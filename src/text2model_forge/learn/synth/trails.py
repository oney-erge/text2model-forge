"""Motions made from how the animal moves, for cells whose library clip is missing or wrong (plan step P2c).

- **slither**: a snake's body follows its own head's track, so no part slides sideways. The only library clip is a
  sidewinding one, which travels across its own body; under "slithers forward" it taught the wrong motion.
- **swim**: a fish sends a wave down its body that grows toward the tail, side to side; a dolphin or whale sends it up and
  down. The library has one shark.
- **land**: a bird or dragon comes down on flapping or held wings, pitches up to brake, touches down and stands. The
  library has one landing for each.

Every draw of the parameters is its own performance, named in the row's lineage.
"""
from __future__ import annotations

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.motion import MotionClip, clip_world, matrix_to_quat, rest_world
from . import reference as R
from . import v3
from .rigs import body_scale

FRAMES, FPS = v3.WINDOW, v3.FPS
LICENCE = "Apache-2.0 (Text2Model Forge, procedural)"


def _turn(axis: int, angle: np.ndarray) -> np.ndarray:
    """Rotation matrices about x (0) or z (2)."""
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(c), np.ones_like(c)
    rows = [[one, zero, zero], [zero, c, -s], [zero, s, c]] if axis == 0 else [[c, -s, zero], [s, c, zero], [zero, zero, one]]
    return np.stack([np.stack(row, -1) for row in rows], -2)


def _clip_from_world(spec: ArticulationSpec, world: np.ndarray, root_path: np.ndarray, name: str, source: str) -> MotionClip:
    """A clip from each joint's world rotation since rest and the root's path since rest."""
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    local = np.empty_like(world)
    for i, joint in enumerate(spec.joints):
        local[:, i] = world[:, i] if joint.parent_id is None else np.swapaxes(world[:, index[joint.parent_id]], -1, -2) @ world[:, i]
    return MotionClip(fps=FPS, joint_ids=[j.joint_id for j in spec.joints], rotations=matrix_to_quat(local), root_translation=root_path,
                      name=name, source=source, licence=LICENCE)


def body_line(spec: ArticulationSpec) -> list[int]:
    """The joints along the body, head first (a serpent's neck runs forward from its root, its spine back)."""
    semantic = {j.semantic: i for i, j in enumerate(spec.joints) if j.semantic}

    def run(prefix: str) -> list[int]:
        return [semantic[k] for k in sorted(k for k in semantic if k.startswith(prefix))]

    neck, back = run("neck_"), run("spine_") or run("tail_")
    return [semantic["head"], *reversed(neck), semantic["pelvis"], *back]


def _ease(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


# --------------------------------------------------------------------------- slither


def slither(spec: ArticulationSpec, rng: np.random.Generator) -> tuple[MotionClip, dict]:
    line = body_line(spec)
    rest = rest_world(spec)[:, :3, 3]
    length = float(np.linalg.norm(np.diff(rest[line], axis=0), axis=1).sum())
    params = {"wave_h": round(float(rng.uniform(0.07, 0.17)), 3), "waves": round(float(rng.uniform(1.1, 2.3)), 2),
              "travel_h_s": round(float(rng.uniform(0.25, 0.9)), 3), "curve_deg_s": round(float(rng.choice([0.0, 0.0, 1.0]) * rng.uniform(-14, 14)), 1),
              "wander": round(float(rng.uniform(0.0, 0.3)), 2), "surge": round(float(rng.uniform(0.0, 0.35)), 2),
              "head_up_deg": round(float(rng.choice([0.0, 1.0]) * rng.uniform(5, 25)), 1), "phase": round(float(rng.uniform(0, 2 * np.pi)), 2)}
    wave = length / params["waves"]
    # The track, as a fine curve: a heading that swings with distance makes constant-speed S-bends (a meander), and a slow
    # drift of the mean heading makes the snake turn.
    step = length / 400
    total = length * 1.2 + params["travel_h_s"] * length * FRAMES / FPS * 1.4
    u = np.arange(0, total, step)
    swing = np.arctan(2 * np.pi * params["wave_h"] * length / wave)
    drift = np.radians(params["curve_deg_s"]) / max(params["travel_h_s"] * length, 1e-9) * (u - length)
    local_wave = 1.0 + params["wander"] * np.sin(2 * np.pi * u / (3.3 * wave) + params["phase"] * 2)
    heading = swing * local_wave * np.sin(2 * np.pi * u / wave + params["phase"]) + drift
    track = np.stack([np.cumsum(np.sin(heading)), -np.cumsum(np.cos(heading))], 1) * step                 # -y is forward
    t = np.arange(FRAMES) / FPS
    pace = params["travel_h_s"] * length
    head_at = length * 1.02 + pace * t + params["surge"] * pace / 2.5 * np.sin(2.5 * t + params["phase"])
    flat = np.linalg.norm(np.diff(rest[line][:, :2], axis=0), axis=1)                                     # bones seen from above
    points = np.empty((FRAMES, len(line), 2))
    for f in range(FRAMES):                                     # each joint sits on the track, one bone's length behind the last
        at = head_at[f]
        here = np.array([np.interp(at, u, track[:, 0]), np.interp(at, u, track[:, 1])])
        points[f, 0] = here
        for k, bone in enumerate(flat, start=1):
            behind = at - bone
            for _ in range(4):                                  # the chord, not the arc, is the bone
                spot = np.array([np.interp(behind, u, track[:, 0]), np.interp(behind, u, track[:, 1])])
                behind -= bone - np.linalg.norm(spot - here)
            at, here = behind, np.array([np.interp(behind, u, track[:, 0]), np.interp(behind, u, track[:, 1])])
            points[f, k] = here
    world = np.tile(np.eye(3), (FRAMES, len(spec.joints), 1, 1))
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    place = {joint: k for k, joint in enumerate(line)}
    for i, joint in enumerate(spec.joints):                     # a joint turns as the bone below it lies on the track
        child = next((index[c] for c in spec.children().get(joint.joint_id, []) if index[c] in place), None)
        if i in place and child is not None:
            a, b, ra, rb = points[:, place[i]], points[:, place[child]], rest[i, :2], rest[child, :2]
            world[:, i] = _turn(2, np.arctan2((b - a)[:, 1], (b - a)[:, 0]) - np.arctan2((rb - ra)[1], (rb - ra)[0]))
        elif joint.parent_id is not None:
            world[:, i] = world[:, index[joint.parent_id]]
    if params["head_up_deg"]:
        for share, name in ((0.5, "neck_02"), (1.0, "neck_03"), (0.4, "head")):
            for i, joint in enumerate(spec.joints):
                if joint.semantic == name or (name == "head" and joint.semantic == "jaw"):
                    world[:, i] = world[:, i] @ _turn(0, np.full(FRAMES, -np.radians(params["head_up_deg"]) * share))
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    path = np.zeros((FRAMES, 3))
    path[:, :2] = points[:, place[root]] - rest[root, :2]
    clip = _clip_from_world(spec, world, path, "serpent:slither", "forge-procedural:slither")
    return R.ground(spec, clip, "serpent"), params


# --------------------------------------------------------------------------- swim


SWIMMERS = {"fish": dict(subject=("A fish", "The fish"), axis=2, waves=(0.8, 1.2), tail=(0.07, 0.13), head=(0.005, 0.02), beats=(1.2, 3.2)),
            "eel": dict(subject=("An eel", "A long fish"), axis=2, waves=(1.3, 2.0), tail=(0.08, 0.14), head=(0.03, 0.06), beats=(0.8, 1.8)),
            "shark": dict(subject=("A shark", "A big fish"), axis=2, waves=(0.6, 0.95), tail=(0.08, 0.15), head=(0.01, 0.03), beats=(0.5, 1.2)),
            "dolphin": dict(subject=("A dolphin", "A whale"), axis=0, waves=(0.5, 0.85), tail=(0.08, 0.16), head=(0.015, 0.035), beats=(0.4, 1.3))}


def swim(spec: ArticulationSpec, rng: np.random.Generator) -> tuple[MotionClip, dict]:
    kind = str(rng.choice(list(SWIMMERS)))
    k = SWIMMERS[kind]
    line = body_line(spec)
    rest = rest_world(spec)[:, :3, 3]
    length = float(np.linalg.norm(np.diff(rest[line], axis=0), axis=1).sum())
    beats = float(rng.uniform(*k["beats"]))
    params = {"swimmer": kind, "beats_s": round(beats, 2), "waves": round(float(rng.uniform(*k["waves"])), 2),
              "tail_h": round(float(rng.uniform(*k["tail"])), 3), "head_h": round(float(rng.uniform(*k["head"])), 3),
              "coast": round(float(rng.choice([0.0, 0.0, 1.0]) * rng.uniform(0.3, 0.8)), 2), "turn_deg_s": round(float(rng.choice([0.0, 0.0, 1.0]) * rng.uniform(-18, 18)), 1),
              "rise_h_s": round(float(rng.choice([0.0, 1.0]) * rng.uniform(-0.12, 0.12)), 3), "phase": round(float(rng.uniform(0, 2 * np.pi)), 2),
              "altitude_h": round(float(rng.uniform(0.4, 1.2)), 2)}
    params["travel_h_s"] = round(float(np.clip(0.62 * beats * params["waves"] ** -0.3 * rng.uniform(0.75, 1.15), 0.25, 2.2)), 3)
    t = np.arange(FRAMES) / FPS
    effort = 1.0 - params["coast"] * (0.5 + 0.5 * np.sin(2 * np.pi * t / 2.6 + params["phase"])) ** 2        # beat, then glide
    cycle = 2 * np.pi * np.cumsum(beats * (0.35 + 0.65 * effort)) / FPS + params["phase"]
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rest[line], axis=0), axis=1))]) / length
    spread = params["head_h"] + (params["tail_h"] - params["head_h"]) * along ** 1.8
    offset = spread[None] * np.sin(2 * np.pi * params["waves"] * along[None] - cycle[:, None]) * effort[:, None] * length
    way = np.radians(params["turn_deg_s"]) * t
    world = np.tile(np.eye(3), (FRAMES, len(spec.joints), 1, 1))
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    place = {joint: n for n, joint in enumerate(line)}
    course = _turn(2, way)
    for i, joint in enumerate(spec.joints):
        # Toward the tail: the root also has the head as a child.
        child = next((index[c] for c in spec.children().get(joint.joint_id, []) if index[c] in place and i in place and place[index[c]] > place[i]), None)
        if i in place and child is not None:
            slope = (offset[:, place[child]] - offset[:, place[i]]) / max((along[place[child]] - along[place[i]]) * length, 1e-9)
            bend = np.arctan(slope)
            # Along +y (toward the tail) a shift toward +x is a turn of -bend about z; a rise is a turn of +bend about x.
            world[:, i] = course @ _turn(k["axis"], -bend if k["axis"] == 2 else bend)
        elif joint.parent_id is not None:
            world[:, i] = world[:, index[joint.parent_id]]
            if (joint.semantic or "").startswith("fin_front") and "tip" not in joint.semantic:
                beat = np.radians(8 + 10 * effort) * np.sin(cycle * 0.5 + (0.0 if kind != "dolphin" else np.pi / 3))
                side = 1.0 if joint.semantic.endswith("_l") else -1.0
                lift = np.stack([np.stack([np.cos(beat * side), np.zeros(FRAMES), np.sin(beat * side)], -1), np.tile([0.0, 1.0, 0.0], (FRAMES, 1)),
                                 np.stack([-np.sin(beat * side), np.zeros(FRAMES), np.cos(beat * side)], -1)], -2)
                world[:, i] = world[:, i] @ lift
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    pace = params["travel_h_s"] * length * (0.55 + 0.45 * effort)
    path = np.zeros((FRAMES, 3))
    path[:, 0] = np.cumsum(np.sin(way) * pace) / FPS
    path[:, 1] = -np.cumsum(np.cos(way) * pace) / FPS
    path[:, 2] = params["altitude_h"] * length + params["rise_h_s"] * length * t
    sideways = offset[:, place[root]]
    if k["axis"] == 2:
        path[:, 0] += np.cos(way) * sideways
        path[:, 1] += np.sin(way) * sideways
    else:
        path[:, 2] += sideways
    return _clip_from_world(spec, world, path, "marine:swim", f"forge-procedural:swim-{kind}"), params


# --------------------------------------------------------------------------- land


def land(spec: ArticulationSpec, rng: np.random.Generator, family: str, flights: dict[str, MotionClip], stand: MotionClip) -> tuple[MotionClip, dict]:
    """``flights``: clips already on this body, wings moving, root in place ("flap", "glide"); ``stand``: its idle."""
    h = body_scale(spec)
    kind = str(rng.choice(sorted(flights)))
    params = {"approach": kind, "from_h": round(float(rng.uniform(0.7, 2.2)), 2), "in_h_s": round(float(rng.uniform(0.6, 2.0)), 2),
              "touch_s": round(float(rng.uniform(1.6, 2.8)), 2), "flare_deg": round(float(rng.uniform(12, 38)), 1),
              "flare_s": round(float(rng.uniform(0.5, 0.9)), 2), "run_out_h": round(float(rng.uniform(0.0, 0.25)), 2), "retime": round(float(rng.uniform(0.85, 1.2)), 2)}
    touch = int(params["touch_s"] * FPS)
    fold = int(0.45 * FPS)
    flight = v3.resample(flights[kind], max(4, round(flights[kind].frames * params["retime"])))
    flight = v3.tile(flight, touch + fold)
    if "flap" in flights and kind != "flap":                    # a glide still brakes with a wing beat or two
        beat = v3.tile(flights["flap"], int(params["flare_s"] * FPS) + fold + 12)
        flight = v3.chain(v3.tile(flight, touch - int(params["flare_s"] * FPS)), beat, 0.3)
    n = flight.frames
    t = np.arange(n) / FPS
    flight = MotionClip(fps=FPS, joint_ids=list(flight.joint_ids), rotations=flight.rotations.copy(), root_translation=np.zeros((n, 3)), name="", source="", licence="")
    pitch = np.radians(params["flare_deg"]) * _ease((t - (params["touch_s"] - params["flare_s"])) / (0.6 * params["flare_s"])) * (1 - _ease((t - params["touch_s"] + 0.1) / 0.35))
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    from ...articulation.motion import quat_multiply

    flight.rotations[:, root] = quat_multiply(matrix_to_quat(_turn(0, -pitch)), flight.rotations[:, root])
    clip = v3.chain(flight, v3.tile(stand, FRAMES), 0.45)
    clip = MotionClip(fps=FPS, joint_ids=list(clip.joint_ids), rotations=clip.rotations[:FRAMES], root_translation=np.zeros((FRAMES, 3)), name="", source="", licence="")
    # The height is set from the feet: they come down on one smooth line and stay on the ground from the touch on.
    feet = [next(i for i, j in enumerate(spec.joints) if j.joint_id == f) for f in R.soles_of(spec, family)]
    low = clip_world(spec, clip)[:, feet, 2, 3].min(1)
    s = np.arange(FRAMES) / FPS / params["touch_s"]
    clearance = params["from_h"] * h * (1 - _ease(np.clip(s * 0.5 + 0.5 * s ** 2, 0, 1)))
    path = np.zeros((FRAMES, 3))
    path[:, 2] = clearance - low
    speed = params["in_h_s"] * h * (1 - _ease((s - 0.45) / 0.55)) + 0.0
    path[:, 1] = -np.cumsum(speed) / FPS - params["run_out_h"] * h * _ease((s - 0.9) / 0.25)
    clip.root_translation = path
    clip.name, clip.source, clip.licence = f"{family}:land", f"forge-composed:land-{kind}", v3.LICENCE
    return clip, params


# --------------------------------------------------------------------------- rows


RIGHTS = {"source_id": "forge-procedural-motion", "licence": LICENCE, "bucket": "commercial",
          "terms_url": "https://github.com/oney-erge/text2model-forge/blob/main/LICENSE", "attribution": "Text2Model Forge"}


def build(out, family: str, action: str, *, count: int = 120, seed: int = 21, first_seed: int = 1600, reference_dir=None, log=print) -> dict:
    """``count`` windows of ``action``, one draw of its parameters and one body each; the exam's rule must pass where it has one."""
    import hashlib
    import json
    from pathlib import Path

    from ..curation import taxonomy as T
    from ..curation.wording import wordings
    from .judge import judge

    out = Path(out)
    rng = np.random.default_rng(seed)
    references = v3.load_family_references(family, Path(reference_dir)) if action == "land" else {}
    reference = next(iter(references.values()), None)
    rows, rejected = [], []
    for n, (rig_id, split, spec) in enumerate(v3.rigs_for(family, count, first_seed)):
        if action == "slither":
            clip, params = slither(spec, rng)
        elif action == "swim":
            clip, params = swim(spec, rng)
        else:
            flap, hold = ("Flap", "Glide") if family == "bird" else ("Fly Flap", "Fly Glide")
            moved = {k: R.to_rig(reference, reference["clips"][k], spec, family, airborne=k != "Idle")[0] for k in (flap, hold, "Idle")}
            clip, params = land(spec, rng, family, {"flap": moved[flap], "glide": moved[hold]}, moved["Idle"])
        if rng.random() < 0.5:
            clip = v3.mirror(clip, spec)
            params["mirrored"] = True
        checks = judge(spec, clip, action=action, in_place=False)
        reasons = [c for c in ("no_glitch", "smooth") if not checks.checks.get(c, True)]
        ruled = v3._creature_rule(spec, family, action, clip)
        if ruled is False:
            reasons.append(f"fails the {action} rule")
        clip_id = f"{rig_id}-{action}-{n}"
        if reasons:
            rejected.append({"id": clip_id, "action": action, "reasons": reasons, "params": params})
            continue
        low, high = {"slither": (0.4, 0.7), "swim": (0.55, 1.3)}.get(action, (-1.0, 99.0))
        speed = "" if action == "land" else "slowly" if params["travel_h_s"] < low else "quickly" if params["travel_h_s"] > high else ""
        turn = float(params.get("curve_deg_s", params.get("turn_deg_s", 0.0))) * 4 * (-1 if params.get("mirrored") else 1)
        text = T.caption(family, action, speed=speed, direction="" if action == "land" else "forward", turn_deg=turn if abs(turn) > 45 else 0.0)
        path = out / "accepted" / family / action / f"{clip_id}.npz"
        sha = v3._write(path, spec, clip, family, action, clip_id, rig_id, split, text)
        row = v3._row(out, path, sha, family, action, clip_id, rig_id, split, text, params, {k: round(float(v), 4) for k, v in checks.numbers.items() if isinstance(v, (int, float))})
        row["rights"] = {**(RIGHTS if action != "land" else row["rights"]), "item_id": clip_id}
        row["in_place"] = False
        row["motion_sha256"] = v3.motion_fingerprint(clip)
        mark = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
        kind = params.get("swimmer") or params.get("approach") or action
        row["lineage"].update(reference=f"forge-{'composed' if action == 'land' else 'procedural'}/{family}-{action}:{kind}-{mark}", generator="synth.trails")
        if action == "land":                                    # it is made from these clips, so it shares their split
            names = {"flap": flap, "glide": hold}
            row["lineage"]["params"]["lead_idle"] = f"{reference['rig']}:Idle"
            row["lineage"]["params"]["hold"] = f"{reference['rig']}:{names[params['approach']]}"
        if action == "swim":
            row["text"]["persona_captions"] = wordings(text, family, action, 5, seed=n, subjects=SWIMMERS[params["swimmer"]]["subject"])
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejected), encoding="utf-8")
    splits = {s: sorted({r["group_id"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")}
    (out / "splits.json").write_text(json.dumps({**splits, "version": "trails-rig-holdout"}, indent=1), encoding="utf-8")
    summary = {"family": family, "action": action, "accepted": len(rows), "rejected": len(rejected), "performances": len({r["lineage"]["reference"] for r in rows})}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if not (out / "status.json").exists():
        (out / "status.json").write_text(json.dumps({"status": "needs_curation", "dataset_version": "trails-v1", "open_items": ["reviewer look at review/"]}, indent=1), encoding="utf-8")
    log(json.dumps(summary))
    return summary
