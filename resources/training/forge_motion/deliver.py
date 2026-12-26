"""M1 deliverables (``docs/plan.md``, "Training roadmap"): loops, in-place walks and textured GLBs from a trained T2.

    python -m forge_motion.deliver --run RUN [--checkpoint best] [--seeds 1,2,3] [--no-glb] [--preview]
    python -m forge_motion.deliver --clip CLIP.npz --action walk_forward --out DIR [--no-glb] [--preview]

For each exam action, it samples the exam prompt on the warrior with the exam seeds, and keeps the first sample
that passes the exam's basic check (``exam.passes``). Then:

* ``best_loop`` cuts the best cycle by pose and velocity match, and crossfades the seam into the frames before
  the cycle (walks and idle). The loop's last frame then leads into its first as the source's own frames did.
* ``in_place`` takes the forward walk's travel out of the root, keeping its sway and bob. ``walk_in_place`` is an
  export option made this way, not a separate skill (plan). The sampled ``walk_in_place`` is still examined; it is
  not delivered.
* ``export_glb`` writes a skinned GLB on the warrior's textured mesh, with its rigid sword and simulated cape,
  through ``resources/adapters/articulation_export_glb.py``, which reimports the file and checks it.
* Every loop gets a stick preview GIF played twice, so the seam shows. ``--preview`` adds a textured preview
  rendered from the GLB by Blender's Cycles on the CPU (``resources/adapters/render_glb_preview.py``).

Outputs go to ``RUN/deliver/<label>/`` (or ``--out``): ``<name>.npz``, ``<name>.gif``, ``<name>.glb`` with the
exporter's ``<name>.json``, ``<name>_textured.gif``, and ``deliver.json``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, quat_slerp, quat_to_matrix, rotation_6d, standing_height

REPO = Path(__file__).resolve().parents[3]
BLENDER = REPO / "runtime" / "tools" / "blender-4.5.17-windows-x64" / "blender.exe"
EXPORTER = REPO / "resources" / "adapters" / "articulation_export_glb.py"
PREVIEWER = REPO / "resources" / "adapters" / "render_glb_preview.py"
LOOPED = ("walk_forward", "idle")          # actions delivered as loops
IN_PLACE_FROM = {"walk_in_place": "walk_forward"}


# --------------------------------------------------------------------------- loops

def _root_index(spec: ArticulationSpec, clip: MotionClip) -> int:
    return clip.joint_ids.index(next(j.joint_id for j in spec.joints if j.parent_id is None))


def _frame_features(spec: ArticulationSpec, clip: MotionClip) -> list[np.ndarray]:
    """Per-frame blocks for matching, each (T, n): pose, pose velocity, root velocity in the heading frame, height.

    Pose is every non-root joint's local rotation (6D, continuous). The root's velocity is turned into the frame of
    its own heading, so a cycle that ends facing a little to one side still matches. Lengths are in body heights."""
    k = _root_index(spec, clip)
    pose = np.delete(rotation_6d(clip.rotations), k, axis=1).reshape(clip.frames, -1)
    h = standing_height(spec)
    forward = quat_to_matrix(clip.rotations[:, k]) @ np.array([0.0, -1.0, 0.0])
    yaw = np.arctan2(forward[:, 0], -forward[:, 1])
    velocity = np.gradient(clip.root_translation, axis=0) * clip.fps / h
    c, s = np.cos(-yaw), np.sin(-yaw)
    local = np.stack([c * velocity[:, 0] - s * velocity[:, 1], s * velocity[:, 0] + c * velocity[:, 1], velocity[:, 2]], 1)
    return [pose, np.gradient(pose, axis=0), local, clip.root_translation[:, 2:3] / h]


def seam_costs(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """(T, T) cost of a loop that plays frames a..b-1 and wraps to a: how unlike frames a and b are.

    Each block is scaled by its own spread over the clip, so pose, velocity and height weigh alike whatever their
    units; a block that does not move (an idle's root velocity) adds nothing."""
    total = np.zeros((clip.frames, clip.frames))
    for block in _frame_features(spec, clip):
        spread = float(block.std(axis=0).mean())
        z = block / spread if spread > 1e-9 else block * 0.0
        squared = (z * z).sum(axis=1)
        total += np.maximum(squared[:, None] + squared[None, :] - 2.0 * z @ z.T, 0.0) / block.shape[1]
    return total / 4.0


def best_loop(spec: ArticulationSpec, clip: MotionClip, *, min_s: float = 0.6, blend_s: float = 0.2,
              travel: bool = True) -> tuple[MotionClip, dict]:
    """The best looping cycle of ``clip``, with its seam crossfaded; and numbers on how good the seam is.

    The cycle is frames a..b-1 of the source, with the lowest ``seam_costs`` among cycles of at least ``min_s``. The
    last ``blend_s`` seconds fade into the frames just before a (a must leave room for them), moved on by one
    cycle's travel when ``travel``. So the last frame equals frame a-1 moved by the travel, and the loop's wrap is
    the source's own step from a-1 to a. Without ``travel`` (idle), the root returns to where it started."""
    fps, frames = clip.fps, clip.frames
    blend = max(1, round(blend_s * fps))
    shortest = max(2, round(min_s * fps))
    if frames < blend + shortest + 1:
        raise ValueError(f"clip too short to loop: {frames} frames, need at least {blend + shortest + 1}")
    # Rounded, because a steady gait has many equal seams, and rounding noise would pick another one on each machine.
    costs = seam_costs(spec, clip).round(9)
    a_idx, b_idx = np.meshgrid(np.arange(frames), np.arange(frames), indexing="ij")
    allowed = (a_idx >= blend) & (b_idx - a_idx >= shortest)
    # Among near-equal seams, prefer the longer cycle: it repeats less often.
    score = np.where(allowed, costs - 1e-3 * (b_idx - a_idx) / frames, np.inf)
    a, b = (int(v) for v in np.unravel_index(np.argmin(score), score.shape))
    length = b - a
    shift = clip.root_translation[b] - clip.root_translation[a]
    shift[2] = 0.0
    if not travel:
        shift[:] = 0.0
    rotations = clip.rotations[a:b].copy()
    root = clip.root_translation[a:b].copy()
    before_rot, before_root = clip.rotations[a - blend:a], clip.root_translation[a - blend:a] + shift
    weights = (np.arange(1, blend + 1) / blend)
    weights = weights * weights * (3 - 2 * weights)            # smoothstep, 1 on the last frame
    rotations[-blend:] = quat_slerp(rotations[-blend:], before_rot, weights[:, None])
    root[-blend:] = root[-blend:] * (1 - weights[:, None]) + before_root * weights[:, None]
    looped = MotionClip(fps=fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=root,
                        name=f"{clip.name} loop", source=f"{clip.source}+loop", licence=clip.licence)
    pose_a, pose_b = clip.rotations[a], clip.rotations[b]
    dots = np.abs((pose_a * pose_b).sum(axis=-1)).clip(0, 1)
    h = standing_height(spec)
    info = {"start": a, "end": b, "frames": length, "seconds": round(length / fps, 3), "seam_cost": round(float(costs[a, b]), 4),
            "seam_mean_joint_deg": round(float(np.degrees(2 * np.arccos(dots)).mean()), 2),
            "travel_per_cycle_h": round(float(np.linalg.norm(shift[:2]) / h), 3), "blend_frames": blend}
    info["wrap_jump_h"] = round(float(wrap_jump(spec, looped, travel=travel)), 4)
    return looped, info


def wrap_jump(spec: ArticulationSpec, loop: MotionClip, *, travel: bool = True) -> float:
    """The largest joint move at the wrap (last frame to the next cycle's first) over the loop's median largest
    frame-to-frame move. About 1 is seamless; a visible pop is several times larger."""
    from text2model_forge.articulation.motion import clip_world, joint_positions

    positions = joint_positions(clip_world(spec, repeat(loop, 2, travel=travel)))
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=-1).max(axis=1)
    wrap = steps[loop.frames - 1]
    inside = np.delete(steps, loop.frames - 1)
    return float(wrap / max(float(np.median(inside)), 1e-9))


def cycle_travel(loop: MotionClip, *, travel: bool = True) -> np.ndarray:
    """The root's horizontal travel over one cycle of a loop: from its first frame to the next cycle's first frame,
    one step after its last. ``travel=False`` (idle) is no travel."""
    if not travel or loop.frames < 2:
        return np.zeros(3)
    shift = (loop.root_translation[-1] - loop.root_translation[0]) * loop.frames / (loop.frames - 1)
    shift[2] = 0.0
    return shift


def repeat(loop: MotionClip, times: int = 2, *, travel: bool = True) -> MotionClip:
    """The loop played ``times`` times in a row, each cycle moved on by the cycle's travel (the seam shows)."""
    shift = cycle_travel(loop, travel=travel)
    return MotionClip(fps=loop.fps, joint_ids=list(loop.joint_ids), rotations=np.concatenate([loop.rotations] * times),
                      root_translation=np.concatenate([loop.root_translation + n * shift for n in range(times)]),
                      name=loop.name, source=loop.source, licence=loop.licence)


def in_place(loop: MotionClip) -> MotionClip:
    """The loop with its travel taken out of the root, its sway and bob kept, starting at the rest XY.

    Frame i loses i/frames of one cycle's travel, so the frame after the last (the next cycle's first) lands where
    the first frame is: the in-place loop wraps without a jump."""
    shift = cycle_travel(loop)
    root = loop.root_translation.copy()
    steps = (np.arange(loop.frames) / loop.frames)[:, None]
    root[:, :2] = root[:, :2] - root[0, :2] - steps * shift[:2]
    return MotionClip(fps=loop.fps, joint_ids=list(loop.joint_ids), rotations=loop.rotations.copy(), root_translation=root,
                      name=f"{loop.name} in place", source=f"{loop.source}+in_place", licence=loop.licence)


# --------------------------------------------------------------------------- GLB

ALIGNED = ("walk_forward", "jog", "run")     # forward locomotion whose path is turned to the body's facing
ALIGN_MIN_DEG = 2.0
# A crab walk is a few degrees off (run 9: 4 to 22). A larger turn is no crab walk: the facing is read from the first second, and a
# body that turns in it sent the whole path up to 180 degrees round, so a jog ran backwards (23 December: 11 of 48 jogs lost their
# pass this way, and none of the walks, whose turns are all under 25 degrees, needs more).
ALIGN_MAX_DEG = 25.0


def align_travel(spec: ArticulationSpec, clip: MotionClip, *, window_s: float = 1.0) -> tuple[MotionClip, float]:
    """A forward walk's path turned about its start to the body's facing (the hips' facing averaged over the first
    second, as the exam reads it), and the turn in degrees. Run 9 walked straight but 4-22 degrees off its facing, a
    crab walk; training walks are within 1.6 (reviewer, 11 December). Feet are planted again after (``plant_feet``)."""
    from text2model_forge.articulation.motion import clip_world, joint_positions

    sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    if not {"thigh_l", "thigh_r"} <= set(sem):
        return clip, 0.0
    p = joint_positions(clip_world(spec, clip))
    lateral = p[:, sem["thigh_l"], :2] - p[:, sem["thigh_r"], :2]
    angles = np.unwrap(np.arctan2(lateral[:, 1], lateral[:, 0]))
    n = max(1, min(clip.frames, int(round(window_s * clip.fps))))
    facing = float(angles[:n].mean()) - np.pi / 2               # forward is the hip line turned a quarter clockwise
    root = clip.root_translation[:, :2] - clip.root_translation[:1, :2]
    if float(np.linalg.norm(root[-1])) < 0.25 * standing_height(spec):
        return clip, 0.0                                          # hardly travels: nothing to align
    turn = float(np.arctan2(np.sin(facing - np.arctan2(root[-1, 1], root[-1, 0])),
                            np.cos(facing - np.arctan2(root[-1, 1], root[-1, 0]))))
    if not ALIGN_MIN_DEG <= abs(np.degrees(turn)) <= ALIGN_MAX_DEG:
        return clip, 0.0
    c, s_ = np.cos(turn), np.sin(turn)
    path = clip.root_translation.copy()
    path[:, 0] = clip.root_translation[0, 0] + c * root[:, 0] - s_ * root[:, 1]
    path[:, 1] = clip.root_translation[0, 1] + s_ * root[:, 0] + c * root[:, 1]
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations, root_translation=path,
                      name=clip.name, source=clip.source, licence=clip.licence), float(np.degrees(turn))


def finish_for_delivery(spec: ArticulationSpec, action: str, clip: MotionClip) -> MotionClip:
    """What delivery does to a sampled clip before it is checked and handed over: the tremble that every sample carries is taken out
    (``calm.without_tremble``), a joint thrown round in one frame is carried there over a few (``untwist.without_cuts``), a leg that is
    stored half a turn round for the whole clip is turned back (``untwist.limbs_turned_back``), a forward walk's path is turned to its
    facing, legs that pass through each other are set apart (``legs.apart``), a body that hangs in the air is let down (``floor.down_to_the_floor``), the feet are planted (``ik.plant_feet``), what still
    shakes is smoothed (``movement.settle``, no more than it needs), fingers that nobody animated are bent (``hands.close_hands``), and last the body and a person's toes are kept out of the floor (``floor.above_the_floor``). Smoothing after planting left 93% of T2's tries moving like real clips; before planting, 87% (21 December)."""
    from text2model_forge.articulation.ik import plant_feet

    from .calm import without_tremble
    from .check import OFF_THE_GROUND
    from .floor import above_the_floor, down_to_the_floor
    from .hands import close_hands
    from .legs import apart
    from .movement import settle
    from .untwist import STEP_DEG, STEP_TIMES, limbs_turned_back, without_cuts

    clip, _ = without_cuts(without_tremble(clip))
    clip, _ = without_cuts(clip, STEP_DEG, STEP_TIMES)
    clip, _ = limbs_turned_back(spec, clip)
    if action in ALIGNED:
        clip, _ = align_travel(spec, clip)
    clip = apart(spec, clip)
    clip, _ = settle(spec, action, plant_feet(down_to_the_floor(spec, clip, action), spec))
    clip = down_to_the_floor(spec, clip, action)                         # planted feet can hold the body up again
    clip, _ = without_cuts(clip, STEP_DEG, STEP_TIMES)                   # a plant that lets go in a frame, a leg thrown by it
    clip = close_hands(spec, action, clip)
    return clip if action in OFF_THE_GROUND else above_the_floor(spec, clip)


def warrior_asset(root: Path | None = None) -> dict:
    """The warrior as a typed asset: textured source, centred joints, voxel weights, rigid sword, cloth cape."""
    from text2model_forge.articulation.compose import typed_binding
    from text2model_forge.articulation.typed_run import build_typed_asset

    from .manifest import data_root

    base = Path(root) if root else data_root() / "any-motion-20261202"
    config = json.loads((base / "warrior_config.json").read_text(encoding="utf-8"))
    typed = build_typed_asset(config, base)
    typed["binding"] = typed_binding(typed["spec"], typed["vertices"], typed["faces"], typed["part_masks"], typed["weights"])
    return typed


def _on_spec(clip: MotionClip, spec: ArticulationSpec) -> MotionClip:
    """The clip's joints in the spec's order (clips made on another copy of the same rig)."""
    ids = [j.joint_id for j in spec.joints]
    if ids == clip.joint_ids:
        return clip
    missing = sorted(set(ids) - set(clip.joint_ids))
    if missing:
        raise ValueError(f"clip does not animate {missing[:5]}")
    order = [clip.joint_ids.index(j) for j in ids]
    return MotionClip(fps=clip.fps, joint_ids=ids, rotations=clip.rotations[:, order], root_translation=clip.root_translation,
                      name=clip.name, source=clip.source, licence=clip.licence)


def export_glb(asset: dict, clip: MotionClip, out: Path, action: str, *, blender: Path = BLENDER,
               runner=subprocess.run) -> dict:
    """Skin, simulate and bake ``clip`` on the typed asset, then write ``out`` (.glb) through Blender.

    The exporter reimports the GLB and compares frames; its report (``out`` with .json) is returned, with the
    exit code. ``runner`` is ``subprocess.run`` (tests pass a fake)."""
    from text2model_forge.articulation.compose import animate
    from text2model_forge.articulation.export import bake_soft_parts, rig_arrays

    out = Path(out)
    spec = asset["spec"]
    animated = animate(spec, asset["vertices"], asset["faces"], asset["binding"], _on_spec(clip, spec),
                       part_masks=asset["part_masks"], pin_masks=asset.get("pin_masks"))
    baked = bake_soft_parts(animated)
    rig = out.with_name(out.stem + "_rig.npz")
    np.savez_compressed(rig, **rig_arrays(spec, animated, asset["binding"], baked))
    for stale in (out, out.with_suffix(".json")):
        if stale.exists():
            stale.unlink()
    command = [str(blender), "--background", str(asset["sidecar"]["source"]), "--python", str(EXPORTER), "--",
               "--rig", str(rig), "--out", str(out), "--mesh", str(asset["sidecar"]["mesh"]), "--action", action]
    done = runner(command, capture_output=True, text=True)
    report = json.loads(out.with_suffix(".json").read_text(encoding="utf-8")) if out.with_suffix(".json").exists() else {}
    return {"glb": out.name if out.exists() else None, "exit": done.returncode, "check": report,
            "baked_parts": {b.part_id: {k: round(float(v), 5) for k, v in b.error.items()
                                        if isinstance(v, (int, float, np.floating))} for b in baked},
            "log": (done.stdout or "")[-600:] + (done.stderr or "")[-600:] if done.returncode else ""}


def textured_preview(glb: Path, out_gif: Path, *, frames: int = 8, size: int = 320, blender: Path = BLENDER,
                     runner=subprocess.run) -> dict:
    """Render ``frames`` frames of the GLB with Cycles on the CPU and join them into a GIF."""
    from PIL import Image

    folder = out_gif.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    command = [str(blender), "--background", "--factory-startup", "--python", str(PREVIEWER), "--", "--glb", str(glb),
               "--out", str(folder), "--frames", str(frames), "--size", str(size)]
    done = runner(command, capture_output=True, text=True)
    pictures = sorted(folder.glob("frame_*.png"))
    if done.returncode or not pictures:
        return {"gif": None, "exit": done.returncode, "log": (done.stdout or "")[-600:] + (done.stderr or "")[-600:]}
    images = [Image.open(p).convert("RGB") for p in pictures]
    images[0].save(out_gif, save_all=True, append_images=images[1:] + images, duration=160, loop=0)  # played twice
    return {"gif": out_gif.name, "exit": 0, "frames": len(pictures)}


# --------------------------------------------------------------------------- one clip, one run

def retime_for_size(clip: MotionClip, height_m: float | None, *, reference_height_m: float = 1.75) -> MotionClip:
    """The clip played as a body ``height_m`` tall would move it (docs/plan.md "Characters from words": equal Froude
    number, so a 3 m ogre's clip runs 1.31 times longer and a 50 m kaiju's 5.3 times). The path is unchanged in body
    heights; only time stretches. ``None`` leaves the clip as it is."""
    if not height_m:
        return clip
    from text2model_forge.learn.motion_qualities import froude_retime

    return retime(clip, froude_retime(height_m, reference_height_m))


def retime(clip: MotionClip, factor: float) -> MotionClip:
    """The same movement over the same ground in ``factor`` times the time."""
    frames = max(2, round(clip.frames * factor))
    if frames == clip.frames:
        return clip
    t = np.linspace(0.0, clip.frames - 1, frames)
    low = np.floor(t).astype(int)
    high = np.minimum(low + 1, clip.frames - 1)
    w = (t - low)[:, None]
    rotations = np.stack([quat_slerp(clip.rotations[low, j], clip.rotations[high, j], w[:, 0])
                          for j in range(clip.rotations.shape[1])], axis=1)
    root = clip.root_translation[low] * (1 - w) + clip.root_translation[high] * w
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=root,
                      name=clip.name, source=clip.source, licence=clip.licence)


def deliver_clip(spec: ArticulationSpec, action: str, clip: MotionClip, out: Path, *, asset: dict | None = None,
                 glb: bool = True, preview: bool = False, blender: Path = BLENDER, runner=subprocess.run,
                 height_m: float | None = None) -> list[dict]:
    """Every deliverable made from one sampled clip of ``action``: the loop and, for a forward walk, its in-place
    loop, each with a stick GIF and (``glb``) a GLB. ``height_m`` (the Character Card's) retimes the clip for size."""
    from text2model_forge.learn.previews import motion_gif

    from .exam import measure, passes

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clip = retime_for_size(clip, height_m)
    items = []
    loop, info = best_loop(spec, clip, travel=action != "idle")
    made = [(action, loop, info)]
    if action == "walk_forward":
        made.append(("walk_in_place", in_place(loop), {**info, "from": "walk_forward", "travel_per_cycle_h": 0.0}))
    for name, motion, numbers in made:
        motion.save(out / f"{name}.npz")
        twice = repeat(motion, 2, travel=name == "walk_forward")
        motion_gif((spec, twice), out / f"{name}.gif", size_px=280, title=f"{name} (loop played twice)")
        checked = measure(spec, twice)
        item = {"name": name, "loop": numbers, "exam_check_on_two_loops": passes(name, checked),
                "measured": {k: v for k, v in checked.items() if not isinstance(v, list)}, "gif": f"{name}.gif"}
        if glb and asset is not None:
            item["glb"] = export_glb(asset, motion, out / f"{name}.glb", name, blender=blender, runner=runner)
            if preview and item["glb"]["glb"]:
                item["preview"] = textured_preview(out / f"{name}.glb", out / f"{name}_textured.gif", blender=blender,
                                                   runner=runner)
        items.append(item)
    return items


def deliver(run: Path, checkpoint: str | None = "best", *, seeds: tuple[int, ...] = (1, 2, 3), device: str = "cuda",
            cfg: float = 3.0, glb: bool = True, preview: bool = False, log=print) -> dict:
    """The M1 deliverables of a run's checkpoint (sampling needs the GPU; everything after it runs on the CPU)."""
    from .exam import exam_prompts, exam_rigs, measure, passes
    from text2model_forge.articulation.ik import plant_feet

    from .features import features_to_clip
    from .train import generate, load_generator

    run = Path(run)
    model, meta, stats, path = load_generator(run, checkpoint, device)
    rigs, prompts = exam_rigs(meta), exam_prompts(meta)
    if "warrior" not in rigs:
        raise SystemExit("the warrior benchmark files are missing under the data root; nothing to deliver on")
    spec = rigs["warrior"]
    label = path.stem
    out = run / "deliver" / label
    out.mkdir(parents=True, exist_ok=True)
    asset = warrior_asset() if glb else None
    record = {"run": run.name, "checkpoint": path.name, "seeds": list(seeds), "cfg": cfg, "started": time.strftime("%Y-%m-%d %H:%M"),
              "items": [], "skipped": []}
    for action in [a for a in LOOPED if a in prompts]:
        chosen = None
        for seed in seeds:
            feature = generate(model, meta, stats, spec, [prompts[action]], seed=seed, device=device, cfg=cfg)[0]
            clip = plant_feet(features_to_clip(spec, feature, name=f"warrior {action} {seed}", source=f"forge-t2:{path.name}",
                                               licence=meta["licence"]["use"]), spec)        # delivered feet stay planted
            if passes(action, measure(spec, clip)):
                chosen = (seed, clip)
                break
        if chosen is None:
            record["skipped"].append({"action": action, "why": f"no seed of {list(seeds)} passed the exam's check"})
            log(f"deliver: {action} skipped, no passing sample")
            continue
        items = deliver_clip(spec, action, chosen[1], out, asset=asset, glb=glb, preview=preview)
        for item in items:
            item["seed"] = chosen[0]
        record["items"] += items
        log(f"deliver: {action} seed {chosen[0]}: " + "; ".join(
            f"{i['name']} {i['loop']['seconds']} s, seam x{i['loop']['wrap_jump_h']}"
            + (f", GLB {'ok' if i.get('glb', {}).get('exit') == 0 else 'FAILED'}" if 'glb' in i else "") for i in items))
    (out / "deliver.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.deliver")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clip", type=Path, help="deliver an existing clip on the warrior instead of sampling")
    parser.add_argument("--action", choices=LOOPED, default="walk_forward")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-glb", action="store_true")
    parser.add_argument("--preview", action="store_true", help="textured preview GIFs (Blender Cycles on the CPU)")
    args = parser.parse_args()
    if args.clip:
        from .manifest import data_root

        spec = ArticulationSpec.model_validate_json(
            (data_root() / "any-motion-20261202" / "warrior_centred_spec.json").read_text(encoding="utf-8"))
        out = args.out or args.clip.parent / f"{args.clip.stem}-deliver"
        items = deliver_clip(spec, args.action, MotionClip.load(args.clip), out,
                             asset=None if args.no_glb else warrior_asset(), glb=not args.no_glb, preview=args.preview)
        (out / "deliver.json").write_text(json.dumps({"clip": str(args.clip), "items": items}, indent=1, default=str),
                                          encoding="utf-8")
        print(json.dumps(items, indent=1, default=str))
        return
    if not args.run:
        parser.error("--run or --clip is required")
    record = deliver(args.run, args.checkpoint, seeds=tuple(int(s) for s in args.seeds.split(",")), device=args.device,
                     cfg=args.cfg, glb=not args.no_glb, preview=args.preview)
    print(json.dumps({k: v for k, v in record.items() if k != "items"}, indent=1))


if __name__ == "__main__":
    main()
