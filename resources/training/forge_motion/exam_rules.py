"""The exam's rules for every family (``docs/plan.md``, "Exam for non-humanoid families"; D5 exam set).

    python -m forge_motion.exam_rules --clips DIR [--exam-set EXAM_SET_DIR]

``score`` gives one verdict per (rig, action, clip), using rules that are already decided. Nothing here sets a
threshold:

* humanoid ``walk_forward``, ``walk_in_place`` and ``idle``: ``exam.measure`` and ``exam.passes``, M1's rules
  (data-curation-plan 7.5);
* the six creature actions the reviewer ruled on 6 December (``CREATURE_RULES``: trot, sit, slither, glide, dive,
  land; rule name ``creature-v1``, thresholds in docs/plan.md "Exam rules for creature actions"): measured here;
* any action with a D2.1 measurement rule (walk forward or backward, run, flap, take-off and the strikes,
  ``profile_d21.rule_passes``, ruled 5 December): the D2.1 rule on the clip;
* any other action (turn, jump, wave, fall, ...): **no exam rule yet**. ``pass`` is None and the owner's look
  decides. As information only, ``d6_action_check`` carries the D6 code judge's ``action`` check
  (reviewer-confirmed for synthetic data) for the reviewer to adopt or replace.

``run_exam_set`` scores every clip a sampler made for the D5 exam set (rigs, prompts per family, seeds). It serves the
UniMate baseline now and T2 v2 (M4) later, and writes ``exam_rules.json`` and a page.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world
from text2model_forge.learn.curation import profile_d21
from text2model_forge.learn.synth.judge import judge
from text2model_forge.learn.synth.rigs import body_scale, legs

M1_ACTIONS = ("walk_forward", "walk_in_place", "idle")     # exam.passes has humanoid rules for these
IN_PLACE_ACTIONS = {"walk_in_place", "idle", "sit", "bite", "attack_strike", "attack_thrust", "punch", "kick", "wave",
                    "turn", "roar", "tail_swing", "strike", "glide", "fly_flap"}


# --------------------------------------------------------------------------- creature rules (reviewer, 6 December)
# First values from docs/plan.md "Exam rules for creature actions", measured there on engine-made positive and
# negative clips and on the 51 accepted pilot trots re-made with the fixed leg limits. Lengths in body_scale units.
CREATURE_RULES: dict[str, tuple[str, ...]] = {
    "trot": ("quadruped", "dragon"), "sit": ("quadruped", "dragon"), "slither": ("serpent",),
    "glide": ("bird", "dragon"), "dive": ("bird", "dragon"), "land": ("bird", "dragon"),
}
CREATURE_RULE = "creature-v1"
TROT_DIAGONAL_MIN, TROT_SAME_SIDE_MAX = 0.4, 0.3            # foot-height correlation of diagonal / same-side pairs
SIT_DROP_MIN, SIT_CHEST_ABOVE_MIN, SIT_RANGE_MAX = 0.25, 0.2, 0.10
SLITHER_WAVE_MIN = 0.03                                     # median lateral spine wave
GLIDE_AIRBORNE_MIN, GLIDE_SPAN_RATIO_MIN, GLIDE_FORWARD_MIN = 0.5, 2.0, 0.5
DIVE_FALL_MIN, DIVE_FORWARD_MIN, DIVE_FEET_MIN = 1.0, 0.5, 0.1
LAND_FALL_MIN, LAND_FEET_MAX = 0.5, 0.05
WING_TIPS = (("wing_tip_l", "wing_tip_r"), ("wing_digit_1_02_l", "wing_digit_1_02_r"), ("wing_hand_l", "wing_hand_r"))


def _find(spec: ArticulationSpec, *names: str) -> int | None:
    """Index of the first joint whose semantic or id is one of ``names``."""
    for name in names:
        for n, joint in enumerate(spec.joints):
            if name in (joint.semantic, joint.joint_id):
                return n
    return None


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    scale = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / scale) if scale > 1e-12 else 0.0


def _gait_rhythm(spec: ArticulationSpec, p: np.ndarray) -> dict[str, float] | None:
    """Mean foot-height correlation of the diagonal pairs (LF-RH, RF-LH) and of the same-side pairs."""
    feet = {key: _find(spec, f"{end}_foot_{side}") for key, (end, side) in
            {"LF": ("front", "l"), "RF": ("front", "r"), "LH": ("back", "l"), "RH": ("back", "r")}.items()}
    if any(index is None for index in feet.values()):
        return None
    z = {key: p[:, index, 2] for key, index in feet.items()}
    return {"diagonal_corr": (_correlation(z["LF"], z["RH"]) + _correlation(z["RF"], z["LH"])) / 2,
            "same_side_corr": (_correlation(z["LF"], z["LH"]) + _correlation(z["RF"], z["RH"])) / 2}


def _lateral_wave(spec: ArticulationSpec, p: np.ndarray) -> float | None:
    """Median over frames of the spine's largest sideways deviation from the body's own mean line.

    Sideways is perpendicular (in the ground plane) to the chord from the first spine joint to the last, so the
    number does not depend on which way the animal heads."""
    spine = [n for n, joint in enumerate(spec.joints) if str(joint.semantic or joint.joint_id).startswith("spine_")]
    if len(spine) < 4:
        return None
    waves = []
    for frame in p[:, spine, :2]:
        chord = frame[-1] - frame[0]
        length = float(np.linalg.norm(chord))
        if length < 1e-6:
            continue
        side = np.array([-chord[1], chord[0]]) / length
        offsets = frame @ side
        waves.append(float(np.abs(offsets - offsets.mean()).max()))
    return float(np.median(waves)) if waves else None


def _feet_end(spec: ArticulationSpec, p: np.ndarray, ground: float) -> float | None:
    """Height of the lowest foot or toe at the last frame, above the rest's lowest joint."""
    feet = [n for n, joint in enumerate(spec.joints) if (joint.semantic or "").startswith("toe_")]
    feet += [next(i for i, j in enumerate(spec.joints) if j.joint_id == leg.effector) for leg in legs(spec)]
    return float(p[-1, feet, 2].min() - ground) if feet else None


def creature_numbers(spec: ArticulationSpec, clip: MotionClip) -> dict[str, Any]:
    """Every measurement the six creature rules read, in body_scale units (None where the rig lacks the joints)."""
    h = body_scale(spec)
    p = joint_positions(clip_world(spec, clip)) / h
    rest = joint_positions(rest_world(spec)) / h
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    pelvis, chest = _find(spec, "pelvis") or root, _find(spec, "chest")
    m = profile_d21.measure(spec, p * h, h, clip.fps)
    out: dict[str, Any] = {"d_f_h": m["d_f_h"], "in_place": bool(m["in_place"]), "wing_stroke_h": m["wing_stroke_h"],
                           "root_range_h": m["root_range_h"], "fall_h": float(p[0, root, 2] - p[-1, root, 2]),
                           "root_lift_min_h": float(p[:, root, 2].min() - rest[root, 2])}
    out.update(_gait_rhythm(spec, p) or {})
    out["pelvis_drop_h"] = float(p[0, pelvis, 2] - p[-1, pelvis, 2])
    out["chest_above_pelvis_h"] = float(p[-1, chest, 2] - p[-1, pelvis, 2]) if chest is not None else None
    out["lateral_wave_h"] = _lateral_wave(spec, p)
    tips = next(((_find(spec, a), _find(spec, b)) for a, b in WING_TIPS if _find(spec, a) is not None and _find(spec, b) is not None), None)
    if tips is not None:
        span = np.linalg.norm(p[:, tips[0]] - p[:, tips[1]], axis=1).mean()
        rest_span = float(np.linalg.norm(rest[tips[0]] - rest[tips[1]]))
        out["span_ratio"] = float(span / rest_span) if rest_span > 1e-9 else None
    else:
        out["span_ratio"] = None
    out["feet_end_h"] = _feet_end(spec, p, float(rest[:, 2].min()))
    return out


def creature_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any] | None:
    """The reviewer's creature rule for ``action`` on ``clip``, or None when this (family, action) has none."""
    if family not in CREATURE_RULES.get(action, ()):
        return None
    n = creature_numbers(spec, clip)
    forward = n["d_f_h"]

    def have(*keys: str) -> bool:
        return all(n.get(key) is not None for key in keys)

    if action == "trot":
        ok = (have("diagonal_corr", "same_side_corr") and (forward >= profile_d21.FORWARD_DF_H or n["in_place"])
              and n["diagonal_corr"] >= TROT_DIAGONAL_MIN and n["same_side_corr"] <= TROT_SAME_SIDE_MAX)
    elif action == "sit":
        ok = (have("chest_above_pelvis_h") and n["pelvis_drop_h"] >= SIT_DROP_MIN
              and n["chest_above_pelvis_h"] >= SIT_CHEST_ABOVE_MIN and n["root_range_h"] <= SIT_RANGE_MAX)
    elif action == "slither":
        ok = have("lateral_wave_h") and forward >= profile_d21.FORWARD_DF_H and n["lateral_wave_h"] >= SLITHER_WAVE_MIN
    elif action == "glide":
        ok = (have("span_ratio") and n["root_lift_min_h"] >= GLIDE_AIRBORNE_MIN and n["span_ratio"] >= GLIDE_SPAN_RATIO_MIN
              and n["wing_stroke_h"] < profile_d21.FLAP_H and forward >= GLIDE_FORWARD_MIN)
    elif action == "dive":
        ok = have("feet_end_h") and n["fall_h"] >= DIVE_FALL_MIN and forward >= DIVE_FORWARD_MIN and n["feet_end_h"] >= DIVE_FEET_MIN
    else:  # land
        ok = have("feet_end_h") and n["fall_h"] >= LAND_FALL_MIN and n["feet_end_h"] <= LAND_FEET_MAX
    return {"rule": CREATURE_RULE, "pass": bool(ok), "numbers": _plain(n)}


def score(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> dict[str, Any]:
    """One verdict: ``rule`` names the rule used (``m1``, ``d2.1`` or None), ``pass`` is its result or None."""
    if family == "humanoid" and action in M1_ACTIONS:
        from .exam import measure, passes

        m = measure(spec, clip)
        return {"rule": "m1", "pass": bool(passes(action, m)), "numbers": _plain(m)}
    creature = creature_rule(spec, family, action, clip)
    if creature is not None:
        return creature
    positions = joint_positions(clip_world(spec, clip))
    m = profile_d21.measure(spec, positions, body_scale(spec), clip.fps)
    ruled = profile_d21.rule_passes(action, m)
    out: dict[str, Any] = {"rule": "d2.1" if ruled is not None else None, "pass": ruled, "numbers": _plain(m)}
    if ruled is None:
        verdict = judge(spec, clip, action=action, in_place=action in IN_PLACE_ACTIONS)
        out["d6_action_check"] = verdict.checks.get("action")
        out["d6_issues"] = verdict.issues[:3]
    return out


def _plain(m: dict) -> dict:
    return {k: (round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
            for k, v in m.items() if not isinstance(v, list)}


def run_exam_set(exam_set: Path, clips: Path, *, out: Path | None = None) -> dict:
    """Score every clip under ``clips/<rig>/<rig>_<action>_<seed>.npz`` (the baseline's layout) for the exam set.

    Rigs whose file does not match its recorded hash are refused, as in ``baseline.load_exam_set``. Counts per rig and
    action are passes / scored for ruled cells; unruled cells list their clips for the owner's look."""
    from .baseline import load_exam_set

    exam, rigs, refused = load_exam_set(Path(exam_set))
    families = {r["id"]: r["family"] for r in exam.get("rigs", [])}
    rows, counts = [], {}
    for rig_id, rig_path in rigs.items():
        spec = ArticulationSpec.model_validate_json(rig_path.read_text(encoding="utf-8"))
        family = families[rig_id]
        for action in sorted(exam.get("prompts", {}).get(family, {})):
            for seed in exam.get("seeds", [1, 2, 3]):
                path = Path(clips) / rig_id / f"{rig_id}_{action}_{seed}.npz"
                if not path.exists():
                    continue
                verdict = score(spec, family, action, MotionClip.load(path))
                rows.append({"rig": rig_id, "family": family, "action": action, "seed": seed,
                             "clip": path.relative_to(clips).as_posix(), **verdict})
                cell = counts.setdefault(rig_id, {}).setdefault(action, {"rule": verdict["rule"], "pass": 0, "scored": 0,
                                                                          "unruled": 0})
                if verdict["pass"] is None:
                    cell["unruled"] += 1
                else:
                    cell["pass"] += int(verdict["pass"])
                    cell["scored"] += 1
    seeds = len(exam.get("seeds", [1, 2, 3]))
    need = math.ceil(2 * seeds / 3)
    gate = {f"{rig}/{action}": cell["pass"] >= need for rig, cells in counts.items() for action, cell in cells.items()
            if cell["rule"] is not None and cell["scored"] == seeds}
    result = {"exam_set": exam.get("version"), "refused_rigs": refused, "seeds": seeds, "gate_needs": f"{need}/{seeds}",
              "counts": counts, "ruled_cells_passing": gate,
              "unruled_actions": sorted({r["action"] for r in rows if r["rule"] is None}), "samples": rows}
    out = Path(out or clips)
    out.mkdir(parents=True, exist_ok=True)
    (out / "exam_rules.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_page(out / "exam_rules.html", result)
    return result


def write_page(path: Path, result: dict) -> Path:
    parts = ["<!DOCTYPE html><meta charset='utf-8'><title>Exam by family</title>",
             "<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;"
             "padding:4px 8px}.ok{background:#dff3df}.no{background:#f6dede}.none{background:#eee}</style>",
             "<h1>Exam by family</h1>",
             f"<p>Ruled cells pass with {html.escape(result['gate_needs'])} seeds. Grey cells have no exam rule yet "
             "(the reviewer decides); the D6 judge's action check is shown there for information only.</p>",
             "<table><tr><th>rig</th><th>action</th><th>rule</th><th>passes</th><th>D6 action check (info)</th></tr>"]
    info: dict[tuple[str, str], list[str]] = {}
    for row in result["samples"]:
        if row["rule"] is None:
            info.setdefault((row["rig"], row["action"]), []).append("yes" if row.get("d6_action_check") else "no")
    for rig, cells in result["counts"].items():
        for action, cell in cells.items():
            if cell["rule"] is None:
                css, passes, d6 = "none", f"{cell['unruled']} clip(s), look", " ".join(info.get((rig, action), []))
            else:
                ok = result["ruled_cells_passing"].get(f"{rig}/{action}")
                css, passes, d6 = ("ok" if ok else "no"), f"{cell['pass']}/{cell['scored']}", ""
            parts.append(f"<tr class='{css}'><td>{html.escape(rig)}</td><td>{html.escape(action)}</td>"
                         f"<td>{html.escape(str(cell['rule']))}</td><td>{passes}</td><td>{html.escape(d6)}</td></tr>")
    parts.append("</table>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> None:
    from .manifest import data_root

    parser = argparse.ArgumentParser(prog="forge_motion.exam_rules")
    parser.add_argument("--clips", type=Path, required=True, help="folder with <rig>/<rig>_<action>_<seed>.npz clips")
    parser.add_argument("--exam-set", type=Path, default=data_root() / "train" / "exam-set-v1")
    args = parser.parse_args()
    result = run_exam_set(args.exam_set, args.clips)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
