"""Step 2, gate: the kinematic checks of plan 4.5 (gate ``d1.1-v2``; D2.1: ``--profile d2.1``, ``d2.1-v1``) on every converted take.

Reader-level failures stop a source; content failures reject one take. Moved from D1.1's ``checks.py``
(5 December 2026) without behaviour changes; call ``curation.configure(run_dir)`` first.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, rest_world

from . import convert as pc
from .paths import RunPaths

# Set by configure().
RUN_ROOT: Path = None  # type: ignore[assignment]
CONVERTED_DIR: Path = None  # type: ignore[assignment]
GATE_PATH: Path = None  # type: ignore[assignment]
GATE_FAILURES_PATH: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT, CONVERTED_DIR, GATE_PATH, GATE_FAILURES_PATH
    RUN_ROOT = paths.run_root
    CONVERTED_DIR = paths.converted
    GATE_PATH = paths.run_root / "gate.json"
    GATE_FAILURES_PATH = paths.run_root / "gate_failures.jsonl"


GATE_VERSION = "d1.1-v2"
GATE_VERSION_D21 = "d2.1-v1"       # D2.1's gate (data-curation-plan 8.0a item 9): rest and skeleton checks only, per take
THRESHOLDS = {
    "hip_tolerance_h": 0.10,
    "knee_line_tolerance_h": 0.15,
    "min_thigh_swing_deg": 25.0,
    "max_upper_arm_median_deg": 60.0,
    # Plausibility (reader-level): no walk or idle reads these.
    "max_plausible_thigh_swing_deg": 150.0,
    "max_head_below_hips_fraction": 0.01,
    # Content-level: knees above the hips means sitting, kneeling or jumping, not walking or standing.
    "max_knee_above_hip_fraction": 0.02,
    # Source stop rules (plan 4.5, v2): any reader-level failure in the 20-take sample, more than 5%
    # reader-level failures over the whole source, or more than 25% content failures.
    "sample_per_source": 20,
    "max_reader_failure_fraction": 0.05,
    "max_content_failure_fraction": 0.25,
    "rest_face_min_neg_y": 0.70,
    "rest_lowest_z_h": 0.01,
    "rest_root_xy_h": 0.01,
}


# D2.1 (reviewer, 6 December, 8.0a item 9): the rest checks stay; the femur tolerance widens to 0.15 h because CMU
# performers 106 and 141 share a skeleton whose hips sit 0.257 h apart (their femur pivot reads 0.128 h from the hip
# midpoint), while a thigh mapped to the knee reads 0.2 h or more. Everything that reads the motion moves to the window
# step (``profile_d21.window_defect``): D1.1's inversion and swing checks were written for walking and standing and
# refused cartwheels, floor work, sits and kicks.
THRESHOLDS_D21 = {**THRESHOLDS, "hip_tolerance_h": 0.15}
PROFILES = {"d1.1": (GATE_VERSION, THRESHOLDS), "d2.1": (GATE_VERSION_D21, THRESHOLDS_D21)}


@dataclass
class Take:
    path: Path
    source_id: str
    take_id: str
    performer_id: str
    rig_id: str
    caption_original: str
    source_label: str
    spec: ArticulationSpec
    clip: MotionClip
    measurements: dict[str, Any]
    flags: dict[str, Any]


def _text(data: Any, key: str) -> str:
    raw = np.asarray(data[key])
    item = raw.item() if raw.shape == () else raw.reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def _json(data: Any, key: str, default: Any) -> Any:
    if key not in data:
        return default
    try:
        return json.loads(_text(data, key))
    except Exception:
        return default


def _load_take(path: Path) -> Take | None:
    with np.load(path, allow_pickle=False) as data:
        required = {"spec_json", "joint_ids", "rotations", "root_translation"}
        if not required.issubset(set(data.files)):
            return None
        provenance = _json(data, "provenance", {})
        flags = _json(data, "flags", {})
        source_label = str(provenance.get("source_label") or flags.get("source_label") or "")
        return Take(
            path=path,
            source_id=_text(data, "source_id"),
            take_id=_text(data, "take_id"),
            performer_id=_text(data, "performer_id"),
            rig_id=_text(data, "rig_id"),
            caption_original=_text(data, "caption_original"),
            source_label=source_label,
            spec=ArticulationSpec.model_validate_json(_text(data, "spec_json")),
            clip=MotionClip(
                joint_ids=[x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in np.asarray(data["joint_ids"]).reshape(-1).tolist()],
                fps=float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 30.0,
                rotations=np.asarray(data["rotations"], dtype=np.float64),
                root_translation=np.asarray(data["root_translation"], dtype=np.float64),
            ),
            measurements=_json(data, "measurements", {}),
            flags=flags,
        )


def _height(take: Take) -> float:
    value = float(take.measurements.get("rest_height") or 0.0)
    if value <= 0.0:
        value = float(np.ptp(joint_positions(rest_world(take.spec))[:, 2]))
    return max(value, 1e-6)


def _semantic_indices(spec: ArticulationSpec, semantics: set[str]) -> list[int]:
    return [index for index, joint in enumerate(spec.joints) if joint.semantic in semantics]


def _angle_deg(value: float) -> float:
    return math.degrees(value)


def _pelvis_forward(positions: np.ndarray, spec: ArticulationSpec) -> np.ndarray | None:
    """Per-frame horizontal forward of the pelvis: up x (right hip - left hip). Faces -Y at the rest."""
    left = pc._joint_index(spec, "thigh_l")
    right = pc._joint_index(spec, "thigh_r")
    if left is None or right is None:
        return None
    lateral = positions[:, right] - positions[:, left]
    lateral[:, 2] = 0.0
    norms = np.linalg.norm(lateral, axis=1, keepdims=True)
    lateral = lateral / np.maximum(norms, 1e-9)
    return np.cross(np.array([0.0, 0.0, 1.0]), lateral)


def _thigh_swing_degrees(positions: np.ndarray, spec: ArticulationSpec) -> float:
    """Thigh swing in the pelvis's own sagittal plane, p95 - p5 over the take (robust to turns and spikes).

    v1 took max - min of an angle whose sign came from the larger world axis, so it read 180 degrees on
    any turning or glitched take. A real walk reads about 30-50 degrees here.
    """
    forward = _pelvis_forward(positions, spec)
    if forward is None:
        return math.nan
    swings = []
    for side in ("l", "r"):
        hip = pc._joint_index(spec, f"thigh_{side}")
        knee = pc._joint_index(spec, f"calf_{side}")
        if hip is None or knee is None:
            continue
        thigh = positions[:, knee] - positions[:, hip]
        sagittal = np.degrees(np.arctan2(np.einsum("ij,ij->i", thigh, forward), -thigh[:, 2]))
        swings.append(float(np.percentile(sagittal, 95) - np.percentile(sagittal, 5)))
    return max(swings) if swings else math.nan


def _inversion(positions: np.ndarray, spec: ArticulationSpec, height: float) -> dict[str, float]:
    """Fractions of frames with a knee above its hip, or the head below the hips (a turned-over body)."""
    knee_above = 0.0
    for side in ("l", "r"):
        hip = pc._joint_index(spec, f"thigh_{side}")
        knee = pc._joint_index(spec, f"calf_{side}")
        if hip is not None and knee is not None:
            frac = float(np.mean(positions[:, knee, 2] > positions[:, hip, 2] + 0.03 * height))
            knee_above = max(knee_above, frac)
    head = _semantic_indices(spec, {"head"})
    hips = [index for index in (pc._joint_index(spec, "thigh_l"), pc._joint_index(spec, "thigh_r")) if index is not None]
    head_below = 0.0
    if head and hips:
        head_below = float(np.mean(positions[:, head[0], 2] < positions[:, hips, 2].mean(axis=1)))
    return {"knee_above_hip_fraction": knee_above, "head_below_hips_fraction": head_below}


def _upper_arm_median_degrees(positions: np.ndarray, spec: ArticulationSpec) -> float:
    angles = []
    for side in ("l", "r"):
        upper = pc._joint_index(spec, f"upper_arm_{side}")
        lower = pc._joint_index(spec, f"lower_arm_{side}")
        if upper is None or lower is None:
            continue
        vector = positions[:, lower] - positions[:, upper]
        norms = np.linalg.norm(vector, axis=1)
        valid = norms > 1e-6
        if not np.any(valid):
            continue
        dots = np.einsum("ij,j->i", vector, np.array([0.0, 0.0, -1.0]))
        angles.extend(np.arccos(np.clip(dots[valid] / norms[valid], -1.0, 1.0)).tolist())
    return _angle_deg(float(np.median(angles))) if angles else math.nan


def _rest_forward(positions: np.ndarray, spec: ArticulationSpec) -> np.ndarray | None:
    left = pc._joint_index(spec, "thigh_l")
    right = pc._joint_index(spec, "thigh_r")
    if left is None or right is None:
        return None
    between = positions[right] - positions[left]
    forward = np.cross(np.array([0.0, 0.0, 1.0]), between)
    forward = np.array([forward[0], forward[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    return forward / norm if norm > 1e-9 else None


def _line_point_distance(point: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> float:
    direction = line_end - line_start
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        return float(np.linalg.norm(point - line_start))
    projection = float(np.dot(point - line_start, direction) / (length * length))
    closest = line_start + direction * projection
    return float(np.linalg.norm(point - closest))


def _caption_raises_arms(caption: str) -> bool:
    lowered = caption.lower()
    if any(word in lowered for word in ("arm", "arms")):
        return any(word in lowered for word in ("raise", "raised", "raising", "out", "overhead", "above", "up", "outstretched", "balance", "balancing"))
    return any(word in lowered for word in ("hands up", "hands above", "hands against"))


def evaluate(take: Take, profile: str = "d1.1") -> dict[str, Any]:
    """The gate's verdict on one take. ``profile="d2.1"`` fails a take only on its rest and skeleton checks; the motion
    numbers (inversion, thigh swing, arm angle) are still measured and carried for information."""
    limits = PROFILES[profile][1]
    failures: list[str] = []
    warnings: list[str] = []
    height = _height(take)
    rest = joint_positions(rest_world(take.spec))
    positions = joint_positions(clip_world(take.spec, take.clip))

    root = rest[pc._root_joint_index(take.spec)]
    if abs(float(root[0])) > limits["rest_root_xy_h"] * height or abs(float(root[1])) > limits["rest_root_xy_h"] * height:
        failures.append("rest_root_xy")
    if abs(float(np.min(rest[:, 2]))) > limits["rest_lowest_z_h"] * height:
        failures.append("rest_lowest_z")

    left_mean_x, right_mean_x = pc._lr_mean_x(take.spec, rest)
    ground_left_x, ground_right_x = pc._lr_mean_x(take.spec, positions)
    if left_mean_x is None or right_mean_x is None or left_mean_x <= right_mean_x:
        failures.append("left_plus_x")

    forward = _rest_forward(rest, take.spec)
    if forward is None or float(-forward[1]) < limits["rest_face_min_neg_y"]:
        failures.append("rest_faces_minus_y")

    hip_l = pc._joint_index(take.spec, "thigh_l")
    hip_r = pc._joint_index(take.spec, "thigh_r")
    hip_anchor = (rest[hip_l] + rest[hip_r]) / 2.0 if hip_l is not None and hip_r is not None else rest[pc._root_joint_index(take.spec)]
    for side in ("l", "r"):
        hip = pc._joint_index(take.spec, f"thigh_{side}")
        knee = pc._joint_index(take.spec, f"calf_{side}")
        ankle = pc._joint_index(take.spec, f"foot_{side}")
        if hip is None or knee is None:
            failures.append(f"missing_thigh_or_calf_{side}")
            continue
        if float(np.linalg.norm(rest[hip] - hip_anchor)) > limits["hip_tolerance_h"] * height:
            failures.append(f"femur_pivot_not_hip_{side}")
        if ankle is not None:
            if _line_point_distance(rest[knee], rest[hip], rest[ankle]) > limits["knee_line_tolerance_h"] * height:
                failures.append(f"tibia_pivot_not_knee_{side}")

    # Reader-level: a correct reader never produces these on walk or idle mocap, so one in the sample
    # stops the source (plan 4.5). Everything above is reader-level too.
    inversion = _inversion(positions, take.spec, height)
    swing = _thigh_swing_degrees(positions, take.spec)
    if profile == "d2.1":
        # Measured for information only: a cartwheel or a crawl is the motion, not a reader fault.
        arm_angle = _upper_arm_median_degrees(positions, take.spec)
        if not take.source_label:
            warnings.append("missing_source_label")
        return _row(take, failures, failures, [], warnings, inversion, root, rest, left_mean_x, right_mean_x, ground_left_x,
                    ground_right_x, forward, swing, arm_angle)
    if inversion["head_below_hips_fraction"] > limits["max_head_below_hips_fraction"]:
        failures.append("body_inverted")
    if math.isfinite(swing) and swing > limits["max_plausible_thigh_swing_deg"]:
        failures.append("implausible_thigh_swing")
    reader_failures = list(failures)

    # Content-level: the take itself is not a plain walk (a limp, raised arms, a sit). Reject the take,
    # keep the source.
    label = take.source_label.lower()
    caption = (take.caption_original or "").lower()
    is_walk = any(word in label for word in ("walk", "march"))
    if is_walk and (not math.isfinite(swing) or swing < limits["min_thigh_swing_deg"]):
        failures.append("thigh_swing")
    if inversion["knee_above_hip_fraction"] > limits["max_knee_above_hip_fraction"]:
        failures.append("knee_above_hip")

    arm_angle = _upper_arm_median_degrees(positions, take.spec)
    if is_walk and (not math.isfinite(arm_angle) or arm_angle > limits["max_upper_arm_median_deg"]) and not _caption_raises_arms(caption):
        failures.append("upper_arm_elevation")
    content_failures = [failure for failure in failures if failure not in reader_failures]

    if take.flags.get("mirrored"):
        warnings.append("mirrored")
    if not take.source_label:
        warnings.append("missing_source_label")

    return _row(take, failures, reader_failures, content_failures, warnings, inversion, root, rest, left_mean_x,
                right_mean_x, ground_left_x, ground_right_x, forward, swing, arm_angle)


def _row(take: Take, failures: list[str], reader_failures: list[str], content_failures: list[str], warnings: list[str],
         inversion: dict[str, float], root: np.ndarray, rest: np.ndarray, left_mean_x, right_mean_x, ground_left_x,
         ground_right_x, forward, swing: float, arm_angle: float) -> dict[str, Any]:
    return {
        "take_id": take.take_id,
        "path": str(take.path),
        "source_id": take.source_id,
        "source_label": take.source_label,
        "caption_original": take.caption_original,
        "performer_id": take.performer_id,
        "rig_id": take.rig_id,
        "ok": not failures,
        "failures": failures,
        "reader_failures": reader_failures,
        "content_failures": content_failures,
        "warnings": warnings,
        **inversion,
        "rest_root_x": float(root[0]),
        "rest_root_y": float(root[1]),
        "rest_lowest_z": float(np.min(rest[:, 2])),
        "left_mean_x": float(left_mean_x) if left_mean_x is not None else None,
        "right_mean_x": float(right_mean_x) if right_mean_x is not None else None,
        "ground_left_x": float(ground_left_x) if ground_left_x is not None else None,
        "ground_right_x": float(ground_right_x) if ground_right_x is not None else None,
        "rest_forward_y": float(-forward[1]) if forward is not None else None,
        "thigh_swing_deg": swing if math.isfinite(swing) else None,
        "upper_arm_median_deg": arm_angle if math.isfinite(arm_angle) else None,
    }


def source_policy(by_source: dict[str, dict[str, int]], limits: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Plan 4.5's source stop rules: a source is stopped by a reader-level failure in its sample, a reader-failure rate
    over ``max_reader_failure_fraction``, or a content-failure rate over ``max_content_failure_fraction``."""
    allowed, stopped = [], []
    for source_id, counts in sorted(by_source.items()):
        evaluated = int(counts.get("evaluated", 0))
        reader, content = int(counts.get("reader_failed", 0)), int(counts.get("content_failed", 0))
        reason = None
        if evaluated == 0:
            reason = "pre_window_gate_not_evaluated"
        elif int(counts.get("sample_reader_failed", 0)) > 0:
            reason = "reader_failure_in_sample"
        elif reader / evaluated > float(limits["max_reader_failure_fraction"]):
            reason = "reader_failure_rate"
        elif content / evaluated > float(limits["max_content_failure_fraction"]):
            reason = "content_failure_rate"
        if reason is None:
            allowed.append(str(source_id))
        else:
            stopped.append({"source_id": str(source_id), "reason": reason, **{k: int(v) for k, v in counts.items()}})
    return allowed, stopped


def main(argv: list[str] | None = None) -> None:
    RunPaths.require(RUN_ROOT)
    parser = argparse.ArgumentParser(description="Run D1.1 pre-window kinematic/rest gates on converted takes.")
    parser.add_argument("--source", default="all",
                        help="cmu, accad, all (D1.1's two), or comma-separated converted/ folders of humanoid sources "
                             "(D2.1: 100style, hdm05, aistpp, ...); the 4.5 checks are humanoid checks")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-per-source", type=int)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="d1.1",
                        help="d1.1 (default): plan 4.5 v2 for walking and standing; d2.1: rest and skeleton checks only, "
                             "the motion checks move to the window step (data-curation-plan 8.0a item 9)")
    args = parser.parse_args(argv)
    version, limits = PROFILES[args.profile]

    wanted_dirs: list[Path] = []
    if args.source in {"cmu", "all"}:
        wanted_dirs.append(CONVERTED_DIR / "cmu-mocap")
    if args.source in {"accad", "all"}:
        wanted_dirs.append(CONVERTED_DIR / "accad-open-motion")
    if args.source not in {"cmu", "accad", "all"}:
        for name in args.source.split(","):
            folder = CONVERTED_DIR / {"cmu": "cmu-mocap", "accad": "accad-open-motion"}.get(name.strip(), name.strip())
            if not folder.is_dir():
                raise SystemExit(f"no converted takes in {folder}")
            wanted_dirs.append(folder)

    # v2: every take is checked (per-take verdicts feed the windower); a seeded random sample of
    # ``sample_per_source`` per source decides the reader-level source stop, as plan 4.5 asks.
    rng = random.Random(args.seed)
    sample_size = args.sample_per_source or int(THRESHOLDS["sample_per_source"])
    results = []
    failures = []
    by_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {"evaluated": 0, "passed": 0, "failed": 0, "reader_failed": 0, "content_failed": 0,
                 "sample_evaluated": 0, "sample_reader_failed": 0}
    )
    for source_dir in wanted_dirs:
        paths = sorted(source_dir.glob("*.npz"), key=lambda path: path.name)
        if args.limit is not None:
            paths = paths[: args.limit]
        sample = {path.name for path in rng.sample(paths, min(sample_size, len(paths)))}
        for path in paths:
            take = _load_take(path)
            if take is None:
                failures.append({"path": str(path), "ok": False, "failures": ["invalid_npz"], "warnings": []})
                continue
            row = evaluate(take, args.profile)
            row["in_sample"] = path.name in sample
            results.append(row)
            counts = by_source[take.source_id]
            counts["evaluated"] += 1
            counts["sample_evaluated"] += int(row["in_sample"])
            if row["ok"]:
                counts["passed"] += 1
            else:
                counts["failed"] += 1
                failures.append(row)
            if row["reader_failures"]:
                counts["reader_failed"] += 1
                counts["sample_reader_failed"] += int(row["in_sample"])
            elif row["content_failures"]:
                counts["content_failed"] += 1

    payload = {
        "gate_version": version,
        "thresholds": limits,
        "seed": args.seed,
        "sample_per_source": sample_size,
        "evaluated": len(results),
        "passed": sum(1 for row in results if row["ok"]),
        "failed": sum(1 for row in results if not row["ok"]),
        "by_source": dict(by_source),
        "results": results,
    }
    if args.profile == "d2.1":
        allowed, stopped = source_policy(dict(by_source), limits)
        (RUN_ROOT / "gate_policy.json").write_text(
            json.dumps({"gate_version": version, "allowed_sources": allowed, "stopped_sources": stopped}, indent=2, sort_keys=True),
            encoding="utf-8")
        if stopped:
            print(f"gate: STOPPED sources (plan 4.5): {[(e['source_id'], e['reason']) for e in stopped]}")
    GATE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    with GATE_FAILURES_PATH.open("w", encoding="utf-8") as stream:
        for row in failures:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"gate: {payload['passed']}/{payload['evaluated']} passed, sources={dict(by_source)}")


if __name__ == "__main__":
    main()
