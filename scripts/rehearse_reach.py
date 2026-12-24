"""Vary limb lengths on a cached rehearsal rig. This does not validate skinned motion."""

import argparse
import json
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world
from text2model_forge.asset_language.retarget import fingerprint
from text2model_forge.asset_language.syntax import read
from text2model_forge.asset_language.weapon_path import solve_path
from text2model_forge.asset_language.weapon_trace import measure


def resize(rig, upper, lower):
    """Scale the elbow and wrist offsets, without changing the hand or chest."""
    if not all(np.isfinite(v) and v > 0 for v in (upper, lower)):
        raise ValueError("arm ratios must be positive")
    data = rig.model_dump()
    for joint in data["joints"]:
        name = joint["joint_id"]
        if name in {"lower_arm_l", "lower_arm_r", "hand_l", "hand_r"}:
            ratio = upper if name.startswith("lower_arm") else lower
            joint["translation"] = [v*ratio for v in joint["translation"]]
    return ArticulationSpec.model_validate(data)


def sweep(folder, pairs):
    program = read(folder / "program.json")
    part = next(p for p in program.parts if p.id == program.motion.part)
    rig = ArticulationSpec.model_validate_json((folder / "rig.json").read_bytes())
    clip = MotionClip.load(folder / "score-base.npz")
    frame = json.loads((folder / "grip-hand.json").read_bytes())["grip_frame"]
    trace = json.loads((folder / "weapon-path.json").read_bytes())
    if trace["revision"] != program.revision:
        raise ValueError("mismatched rehearsal and score")
    rows = []
    for upper, lower in pairs:
        proxy = resize(rig, upper, lower)
        posed, _ = solve_path(proxy, clip, program, part, frame)
        posed = posed.resampled(2 * clip.fps)
        path = measure(program, proxy, clip_world(proxy, posed), np.arange(posed.frames)/posed.fps,
                       np.asarray(frame["offset_m"]), np.asarray(frame["shaft"]), trace["grip_to_tip_m"])
        rows.append(dict(upper=upper, lower=lower, arm_m=path["arm_m"],
                         rms_grip_arms=path["rms_grip_error_m"]/path["arm_m"],
                         rms_aim_deg=path["rms_aim_error_deg"], reasons=path["reasons"]))
    return dict(evidence="arm rehearsal only", movement_sha256=fingerprint(program), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--ratio", nargs=2, type=float, action="append", required=True,
                        metavar=("UPPER", "FOREARM"))
    args = parser.parse_args()
    print(json.dumps(sweep(args.build, args.ratio), indent=2, allow_nan=False))
