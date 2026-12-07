"""Movement qualities: how a clip moves, not what it does (``docs/plan.md`` "Characters from words"; data plan 11B D7.2).

One set of numbers serves four jobs:

- it gates persona captions (an "ogre" caption only goes on a clip that measures heavy);
- it gives the archetype lexicon its ranges (``resources/registry/archetypes.json``);
- it scores the archetype exam;
- it is what the 9B judge reads for a character requirement ("the ogre lumbers").

Lengths are in body heights (``h``, the standing height), times in seconds, angles in degrees. A quality that does not
apply to the body (cadence without feet) is ``nan``. Joints are found by their Forge semantics, so any family works.

| Quality | What it measures |
| --- | --- |
| ``speed_h_s`` | root speed over the ground |
| ``cadence_hz`` | foot plants per second, all feet |
| ``cadence_froude`` | cadence times sqrt(hip height / g): the same for a giant and a person moving alike |
| ``step_h`` | ground covered per foot plant |
| ``bob_h`` | the root's up-and-down range, the trend removed |
| ``strike_h_s`` | how fast a foot comes down in the last frames before it plants (a stomp is fast) |
| ``stance_h`` | the feet's median distance apart across the body |
| ``lean_deg`` | the trunk's forward lean (pelvis to head against vertical, forward positive) |
| ``head_height`` | the head's median height over its rest height (a crouch or hunch is under 1) |
| ``arm_swing_h`` | how far the hands swing along the facing, relative to the pelvis |
| ``hands_forward_h`` | how far ahead of the chest the hands are held (a zombie's arms) |
| ``hands_spread_h`` | how far apart the hands are held across the body |
| ``activity_h_s`` | mean speed of every joint relative to the root: busy or calm |
| ``jerk_log`` | log10 of the median jerk of the hands, feet and head: smooth or twitchy |
"""
from __future__ import annotations

import math
import re

import numpy as np

from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import MotionClip, clip_world, joint_positions, rest_world, standing_height

QUALITIES = ("speed_h_s", "cadence_hz", "cadence_froude", "step_h", "bob_h", "strike_h_s", "stance_h", "lean_deg",
             "head_height", "arm_swing_h", "hands_forward_h", "hands_spread_h", "activity_h_s", "jerk_log")
G = 9.81
PLANT_HEIGHT_H = 0.04      # a foot this close to the clip's ground ...
PLANT_SPEED_H_S = 0.6      # ... and moving slower than this over the ground is planted
PLANT_MIN_FRAMES = 3       # a plant shorter than this is a scuff, not a step
STRIKE_FRAMES = 3          # the frames before a plant whose downward speed is the strike


def _find(spec: ArticulationSpec, pattern: str) -> list[int]:
    regex = re.compile(pattern)
    return [n for n, j in enumerate(spec.joints) if regex.fullmatch((j.semantic or j.joint_id).lower())]


def _one(spec: ArticulationSpec, *patterns: str) -> int | None:
    for pattern in patterns:
        found = _find(spec, pattern)
        if found:
            return found[0]
    return None


def _facing(spec: ArticulationSpec, p: np.ndarray, root: int, head: int | None) -> np.ndarray:
    """Unit facing in XY per frame: across the thighs for a biped, else from the root to the head."""
    thigh_l, thigh_r = _one(spec, r"thigh_l"), _one(spec, r"thigh_r")
    if thigh_l is not None and thigh_r is not None:
        left = p[:, thigh_l, :2] - p[:, thigh_r, :2]
        facing = np.stack([left[:, 1], -left[:, 0]], axis=1)           # left is +X, facing is -Y
    elif head is not None:
        facing = p[:, head, :2] - p[:, root, :2]
    else:
        facing = np.tile([0.0, -1.0], (len(p), 1))
    return facing / np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-9)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each run of True, end exclusive."""
    out, start = [], None
    for k, flag in enumerate(flags):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            out.append((start, k))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def measure(spec: ArticulationSpec, clip: MotionClip, *, h: float | None = None) -> dict[str, float]:
    """Every quality of ``clip`` on ``spec`` (see the module table)."""
    world = clip_world(spec, clip)
    return measure_positions(spec, joint_positions(world), h or standing_height(spec), clip.fps)


def measure_positions(spec: ArticulationSpec, positions: np.ndarray, h: float, fps: float) -> dict[str, float]:
    """The qualities from world joint positions (frames x joints x 3, metres) of a body ``h`` tall."""
    out = {name: math.nan for name in QUALITIES}
    frames = len(positions)
    if frames < 4 or h <= 0:
        return out
    p = positions / h
    seconds = (frames - 1) / fps
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    head = _one(spec, r"head")
    chest = _one(spec, r"chest", r"spine_0[23]", r"neck(_\d+)?")
    hands = _find(spec, r"hand_[lr]")
    feet = _find(spec, r"(?:front_|back_)?foot_[lr]") or _find(spec, r"leg_\d+_tarsus_[lr]")
    facing = _facing(spec, p, root, head)
    left = np.stack([-facing[:, 1], facing[:, 0]], axis=1)

    xy = p[:, root, :2]
    out["speed_h_s"] = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() / seconds)
    z = p[:, root, 2]
    trend = np.polyval(np.polyfit(np.arange(frames), z, 1), np.arange(frames))
    out["bob_h"] = float(np.percentile(z - trend, 95) - np.percentile(z - trend, 5))
    rel = p - p[:, [root], :]
    out["activity_h_s"] = float(np.linalg.norm(np.diff(rel, axis=0), axis=2).mean() * fps)
    ends = hands + feet + ([head] if head is not None else [])
    if ends and frames >= 5:
        jerk = np.linalg.norm(np.diff(p[:, ends], n=3, axis=0), axis=2) * fps ** 3
        out["jerk_log"] = float(np.log10(max(float(np.median(jerk)), 1e-6)))

    if head is not None:
        rest = joint_positions(rest_world(spec)) / h
        ground_rest = rest[:, 2].min()
        out["head_height"] = float(np.median(p[:, head, 2] - p[:, :, 2].min(axis=1)) /
                                   max(rest[head, 2] - ground_rest, 1e-6))
        trunk = p[:, head] - p[:, root]
        forward = (trunk[:, :2] * facing).sum(axis=1)
        out["lean_deg"] = float(np.degrees(np.median(np.arctan2(forward, np.maximum(trunk[:, 2], 1e-6)))))
    if hands:
        along = np.stack([((p[:, k, :2] - p[:, root, :2]) * facing).sum(axis=1) for k in hands], axis=1)
        out["arm_swing_h"] = float(np.mean([np.percentile(a, 95) - np.percentile(a, 5) for a in along.T]))
        if chest is not None:
            ahead = np.stack([((p[:, k, :2] - p[:, chest, :2]) * facing).sum(axis=1) for k in hands], axis=1)
            out["hands_forward_h"] = float(np.median(ahead))
        if len(hands) >= 2:
            across = ((p[:, hands[0], :2] - p[:, hands[1], :2]) * left).sum(axis=1)
            out["hands_spread_h"] = float(np.median(np.abs(across)))

    if feet:
        ground = np.percentile(p[:, feet, 2], 5)
        speed = np.vstack([np.zeros((1, len(feet))), np.linalg.norm(np.diff(p[:, feet, :2], axis=0), axis=2) * fps])
        planted = (p[:, feet, 2] - ground < PLANT_HEIGHT_H) & (speed < PLANT_SPEED_H_S)
        plants, strikes = 0, []
        for column in range(len(feet)):
            for start, end in _runs(planted[:, column]):
                if end - start < PLANT_MIN_FRAMES or start == 0:
                    continue                                           # a scuff, or a foot planted before the clip
                plants += 1
                before = p[max(start - STRIKE_FRAMES, 0):start + 1, feet[column], 2]
                if len(before) >= 2:
                    strikes.append(float(-(np.diff(before)).min() * fps) if (np.diff(before) < 0).any() else 0.0)
        out["cadence_hz"] = plants / seconds
        if plants:
            out["step_h"] = out["speed_h_s"] / out["cadence_hz"]
            out["strike_h_s"] = float(np.median(strikes)) if strikes else math.nan
        hip = rest_world(spec)[root][2, 3] - joint_positions(rest_world(spec))[:, 2].min()
        out["cadence_froude"] = out["cadence_hz"] * math.sqrt(max(float(hip), 1e-6) / G)
        sided = [(a, b) for a in range(len(feet)) for b in range(len(feet))
                 if (spec.joints[feet[a]].semantic or "").endswith("_l")
                 and (spec.joints[feet[b]].semantic or "") == (spec.joints[feet[a]].semantic or "")[:-2] + "_r"]
        if sided:
            widths = [np.abs(((p[:, feet[a], :2] - p[:, feet[b], :2]) * left).sum(axis=1)) for a, b in sided]
            out["stance_h"] = float(np.median(np.concatenate(widths)))
    return out


def froude_retime(height_m: float, reference_height_m: float = 1.75) -> float:
    """How much slower a body ``height_m`` tall should move than one ``reference_height_m`` tall, moving alike.

    At equal Froude number (v^2 / g L) speeds scale with sqrt(L) and stride rates with 1/sqrt(L), so a clip made for
    a person plays this many times longer on a giant: 1.31 for a 3 m ogre, 5.3 for a 50 m kaiju."""
    return math.sqrt(max(height_m, 1e-6) / reference_height_m)
