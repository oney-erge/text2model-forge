"""Procedural fills for creature cells no reference clip covers: turning, flinching and dying (data plan 11C, P1).

Each edit takes a family's own clip (an idle, an in-place walk or a swim, already on the target rig and tiled to the
window) and changes only what the action needs:

- ``turn``: the body yaws through a drawn angle, eased in and out. A body with feet keeps its stance feet planted
  (contacts read before the turn), so it steps round. A snake or a fish also travels, bending into the turn.
- ``flinch``: a blow from the front or the left; the body jolts away and tips, the head snaps back, wings and tail
  flare, and it settles again. Feet stay planted.
- ``belly_up``: a fish rolls over, its tail stops beating, and it sinks.
- ``fade``: a floating spirit's head and arms drop, its tail goes slack, and it sinks to the ground.
- ``dive``: a glide pitched nose down (eased in over the first third) on a path that falls faster and faster, still
  airborne at the end (reviewer, 11 December: no bird or dragon dive existed in training).

A mirrored variant (``v3.make_variant``) turns or is hit the other way, so the caption reads the final direction.
:func:`measure_edit` returns what an edit actually did, for the generator's own acceptance check. These checks say the
motion matches what was asked of the edit. They are not exam rules; those for creature turns and hits are the
reviewer's (data plan 11C).

Forge synthetic rigs rest with identity joint frames, so a rotation about a world axis is the same axis in a joint's
parent frame: facing is -Y, left is +X, up is +Z.
"""
from __future__ import annotations

import math

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.ik import detect_contacts, plant_contacts
from ...articulation.motion import (MotionClip, axis_angle_to_quat, clip_world, joint_positions, quat_multiply,
                                    quat_normalize, quat_slerp, quat_to_matrix)
from . import reference as R
from .rigs import body_scale

X, Y, Z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
FORWARD = np.array([0.0, -1.0, 0.0])
TURN_ANGLES = (90.0, 135.0, 180.0)
FLINCH_RISE_S, FLINCH_FALL_S = 0.12, 0.55


def _ease(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _ids(spec: ArticulationSpec, prefixes: tuple[str, ...]) -> list[int]:
    return [n for n, j in enumerate(spec.joints) if (j.semantic or j.joint_id).startswith(prefixes)]


def _root(spec: ArticulationSpec) -> int:
    return next(n for n, j in enumerate(spec.joints) if j.parent_id is None)


def _turned(rotations: np.ndarray, joint: int, axis: np.ndarray, degrees: np.ndarray) -> None:
    """Pre-multiply ``joint``'s local rotation by a per-frame rotation about ``axis``, in place."""
    q = axis_angle_to_quat(np.tile(axis, (len(rotations), 1)), np.radians(degrees))
    rotations[:, joint] = quat_normalize(quat_multiply(q, rotations[:, joint]))


def _clip(like: MotionClip, rotations: np.ndarray, root: np.ndarray) -> MotionClip:
    return MotionClip(fps=like.fps, joint_ids=list(like.joint_ids), rotations=rotations, root_translation=root,
                      name=like.name, source=like.source, licence=like.licence)


def heading_deg(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """The root's yaw per frame, in degrees from its first frame (positive: to the left), unwrapped."""
    forward = quat_to_matrix(clip.rotations[:, _root(spec)]) @ FORWARD
    angle = np.unwrap(np.arctan2(forward[:, 0], -forward[:, 1]))
    return np.degrees(angle - angle[0])


def turn(spec: ArticulationSpec, clip: MotionClip, family: str, rng: np.random.Generator,
         *, speed: tuple[float, float] | None = None, turn_deg: float | None = None) -> tuple[MotionClip, dict]:
    """``turn_deg`` fixes the angle for a clip whose footwork is made for it (a horse's turn-in-place); the yaw then
    spans the whole clip and nothing random is drawn."""
    frames, h = clip.frames, body_scale(spec)
    if turn_deg is not None:
        angle, start, end = float(turn_deg), 0.04, 0.96
    else:
        angle = float(rng.choice(TURN_ANGLES)) * (1.0 if rng.random() < 0.5 else -1.0)
        start, end = rng.uniform(0.08, 0.18), rng.uniform(0.80, 0.92)
    progress = _ease((np.linspace(0, 1, frames) - start) / (end - start))
    yaw = angle * progress
    feet = R.feet_of(spec, family)
    contacts = detect_contacts(spec, clip, feet) if feet else None           # read before the body turns
    rotations, root = clip.rotations.copy(), clip.root_translation.copy()
    _turned(rotations, _root(spec), Z, yaw)
    params = {"turn_deg": angle}
    rate = np.gradient(yaw) * clip.fps                                      # degrees a second
    if speed:
        # A snake or a fish turns as it moves: forward along its heading, the body curved into the turn. A legged body
        # walks its turn the same way, at its walk's speed, so its stance feet can stay still in the world.
        v = float(rng.uniform(*speed))
        params["travel_h_s"] = round(v, 3)
        heading = np.radians(yaw)
        step = np.stack([np.sin(heading), -np.cos(heading)], axis=1) * v * h / clip.fps
        step[0] = 0.0
        root[:, :2] = root[0, :2] + np.cumsum(step, axis=0)
        params["read_from"] = "heading" if feet else "path"         # a snake's or fish's own wave yaws its root
        bend = np.clip(rate / 90.0, -1.0, 1.0) * 6.0                       # up to 6 degrees a joint
        for joint in _ids(spec, ("neck_", "head")):
            _turned(rotations, joint, Z, bend)
        for joint in _ids(spec, ("tail_", "spine_")):
            _turned(rotations, joint, Z, -bend)
    out = _clip(clip, rotations, root)
    out, params["planted"] = _planted(spec, out, feet, contacts)
    return out, params


JERK_PENALTY = 1.2            # planting is kept only if it makes the clip at most this much jerkier


def _planted(spec: ArticulationSpec, clip: MotionClip, feet: list[str], contacts: np.ndarray | None) -> tuple[MotionClip, bool]:
    """The clip with its stance feet held, unless holding them jerks the body: two-bone IK on a spider's eight short
    legs or a bird's long ones can flip the knees (jerk x1.6 to x5), while a dragon or a kaiju turns cleaner."""
    if not feet:
        return clip, False
    from .judge import judge

    held = plant_contacts(clip, spec, feet, contacts, loop=False)
    jerk = [judge(spec, c, action="turn").numbers.get("jerk_p95", 0.0) for c in (clip, held)]
    return (held, True) if jerk[1] <= JERK_PENALTY * max(jerk[0], 1e-9) else (clip, False)


def _impulse(frames: int, fps: float, at: float) -> np.ndarray:
    """0 before the blow, up to 1 in ``FLINCH_RISE_S``, back to 0 over ``FLINCH_FALL_S``."""
    t = np.arange(frames) / fps - at
    rise = _ease(t / FLINCH_RISE_S)
    fall = 1.0 - _ease((t - FLINCH_RISE_S) / FLINCH_FALL_S)
    return np.where(t < 0, 0.0, rise * fall)


def flinch(spec: ArticulationSpec, clip: MotionClip, family: str, rng: np.random.Generator) -> tuple[MotionClip, dict]:
    frames, h = clip.frames, body_scale(spec)
    side = "front" if rng.random() < 0.5 else "left"
    strength = float(rng.uniform(1.0, 1.5))
    at = float(rng.uniform(0.2, 0.55)) * (frames / clip.fps)
    e = _impulse(frames, clip.fps, at) * strength
    feet = R.feet_of(spec, family)
    contacts = detect_contacts(spec, clip, feet) if feet else None
    rotations, root = clip.rotations.copy(), clip.root_translation.copy()
    head_chain = _ids(spec, ("neck", "head"))
    if side == "front":
        root[:, 1] += 0.10 * h * e                                          # knocked back
        _turned(rotations, _root(spec), X, -9.0 * e)                       # tips back: negative X lifts the head
        for joint in head_chain:
            _turned(rotations, joint, X, -22.0 * e / max(len(head_chain) ** 0.5, 1.0))
    else:
        root[:, 0] -= 0.09 * h * e                                          # pushed to the right
        _turned(rotations, _root(spec), Y, -10.0 * e)
        for joint in head_chain:
            _turned(rotations, joint, Z, -25.0 * e / max(len(head_chain) ** 0.5, 1.0))
    root[:, 2] -= 0.03 * h * e
    tail = _ids(spec, ("tail_",))
    for k, joint in enumerate(tail):
        _turned(rotations, joint, X, 9.0 * np.roll(e, min(k * 2, 8)) / max(len(tail) ** 0.4, 1.0))
    for joint in _ids(spec, ("wing_upper_",)):
        sign = 1.0 if (spec.joints[joint].side or "") == "r" else -1.0
        _turned(rotations, joint, Y, sign * 28.0 * e)                       # wings flare up and out
    for joint in _ids(spec, ("upper_arm_",)):
        sign = 1.0 if (spec.joints[joint].side or "") == "r" else -1.0
        _turned(rotations, joint, Y, sign * 24.0 * e)
    out, planted = _planted(spec, _clip(clip, rotations, root), feet, contacts)
    return out, {"hit_from": side, "hit_at_s": round(at, 2), "strength": round(strength, 2), "planted": planted}


def _blend_to_rest(rotations: np.ndarray, joints: list[int], weight: np.ndarray) -> None:
    identity = np.zeros((len(rotations), 4))
    identity[:, 3] = 1.0
    for joint in joints:
        rotations[:, joint] = quat_slerp(rotations[:, joint], identity, weight)


def _sink(spec: ArticulationSpec, clip: MotionClip, progress: np.ndarray, to_h: float) -> np.ndarray:
    """Root heights that carry the lowest joint down to ``to_h`` body lengths above the floor by the end."""
    h = body_scale(spec)
    lowest = joint_positions(clip_world(spec, clip))[..., 2].min(axis=1)
    drop = progress * np.maximum(lowest - to_h * h, 0.0)
    root = clip.root_translation.copy()
    root[:, 2] -= drop
    return root


def belly_up(spec: ArticulationSpec, clip: MotionClip, family: str, rng: np.random.Generator) -> tuple[MotionClip, dict]:
    frames = clip.frames
    x = np.linspace(0, 1, frames)
    start, length = rng.uniform(0.08, 0.25), rng.uniform(0.35, 0.55)
    progress = _ease((x - start) / length)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    rotations = clip.rotations.copy()
    body = [n for n in range(len(spec.joints)) if n != _root(spec)]
    _blend_to_rest(rotations, body, _ease((x - start) / (length * 1.3)) * 0.9)   # the beating tail goes still
    _turned(rotations, _root(spec), Y, sign * 178.0 * progress)
    still = _clip(clip, rotations, clip.root_translation)
    root = _sink(spec, still, _ease((x - start - 0.2) / 0.55), 0.05)
    return _clip(clip, rotations, root), {"roll_deg": round(sign * 178.0, 1)}


def fade(spec: ArticulationSpec, clip: MotionClip, family: str, rng: np.random.Generator) -> tuple[MotionClip, dict]:
    frames = clip.frames
    x = np.linspace(0, 1, frames)
    start, length = rng.uniform(0.08, 0.25), rng.uniform(0.45, 0.65)
    progress = _ease((x - start) / length)
    rotations = clip.rotations.copy()
    _blend_to_rest(rotations, _ids(spec, ("upper_arm_", "lower_arm_", "hand_", "tail_")), progress * 0.85)
    # The rest pose holds the arms out at about 38 degrees; dead arms hang straight down.
    for joint in _ids(spec, ("upper_arm_",)):
        sign = 1.0 if (spec.joints[joint].side or "") == "l" else -1.0
        _turned(rotations, joint, Y, sign * 34.0 * progress)
    slump = float(rng.uniform(25.0, 40.0))
    for joint in _ids(spec, ("spine_", "chest", "neck", "head")):
        _turned(rotations, joint, X, slump / 3.0 * progress)               # positive X bows the head forward
    _turned(rotations, _root(spec), X, 22.0 * _ease((x - start - 0.35) / 0.5))   # and the body tips over
    still = _clip(clip, rotations, clip.root_translation)
    root = _sink(spec, still, _ease((x - start - 0.15) / 0.65), 0.0)
    return _clip(clip, rotations, root), {"slump_deg": round(slump, 1)}


DIVE_PITCH_DEG = (20.0, 35.0)          # nose down, reached a third of the way in
DIVE_DROP_H = (1.5, 2.5)               # body heights fallen over the window (the exam's dive rule asks 1.0)
DIVE_END_H = 0.3                       # the lowest joint stays this high above the ground at the end


def dive(spec: ArticulationSpec, clip: MotionClip, family: str, rng: np.random.Generator) -> tuple[MotionClip, dict]:
    """A glide turned into a dive: nose down about the body's left axis (+X), falling along a steepening path."""
    h = body_scale(spec)
    t = np.linspace(0.0, 1.0, clip.frames)
    pitch, drop = float(rng.uniform(*DIVE_PITCH_DEG)), float(rng.uniform(*DIVE_DROP_H))
    rotations = clip.rotations.copy()
    _turned(rotations, _root(spec), X, pitch * _ease(np.minimum(1.0, 3.0 * t)))      # +X: -Y (the nose) goes down
    root = clip.root_translation.copy()
    root[:, 2] -= drop * h * t ** 1.3
    moved = _clip(clip, rotations, root)
    lowest = joint_positions(clip_world(spec, moved))[..., 2].min(axis=1)
    root[:, 2] += max(0.0, DIVE_END_H * h - float(lowest[-1]))
    return _clip(clip, rotations, root), {"dive_pitch_deg": round(pitch, 1), "dive_drop_h": round(drop, 3)}


EDITS = {"turn": turn, "flinch": flinch, "belly_up": belly_up, "fade": fade, "dive": dive}


def apply(name: str, spec: ArticulationSpec, clip: MotionClip, family: str, rng: np.random.Generator,
          *, speed: tuple[float, float] | None = None, turn_deg: float | None = None) -> tuple[MotionClip, dict]:
    if name == "turn":
        return turn(spec, clip, family, rng, speed=speed, turn_deg=turn_deg)
    return EDITS[name](spec, clip, family, rng)


def mirrored(params: dict) -> dict:
    """The params after the variant is mirrored: left turns become right turns, a hit from the left one from the right."""
    out = dict(params)
    if "turn_deg" in out:
        out["turn_deg"] = -out["turn_deg"]
    if out.get("hit_from") == "left":
        out["hit_from"] = "right"
    if "roll_deg" in out:
        out["roll_deg"] = -out["roll_deg"]
    return out


def measure_edit(name: str, spec: ArticulationSpec, clip: MotionClip, params: dict) -> tuple[bool, str, dict]:
    """Whether the clip does what the edit was asked: ``(passed, why not, numbers)``. See the module docstring."""
    h = body_scale(spec)
    positions = joint_positions(clip_world(spec, clip))
    root = positions[:, _root(spec)]
    if name == "turn":
        if "travel_h_s" in params and params.get("read_from", "path") == "path":
            # A snake or a fish: its own body wave yaws the root, so the turn is read from the path it follows.
            first, last = root[6, :2] - root[0, :2], root[-1, :2] - root[-7, :2]
            turned = float(np.degrees(np.arctan2(first[0] * last[1] - first[1] * last[0], first @ last)))
            if abs(params["turn_deg"]) >= 179.0:
                turned = abs(turned) * np.sign(params["turn_deg"])      # a half turn has no sign in the path alone
        else:
            turned = float(heading_deg(spec, clip)[-1])
        numbers = {"turned_deg": round(turned, 1), "root_range_h": round(float(np.ptp(root[:, :2], axis=0).max() / h), 3)}
        wanted = params["turn_deg"]
        if abs(turned - wanted) > 25.0:
            return False, f"turned {turned:.0f} deg, asked {wanted:.0f}", numbers
        if "travel_h_s" not in params and numbers["root_range_h"] > 0.5:
            return False, f"travelled {numbers['root_range_h']} h while turning in place", numbers
        return True, "", numbers
    if name == "flinch":
        away = np.linalg.norm(root[:, :2] - root[0, :2], axis=1) / h
        numbers = {"jolt_h": round(float(away.max()), 3), "settle_h": round(float(away[-1]), 3)}
        if numbers["jolt_h"] < 0.04:
            return False, f"the jolt moved the body only {numbers['jolt_h']} h", numbers
        if numbers["settle_h"] > 0.04:
            return False, f"it did not settle back ({numbers['settle_h']} h away)", numbers
        return True, "", numbers
    drop = float((root[0, 2] - root[-1, 2]) / h)
    numbers = {"drop_h": round(drop, 3)}
    if name == "dive":
        nose = quat_to_matrix(clip.rotations[-1, _root(spec)]) @ FORWARD
        numbers["nose_down_deg"] = round(math.degrees(math.asin(float(np.clip(-nose[2], -1, 1)))), 1)
        if numbers["nose_down_deg"] < 10.0:
            return False, f"its nose points {numbers['nose_down_deg']} deg down", numbers
        if drop < 1.0:
            return False, f"it fell only {numbers['drop_h']} h", numbers
        return True, "", numbers
    if name == "belly_up":
        up = quat_to_matrix(clip.rotations[-1, _root(spec)]) @ Z
        numbers["tilt_deg"] = round(math.degrees(math.acos(float(np.clip(up[2], -1, 1)))), 1)
        if numbers["tilt_deg"] < 150.0:
            return False, f"it rolled only {numbers['tilt_deg']} deg", numbers
        return True, "", numbers
    if drop < 0.15:
        return False, f"it sank only {numbers['drop_h']} h", numbers
    return True, "", numbers
