"""Reconstruct an articulated one-hand strike when a retargeted arm is frozen."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..articulation.motion import (
    axis_angle_to_quat, clip_world, matrix_to_quat, quat_multiply,
    quat_slerp, quat_to_matrix, swing_twist,
)
from .jump_pose import smooth_rotations


def _unit(a):
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-8):
        raise ValueError("undefined strike direction")
    return a / length


def _ease(t, start, stop):
    x = np.clip((t - start) / (stop - start), 0, 1)
    return x * x * (3 - 2 * x)


def windows(program, part, times):
    """Return inclusive phase bounds in the delivered animation's own clock."""
    phases, duration = program.motion_phases()
    for phase in phases:
        if phase.intent.action != "swing":
            continue
        if phase.intent.target != part.id:
            raise ValueError("swing does not target the equipped prop")
        lo = int(np.argmin(abs(times - phase.start_fraction * duration)))
        hi = int(np.argmin(abs(times - phase.end_fraction * duration)))
        if hi - lo < 8:
            raise ValueError("too few poses to resolve windup, contact and recovery")
        yield phase.name, slice(lo, hi + 1)


def _variation(quaternions):
    cosine = np.abs(quaternions @ quaternions[0])
    return float(np.degrees(2 * np.arccos(np.clip(cosine.min(), 0, 1))))


def articulated(clip, section, socket):
    # Ignore the join. Its blend from the preceding walk can hide a frozen
    # attack in which only the clavicle and chest drive the weapon.
    q = clip.rotations[section]
    core = q[round(.24 * len(q)):round(.84 * len(q))]
    names = (socket, "lower_arm_" + socket[-1])
    return any(_variation(core[:, clip.joint_ids.index(name)]) > 4 for name in names)


def _smooth_rotation(matrices, fps):
    """Short, phase-local, sign-continuous quaternion filter (no temporal lag)."""
    q = matrix_to_quat(matrices)[:, None]
    return quat_to_matrix(smooth_rotations(q, fps, sigma=.054)[:, 0])


def _limit_twist(q, joint):
    if joint.axis is None or joint.twist_lower is None:
        return q
    _, twist = swing_twist(q, joint.axis)
    clipped = np.clip(twist, joint.twist_lower, joint.twist_upper)
    return quat_multiply(q, axis_angle_to_quat(joint.axis, clipped - twist))


def _clavicle(q, rig, socket, section, clip):
    """Release excessive collarbone retraction before aiming the arm."""
    name = "clavicle_" + socket[-1]
    if name not in clip.joint_ids:
        return
    joint = next(j for j in rig.joints if j.joint_id == name)
    if joint.axis is None or joint.swing_limit is None:
        return
    index = clip.joint_ids.index(name)
    initial = q[section, index]
    swing, twist = swing_twist(initial, joint.axis)
    pure = quat_multiply(initial, axis_angle_to_quat(joint.axis, -twist))
    amount = np.minimum(1, joint.swing_limit / np.maximum(swing, 1e-8))
    limited = quat_slerp([0., 0., 0., 1.], pure, amount[:, None])
    # Keep a little backward roll for windup, mirrored with the arm.
    sign = 1 if socket == "hand_r" else -1
    roll = sign * np.maximum(twist * sign, np.radians(-4))
    target = _limit_twist(quat_multiply(limited, axis_angle_to_quat(joint.axis, roll)), joint)
    t = np.linspace(0, 1, len(initial))
    envelope = _ease(t, 0, .25) * (1 - _ease(t, .78, 1))
    q[section, index] = quat_slerp(initial, target, envelope[:, None])


def _solve(rig, clip, world, part, frame, section):
    ids = [j.joint_id for j in rig.joints]
    side = part.socket[-1]
    sign = 1 if side == "l" else -1
    names = ["upper_arm_" + side, "lower_arm_" + side, part.socket]
    shoulder, elbow, hand = (rig.joints[ids.index(name)] for name in names)
    if elbow.parent_id != shoulder.joint_id or hand.parent_id != elbow.joint_id:
        raise ValueError("strike requires the measured shoulder, elbow and hand chain")
    indices = [clip.joint_ids.index(name) for name in names]
    upper, lower, wrist = clip.rotations[section][:, indices].transpose(1, 0, 2)
    shaft = _unit(np.asarray(frame["shaft"]))
    snap_axis = _unit(np.cross(shaft, frame["hand_axis"]))
    t = np.linspace(0, 1, len(upper))
    blend = _ease(t, 0, .21) * (1 - _ease(t, .81, 1))
    load, cut, recover = _ease(t, .15, .39), _ease(t, .355, .55), _ease(t, .55, .83)
    # Cock the elbow and release it through contact. The wrist follows
    # the measured grip plane and remains rigidly attached to the handle.
    flex = np.radians(46 + 19 * load - 52 * cut + 32 * recover)
    flex = np.clip(flex, elbow.lower, elbow.upper)
    lower = quat_slerp(lower, axis_angle_to_quat(elbow.axis, flex), blend[:, None])
    snap = np.radians(-6 * load + 36 * cut - 27 * recover)
    wrist = _limit_twist(quat_multiply(wrist, axis_angle_to_quat(snap_axis, snap * blend)), hand)

    # World-space targets in the average facing frame. A mirrored target
    # must drive the other arm, not just flip the weapon mesh.
    reach = _unit(np.column_stack([
        sign * (.60 + .28 * load - .93 * cut + .60 * recover),
        -(.49 - .18 * load + .70 * cut - .58 * recover),
        -(.59 - .48 * load - .24 * cut + .68 * recover),
    ]))
    blade = _unit(np.column_stack([
        sign * (.30 + .45 * load - 2.05 * cut + 1.60 * recover),
        -(.25 - .48 * load + 1.21 * cut - .78 * recover),
        .96 - .08 * load - .64 * cut + .62 * recover,
    ]))
    root = next(i for i, joint in enumerate(rig.joints) if not joint.parent_id)
    lateral = world[section, root, :2, 0].mean(axis=0)
    facing = quat_to_matrix(axis_angle_to_quat([0, 0, 1], np.arctan2(lateral[1], lateral[0])))
    parent = world[section, ids.index(shoulder.parent_id), :3, :3]
    base = _smooth_rotation(parent, clip.fps) @ quat_to_matrix(upper)
    forearm = base @ quat_to_matrix(lower)
    current = _unit(base @ elbow.translation + forearm @ hand.translation)
    held = forearm @ quat_to_matrix(wrist) @ shaft
    # Orthogonal Procrustes on two goals, regularized toward the authored
    # shoulder orientation. Enforce a proper rotation (no reflection).
    correlation = (.2 * np.eye(3) + np.einsum("ti,tj->tij", reach @ facing.T, current)
                   + .68 * np.einsum("ti,tj->tij", blade @ facing.T, held))
    left, _, right = np.linalg.svd(correlation)
    left[:, :, 2] *= np.linalg.det(left @ right)[:, None]
    target = _smooth_rotation(left @ right @ base, clip.fps)
    local = matrix_to_quat(parent.transpose(0, 2, 1) @ target)
    upper = _limit_twist(quat_slerp(upper, local, .77 * blend[:, None]), shoulder)
    return indices, np.stack([upper, lower, wrist], axis=1)


def articulate_swings(rig, clip, program, part, frame):
    """Repair frozen swing interiors only. Both transition keys stay exact."""
    times = np.arange(clip.frames) / clip.fps
    report = []
    rotations = clip.rotations.copy()
    torso = [i for i, name in enumerate(clip.joint_ids)
             if name in {"pelvis", "chest", "neck", "head"} or name.startswith(("spine_", "clavicle_"))]
    for name, section in windows(program, part, times):
        solve = not articulated(clip, section, part.socket)
        if solve:
            # Frozen arms often coincide with a rapid whole-body turn.
            # Condition those channels before reach and foot placement.
            rotations[section, torso] = smooth_rotations(clip.rotations[section, torso], clip.fps, sigma=.055)
            _clavicle(rotations, rig, part.socket, section, clip)
            conditioned = replace(clip, rotations=rotations)
            indices, solved = _solve(rig, conditioned, clip_world(rig, conditioned), part, frame, section)
            interior = slice(section.start + 1, section.stop - 1)
            rotations[interior, indices] = solved[1:-1]
        report.append({"phase": name, "target": part.id, "socket": part.socket,
                       "source": "arm solve" if solve else "authored arm"})
    return replace(clip, rotations=rotations) if report else clip, report


def _span(rotations):
    """Peak angular separation in a bounded, uniformly sampled set."""
    keys = rotations[np.linspace(0, len(rotations) - 1, min(128, len(rotations))).astype(int)]
    return float(np.degrees(2 * np.arccos(np.clip(abs(keys @ keys.T).min(), 0, 1))))


def measure_swing(name, section, part, rig, clip, world, times, offset, axis, length, height):
    """Audit the actual delivered tip and both hands independently of the producer."""
    ids = [j.joint_id for j in rig.joints]
    opposite = "hand_l" if part.socket == "hand_r" else "hand_r"
    if "chest" not in ids or opposite not in ids:
        raise ValueError("strike validation requires chest and both hands")
    elbow = "lower_arm_" + part.socket[-1]
    root = next(i for i, joint in enumerate(rig.joints) if not joint.parent_id)
    pose = world[section]
    wrist = pose[:, ids.index(part.socket)]
    chest = pose[:, ids.index("chest")]
    clock = times[section]

    def travel(socket):
        delta = pose[:, ids.index(socket), :3, 3] - chest[:, :3, 3]
        local = np.einsum("tji,tj->ti", chest[:, :3, :3], delta)
        return float(np.linalg.norm(np.diff(local, axis=0), axis=1).sum())

    held, free = travel(part.socket), travel(opposite)
    direction = wrist[:, :3, :3] @ axis
    forward = -pose[:, root, :3, 1].mean(axis=0)
    forward[2] = 0.
    grip = wrist[:, :3, 3] + wrist[:, :3, :3] @ offset - chest[:, :3, 3]
    reach = grip @ _unit(forward)
    farthest = int(np.argmax(reach))
    arm_length = sum(np.linalg.norm(rig.joints[ids.index(name)].translation) for name in (elbow, part.socket))
    tip = wrist[:, :3, :3] @ (offset + axis * length) + wrist[:, :3, 3] - pose[:, root, :3, 3]
    speeds = np.linalg.norm(np.diff(tip, axis=0), axis=1) / np.diff(clock)
    peak = int(np.argmax(speeds))
    keys = direction[np.linspace(0, len(direction) - 1, min(128, len(direction))).astype(int)]
    arc = float(np.degrees(np.arccos(np.clip((keys @ keys.T).min(), -1, 1))))
    follow = float(np.linalg.norm(tip[peak + 1:] - tip[peak], axis=1).max())
    problems = []
    if held < 1.15 * free or held < .12 * height:
        problems.append("target hand does not drive strike")
    if not articulated(clip, section, part.socket):
        problems.append("elbow and wrist frozen during strike")
    if reach[farthest] < .65 * arm_length or grip[farthest, 2] < -.6 * arm_length:
        problems.append("strike held too close to hip")
    if arc < 45 or follow < .10 * height or peak == 0:
        problems.append("missing blade sweep or follow-through")
    return {
        "phase": name, "target": part.id, "socket": part.socket,
        "grip_forward_of_chest_m": float(reach[farthest]),
        "grip_above_chest_m": float(grip[farthest, 2]), "reach_time_s": float(clock[farthest]),
        "attack_keys": len(clock), "target_hand_travel_m": held, "other_hand_travel_m": free,
        "elbow_range_deg": _span(clip.rotations[section, clip.joint_ids.index(elbow)]),
        "wrist_range_deg": _span(clip.rotations[section, clip.joint_ids.index(part.socket)]),
        "shaft_sweep_deg": arc, "peak_tip_speed_relative_to_root_m_s": float(speeds[peak]),
        "peak_time_s": float(clock[peak]), "follow_through_m": follow, "reasons": problems,
    }
