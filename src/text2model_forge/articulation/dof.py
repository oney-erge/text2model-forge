"""Joint motion in bind-local coordinates, shared by the compiler and playback metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .contracts import ArticulationSpec, Joint
from .motion import MotionClip, axis_angle_to_quat, quat_angle, quat_multiply, quat_slerp, swing_twist


def _span(values: np.ndarray) -> list[float]:
    return [float(values.min()), float(values.max())]


def _turns(twist: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Lift a sampled hinge angle into its continuous branch.

    A signed quaternion measurement cannot distinguish +pi from -pi or
    tell us the initial turn number. Prefer a legal starting angle nearest
    the bind pose and assume less than a half turn between samples.
    """
    turns = np.unwrap(twist)
    first = turns[0]
    tau = 2 * np.pi
    lo = np.ceil((lower - first - 1.e-12) / tau)
    hi = np.floor((upper - first + 1.e-12) / tau)
    shift = np.clip(0., lo, hi) if lo <= hi else np.rint(((lower+upper)*.5-first)/tau)
    turns += tau * shift
    # Exactly half a turn admits two equally short arcs. Retain the
    # legal endpoint when the modulo convention selected the other one.
    steps = np.diff(turns)
    for i in np.flatnonzero(np.isclose(abs(steps), np.pi, atol=1.e-12, rtol=0.)):
        alternate = turns[i+1] - np.copysign(tau, steps[i])
        if not lower <= turns[i+1] <= upper and lower <= alternate <= upper:
            turns[i+1:] -= np.copysign(tau, steps[i])
    return turns


def _excess(value, lower, upper):
    return abs(value - np.clip(value, lower, upper))


def rotation_error(joint: Joint, q: np.ndarray, observed: dict | None = None) -> np.ndarray:
    """Rotation excess per sample in radians. Preserve the full off-axis error."""
    if joint.kind in {"fixed", "prismatic"}:
        return quat_angle(q)
    if joint.axis is None:
        return np.zeros(len(q))
    swing, twist = swing_twist(q, np.asarray(joint.axis))
    if joint.kind == "revolute":
        twist = _turns(twist, joint.lower, joint.upper)
        excess = swing + _excess(twist, joint.lower, joint.upper)
    else:
        excess = np.zeros_like(swing)
        if joint.swing_limit is not None:
            excess += np.maximum(swing - joint.swing_limit, 0.)
        if joint.twist_lower is not None:
            # For balls, twist is a coordinate on a circle. The equivalent
            # angle on the opposite side of the branch cut might be closer.
            mid = (joint.twist_lower + joint.twist_upper) * .5
            twist = twist + 2*np.pi*np.rint((mid-twist)/(2*np.pi))
            excess += _excess(twist, joint.twist_lower, joint.twist_upper)
    if observed is not None:
        observed.update(swing_rad=_span(swing), twist_rad=_span(twist))
    return excess


def translation_error(joint: Joint, offset: np.ndarray, observed: dict | None = None) -> np.ndarray:
    """Distance in metres to the nearest permitted local offset."""
    if joint.kind != "prismatic":
        return np.linalg.norm(offset, axis=1)
    axis = np.asarray(joint.axis)
    axis = axis / np.linalg.norm(axis)
    along = offset @ axis
    allowed = np.clip(along, joint.lower, joint.upper)[:, None] * axis
    if observed is not None:
        lateral = np.linalg.norm(offset-along[:, None]*axis, axis=1)
        observed.update(slide_m=_span(along), off_axis_m=_span(lateral))
    return np.linalg.norm(offset-allowed, axis=1)


def project_rotation(joint: Joint, q: np.ndarray) -> np.ndarray:
    """Project a sequence of local deltas onto the rig's rotation constraints."""
    if joint.kind in {"fixed", "prismatic"}:
        return np.broadcast_to([0., 0., 0., 1.], q.shape)
    if joint.axis is None:
        if joint.swing_limit is not None or joint.twist_lower is not None:
            raise ValueError(f"{joint.joint_id}: limits have no local axis")
        return q
    axis = np.asarray(joint.axis)
    swing, twist = swing_twist(q, axis)
    if joint.kind == "revolute":
        angle = _turns(twist, joint.lower, joint.upper)
        candidate = axis_angle_to_quat(axis, np.clip(angle, joint.lower, joint.upper))
    else:
        pure = quat_multiply(q, axis_angle_to_quat(axis, -twist))
        if joint.swing_limit is not None:
            fraction = np.minimum(1., joint.swing_limit / np.maximum(swing, 1.e-12))
            pure = quat_slerp(pure, [0., 0., 0., 1.], 1.-fraction)
        if joint.twist_lower is not None:
            mid = (joint.twist_lower + joint.twist_upper)*.5
            twist += 2*np.pi*np.rint((mid-twist)/(2*np.pi))
            twist = np.clip(twist, joint.twist_lower, joint.twist_upper)
        candidate = quat_multiply(pure, axis_angle_to_quat(axis, twist))
    return np.where((candidate*q).sum(axis=-1, keepdims=True) < 0., -candidate, candidate)


def project_rotations(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """Constrain affected local rotations only, preserving all other channels."""
    rotations = clip.rotations.copy()
    joints = {j.joint_id: j for j in spec.joints}
    for i, name in enumerate(clip.joint_ids):
        if name not in joints:
            raise ValueError(f"unknown clip joint: {name}")
        joint = joints[name]
        q = rotations[:, i]
        if np.any(rotation_error(joint, q) > 1.e-12):
            rotations[:, i] = project_rotation(joint, q)
    return replace(clip, rotations=rotations)


def _description(joint: Joint):
    if joint.kind == "fixed":
        return 0, {}, True
    if joint.kind in {"prismatic", "revolute"}:
        unit = "slide_m" if joint.kind == "prismatic" else "twist_rad"
        return int(joint.lower != joint.upper), {unit: [joint.lower, joint.upper]}, True
    limits = {}
    if joint.swing_limit is not None:
        limits["swing_rad"] = [0., joint.swing_limit]
    if joint.twist_lower is not None:
        limits["twist_rad"] = [joint.twist_lower, joint.twist_upper]
    locked = joint.twist_lower is not None and joint.twist_lower == joint.twist_upper
    return 2 if locked else 3, limits, len(limits) == 2 and joint.axis is not None


def audit_dof(spec: ArticulationSpec, clip: MotionClip) -> dict:
    """Check actual proposed deltas, before FK discards any fixed rotations.

    The count describes the rig's local coordinates, excluding global travel.
    Moving joints can share a driver. An incomplete ball range is reported
    separately from violations of the declared limits. Samples alone cannot
    prove anatomical validity, contact, or freedom from between-key violations.
    """
    columns = {name: i for i, name in enumerate(clip.joint_ids)}
    unknown = set(columns) - {j.joint_id for j in spec.joints}
    if unknown:
        raise ValueError(f"unknown clip joints: {sorted(unknown)}")
    if len(columns) != len(clip.joint_ids) or clip.frames < 1:
        raise ValueError("expected a nonempty clip with unique joint IDs")
    if not np.allclose(np.linalg.norm(clip.rotations, axis=-1), 1., rtol=0., atol=1.e-6):
        raise ValueError("invalid joint quaternion")
    if not np.isfinite(clip.root_translation).all() or (
        clip.translations is not None and not np.isfinite(clip.translations).all()
    ):
        raise ValueError("expected finite translations")
    rest = np.broadcast_to([0., 0., 0., 1.], (clip.frames, 4))
    zero = np.zeros((clip.frames, 3))
    rows, issues = [], []
    eps_rad, eps_m = 1.e-6, 1.e-7
    for joint in spec.joints:
        name = joint.joint_id
        column = columns.get(name)
        q = rest if column is None else clip.rotations[:, column]
        offset = zero if clip.translations is None or column is None else clip.translations[:, column]
        dof, limits, complete = _description(joint)
        observed = {"rotation_rad": _span(quat_angle(q)), "translation_m": _span(np.linalg.norm(offset, axis=1))}
        angle = rotation_error(joint, q, observed)
        distance = translation_error(joint, offset, observed)
        if limits and joint.axis is None:
            issues.append(f"{name}: limits have no local axis")
        bad = np.flatnonzero((angle > eps_rad) | (distance > eps_m))
        first = int(bad[0]) if bad.size else None
        if angle.max() > eps_rad:
            issues.append(f"{name}: {joint.kind} rotation exceeds constraints by {angle.max():.7g} rad "
                          f"at frame {angle.argmax()}")
        if distance.max() > eps_m:
            issues.append(f"{name}: {joint.kind} translation exceeds constraints by {distance.max():.7g} m "
                          f"at frame {distance.argmax()}")
        same = np.abs(q @ q[0])
        moving = bool(np.any(same < np.cos(eps_rad*.5)) or np.any(np.linalg.norm(offset-offset[0], axis=1) > eps_m))
        rows.append(dict(joint_id=name, parent_id=joint.parent_id, kind=joint.kind, dof=dof,
                         axis=list(joint.axis) if joint.axis is not None else None,
                         tracked=column is not None, moving=moving, limits_complete=complete,
                         limits=limits, observed=observed, excess_rad=float(angle.max()),
                         excess_m=float(distance.max()), first_bad_frame=first))
    return dict(passed=not issues, issues=issues, joints=rows, samples=clip.frames,
                declared_dof=sum(r["dof"] for r in rows),
                moving_joints=[r["joint_id"] for r in rows if r["moving"]],
                incomplete_limits=[r["joint_id"] for r in rows if not r["limits_complete"]],
                tolerance_rad=eps_rad, tolerance_m=eps_m, visual_approval=False)
