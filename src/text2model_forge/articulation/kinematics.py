"""Forward kinematics in the coordinate system recorded by the articulation contract."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .contracts import ArticulationSpec, Joint


def _rotation(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = quaternion
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def _local(joint: Joint, value: float) -> np.ndarray:
    if not math.isfinite(value):
        raise ValueError(f"{joint.joint_id}: motion value must be finite")
    if joint.kind == "fixed" and value != 0:
        raise ValueError(f"{joint.joint_id}: fixed joint cannot move")
    if joint.kind == "ball" and value != 0:
        raise ValueError(f"{joint.joint_id}: ball-joint motion requires swing/twist support")
    if joint.kind in {"revolute", "prismatic"}:
        if joint.lower is None or joint.upper is None or not joint.lower <= value <= joint.upper:
            raise ValueError(f"{joint.joint_id}: motion exceeds joint limits")
    bind = np.eye(4)
    bind[:3, :3] = _rotation(joint.rotation_xyzw)
    bind[:3, 3] = joint.translation
    delta = np.eye(4)
    if joint.kind == "revolute":
        axis = np.asarray(joint.axis, dtype=float)
        sine = math.sin(value / 2)
        delta[:3, :3] = _rotation((*tuple(axis * sine), math.cos(value / 2)))
    elif joint.kind == "prismatic":
        delta[:3, 3] = np.asarray(joint.axis, dtype=float) * value
    return bind @ delta


def forward_kinematics(spec: ArticulationSpec, positions: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Return joint transforms, rejecting unknown joint IDs and out-of-range values."""
    joints = {joint.joint_id: joint for joint in spec.joints}
    unknown = set(positions) - joints.keys()
    if unknown:
        raise ValueError(f"unknown joints: {sorted(unknown)}")
    result: dict[str, np.ndarray] = {}

    def transform(joint_id: str) -> np.ndarray:
        if joint_id not in result:
            joint = joints[joint_id]
            parent = np.eye(4) if joint.parent_id is None else transform(joint.parent_id)
            result[joint_id] = parent @ _local(joint, float(positions.get(joint_id, 0)))
        return result[joint_id]

    for joint_id in joints:
        transform(joint_id)
    return result
