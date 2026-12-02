"""Reference linear-blend skinning and rigid-region diagnostics."""
from __future__ import annotations

import numpy as np

from .contracts import ArticulationSpec
from .kinematics import forward_kinematics


def skin_vertices(rig: ArticulationSpec, vertices: np.ndarray, joint_ids: list[str],
                  weights: np.ndarray, positions: dict[str, float]) -> np.ndarray:
    """Deform mesh-space vertices via bind-relative joint transforms.

    The graph and mesh must already use the same coordinates. This is a CPU
    reference implementation, not a replacement for export/reimport checks.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be a finite N x 3 array")
    if not joint_ids or len(set(joint_ids)) != len(joint_ids):
        raise ValueError("joint IDs must be nonempty and unique")
    if weights.shape != (len(vertices), len(joint_ids)) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("weights must be a finite nonnegative vertex-by-joint matrix")
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("vertex weights must sum to one")
    rest = forward_kinematics(rig, {})
    pose = forward_kinematics(rig, positions)
    if set(joint_ids) - rest.keys():
        raise ValueError("weights reference unknown joints")
    homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
    result = np.zeros((len(vertices), 3))
    for index, name in enumerate(joint_ids):
        transform = pose[name] @ np.linalg.inv(rest[name])
        result += (homogeneous @ transform.T)[:, :3] * weights[:, index, None]
    return result


def rigid_residual(rest: np.ndarray, posed: np.ndarray) -> dict[str, float | int]:
    """Fit a proper rigid transform and report point residuals in mesh units."""
    rest = np.asarray(rest, dtype=np.float64)
    posed = np.asarray(posed, dtype=np.float64)
    if rest.ndim != 2 or rest.shape[1] != 3 or len(rest) < 3 or posed.shape != rest.shape:
        raise ValueError("rigid-region inputs must be matching N x 3 arrays with at least three vertices")
    if not np.isfinite(rest).all() or not np.isfinite(posed).all():
        raise ValueError("rigid-region coordinates must be finite")
    centered_rest = rest - rest.mean(axis=0)
    centered_pose = posed - posed.mean(axis=0)
    if np.linalg.matrix_rank(centered_rest) < 2:
        raise ValueError("rigid-region points must not be collinear")
    u, _, vh = np.linalg.svd(centered_rest.T @ centered_pose)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vh)
    rotation = u @ correction @ vh
    errors = np.linalg.norm(centered_rest @ rotation - centered_pose, axis=1)
    return {"vertices": len(rest), "rms_error": float(np.sqrt(np.mean(errors**2))), "max_error": float(errors.max())}
