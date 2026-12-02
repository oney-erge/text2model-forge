"""Rigid-transform residuals for a reviewed mesh region."""
from __future__ import annotations

import numpy as np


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
