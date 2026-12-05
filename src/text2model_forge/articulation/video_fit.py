"""Borrow motion from video: fit the typed rig's joint rotations to tracked 2D points (plan §4 I).

A video model animates a render of the assembled asset; a point tracker follows projected joints
(or any surface points bound to joints). This module fits **only the rig's joint rotations and
root translation** to those 2D tracks, frame by frame with Levenberg-Marquardt:

    sum_views sum_tracks w * || project(P_v, FK(theta)_j) - u ||^2
      + temporal * || theta_t - theta_{t-1} ||^2 + rest * || rotations ||^2 + limit penalties

so props stay rigid (they follow sockets in ``compose.animate``) and cloth is left to physics.
Several views reduce depth ambiguity; a single view is accepted but reported as lower
confidence. The residual per frame is returned, not hidden.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import ArticulationSpec
from .motion import MotionClip, quat_normalize, rest_world


@dataclass
class Track:
    """2D observations of one joint in one view: (T, 2) pixels and (T,) confidences (0 = missing)."""

    joint_id: str
    view: int
    pixels: np.ndarray
    confidence: np.ndarray


def _rotvec_to_matrix(r: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(r, axis=-1, keepdims=True)
    axis = r / np.where(angle > 1e-12, angle, 1.0)
    x, y, z = np.moveaxis(axis, -1, 0)
    zero = np.zeros_like(x)
    k = np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def _rotvec_to_quat(r: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(r, axis=-1, keepdims=True)
    axis = r / np.where(angle > 1e-12, angle, 1.0)
    return quat_normalize(np.concatenate([axis * np.sin(angle / 2), np.cos(angle / 2)], axis=-1))


class FastFK:
    """Joint positions from per-joint rotation vectors on a world-aligned bind (no matrices kept)."""

    def __init__(self, spec: ArticulationSpec):
        if any(not np.allclose(j.rotation_xyzw, (0, 0, 0, 1), atol=1e-6) for j in spec.joints):
            raise ValueError("video fitting needs world-aligned binds")
        index = {j.joint_id: i for i, j in enumerate(spec.joints)}
        self.order, placed, pending = [], set(), list(spec.joints)
        while pending:
            rest = []
            for joint in pending:
                if joint.parent_id is None or joint.parent_id in placed:
                    self.order.append(index[joint.joint_id])
                    placed.add(joint.joint_id)
                else:
                    rest.append(joint)
            pending = rest
        self.parent = np.array([index[j.parent_id] if j.parent_id else -1 for j in spec.joints])
        self.offset = np.array([j.translation for j in spec.joints], dtype=np.float64)
        self.count = len(spec.joints)

    def positions(self, rotvecs: np.ndarray, root: np.ndarray) -> np.ndarray:
        local = _rotvec_to_matrix(rotvecs)
        world_r = np.empty_like(local)
        world_p = np.empty((self.count, 3))
        for i in self.order:
            p = self.parent[i]
            if p < 0:
                world_r[i] = local[i]
                world_p[i] = self.offset[i] + root
            else:
                world_r[i] = world_r[p] @ local[i]
                world_p[i] = world_p[p] + world_r[p] @ self.offset[i]
        return world_p


def _project(projection: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1) @ projection.T
    return homogeneous[:, :2] / np.where(np.abs(homogeneous[:, 2:3]) > 1e-12, homogeneous[:, 2:3], 1e-12)


def fit_tracks(spec: ArticulationSpec, projections: list[np.ndarray], tracks: list[Track], *, fps: float = 30.0,
               temporal: float = 2.0, rest_weight: float = 0.05, iterations: int = 15, movable: list[str] | None = None,
               name: str = "video-fit", licence: str = "as the video model") -> tuple[MotionClip, dict]:
    fk = FastFK(spec)
    ids = [j.joint_id for j in spec.joints]
    index = {j: i for i, j in enumerate(ids)}
    frames = len(tracks[0].pixels)
    movable_index = [index[j] for j in (movable or ids)]
    for t in tracks:
        if t.joint_id not in index or len(t.pixels) != frames:
            raise ValueError(f"track {t.joint_id} is unknown or the wrong length")
    scale = float(np.ptp(rest_world(spec)[:, :3, 3], axis=0).max()) or 1.0
    params = np.zeros(3 + 3 * len(movable_index))
    rotations = np.zeros((frames, len(ids), 3))
    roots = np.zeros((frames, 3))
    residuals = np.zeros(frames)

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.zeros((len(ids), 3))
        r[movable_index] = x[3:].reshape(-1, 3)
        return r, x[:3]

    def residual(x: np.ndarray, t: int, previous: np.ndarray | None) -> np.ndarray:
        r, root = unpack(x)
        points = fk.positions(r, root)
        parts = []
        for track in tracks:
            w = float(track.confidence[t])
            if w <= 0:
                continue
            predicted = _project(projections[track.view], points[index[track.joint_id]][None])[0]
            parts.append(np.sqrt(w) * (predicted - track.pixels[t]))
        parts.append(np.sqrt(rest_weight) * x[3:] * 10.0)
        if previous is not None:
            parts.append(np.sqrt(temporal) * (x - previous) * np.r_[np.full(3, 10.0 / scale), np.full(len(x) - 3, 10.0)])
        return np.concatenate(parts)

    previous = None
    views = len({t.view for t in tracks})
    for t in range(frames):
        x = params.copy()
        damping = 1e-2
        current = residual(x, t, previous)
        for _ in range(iterations):
            step = 1e-4
            jac = np.empty((len(current), len(x)))
            for k in range(len(x)):
                probe = x.copy()
                probe[k] += step
                jac[:, k] = (residual(probe, t, previous) - current) / step
            lhs = jac.T @ jac + damping * np.eye(len(x))
            delta = np.linalg.solve(lhs, -jac.T @ current)
            candidate = x + delta
            trial = residual(candidate, t, previous)
            if trial @ trial < current @ current:
                x, current, damping = candidate, trial, damping * 0.5
                if np.linalg.norm(delta) < 1e-6:
                    break
            else:
                damping *= 4.0
        r, root = unpack(x)
        rotations[t], roots[t] = r, root
        observed = [tr for tr in tracks if tr.confidence[t] > 0]
        points = fk.positions(r, root)
        residuals[t] = float(np.mean([np.linalg.norm(_project(projections[tr.view], points[index[tr.joint_id]][None])[0] - tr.pixels[t])
                                      for tr in observed])) if observed else float("nan")
        params, previous = x, x
    clip = MotionClip(fps=fps, joint_ids=ids, rotations=_rotvec_to_quat(rotations), root_translation=roots, name=name,
                      source="video-fit", licence=licence)
    report = {"frames": frames, "views": views, "mean_reprojection_px": float(np.nanmean(residuals)),
              "worst_frame": int(np.nanargmax(residuals)) if np.isfinite(residuals).any() else None,
              "per_frame_px": residuals.round(3).tolist(),
              "confidence": "multi-view" if views >= 2 else "single view: depth is ambiguous; treat as a hypothesis"}
    return clip, report
