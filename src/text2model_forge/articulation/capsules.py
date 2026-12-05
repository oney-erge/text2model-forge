"""Body collision capsules fitted to a skeleton, and point/capsule distance queries.

Capsules follow bone segments (joint to child joint). They serve cloth collision (J) and the
penetration and self-intersection signals (F3). Radii come from the body surface at rest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import ArticulationSpec


@dataclass
class Capsules:
    joint_index: np.ndarray       # (C,) start joint (moves with it)
    child_index: np.ndarray       # (C,) end joint
    radius: np.ndarray            # (C,)
    names: list[str]

    def __len__(self) -> int:
        return len(self.radius)

    def endpoints(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World endpoints for (T, J, 4, 4) or (J, 4, 4) transforms."""
        positions = world[..., :3, 3]
        return positions[..., self.joint_index, :], positions[..., self.child_index, :]


def segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances from points (..., N, 3) to segments (..., C, 3); returns (..., N, C)."""
    ab = b - a
    denom = np.maximum(np.sum(ab * ab, axis=-1), 1e-12)
    ap = points[..., :, None, :] - a[..., None, :, :]
    t = np.clip(np.sum(ap * ab[..., None, :, :], axis=-1) / denom[..., None, :], 0.0, 1.0)
    closest = a[..., None, :, :] + t[..., None] * ab[..., None, :, :]
    return np.linalg.norm(points[..., :, None, :] - closest, axis=-1)


def fit_capsules(spec: ArticulationSpec, rest_world: np.ndarray, body_vertices: np.ndarray, *,
                 shrink: float = 0.8, minimum_length_fraction: float = 0.02, sample: int = 20000,
                 seed: int = 0) -> Capsules:
    """One capsule per bone segment, radius from the body vertices nearest to that segment.

    The radius is ``shrink`` times the 60th percentile distance of the vertices assigned to it,
    so cloth resting on the surface is not reported as penetrating.
    """
    index = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
    positions = rest_world[:, :3, 3]
    height = float(np.ptp(positions, axis=0).max()) or 1.0
    starts, ends, names = [], [], []
    for joint in spec.joints:
        if joint.parent_id is None:
            continue
        parent = index[joint.parent_id]
        child = index[joint.joint_id]
        if np.linalg.norm(positions[child] - positions[parent]) < minimum_length_fraction * height:
            continue
        starts.append(parent)
        ends.append(child)
        names.append(f"{joint.parent_id}->{joint.joint_id}")
    starts_a = np.asarray(starts, dtype=int)
    ends_a = np.asarray(ends, dtype=int)
    body = np.asarray(body_vertices, dtype=np.float64)
    if len(body) > sample:
        body = body[np.random.default_rng(seed).choice(len(body), sample, replace=False)]
    radius = np.zeros(len(starts_a))
    if len(starts_a) and len(body):
        distances = np.concatenate([segment_distance(body[i:i + 4000], positions[starts_a], positions[ends_a])
                                    for i in range(0, len(body), 4000)])
        nearest = distances.argmin(axis=1)
        for c in range(len(starts_a)):
            assigned = distances[nearest == c, c]
            radius[c] = shrink * np.percentile(assigned, 50) if len(assigned) >= 8 else 0.0
    return Capsules(joint_index=starts_a, child_index=ends_a, radius=radius, names=names)


def penetration(points: np.ndarray, capsules: Capsules, world: np.ndarray, *, exclude: set[int] | None = None,
                margin: float = 0.0, rest_points: np.ndarray | None = None,
                rest_world: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: deepest *new* penetration and count of points newly inside a capsule.

    ``points`` is (T, N, 3); ``world`` is (T, J, 4, 4). Capsules whose start or end joint is in
    ``exclude`` are skipped (a held prop legitimately touches its hand). With rest points and
    transforms, each point's depth at rest is subtracted, so a prop modelled resting against a
    thigh is not reported until it goes deeper.
    """
    keep = np.array([i for i in range(len(capsules))
                     if not exclude or (capsules.joint_index[i] not in exclude and capsules.child_index[i] not in exclude)],
                    dtype=int)
    frames = points.shape[0]
    if not len(keep) or not points.shape[1]:
        return np.zeros(frames), np.zeros(frames, dtype=int)
    a, b = capsules.endpoints(world)
    a, b = a[:, keep], b[:, keep]
    radius = capsules.radius[keep]
    allowance = np.zeros((points.shape[1], len(keep)))
    if rest_points is not None and rest_world is not None:
        ra, rb = capsules.endpoints(rest_world)
        allowance = np.maximum(-(segment_distance(rest_points, ra[keep], rb[keep]) - radius[None, :]), 0.0)
    depth = np.zeros(frames)
    count = np.zeros(frames, dtype=int)
    for t in range(frames):
        d = segment_distance(points[t], a[t], b[t]) - radius[None, :] + allowance
        inside = d < -margin
        depth[t] = float(max(0.0, -(d.min()))) if inside.any() else 0.0
        count[t] = int(inside.any(axis=1).sum())
    return depth, count
