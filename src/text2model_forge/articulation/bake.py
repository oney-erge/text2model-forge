"""Bake simulated parts into bones so any engine can play them (plan §4 J, export).

A cloth or rod part's simulated vertex trajectories are approximated by K rigid bones (skinning
decomposition, after James & Twigg 2005 and Le & Deng's SSDR):

1. k-means clusters of the rest vertices give the bones;
2. each bone's per-frame transform is the best rigid fit (Kabsch) of its cluster;
3. each vertex's weights over its nearest bones are solved by non-negative least squares across
   all frames, then normalised.

The result is a set of extra joints (children of the part's pin joint), their per-frame world
transforms and per-vertex weights; the reconstruction error is reported, not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BakedPart:
    part_id: str
    bone_names: list[str]
    parent_joint: str
    rest_heads: np.ndarray          # (K, 3)
    world: np.ndarray               # (T, K, 4, 4) bone world transforms (rest transform = translation to head)
    vertex_ids: np.ndarray          # (n,)
    weight_index: np.ndarray        # (n, m) local bone indices
    weights: np.ndarray             # (n, m)
    error: dict


def _kmeans(points: np.ndarray, k: int, *, iterations: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        distance = np.min(np.linalg.norm(points[:, None] - np.asarray(centres)[None], axis=2), axis=1)
        centres.append(points[int(np.argmax(distance))])
    centres = np.asarray(centres)
    for _ in range(iterations):
        labels = np.argmin(np.linalg.norm(points[:, None] - centres[None], axis=2), axis=1)
        updated = np.array([points[labels == c].mean(axis=0) if np.any(labels == c) else centres[c] for c in range(k)])
        if np.allclose(updated, centres):
            break
        centres = updated
    return np.argmin(np.linalg.norm(points[:, None] - centres[None], axis=2), axis=1)


def _rigid(rest: np.ndarray, posed: np.ndarray) -> np.ndarray:
    """(T, 4, 4) best rigid transforms mapping rest points to each frame."""
    mu0 = rest.mean(axis=0)
    a = rest - mu0
    result = np.tile(np.eye(4), (len(posed), 1, 1))
    for t, frame in enumerate(posed):
        mu = frame.mean(axis=0)
        u, _, vt = np.linalg.svd(a.T @ (frame - mu))
        d = np.sign(np.linalg.det(u @ vt))
        rotation = (u @ np.diag([1, 1, d]) @ vt).T
        result[t, :3, :3] = rotation
        result[t, :3, 3] = mu - rotation @ mu0
    return result


def _nnls_simplex(a: np.ndarray, b: np.ndarray, iterations: int = 80) -> np.ndarray:
    """min ||A w - b|| with w >= 0 and sum(w) = 1, by projected gradient."""
    m = a.shape[1]
    w = np.full(m, 1.0 / m)
    step = 1.0 / max(np.linalg.norm(a, 2) ** 2, 1e-12)
    for _ in range(iterations):
        w = w - step * (a.T @ (a @ w - b))
        # Project onto the probability simplex.
        u = np.sort(w)[::-1]
        css = np.cumsum(u)
        rho = np.nonzero(u * np.arange(1, m + 1) > (css - 1))[0][-1]
        theta = (css[rho] - 1) / (rho + 1)
        w = np.maximum(w - theta, 0)
    return w


def bake_part(part_id: str, rest: np.ndarray, trajectory: np.ndarray, vertex_ids: np.ndarray, parent_joint: str, *,
              bones: int = 12, influences: int = 3, seed: int = 0) -> BakedPart:
    """Approximate a simulated part with ``bones`` rigid bones."""
    rest = np.asarray(rest, dtype=np.float64)
    trajectory = np.asarray(trajectory, dtype=np.float64)
    k = int(min(bones, max(2, len(rest) // 8)))
    labels = _kmeans(rest, k, seed=seed)
    transforms = np.stack([_rigid(rest[labels == c], trajectory[:, labels == c]) if np.sum(labels == c) >= 3 else
                           np.tile(np.eye(4), (len(trajectory), 1, 1)) for c in range(k)], axis=1)   # (T, K, 4, 4)
    heads = np.array([rest[labels == c].mean(axis=0) for c in range(k)])
    distance = np.linalg.norm(rest[:, None] - heads[None], axis=2)
    nearest = np.argsort(distance, axis=1)[:, :influences]
    weights = np.zeros((len(rest), influences))
    homogeneous = np.concatenate([rest, np.ones((len(rest), 1))], axis=1)
    for v in range(len(rest)):
        columns = []
        for c in nearest[v]:
            columns.append((transforms[:, c, :3, :] @ homogeneous[v]).reshape(-1))      # (T*3,)
        a = np.stack(columns, axis=1)
        weights[v] = _nnls_simplex(a, trajectory[:, v].reshape(-1))
    reconstructed = np.zeros_like(trajectory)
    for j in range(influences):
        m = transforms[:, nearest[:, j]]                                                # (T, n, 4, 4)
        moved = np.einsum("tnij,nj->tni", m[..., :3, :], homogeneous)
        reconstructed += moved * weights[:, j][None, :, None]
    error = np.linalg.norm(reconstructed - trajectory, axis=2)
    extent = float(np.ptp(rest, axis=0).max()) or 1.0
    # World transforms of the bones: rest transform is a translation to the head.
    world = transforms.copy()
    rest_mats = np.tile(np.eye(4), (k, 1, 1))
    rest_mats[:, :3, 3] = heads
    world = world @ rest_mats[None]
    return BakedPart(part_id=part_id, bone_names=[f"{part_id}_bake_{c:02d}" for c in range(k)], parent_joint=parent_joint,
                     rest_heads=heads, world=world, vertex_ids=np.asarray(vertex_ids), weight_index=nearest, weights=weights,
                     error={"mean_fraction": float(error.mean() / extent), "max_fraction": float(error.max() / extent),
                            "bones": k})
