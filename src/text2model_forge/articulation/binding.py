"""Region-constrained skin weighting for a fitted skeleton."""
from __future__ import annotations

import numpy as np


def bind_weights(
    initial: np.ndarray,
    edges: np.ndarray,
    rigid_owners: np.ndarray,
    *,
    allowed_influences: np.ndarray | None = None,
    iterations: int = 20,
    maximum_influences: int = 4,
) -> np.ndarray:
    """Diffuse initial weights over surface adjacency under explicit ownership.

    A rigid owner is a zero-based joint index, or -1 for deformable vertices.
    The optional mask describes which joints may affect each vertex. The
    solver keeps rigid vertices one-hot, normalizes and caps deformable
    influences, and leaves mesh coordinates and topology to the caller.
    """
    initial = np.asarray(initial, dtype=np.float64)
    edges = np.asarray(edges)
    owners = np.asarray(rigid_owners)
    if initial.ndim != 2 or not all(initial.shape) or not np.isfinite(initial).all() or np.any(initial < 0):
        raise ValueError("initial weights must be a nonempty finite nonnegative vertex-by-joint matrix")
    vertex_count, joint_count = initial.shape
    if owners.shape != (vertex_count,) or not np.issubdtype(owners.dtype, np.integer):
        raise ValueError("rigid owners must be one integer per vertex")
    if owners.min() < -1 or owners.max() >= joint_count:
        raise ValueError("rigid owners must reference known joints or be -1")
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("edges must be an integer E x 2 array")
    if edges.size and (edges.min() < 0 or edges.max() >= vertex_count):
        raise ValueError("edge indices must refer to existing vertices")
    if not 0 <= iterations <= 100 or maximum_influences < 1:
        raise ValueError("binding needs 0 to 100 iterations and at least one influence")

    allowed = np.ones(initial.shape, dtype=bool) if allowed_influences is None else np.asarray(allowed_influences).copy()
    if allowed.dtype != np.bool_ or allowed.shape != initial.shape:
        raise ValueError("allowed influences must be a boolean vertex-by-joint matrix")
    rigid = np.flatnonzero(owners >= 0)
    if not allowed[rigid, owners[rigid]].all():
        raise ValueError("a rigid owner is disallowed by its influence mask")
    allowed[rigid] = False
    allowed[rigid, owners[rigid]] = True
    anchor = np.where(allowed, initial, 0.0)
    anchor[rigid, owners[rigid]] = 1.0
    totals = anchor.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("every vertex needs an initial weight in its allowed joints")
    anchor /= totals

    left, right = edges.T
    sender = np.concatenate([left, right])
    receiver = np.concatenate([right, left])
    degrees = np.bincount(receiver, minlength=vertex_count)
    weights = anchor.copy()
    for _ in range(iterations):
        neighbors = np.column_stack([
            np.bincount(receiver, weights[sender, index], minlength=vertex_count)
            for index in range(joint_count)
        ])
        neighbors /= degrees[:, None].clip(min=1)
        weights = np.where(allowed, 0.15 * anchor + 0.425 * (weights + neighbors), 0.0)
        weights /= weights.sum(axis=1, keepdims=True)

    if maximum_influences < joint_count:
        top = np.argsort(-weights, axis=1, kind="stable")[:, :maximum_influences]
        capped = np.zeros_like(weights)
        np.put_along_axis(capped, top, np.take_along_axis(weights, top, axis=1), axis=1)
        weights = capped / capped.sum(axis=1, keepdims=True)
    return weights
