"""Test whether well-supported part seeds are joined outside intended contacts."""
from __future__ import annotations

from collections import deque

import numpy as np


def unintended_connection(
    edges: np.ndarray, part_seeds: np.ndarray, body_seeds: np.ndarray, contact: np.ndarray
) -> list[int] | None:
    """Return one mesh path from part to body that avoids the declared attachment.

    Inputs are a mesh edge list and three boolean vertex masks on the same
    topology. A returned path is a witness, not a segmentation or a cutting
    instruction. An absent path is meaningful only where the masks are reliable.
    """
    witness, _ = _trace_contacts(edges, part_seeds, body_seeds, contact)
    return witness


def contact_region(
    edges: np.ndarray, part_seeds: np.ndarray, body_seeds: np.ndarray, contact: np.ndarray
) -> np.ndarray:
    """Expand reviewed part seeds across the mesh up to a declared attachment.

    Contact vertices are excluded, so the result is a part core whose
    owner can be locked before solving the transition at the attachment.
    Reject when the reached region includes any protected body seed.
    """
    witness, region = _trace_contacts(edges, part_seeds, body_seeds, contact)
    if witness is not None:
        raise ValueError(f"part reaches protected body outside contact through a path of {len(witness)} vertices")
    return region


def _trace_contacts(
    edges: np.ndarray, part_seeds: np.ndarray, body_seeds: np.ndarray, contact: np.ndarray
) -> tuple[list[int] | None, np.ndarray]:
    part = np.asarray(part_seeds)
    body = np.asarray(body_seeds)
    contact = np.asarray(contact)
    if part.ndim != 1 or any(mask.shape != part.shape or mask.dtype != np.bool_ for mask in (part, body, contact)):
        raise ValueError("part, body and contact must be aligned boolean vertex masks")
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("edges must be an integer E x 2 array")
    count = len(part)
    if edges.size and (edges.min() < 0 or edges.max() >= count):
        raise ValueError("edge indices must refer to existing vertices")
    starts = np.flatnonzero(part & ~contact).tolist()
    goals = (body & ~contact).tolist()
    if not starts or not any(goals) or np.any(part & body & ~contact):
        raise ValueError("part and body seeds must be nonempty and disjoint outside the contact")

    allowed = edges[~contact[edges].any(axis=1)]
    neighbors: list[list[int]] = [[] for _ in range(count)]
    for a, b in allowed.tolist():
        neighbors[a].append(b)
        neighbors[b].append(a)

    predecessor = [-2] * count
    for vertex in starts:
        predecessor[vertex] = -1
    queue = deque(starts)
    while queue:
        vertex = queue.popleft()
        if goals[vertex]:
            path = [vertex]
            while predecessor[path[-1]] != -1:
                path.append(predecessor[path[-1]])
            return list(reversed(path)), np.asarray(predecessor) != -2
        for adjacent in neighbors[vertex]:
            if predecessor[adjacent] == -2:
                predecessor[adjacent] = vertex
                queue.append(adjacent)
    return None, np.asarray(predecessor) != -2
