"""Memory-bounded measurements for generated triangle meshes."""
from __future__ import annotations

import numpy as np
import trimesh


def face_component_sizes(mesh: trimesh.Trimesh) -> list[int]:
    """Count face-adjacency components without copying a mesh per fragment.

    Uses the same face adjacency and isolated-face convention as
    ``mesh.split(only_watertight=False)``. Monotone hooking and path
    compression converge without a Python graph object for every face.
    """
    count = len(mesh.faces)
    if not count:
        return []
    parent = np.arange(count, dtype=np.int64)
    edges = np.asarray(mesh.face_adjacency, dtype=np.int64).reshape(-1, 2)
    while len(edges):
        left, right = parent[edges[:, 0]], parent[edges[:, 1]]
        different = left != right
        if not different.any():
            break
        low = np.minimum(left[different], right[different])
        high = np.maximum(left[different], right[different])
        np.minimum.at(parent, high, low)
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed, parent):
                break
            parent = compressed
    counts = np.bincount(parent, minlength=count)
    return sorted((int(value) for value in counts if value), reverse=True)


def face_component_labels(mesh: trimesh.Trimesh) -> np.ndarray:
    """Each face's connected piece, as the smallest face index in it (the same convention as ``face_component_sizes``)."""
    count = len(mesh.faces)
    parent = np.arange(count, dtype=np.int64)
    edges = np.asarray(mesh.face_adjacency, dtype=np.int64).reshape(-1, 2)
    while len(edges):
        left, right = parent[edges[:, 0]], parent[edges[:, 1]]
        different = left != right
        if not different.any():
            break
        low = np.minimum(left[different], right[different])
        high = np.maximum(left[different], right[different])
        np.minimum.at(parent, high, low)
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed, parent):
                break
            parent = compressed
    return parent


def piece_gaps(mesh: trimesh.Trimesh, *, speck: float = 0.005, sample: int = 1500, seed: int = 0) -> dict:
    """How far a mesh's pieces float apart: for every piece of at least ``speck`` of the faces, the largest step needed
    to reach it from the largest piece, hopping from piece to piece (the bottleneck of the cheapest connection), as a
    share of the mesh's longest side.

    A character may come in real pieces that touch: a robe and the shoes under its hem, a body and the bow in its hand,
    a skeleton's bones. A head floating above its torso is the generator's failure (a robot came as 13 pieces with
    gaps of 5 to 10% of its height, 19 December), and cleanup cannot join it. Returns {pieces, worst_gap, far_share}:
    ``far_share`` is the share of faces in pieces past 3% of the height. Nearest distances use up to ``sample`` points
    a piece, so a gap can read slightly wide, never narrow."""
    faces = len(mesh.faces)
    if not faces:
        return {"pieces": 0, "worst_gap": 0.0, "far_share": 0.0}
    labels = face_component_labels(mesh)
    names, counts = np.unique(labels, return_counts=True)
    kept = [(int(name), int(size)) for name, size in zip(names, counts) if size >= speck * faces]
    height = float(np.max(mesh.extents)) or 1.0
    if len(kept) < 2:
        return {"pieces": len(kept), "worst_gap": 0.0, "far_share": 0.0}
    rng = np.random.default_rng(seed)
    points = []
    for name, _ in kept:
        vertices = mesh.vertices[np.unique(mesh.faces[labels == name].ravel())]
        points.append(vertices[rng.choice(len(vertices), min(sample, len(vertices)), replace=False)])
    n = len(kept)
    distance = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            nearest = np.inf
            for start in range(0, len(points[i]), 400):
                block = points[i][start:start + 400]
                nearest = min(nearest, float(np.sqrt(((block[:, None] - points[j][None]) ** 2).sum(-1)).min()))
            distance[i, j] = distance[j, i] = nearest
    main = int(np.argmax([size for _, size in kept]))
    reach = np.full(n, np.inf)
    reach[main] = 0.0
    done = np.zeros(n, dtype=bool)
    for _ in range(n):
        i = int(np.argmin(np.where(done, np.inf, reach)))
        done[i] = True
        reach = np.where(done, reach, np.minimum(reach, np.maximum(reach[i], distance[i])))
    gap = reach / height
    far = sum(size for (_, size), value in zip(kept, gap) if value > 0.03)
    return {"pieces": n, "worst_gap": round(float(gap.max()), 4), "far_share": round(far / faces, 4)}
