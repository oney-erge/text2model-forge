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
