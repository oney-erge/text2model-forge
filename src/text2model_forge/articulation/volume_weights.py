"""Skin weights from distances through a body's volume, for bones given as segments.

The method of Dionne & de Lasa, "Geodesic Voxel Binding for Production Character Meshes" (SCA 2013): voxelise the mesh
(surface plus filled interior), compute for every bone the geodesic distance inside the volume from the bone's segment,
and weight each vertex by ``(1 / ((1 - a) d + a d^2)) ^ falloff``. Distances cannot cross empty space, and small holes are
closed by dilating the surface before the flood fill, so a surface with holes still gets weights on every vertex, where
a heat solve finds none (a TRELLIS.2 knight, 18 December).

No imports from the package: Blender's Python loads this file by its path."""
from __future__ import annotations

import numpy as np


def _sample_surface(vertices: np.ndarray, faces: np.ndarray, spacing: float) -> np.ndarray:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    longest = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)), np.linalg.norm(a - c, axis=1))
    steps = np.clip(np.ceil(longest / spacing).astype(int), 1, 64)
    points = [vertices]
    for n in np.unique(steps):
        chosen = steps == n
        if n == 1:
            points.append((a[chosen] + b[chosen] + c[chosen]) / 3)
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = (i[keep] / n)[:, None], (j[keep] / n)[:, None]
        aa, bb, cc = a[chosen][:, None], b[chosen][:, None], c[chosen][:, None]
        points.append((aa + u[None] * (bb - aa) + v[None] * (cc - aa)).reshape(-1, 3))
    return np.concatenate(points)


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for axis in range(3):
        out[tuple(slice(1, None) if a == axis else slice(None) for a in range(3))] |= mask[tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))]
        out[tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))] |= mask[tuple(slice(1, None) if a == axis else slice(None) for a in range(3))]
    return out


def voxelize(vertices: np.ndarray, faces: np.ndarray, resolution: int = 64, *, close: int = 2) -> dict:
    """Solid voxel grid of a triangle mesh: surface voxels plus everything not reachable from outside."""
    vertices = np.asarray(vertices, dtype=np.float64)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = float((high - low).max()) / resolution
    origin = low - 2 * size
    shape = tuple(np.ceil((high - low) / size).astype(int) + 5)
    surface = np.zeros(shape, dtype=bool)
    points = _sample_surface(vertices, np.asarray(faces, dtype=np.int64), size * 0.5)
    cells = np.clip(np.floor((points - origin) / size).astype(int), 0, np.array(shape) - 1)
    surface[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    closed = surface
    for _ in range(close):
        closed = _dilate(closed)
    outside = np.zeros(shape, dtype=bool)
    outside[0, :, :] = outside[-1, :, :] = outside[:, 0, :] = outside[:, -1, :] = outside[:, :, 0] = outside[:, :, -1] = True
    outside &= ~closed
    while True:
        grown = _dilate(outside) & ~closed
        if grown.sum() == outside.sum():
            break
        outside = grown
    solid = ~outside
    # Erode the closing layers back off the outside (a morphological closing), keeping the true surface.
    for _ in range(close):
        solid = (solid & ~_dilate(~solid)) | surface
    return {"solid": solid, "origin": origin, "size": size, "shape": shape}


_OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0) and abs(dx) + abs(dy) + abs(dz) <= 2]


def _shift(array: np.ndarray, offset: tuple[int, int, int], fill: float) -> np.ndarray:
    result = np.full_like(array, fill)
    src = tuple(slice(max(-o, 0), array.shape[a] - max(o, 0)) for a, o in enumerate(offset))
    dst = tuple(slice(max(o, 0), array.shape[a] - max(-o, 0)) for a, o in enumerate(offset))
    result[dst] = array[src]
    return result


def _solid_graph(solid: np.ndarray, matrix):
    """Neighbouring solid cells and the distances between their centres. The last grid is kept, since every bone asks for the same one."""
    key = (solid.shape, solid.tobytes())
    if _solid_graph.last and _solid_graph.last[0] == key:
        return _solid_graph.last[1]
    number = np.full(solid.shape, -1, dtype=np.int64)
    number[solid] = np.arange(int(solid.sum()))
    rows, columns, weights = [], [], []
    for offset in _OFFSETS:
        if offset < (0, 0, 0):
            continue
        near = _shift(number, offset, -1)
        both = (number >= 0) & (near >= 0)
        rows.append(number[both])
        columns.append(near[both])
        weights.append(np.full(int(both.sum()), float(np.sqrt(sum(abs(o) for o in offset)))))
    count = int(solid.sum())
    graph = matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))), shape=(count, count)).tocsr()
    _solid_graph.last = key, graph
    return graph


_solid_graph.last = None


def geodesic_field(solid: np.ndarray, seeds: np.ndarray, *, max_iterations: int = 400) -> np.ndarray:
    """Chamfer geodesic distance (in voxels) inside ``solid`` from boolean ``seeds``.

    SciPy's Dijkstra visits only the solid cells and gives the same distances as the sweeps below, about
    fifty times faster on a 128-voxel body. Blender's Python has no SciPy and keeps the sweeps."""
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
    except ImportError:
        pass
    else:
        distance = np.full(solid.shape, np.inf)
        sources = np.flatnonzero((seeds & solid)[solid])
        if len(sources):
            graph = _solid_graph(solid, coo_matrix)
            distance[solid] = dijkstra(graph, directed=False, indices=sources, min_only=True)
        return distance
    distance = np.where(seeds & solid, 0.0, np.inf)
    weights = [float(np.sqrt(abs(dx) + abs(dy) + abs(dz))) for dx, dy, dz in _OFFSETS]
    for _ in range(max_iterations):
        best = distance
        for offset, weight in zip(_OFFSETS, weights):
            best = np.minimum(best, _shift(distance, offset, np.inf) + weight)
        best = np.where(solid, best, np.inf)
        if np.array_equal(best, distance):
            break
        distance = best
    return distance


def segment_weights(vertices: np.ndarray, faces: np.ndarray, segments: np.ndarray, *, resolution: int = 64, falloff: float = 3.0,
                    alpha: float = 0.5, k: int = 4, close: int | None = None) -> tuple[np.ndarray, dict]:
    """Dense (N, B) skin weights for bones given as segments (B x 2 x 3: head, tail), and a small report.

    Without an explicit ``close``, the smallest hole-closing radius (1 to 4 voxels) that puts most bones inside the solid
    is used, so holes in generated meshes do not empty the interior. Every vertex gets weights: this cannot fail the way
    a heat solve does on a surface with holes."""
    vertices = np.asarray(vertices, dtype=np.float64)
    segments = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)

    def inside(grid: dict) -> int:
        cells = np.clip(np.floor((segments.mean(axis=1) - grid["origin"]) / grid["size"]).astype(int), 0, np.array(grid["solid"].shape) - 1)
        return int(grid["solid"][cells[:, 0], cells[:, 1], cells[:, 2]].sum())

    if close is None:
        best = None
        for radius in (1, 2, 3, 4):
            trial = voxelize(vertices, faces, resolution, close=radius)
            count = inside(trial)
            if best is None or count > best[0]:
                best = (count, radius, trial)
            if count >= 0.8 * len(segments):
                break
        grid = best[2]
        close = best[1]
    else:
        grid = voxelize(vertices, faces, resolution, close=close)
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    limit = np.array(solid.shape) - 1
    cells = np.clip(np.floor((vertices - origin) / size).astype(int), 0, limit)
    # A vertex whose own cell is empty (thin shells) reads from its nearest solid neighbour.
    vertex_cells = cells.copy()
    empty = ~solid[cells[:, 0], cells[:, 1], cells[:, 2]]
    if empty.any():
        solid_cells = np.argwhere(solid)
        for row in np.flatnonzero(empty):
            vertex_cells[row] = solid_cells[np.argmin(np.abs(solid_cells - cells[row]).sum(axis=1))]
    fields = np.full((len(vertices), len(segments)), np.inf)
    seeded = 0
    solid_cells = None
    for j, (head, tail) in enumerate(segments):
        seeds = np.zeros(solid.shape, dtype=bool)
        for t in np.linspace(0, 1, 32):
            cell = np.clip(np.floor((head * (1 - t) + tail * t - origin) / size).astype(int), 0, limit)
            seeds[tuple(cell)] = True
        if not (seeds & solid).any():
            # Bone outside the volume: seed the nearest solid voxel to its midpoint.
            mid = np.clip(np.floor(((head + tail) / 2 - origin) / size).astype(int), 0, limit)
            solid_cells = np.argwhere(solid) if solid_cells is None else solid_cells
            seeds[tuple(solid_cells[np.argmin(np.abs(solid_cells - mid).sum(axis=1))])] = True
        else:
            seeded += 1
        field = geodesic_field(solid, seeds)
        fields[:, j] = field[vertex_cells[:, 0], vertex_cells[:, 1], vertex_cells[:, 2]] * size
    finite = np.isfinite(fields)
    d = np.where(finite, np.maximum(fields, size * 0.5), np.inf)
    score = np.where(finite, (1.0 / ((1 - alpha) * d + alpha * d * d)) ** falloff, 0.0)
    unreachable = score.sum(axis=1) <= 0
    if unreachable.any():
        euclid = np.linalg.norm(vertices[unreachable, None] - segments.mean(axis=1)[None], axis=2)
        score[unreachable] = (1.0 / np.maximum(euclid, 1e-6)) ** falloff
    top = np.argsort(-score, axis=1)[:, :k]
    capped = np.zeros_like(score)
    np.put_along_axis(capped, top, np.take_along_axis(score, top, axis=1), axis=1)
    weights = capped / capped.sum(axis=1, keepdims=True)
    report = {"resolution": resolution, "close": close, "voxel_size": size, "solid_voxels": int(solid.sum()), "bones_seeded_inside": seeded,
              "bones": len(segments), "vertices_without_path": int(unreachable.sum())}
    return weights, report
