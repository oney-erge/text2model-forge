"""Geodesic voxel binding: skin weights from distances through the body's volume.

Follows Dionne & de Lasa, "Geodesic Voxel Binding for Production Character Meshes" (SCA 2013):
voxelise the mesh (surface plus filled interior), compute for every bone the geodesic distance
inside the volume from the bone's segment, then weight each vertex by
``(1 / ((1 - a) d + a d^2)) ^ falloff``. Because distances cannot cross empty space, a thigh does
not take weight from the other leg and an arm resting on the torso does not drag it along, which
is what plain proximity weights get wrong. Robust to the holes and self-intersections of
generated meshes: small holes are closed by dilating the surface before the flood fill.
"""
from __future__ import annotations

import numpy as np

from .contracts import ArticulationSpec
from .motion import rest_world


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


def _bones_inside(spec: ArticulationSpec, grid: dict) -> int:
    world = rest_world(spec)
    positions = world[:, :3, 3]
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    children = spec.children()
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    count = 0
    for j, joint in enumerate(spec.joints):
        ends = [positions[index[c]] for c in children[joint.joint_id]] or [positions[j]]
        mids = [(positions[j] + end) / 2 for end in ends]
        cells = [np.clip(np.floor((m - origin) / size).astype(int), 0, np.array(solid.shape) - 1) for m in mids]
        count += int(any(solid[tuple(c)] for c in cells))
    return count


_OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0) and abs(dx) + abs(dy) + abs(dz) <= 2]


def _shift(array: np.ndarray, offset: tuple[int, int, int], fill: float) -> np.ndarray:
    result = np.full_like(array, fill)
    src = tuple(slice(max(-o, 0), array.shape[a] - max(o, 0)) for a, o in enumerate(offset))
    dst = tuple(slice(max(o, 0), array.shape[a] - max(-o, 0)) for a, o in enumerate(offset))
    result[dst] = array[src]
    return result


def geodesic_field(solid: np.ndarray, seeds: np.ndarray, *, max_iterations: int = 400) -> np.ndarray:
    """Chamfer geodesic distance (in voxels) inside ``solid`` from boolean ``seeds``."""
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


def voxel_weights(spec: ArticulationSpec, vertices: np.ndarray, faces: np.ndarray, *, resolution: int = 64,
                  falloff: float = 3.0, alpha: float = 0.5, k: int = 4, close: int | None = None) -> tuple[np.ndarray, dict]:
    """Dense (N, J) skin weights in spec joint order, and a small report.

    Without an explicit ``close``, the smallest hole-closing radius (1 to 4 voxels) that puts most
    bones inside the solid is used, so holes in generated meshes do not empty the interior.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if close is None:
        best = None
        for radius in (1, 2, 3, 4):
            trial = voxelize(vertices, faces, resolution, close=radius)
            inside = _bones_inside(spec, trial)
            if best is None or inside > best[0]:
                best = (inside, radius, trial)
            if inside >= 0.8 * len(spec.joints):
                break
        grid = best[2]
        close = best[1]
    else:
        grid = voxelize(vertices, faces, resolution, close=close)
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    world = rest_world(spec)
    positions = world[:, :3, 3]
    children = spec.children()
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    cells = np.clip(np.floor((vertices - origin) / size).astype(int), 0, np.array(solid.shape) - 1)
    # A vertex whose own cell is empty (thin shells) reads from its nearest solid neighbour.
    vertex_cells = cells.copy()
    empty = ~solid[cells[:, 0], cells[:, 1], cells[:, 2]]
    if empty.any():
        solid_cells = np.argwhere(solid)
        for row in np.flatnonzero(empty):
            vertex_cells[row] = solid_cells[np.argmin(np.abs(solid_cells - cells[row]).sum(axis=1))]
    fields = np.full((len(vertices), len(spec.joints)), np.inf)
    seeded = 0
    for j, joint in enumerate(spec.joints):
        kids = children[joint.joint_id]
        ends = [positions[index[c]] for c in kids] or [positions[j]]
        seeds = np.zeros(solid.shape, dtype=bool)
        for end in ends:
            for t in np.linspace(0, 1, 32):
                p = positions[j] * (1 - t) + end * t
                cell = np.clip(np.floor((p - origin) / size).astype(int), 0, np.array(solid.shape) - 1)
                seeds[tuple(cell)] = True
        if not (seeds & solid).any():
            # Bone outside the volume: seed the nearest solid voxel to its midpoint.
            mid = np.clip(np.floor(((positions[j] + ends[0]) / 2 - origin) / size).astype(int), 0, np.array(solid.shape) - 1)
            solid_cells = np.argwhere(solid)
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
        euclid = np.linalg.norm(vertices[unreachable, None] - positions[None], axis=2)
        score[unreachable] = (1.0 / np.maximum(euclid, 1e-6)) ** falloff
    top = np.argsort(-score, axis=1)[:, :k]
    capped = np.zeros_like(score)
    np.put_along_axis(capped, top, np.take_along_axis(score, top, axis=1), axis=1)
    weights = capped / capped.sum(axis=1, keepdims=True)
    report = {"resolution": resolution, "close": close, "voxel_size": size, "solid_voxels": int(solid.sum()), "bones_seeded_inside": seeded,
              "bones": len(spec.joints), "vertices_without_path": int(unreachable.sum())}
    return weights, report
