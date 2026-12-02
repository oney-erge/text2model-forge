"""Measured checks on meshes shaped like what image-to-3D really returns."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from text2model_forge.mesh_measures import measure


VOXEL = 0.025
LEGS = [(0.45 * np.cos(a), 0.45 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 3, endpoint=False)]


def _tall_stool(path: Path, *, torn_leg: bool = False, stub: bool = False) -> Path:
    """Three legs under a thin seat (6% of the height) as one voxel surface, y-up. ``torn_leg`` opens a narrow slit
    down one leg, as raw reconstructions have."""
    xs = np.arange(-0.65, 0.65, VOXEL) + VOXEL / 2
    ys = np.arange(0.0, 2.0, VOXEL) + VOXEL / 2
    x, y, z = np.meshgrid(xs, ys, xs, indexing="ij")
    solid = (np.hypot(x, z) <= 0.6) & (y >= 1.88)  # the seat
    for cx, cz in LEGS:
        solid |= (np.hypot(x - cx, z - cz) <= 0.075) & (y < 1.9)
    if stub:  # a fourth leg that stops in mid-air, as a live concept drew it
        solid |= (np.hypot(x + 0.45, z) <= 0.075) & (y < 1.9) & (y > 0.5)
    triangles = []
    for axis, sign in ((a, s) for a in range(3) for s in (-1, 1)):
        neighbour = np.roll(solid, -sign, axis=axis)
        edge = [slice(None)] * 3
        edge[axis] = -1 if sign == 1 else 0
        neighbour[tuple(edge)] = False
        u, v = [a for a in range(3) if a != axis]
        for index in np.argwhere(solid & ~neighbour):
            corners = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                point = index.astype(float)
                point[axis] += 1 if sign == 1 else 0
                point[u] += du
                point[v] += dv
                corners.append(point * VOXEL + np.array([-0.65, 0.0, -0.65]))
            quad = corners if (sign == 1) == (axis != 1) else corners[::-1]
            triangles += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    triangles = np.array(triangles)
    if torn_leg:
        centers = triangles.mean(axis=1)
        cx, cz = LEGS[0]
        slit = (centers[:, 0] > cx + 0.05) & (np.abs(centers[:, 2] - cz) < 0.02) & (centers[:, 1] < 1.8) & (
            np.hypot(centers[:, 0] - cx, centers[:, 2] - cz) < 0.12)
        triangles = triangles[~slit]
    mesh = trimesh.Trimesh(vertices=triangles.reshape(-1, 3), faces=np.arange(len(triangles) * 3).reshape(-1, 3))
    mesh.merge_vertices()
    mesh.export(path)
    return path


def test_a_thin_seat_is_one_surface_not_the_legs_under_it(tmp_path: Path) -> None:
    values = measure(_tall_stool(tmp_path / "stool.glb"))
    assert values.supports == 3
    assert values.top_regions == 1  # sampled at 93% of the height, this read the three legs below the seat
    assert values.top_surface_ratio >= 0.6


def test_a_small_hole_down_a_leg_does_not_lose_the_support(tmp_path: Path) -> None:
    values = measure(_tall_stool(tmp_path / "torn.glb", torn_leg=True))
    assert values.open_edges > 0
    assert values.supports == 3  # counted from filled areas, the torn leg filled as a sliver and read as two


def test_a_leg_that_stops_in_mid_air_is_a_hanging_part(tmp_path: Path) -> None:
    """A live three-legged stool had a fourth leg ending mid-air: three at the ground passed the support count."""
    values = measure(_tall_stool(tmp_path / "stub.glb", stub=True))
    assert values.supports == 3 and values.hanging_parts == 1
    assert measure(_tall_stool(tmp_path / "clean.glb")).hanging_parts == 0


def _extruded(path: Path, rectangles: list[tuple[int, int, int, int]], *, yaw: float = 0.0, cell: float = 0.01) -> Path:
    """A watertight solid from rectangles drawn on a floor grid (i0, i1, j0, j1), extruded to a height of 1."""
    grid = np.zeros((100, 100), bool)
    for i0, i1, j0, j1 in rectangles:
        grid[i0:i1, j0:j1] = True
    vertices: list = []
    faces: list = []

    def quad(*points) -> None:
        base = len(vertices)
        vertices.extend(points)
        faces.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])

    for i, j in np.argwhere(grid):
        x0, x1, z0, z1 = i * cell, (i + 1) * cell, j * cell, (j + 1) * cell
        quad((x0, 1, z0), (x0, 1, z1), (x1, 1, z1), (x1, 1, z0))
        quad((x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1))
        if i == 0 or not grid[i - 1, j]:
            quad((x0, 0, z0), (x0, 0, z1), (x0, 1, z1), (x0, 1, z0))
        if i == 99 or not grid[i + 1, j]:
            quad((x1, 0, z0), (x1, 1, z0), (x1, 1, z1), (x1, 0, z1))
        if j == 0 or not grid[i, j - 1]:
            quad((x0, 0, z0), (x0, 1, z0), (x1, 1, z0), (x1, 0, z0))
        if j == 99 or not grid[i, j + 1]:
            quad((x0, 0, z1), (x1, 0, z1), (x1, 1, z1), (x0, 1, z1))
    mesh = trimesh.Trimesh(vertices=np.array(vertices, float), faces=np.array(faces))
    mesh.merge_vertices()
    if yaw:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 1, 0]))
    mesh.export(path)
    return path


@pytest.mark.parametrize("yaw", [0.0, 30.0])
def test_the_corners_of_solid_parts_are_not_stray_strands(tmp_path: Path, yaw: float) -> None:
    """A square post's corners survive no morphological opening: a cube reported four to ten "strands", so box-shaped
    props answered "unknown" at the final gate (85 of 206 saved meshes)."""
    for name, rectangles in {
        "block": [(0, 100, 0, 100)],
        "walls": [(0, 15, 0, 100), (85, 100, 0, 100), (0, 100, 0, 15), (0, 100, 85, 100)],
    }.items():
        values = measure(_extruded(tmp_path / f"{name}.glb", rectangles, yaw=yaw))
        assert (values.sheet_regions, values.strand_regions, values.ambiguous_strand_regions) == (0, 0, 0), name


@pytest.mark.parametrize("yaw", [0.0, 30.0])
def test_a_web_between_parts_and_a_thin_spike_are_still_found(tmp_path: Path, yaw: float) -> None:
    web = measure(_extruded(tmp_path / "web.glb", [(0, 30, 35, 65), (70, 100, 35, 65), (30, 70, 49, 51)], yaw=yaw))
    assert web.sheet_regions >= 1
    spike = measure(_extruded(tmp_path / "spike.glb", [(0, 50, 25, 75), (50, 85, 49, 51)], yaw=yaw))
    assert spike.sheet_regions + spike.strand_regions >= 1
