"""Parameterized, normalized game props with the grip at the local origin."""

from __future__ import annotations

import math

import numpy as np
import trimesh

PROP_HEIGHT_FRACTIONS = {"staff": 0.8, "mace": 0.43, "sword": 0.55, "flamberge": 0.65}


def make_prop(kind: str, length: float):
    if kind not in PROP_HEIGHT_FRACTIONS or not 0.3 <= length <= 2.5:
        raise ValueError(
            "choose a supported rigid prop and a length between 0.3 and 2.5 m"
        )
    meshes = []
    wood, brass, gem, steel = (
        [55, 29, 15, 255],
        [131, 81, 23, 255],
        [12, 102, 112, 255],
        [100, 112, 124, 255],
    )

    def rod(radius, size, y, color):
        mesh = trimesh.creation.cylinder(radius=radius, height=size, sections=24)
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
        )
        mesh.apply_translation([0.0, y, 0.0])
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        meshes.append(mesh)

    def orb(radii, y, color, subdivisions=1):
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
        mesh.apply_scale(radii)
        mesh.apply_translation([0.0, y, 0.0])
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        meshes.append(mesh)

    if kind in {"sword", "flamberge"}:
        grip = min(0.19, length * 0.22)
        guard_y = grip * 0.5
        rod(0.019, grip, 0.0, wood)
        orb([0.036, 0.036, 0.027], -guard_y, brass)
        guard = trimesh.creation.box(extents=[min(0.23, length * 0.27), 0.024, 0.036])
        guard.apply_translation([0, guard_y, 0])
        guard.visual.vertex_colors = np.tile(brass, (len(guard.vertices), 1))
        meshes.append(guard)
        blade_start = guard_y + 0.013
        blade_end = length - guard_y
        t = np.linspace(0, 0.97, 49 if kind == "flamberge" else 9)
        width = min(0.034, length * 0.045) * (1 - 0.45 * t)
        if kind == "flamberge":
            width *= 1 + 0.30 * np.sin(t * 12 * math.pi)
        width *= np.minimum(1.0, (1 - t) / 0.16)
        thickness = 0.006 * (1 - 0.4 * t) * np.minimum(1.0, (1 - t) / 0.16)
        vertices = []
        for u, half, depth in zip(t, width, thickness):
            y = blade_start + u * (blade_end - blade_start)
            vertices.extend(
                [[-half, y, 0], [0, y, depth], [half, y, 0], [0, y, -depth]]
            )
        faces = [[0, 2, 1], [0, 3, 2]]
        for row in range(len(t) - 1):
            for a in range(4):
                i, j = 4 * row + a, 4 * row + (a + 1) % 4
                faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
        tip = len(vertices)
        vertices.append([0, blade_end, 0])
        for a in range(4):
            faces.append([tip - 4 + a, tip - 4 + (a + 1) % 4, tip])
        blade = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if blade.volume < 0:
            blade.invert()
        blade.visual.vertex_colors = np.tile(steel, (len(blade.vertices), 1))
        meshes.append(blade)
        return trimesh.util.concatenate(meshes).export(file_type="glb")

    top, bottom = (
        (0.6 * length, -0.4 * length)
        if kind == "staff"
        else (0.82 * length, -0.18 * length)
    )
    radius = 0.017 if kind == "staff" else 0.022
    rod(radius, length, (top + bottom) / 2, wood)
    for y in (bottom + 0.025, -0.07, 0.08, top - 0.04):
        rod(radius * 1.3, 0.045, y, brass)
    if kind == "staff":
        orb([0.052, 0.085, 0.052], top + 0.055, gem)
        rod(0.046, 0.028, top + 0.005, brass)
        rod(0.038, 0.021, top + 0.12, brass)
    else:
        orb([0.075, 0.088, 0.075], top + 0.03, steel, 2)
        for angle in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            flange = trimesh.creation.box(extents=[0.045, 0.14, 0.026])
            flange.apply_translation([0.075, top + 0.03, 0.0])
            flange.apply_transform(
                trimesh.transformations.rotation_matrix(
                    angle, [0, 1, 0], point=[0, top + 0.03, 0]
                )
            )
            flange.visual.vertex_colors = np.tile(brass, (len(flange.vertices), 1))
            meshes.append(flange)
    result = trimesh.util.concatenate(meshes)
    return result.export(file_type="glb")
