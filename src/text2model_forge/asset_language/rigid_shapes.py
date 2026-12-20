"""Parameterized, normalized game props with the grip at the local origin."""

from __future__ import annotations

import math

import numpy as np
import trimesh


def make_prop(kind: str, length: float):
    if kind not in {"staff", "mace"} or not 0.3 <= length <= 2.5:
        raise ValueError("choose a staff or mace and a length between 0.3 and 2.5 m")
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
