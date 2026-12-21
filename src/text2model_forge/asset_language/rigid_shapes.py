"""Parameterized, normalized game props with the grip at the local origin."""

from __future__ import annotations

import math

import numpy as np
import trimesh

PROP_HEIGHT_FRACTIONS = {"staff": 0.8, "mace": 0.43, "axe": 0.42, "sword": 0.55, "flamberge": 0.65}


def _loft(rings, color):
    """Closed cross sections for the blade, guard, handle and fittings."""
    rows, count, _ = np.shape(rings)
    faces = []
    for row in range(rows - 1):
        for column in range(count):
            a = row * count + column
            b = row * count + (column + 1) % count
            faces.extend([[a, b, b + count], [a, b + count, a + count]])
    last = (rows - 1) * count
    for column in range(1, count - 1):
        faces.extend([[0, column + 1, column], [last, last + column, last + column + 1]])
    mesh = trimesh.Trimesh(np.reshape(rings, (-1, 3)), faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
    return mesh


def _sword(kind, length):
    """A wrapped grip, turned pommel, swept quillons and a beveled blade with a fuller."""
    end = min(0.095, length * 0.11)
    span = min(0.115, length * 0.135)
    leather, brass, steel = [26, 11, 6, 255], [146, 84, 25, 255], [126, 146, 169, 255]
    theta = np.arange(24) * math.tau / 24

    def turned(profile, tint):
        return _loft([np.column_stack((r * np.cos(theta), np.full(24, y), r * np.sin(theta)))
                      for y, r in profile], tint)

    grip = turned([
        (end * t, 0.018 + 0.001 * np.cos(15 * math.pi * t))
        for t in np.linspace(-1, 1, 91)
    ], leather)
    fittings = [
        turned([(-end + y, r) for y, r in [
            (-.046, .008), (-.043, .018), (-.030, .031), (-.023, .032),
            (-.009, .023), (-.007, .018), (-.004, .022), (.003, .022), (.006, .019),
        ]], brass),
        turned([(end - .008, .018), (end - .006, .022), (end, .022)], brass),
    ]
    cross = np.array([[-.75, -1], [.75, -1], [1, -.75], [1, .75],
                      [.75, 1], [-.75, 1], [-1, .75], [-1, -.75]])
    guard = []
    for t in np.linspace(-1, 1, 49):
        width = .008 + .011 * np.exp(-36 * t**2) + .005 * np.exp(-400 * (abs(t) - .91)**2)
        y = end + .011 + .022 * t**2
        guard.append(np.column_stack((np.full(8, span * t), y + width * cross[:, 0],
                                      (.011 + .009 * (1 - abs(t))) * cross[:, 1])))
    fittings.append(_loft(guard, brass))
    blade = []
    cross = np.array([[-1, 0], [-.66, 1], [-.19, 1], [-.12, .52], [.12, .52],
                      [.19, 1], [.66, 1], [1, 0], [.66, -1], [.19, -1],
                      [.12, -.52], [-.12, -.52], [-.19, -1], [-.66, -1]])
    for t in np.linspace(0, .999, 82):
        taper = min(1, (1 - t) / .17)
        width = min(.032, length * .045) * (1 - .38 * t) * taper
        y = end + .02 + (length - end * 2 - .066) * t
        wave = .008 * np.sin(t * math.tau * 6) * taper if kind == "flamberge" else 0
        blade.append(np.column_stack((wave + width * cross[:, 0], np.full(len(cross), y),
                                      .0055 * (1 - .38 * t) * taper * cross[:, 1])))
    return _rigid_asset(kind, {"grip":grip, "fittings":trimesh.util.concatenate(fittings),
                               "blade":_loft(blade, steel)})


def _rigid_asset(kind, groups):
    """One mount, explicit glTF materials on every primitive, portable to WebGL bundles."""
    from .timing import _pack_glb, _unpack_glb

    scene = trimesh.Scene()
    for label, mesh in groups.items():
        _ = mesh.vertex_normals
        scene.add_geometry(mesh, geom_name=label, node_name=label)
    doc, binary = _unpack_glb(scene.export(file_type="glb"))
    # One rigid node with independent PBR responses for leather and metal.
    primitives = []
    doc["materials"] = []
    for mesh in doc["meshes"]:
        name = mesh["name"]
        metal, roughness = {"grip": (0, .84), "shaft": (0, .67), "fittings": (.78, .32),
                            "blade": (.88, .29), "head": (.83,.33), "gem": (.12,.18)}[name]
        for primitive in mesh["primitives"]:
            primitive["material"] = len(doc["materials"])
            primitives.append(primitive)
        doc["materials"].append({"name": name, "pbrMetallicRoughness": {
            "metallicFactor": metal, "roughnessFactor": roughness,
        }})
    doc.update(meshes=[{"name": kind, "primitives": primitives}], nodes=[{"name": kind, "mesh": 0}],
               scenes=[{"nodes": [0]}], scene=0)
    return _pack_glb(doc, binary)


def make_prop(kind: str, length: float):
    if kind not in PROP_HEIGHT_FRACTIONS or not 0.3 <= length <= 2.5:
        raise ValueError(
            "choose a supported rigid prop and a length between 0.3 and 2.5 m"
        )
    pieces = {}
    def add(label, mesh):
        pieces.setdefault(label, []).append(mesh)
    wood, brass, gem, steel = (
        [55, 29, 15, 255],
        [131, 81, 23, 255],
        [12, 102, 112, 255],
        [100, 112, 124, 255],
    )

    def rod(radius, size, y, color, label="fittings"):
        mesh = trimesh.creation.cylinder(radius=radius, height=size, sections=24)
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
        )
        mesh.apply_translation([0.0, y, 0.0])
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        add(label, mesh)

    def orb(radii, y, color, label, subdivisions=1):
        mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
        mesh.apply_scale(radii)
        mesh.apply_translation([0.0, y, 0.0])
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        add(label, mesh)

    if kind in {"sword", "flamberge"}:
        return _sword(kind, length)

    top, bottom = (
        (0.6 * length, -0.4 * length)
        if kind == "staff"
        else (0.82 * length, -0.18 * length)
    )
    radius = {"staff": .017, "mace": .022, "axe": .019}[kind]
    rod(radius, length, (top + bottom) / 2, wood, "shaft")
    for y in (bottom + 0.025, -0.115, 0.115, top - 0.04):
        rod(radius * 1.3, 0.045, y, brass)
    if kind == "staff":
        orb([0.052, 0.085, 0.052], top + 0.055, gem, "gem")
        rod(0.046, 0.028, top + 0.005, brass)
        rod(0.038, 0.021, top + 0.12, brass)
    elif kind == "axe":
        # Both cutting edges lie on local X. The mount fits this plane to
        # the transverse velocity at the strike without animating the prop.
        scale = min(.135, .18*length)
        centre = top-.28*scale
        cross = np.array([[-1, -.55], [-.85, -1], [.85, -1], [1, -.55],
                          [1, .55], [.85, 1], [-.85, 1], [-1, .55]])
        rod(.028, .75*scale, centre, brass)
        for side in (-1., 1.):
            rings = []
            for x, span, bevel in ((.10,.28,.16), (.27,.28,.15), (.52,.36,.11),
                                    (.78,.56,.07), (.93,.72,.035), (1.,.76,.005)):
                rings.append(np.column_stack((np.full(8, side*scale*x),
                                             centre+span*scale*cross[:, 0],
                                             bevel*scale*cross[:, 1])))
            add("blade", _loft(rings, steel))
    else:
        orb([0.075, 0.088, 0.075], top + 0.03, steel, "head", 2)
        for angle in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            flange = trimesh.creation.box(extents=[0.045, 0.14, 0.026])
            flange.apply_translation([0.075, top + 0.03, 0.0])
            flange.apply_transform(
                trimesh.transformations.rotation_matrix(
                    angle, [0, 1, 0], point=[0, top + 0.03, 0]
                )
            )
            flange.visual.vertex_colors = np.tile(brass, (len(flange.vertices), 1))
            add("fittings", flange)
    return _rigid_asset(kind, {name:trimesh.util.concatenate(group) for name,group in pieces.items()})
