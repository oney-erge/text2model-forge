"""Build the judge bench's synthetic cases: one correct stool and one defect at a time, with per-check labels.

    blender --background --factory-startup --python scripts/judge_bench_assets.py -- OUT_DIR

Each case is a voxel-remeshed single surface (like generator output) with procedural wood in vertex colours, written
as OUT_DIR/<case>/asset.glb plus labels in OUT_DIR/cases.json. Labels describe what is true of the mesh, so a judge
can be scored check by check rather than on one overall yes or no.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector, noise

BRIEF = ("A single sturdy three-legged wooden workshop stool with a round worn seat, simple joinery, no moving parts, "
         "and neutral studio presentation.")

# name: (description, build options, labels)
CASES: dict[str, dict] = {
    "good3": {},
    "good3_stretchers": {"stretchers": True},
    "good3_thick": {"leg_radius": 0.09, "seat_radius": 0.6},
    "good3_tall": {"seat_height": 1.35},
    "good3_low": {"seat_height": 0.75, "seat_radius": 0.5},
    "legs4": {"legs": 4},
    "legs4_stretchers": {"legs": 4, "stretchers": True},
    "legs2": {"legs": 2},
    "seat_square": {"seat": "square"},
    "no_seat": {"seat": "none"},
    "floating_chunk": {"floating": True},
    "floating_specks": {"specks": True},
    "sheet": {"sheet": True},
    "torn_sheets": {"sheet": True, "torn": True},
    "strands": {"strands": True},
    "hole_seat": {"hole": True},
    "wrong_colour": {"colour": "blue"},
    "no_texture": {"colour": "grey"},
    "upside_down": {"upside_down": True},
}


def labels_for(options: dict) -> dict:
    labels = {
        "legs": options.get("legs", 3),
        "seat": options.get("seat", "round"),
        "floating": bool(options.get("floating") or options.get("specks")),
        "sheets": bool(options.get("sheet")),
        "strands": bool(options.get("strands")),
        "hole": bool(options.get("hole")),
        "material_ok": options.get("colour") is None,
        "upright": not options.get("upside_down", False),
    }
    labels["defective"] = (
        labels["legs"] != 3 or labels["seat"] != "round" or labels["floating"] or labels["sheets"] or labels["strands"]
        or labels["hole"] or not labels["material_ok"] or not labels["upright"]
    )
    return labels


def _link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _cylinder(a, b, radius, name="part"):
    a, b = Vector(a), Vector(b)
    direction = b - a
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=direction.length, location=(a + b) / 2, vertices=32)
    obj = bpy.context.object
    obj.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
    obj.name = name
    return obj


def _box(center, size, name="box"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.scale = size
    obj.name = name
    return obj


def build(options: dict, rng: random.Random):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    legs = options.get("legs", 3)
    height = options.get("seat_height", 1.05)
    seat_radius = options.get("seat_radius", 0.55)
    leg_radius = options.get("leg_radius", 0.065)
    parts = []
    seat = options.get("seat", "round")
    if seat == "round":
        parts.append(_cylinder((0, 0, height), (0, 0, height + 0.13), seat_radius, "seat"))
    elif seat == "square":
        parts.append(_box((0, 0, height + 0.065), (seat_radius * 1.7, seat_radius * 1.7, 0.13), "seat"))
    else:
        # Without a seat the legs are joined by a thin ring so the asset stays one piece.
        bpy.ops.mesh.primitive_torus_add(major_radius=0.3, minor_radius=0.04, location=(0, 0, height))
        parts.append(bpy.context.object)
    tops, feet = [], []
    for index in range(legs):
        angle = math.radians(90 + index * 360 / legs)
        top = (seat_radius * 0.55 * math.cos(angle), seat_radius * 0.55 * math.sin(angle), height + 0.02)
        foot = (seat_radius * 1.0 * math.cos(angle), seat_radius * 1.0 * math.sin(angle), 0.0)
        tops.append(Vector(top))
        feet.append(Vector(foot))
        parts.append(_cylinder(top, foot, leg_radius, f"leg{index}"))

    def at_height(index, z):
        top, foot = tops[index], feet[index]
        t = (z - foot.z) / (top.z - foot.z)
        return foot.lerp(top, t)

    if options.get("stretchers"):
        for index in range(legs):
            parts.append(_cylinder(at_height(index, height * 0.28), at_height((index + 1) % legs, height * 0.28), 0.03))
    if options.get("sheet"):
        a, b = at_height(0, height * 0.35), at_height(1, height * 0.35)
        c, d = at_height(1, height * 0.75), at_height(0, height * 0.75)
        mesh = bpy.data.meshes.new("sheet")
        bm = bmesh.new()
        verts = [bm.verts.new(v) for v in (a, b, c, d)]
        bm.faces.new(verts)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=24, use_grid_fill=True)
        if options.get("torn"):
            doomed = [f for f in bm.faces if rng.random() < 0.18 and noise.noise(f.calc_center_median() * 6) > 0]
            bmesh.ops.delete(bm, geom=doomed, context="FACES")
        result = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
        moved = [e for e in result["geom"] if isinstance(e, bmesh.types.BMVert)]
        normal = (b - a).cross(d - a).normalized()
        bmesh.ops.translate(bm, verts=moved, vec=normal * 0.018)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        parts.append(_link(bpy.data.objects.new("sheet", mesh)))
    if options.get("strands"):
        for step in range(1, 8):
            point = at_height(0, height * 0.5).lerp(at_height(1, height * 0.5), step / 8)
            parts.append(_cylinder((point.x, point.y, height * 0.2), (point.x, point.y, height * 0.85), 0.007))
        parts.append(_cylinder(at_height(0, height * 0.2), at_height(1, height * 0.2), 0.02))
        parts.append(_cylinder(at_height(0, height * 0.85), at_height(1, height * 0.85), 0.02))
    if options.get("floating"):
        parts.append(_box((seat_radius * 1.25, 0, height * 0.6), (0.16, 0.16, 0.16), "chunk"))
    if options.get("specks"):
        for _ in range(14):
            angle, z = rng.uniform(0, 6.28), rng.uniform(0.15, 1.3)
            parts.append(_box((0.85 * math.cos(angle), 0.85 * math.sin(angle), z), (0.05, 0.05, 0.05), "speck"))

    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.data.remesh_voxel_size = 0.009
    bpy.ops.object.voxel_remesh()
    if options.get("hole"):
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        center = Vector((0.12, 0.05, height + 0.13))
        doomed = [f for f in bm.faces if (f.calc_center_median() - center).length < 0.17]
        bmesh.ops.delete(bm, geom=doomed, context="FACES")
        bm.to_mesh(obj.data)
        bm.free()
    modifier = obj.modifiers.new("decimate", "DECIMATE")
    modifier.ratio = min(1.0, 30000 / max(len(obj.data.polygons), 1))
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    if options.get("upside_down"):
        obj.rotation_euler = (math.pi, 0, 0)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    paint(obj, options.get("colour"))
    return obj


def paint(obj, colour):
    """Procedural wood (or a wrong or flat colour) as vertex colours, kept through glTF export."""
    mesh = obj.data
    attribute = mesh.color_attributes.new(name="Col", type="BYTE_COLOR", domain="CORNER")
    for loop in mesh.loops:
        v = mesh.vertices[loop.vertex_index].co
        if colour == "grey":
            rgb = (0.55, 0.55, 0.55)
        else:
            grain = 0.5 + 0.5 * math.sin(v.x * 38 + 7 * noise.noise(v * 2.5) + v.z * 3)
            wear = noise.noise(v * 9)
            base = Vector((0.20, 0.30, 0.78)) if colour == "blue" else Vector((0.52, 0.33, 0.17))
            shade = 0.72 + 0.42 * grain + 0.18 * wear
            rgb = tuple(max(0.0, min(1.0, c * shade)) for c in base)
        attribute.data[loop.index].color_srgb = (*rgb, 1.0)
    material = bpy.data.materials.new("surface")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    node = nodes.new("ShaderNodeVertexColor")
    node.layer_name = "Col"
    links.new(node.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.75
    mesh.materials.clear()
    mesh.materials.append(material)


def main() -> None:
    out = Path(sys.argv[sys.argv.index("--") + 1])
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for index, (name, options) in enumerate(CASES.items()):
        build(options, random.Random(index))
        folder = out / name
        folder.mkdir(exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(folder / "asset.glb"), export_format="GLB", export_materials="EXPORT")
        cases[name] = {"mesh": f"{name}/asset.glb", "brief": BRIEF, "source": "synthetic", "labels": labels_for(options)}
        print("CASE", name, flush=True)
    (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


main()
