"""Join props made on their own to a delivered character, each moving with one bone.

    blender --background --factory-startup --python attach_props.py -- --input character.glb --props props.json --output out.glb

``props.json`` is a list of {"npz": path, "bone": name, "mode": "hand" | "forearm"}; each npz is a prop placed for its socket
(``articulation.props.placement``: grip at the origin, the prop along +Y, sized for this character, with its paint). A weapon's
grip goes to the middle of its hand bone, the weapon pointing forward and a little up as the rig's own grip socket does
(``retarget_humanoid_motion._bind_socket_grip``); a shield's back goes to the middle of its forearm, its face outward and its
long side along the forearm. Each prop is joined into the body mesh with every vertex wholly on its bone, so it cannot bend
and any game engine plays it (a constraint does not survive a glTF file). The character faces -Y, Blender's frame."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

STANDOFF = 0.035      # of the body's height: a shield sits this far out from the forearm's axis


def _socket_frame(across, forward):
    """Local +X lies across the grip, +Y follows the blade or shield normal."""
    up = np.cross(across, forward)
    norm = np.linalg.norm(up)
    if norm < 1e-8:
        raise ValueError("Degenerate prop socket frame")
    up /= norm
    across = np.cross(forward, up)
    frame = np.column_stack((across, forward, up))
    if not math.isclose(np.linalg.det(frame), 1.0, abs_tol=1e-5):
        raise ValueError("Degenerate or reflected prop socket frame")
    return frame


def main() -> int:
    import bpy
    from mathutils import Vector

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--props", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    items = json.loads(args.props.read_text(encoding="utf-8"))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    scene = bpy.context.scene
    armature = next(item for item in scene.objects if item.type == "ARMATURE")
    body = max((item for item in scene.objects if item.type == "MESH"), key=lambda item: len(item.data.vertices))
    corners = [body.matrix_world @ Vector(corner) for corner in body.bound_box]
    height = max(point.z for point in corners) - min(point.z for point in corners)
    centre_x = sum(point.x for point in corners) / len(corners)
    textured_body = any(node.type == "TEX_IMAGE" for material in body.data.materials if material and material.use_nodes
                        for node in material.node_tree.nodes)
    if textured_body and not body.data.color_attributes:
        # The joined mesh shares one colour layer: white on the body so nothing that multiplies by it darkens the texture.
        layer = body.data.color_attributes.new(name="Color", type="BYTE_COLOR", domain="CORNER")
        layer.data.foreach_set("color", [1.0] * (len(layer.data) * 4))
    report = []
    for item in items:
        data = np.load(item["npz"])
        bone = armature.data.bones[item["bone"]]
        head = armature.matrix_world @ bone.head_local
        tail = armature.matrix_world @ bone.tail_local
        middle = (head + tail) / 2
        if item["mode"] == "hand":
            forward = Vector((0.0, -math.cos(math.radians(20.0)), math.sin(math.radians(20.0))))
            across = Vector((1.0, 0.0, 0.0))
            origin = middle
        else:
            outward = Vector((1.0 if middle.x >= centre_x else -1.0, 0.0, 0.0))
            along = (tail - head).normalized()
            across = (along - outward * along.dot(outward)).normalized()
            forward = outward
            origin = middle + outward * (STANDOFF * height)
        frame = _socket_frame(np.array(across), np.array(forward))
        local = data["vertices"].astype(np.float64)
        world = local @ frame.T + np.array(origin)
        mesh = bpy.data.meshes.new(f"prop_{item['bone']}")
        mesh.from_pydata(world.tolist(), [], data["faces"].astype(int).tolist())
        mesh.update()
        _paint(mesh, body.data, data["colours"])
        prop = bpy.data.objects.new(f"prop_{item['bone']}", mesh)
        scene.collection.objects.link(prop)
        if textured_body:
            # The body keeps its texture; the prop keeps its vertex colour. Its mesh has no UVs of the body's image.
            prop.data.materials.append(_vertex_colour_material(prop.data.color_attributes[0].name))
        else:
            for material in body.data.materials:
                prop.data.materials.append(material)
        prop.vertex_groups.new(name=item["bone"]).add(list(range(len(local))), 1.0, "REPLACE")
        bpy.ops.object.select_all(action="DESELECT")
        prop.select_set(True)
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.join()
        report.append({"bone": item["bone"], "mode": item["mode"], "vertices": len(local)})
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(args.output), export_format="GLB", export_materials="EXPORT", export_skins=True,
                              export_animations=True, export_animation_mode="ACTIONS", export_anim_single_armature=True,
                              export_reset_pose_bones=True, export_anim_slide_to_zero=True, export_rest_position_armature=True)
    print("ATTACHED " + json.dumps(report))
    return 0


def _vertex_colour_material(layer: str):
    import bpy

    material = bpy.data.materials.new("prop paint")
    material.use_nodes = True
    colour = material.node_tree.nodes.new("ShaderNodeVertexColor")
    colour.layer_name = layer
    material.node_tree.links.new(colour.outputs["Color"], material.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return material


def _paint(mesh, body, colours) -> None:
    """The prop's paint in every colour layer the body has, stored as that layer is (per corner or per vertex, bytes or
    floats). Blender joins layers by name, and a layer stored differently on the two meshes comes out white on the body:
    the first knight made with props apart was delivered white (19 December)."""
    rgba = np.concatenate([np.asarray(colours, dtype=np.float32), np.ones((len(colours), 1), dtype=np.float32)], axis=1)
    corner = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner)
    for layer in body.color_attributes:
        made = mesh.color_attributes.new(name=layer.name, type=layer.data_type, domain=layer.domain)
        made.data.foreach_set("color", (rgba[corner] if layer.domain == "CORNER" else rgba).ravel())


if __name__ == "__main__":
    raise SystemExit(main())
