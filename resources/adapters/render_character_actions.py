"""Frames of every action of a delivered character, for the delivery board.

    blender --background --factory-startup --python render_character_actions.py -- --input character.glb \
        --output-directory DIR [--frames 5] [--size 384]

Sprites were the only pictures the delivery stage showed, and the slowest step of a make (46 seconds to 6 minutes). This
renders the delivered file itself: each action at evenly spaced times, from one three-quarter view wide enough for the whole
motion, with the paint shown. Writes ``DIR/<action>_<k>.png`` and ``DIR/index.json`` ({"actions": {name: [files]}, "size"}).
The board is put together by the caller (Blender's Python has no PIL)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output_directory.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    scene = bpy.context.scene
    armature = next((item for item in scene.objects if item.type == "ARMATURE"), None)
    meshes = [item for item in scene.objects if item.type == "MESH" and len(item.data.vertices) > 100]
    if armature is None or not meshes:
        raise RuntimeError("the file has no armature or no mesh to show")
    for mesh in meshes:                                     # the paint is a vertex colour: show it
        if mesh.data.color_attributes:
            material = bpy.data.materials.new("delivered paint")
            material.use_nodes = True
            nodes, links = material.node_tree.nodes, material.node_tree.links
            colour = nodes.new("ShaderNodeVertexColor")
            colour.layer_name = mesh.data.color_attributes[0].name
            links.new(colour.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
            mesh.data.materials.clear()
            mesh.data.materials.append(material)
    corners = [mesh.matrix_world @ Vector(corner) for mesh in meshes for corner in mesh.bound_box]
    low = Vector([min(point[i] for point in corners) for i in range(3)])
    high = Vector([max(point[i] for point in corners) for i in range(3)])
    centre, reach = (low + high) / 2, max(high - low) * 2.1

    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = args.size
    world = bpy.data.worlds.new("delivery")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.09, 0.10, 0.12, 1.0)
    scene.world = world
    for rotation in ((0.9, 0.1, 0.5), (1.1, 0.0, -2.2)):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = rotation
        scene.collection.objects.link(sun)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    toward = Vector((0.55, -1.0, 0.15)).normalized()
    camera.location = centre + toward * reach
    camera.rotation_euler = (toward * -1).to_track_quat("-Z", "Y").to_euler()

    armature.animation_data_create()
    for track in list(armature.animation_data.nla_tracks):
        armature.animation_data.nla_tracks.remove(track)
    index: dict[str, list[str]] = {}
    for action in sorted(bpy.data.actions, key=lambda item: item.name):
        armature.animation_data.action = action
        start, end = action.frame_range
        files = []
        for k in range(args.frames):
            moment = start + (end - start) * k / max(args.frames - 1, 1)
            scene.frame_set(int(moment), subframe=moment - int(moment))
            name = f"{action.name}_{k:02d}.png"
            scene.render.filepath = str(args.output_directory / name)
            bpy.ops.render.render(write_still=True)
            files.append(name)
        index[action.name] = files
    (args.output_directory / "index.json").write_text(json.dumps({"actions": index, "size": args.size}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
