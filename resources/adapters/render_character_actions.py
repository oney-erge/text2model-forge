"""Frames of every action of a delivered character, for the delivery board.

    blender --background --factory-startup --python render_character_actions.py -- --input character.glb \
        --output-directory DIR [--frames 5] [--size 384] [--views-directory DIR2]

Sprites were the only pictures the delivery stage showed, and the slowest step of a make (46 seconds to 6 minutes). This
renders the delivered file itself: each action at evenly spaced times, from a three-quarter view framed on that action's
whole motion (a robot that walked forward and jumped left a frame fixed on its rest pose, 19 December), with the paint shown. Writes ``DIR/<action>_<k>.png`` and ``DIR/index.json`` ({"actions": {name: [files]}, "size"}).
The board is put together by the caller (Blender's Python has no PIL).

With ``--views-directory`` it also writes the delivered character standing (the first moment of its idle) from the front,
three-quarter, right side and back, and lists them under "views" in the index: the final review judges these. Until 19
December it judged the paint stage's pictures of the body, so a knight whose sword and shield were joined at delivery was
sent back to be redrawn "with the sword and shield"."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--views-directory", type=Path)
    parser.add_argument("--views-size", type=int, default=768)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output_directory = args.output_directory.resolve()      # Blender reads a relative render path from the drive's root
    args.output_directory.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    scene = bpy.context.scene
    armature = next((item for item in scene.objects if item.type == "ARMATURE"), None)
    meshes = [item for item in scene.objects if item.type == "MESH" and len(item.data.vertices) > 100]
    if not meshes or (armature is None and args.views_directory is None):
        raise RuntimeError("the file has no armature or no mesh to show")
    def textured(material) -> bool:
        return bool(material and material.use_nodes and any(node.type == "TEX_IMAGE" for node in material.node_tree.nodes))

    for mesh in meshes:                                     # the paint is a vertex colour, or the generator's own texture
        if any(textured(material) for material in mesh.data.materials):
            # Keep the file's materials (a joined prop keeps its vertex colour one). A metallic surface under these two
            # suns and a dark world renders near black, so the preview reads the colour as matte; the file is not changed.
            for material in filter(textured, mesh.data.materials):
                surface = material.node_tree.nodes.get("Principled BSDF")
                if surface is not None:
                    for link in list(surface.inputs["Metallic"].links):
                        material.node_tree.links.remove(link)
                    surface.inputs["Metallic"].default_value = 0.0
            continue
        if mesh.data.color_attributes:
            material = bpy.data.materials.new("delivered paint")
            material.use_nodes = True
            nodes, links = material.node_tree.nodes, material.node_tree.links
            colour = nodes.new("ShaderNodeVertexColor")
            colour.layer_name = mesh.data.color_attributes[0].name
            links.new(colour.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
            mesh.data.materials.clear()
            mesh.data.materials.append(material)
    toward = Vector((0.55, -1.0, 0.15)).normalized()

    def bounds_now() -> tuple[Vector, Vector]:
        """The deformed meshes' bounds at the current frame."""
        depsgraph = bpy.context.evaluated_depsgraph_get()
        low, high = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
        for mesh in meshes:
            evaluated = mesh.evaluated_get(depsgraph)
            data = evaluated.to_mesh()
            try:
                points = np.empty(len(data.vertices) * 3)
                data.vertices.foreach_get("co", points)
                points = points.reshape(-1, 3) @ np.array(evaluated.matrix_world)[:3, :3].T + np.array(evaluated.matrix_world)[:3, 3]
                low = Vector(np.minimum(np.array(low), points.min(axis=0)))
                high = Vector(np.maximum(np.array(high), points.max(axis=0)))
            finally:
                evaluated.to_mesh_clear()
        return low, high

    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = args.size
    world = bpy.data.worlds.new("delivery")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.09, 0.10, 0.12, 1.0)
    scene.world = world
    generator = any(textured(material) for mesh in meshes for material in mesh.data.materials)
    if generator:
        # Light a texture from all round, on the same dark backdrop. Under two suns alone a silver breastplate rendered
        # near black, and the judge reads its colour checks from these pictures (19 December). Camera rays see the dark
        # world; the light the surface gets comes from a white one.
        nodes, links = world.node_tree.nodes, world.node_tree.links
        backdrop = nodes["Background"]
        fill = nodes.new("ShaderNodeBackground")
        fill.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        fill.inputs[1].default_value = 0.8
        path = nodes.new("ShaderNodeLightPath")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        links.new(fill.outputs["Background"], mix.inputs[1])
        links.new(backdrop.outputs["Background"], mix.inputs[2])
        links.new(mix.outputs["Shader"], nodes["World Output"].inputs["Surface"])
    for rotation in ((0.9, 0.1, 0.5), (1.1, 0.0, -2.2)):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 1.5 if generator else 3.0
        sun.rotation_euler = rotation
        scene.collection.objects.link(sun)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera

    if armature is not None:
        armature.animation_data_create()
        for track in list(armature.animation_data.nla_tracks):
            armature.animation_data.nla_tracks.remove(track)
    index: dict[str, list[str]] = {}
    for action in sorted(bpy.data.actions, key=lambda item: item.name) if armature is not None else []:     # views only
        armature.animation_data.action = action
        start, end = action.frame_range
        moments = [start + (end - start) * k / max(args.frames - 1, 1) for k in range(args.frames)]
        low, high = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
        for moment in moments:                              # frame the whole action, then render it
            scene.frame_set(int(moment), subframe=moment - int(moment))
            frame_low, frame_high = bounds_now()
            low, high = Vector(map(min, low, frame_low)), Vector(map(max, high, frame_high))
        centre, reach = (low + high) / 2, max(high - low) * 2.1
        camera.location = centre + toward * reach
        camera.rotation_euler = (toward * -1).to_track_quat("-Z", "Y").to_euler()
        files = []
        for k, moment in enumerate(moments):
            scene.frame_set(int(moment), subframe=moment - int(moment))
            name = f"{action.name}_{k:02d}.png"
            scene.render.filepath = str(args.output_directory / name)
            bpy.ops.render.render(write_still=True)
            files.append(name)
        index[action.name] = files
    views: dict[str, str] = {}
    if args.views_directory is not None:
        folder = args.views_directory.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        standing = bpy.data.actions.get("idle") or (sorted(bpy.data.actions, key=lambda item: item.name) or [None])[0]
        if armature is not None and standing is not None:
            armature.animation_data.action = standing
            scene.frame_set(int(standing.frame_range[0]))
        low, high = bounds_now()
        centre, reach = (low + high) / 2, max(high - low) * 1.75
        scene.render.resolution_x = scene.render.resolution_y = args.views_size
        # The character faces -Y, so the front camera stands at -Y; "right" is the side the static judge views call right.
        for name, direction in (("front", (0.0, -1.0, 0.08)), ("quarter", (0.55, -1.0, 0.15)), ("right", (1.0, 0.0, 0.08)),
                                ("back", (0.0, 1.0, 0.08))):
            look = Vector(direction).normalized()
            camera.location = centre + look * reach
            camera.rotation_euler = (look * -1).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(folder / f"{name}.png")
            bpy.ops.render.render(write_still=True)
            views[name] = str(folder / f"{name}.png")
    (args.output_directory / "index.json").write_text(
        json.dumps({"actions": index, "size": args.size, "views": views}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
