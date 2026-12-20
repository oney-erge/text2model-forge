"""Independent CPU Blender import, attachment checks and stills of the actual exported meshes."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def point(obj, where):
    obj.rotation_euler = (
        (Vector(where) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def stills(source, output, size, samples, frames):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(source.resolve()))
    rig = next(o for o in scene.objects if o.type == "ARMATURE")
    weapon = next(o for o in scene.objects if o.type == "MESH" and o.name == "weapon")
    if weapon.parent != rig or weapon.parent_bone != "hand_right" or weapon.modifiers:
        raise ValueError(
            "Equipment did not import as an unskinned object on hand_right"
        )
    records = []
    end = int(max(action.frame_range[1] for action in bpy.data.actions))
    for frame in range(end + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        center = weapon.matrix_world.translation
        hand = rig.matrix_world @ rig.pose.bones["hand_right"].head
        records.append(
            {
                "frame": frame,
                "grip_gap": (center - hand).length,
                "scale": list(weapon.matrix_world.to_scale()),
                "position": list(center),
            }
        )
    result = {
        "version": bpy.app.version_string,
        "parent": weapon.parent_bone,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "maximum_gap": max(r["grip_gap"] for r in records),
        "samples": records,
    }
    (output / f"{source.stem}-attachment.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.render.resolution_x = size
    scene.render.resolution_y = int(size * 1.12)
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.41, 0.49, 0.62, 1)
    bg.inputs["Strength"].default_value = 0.92
    for location, watts, color in [
        ((-1.3, -1.45, 2.35), 155, (1, 0.81, 0.67)),
        ((1.25, -1.6, 1.55), 75, (0.73, 0.85, 1)),
        ((0.7, 1.3, 1.8), 145, (1, 0.81, 0.55)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.object
        light.data.energy, light.data.size, light.data.color = watts, 1.45, color
        point(light, (0, 0, 0))
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -0.501))
    surface = bpy.data.materials.new("floor")
    surface.diffuse_color = (0.052, 0.083, 0.14, 1)
    bpy.context.object.data.materials.append(surface)
    bpy.ops.object.camera_add()
    camera = scene.camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.245
    scene.render.use_persistent_data = True
    for frame, angle in frames:
        scene.frame_set(frame)
        yaw = math.radians(angle)
        camera.location = (2.4 * math.sin(yaw), -2.4 * math.cos(yaw), 0.235)
        point(camera, (0, 0, 0))
        scene.render.filepath = str(
            (output / f"{source.stem}-{frame:02d}-{angle}.png").resolve()
        )
        bpy.ops.render.render(write_still=True)


parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
parser.add_argument("labels", nargs="+")
parser.add_argument("--size", type=int, default=400)
parser.add_argument("--samples", type=int, default=3)
parser.add_argument("--poses", default="0,0;9,-24;20,37")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
output = args.folder / "stills"
output.mkdir(exist_ok=True)
for label in args.labels:
    stills(
        args.folder / f"{label}.glb",
        output,
        args.size,
        args.samples,
        [tuple(map(int, pair.split(","))) for pair in args.poses.split(";")],
    )
