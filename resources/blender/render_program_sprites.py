"""Render the frames that `program sprites` asked for. Runs inside Blender with one argument, the folder that holds
model.glb and job.json. See src/text2model_forge/asset_language/spriting.py."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

# Direction towards the light, strength and color: a warm key from the upper left, a cool fill and a warm rim from behind.
LIGHTS = (
    ((-0.55, -0.62, 0.9), 2.75, (1.0, 0.95, 0.86)),
    ((0.9, -0.5, 0.45), 1.1, (0.7, 0.8, 1.0)),
    ((0.35, 0.95, 0.75), 1.9, (1.0, 0.86, 0.66)),
)


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    # The importer adds a display shape for bones, which would otherwise be rendered.
    for thing in [o for o in bpy.data.objects if o.name.startswith("Icosphere")]:
        bpy.data.objects.remove(thing, do_unlink=True)
    table, ground = (bpy.data.objects.new(name, None) for name in ("Turntable", "Ground"))
    for thing in (table, ground):
        bpy.context.scene.collection.objects.link(thing)
    # The ground slides back under a walking figure, so the figure stays over the pivot.
    ground.parent = table
    for thing in bpy.data.objects:
        if thing.parent is None and thing is not table:
            thing.parent = ground
    return table, ground


def where(name):
    """A function that gives a joint's place in the world. Joints are bones in a skinned figure and objects in a rigid one."""
    if name in bpy.data.objects:
        thing = bpy.data.objects[name]
        return lambda: thing.matrix_world.translation.copy()
    for rig in bpy.data.objects:
        if rig.type == "ARMATURE" and name in rig.pose.bones:
            return lambda: (rig.matrix_world @ rig.pose.bones[name].matrix).translation
    return None


def stage(job):
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = job["samples"]
    render = scene.render
    render.resolution_x, render.resolution_y = job["size"]
    render.resolution_percentage = 100
    render.film_transparent = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.compression = 15
    # The painted colors come out as they are. The default filmic curve greys them.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    world = bpy.data.worlds.new("Sprites")
    world.use_nodes = True
    sky = world.node_tree.nodes["Background"]
    sky.inputs[0].default_value = (0.86, 0.91, 1.0, 1.0)
    sky.inputs[1].default_value = 0.56
    scene.world = world
    for direction, energy, color in LIGHTS:
        data = bpy.data.lights.new("Sun", "SUN")
        data.energy, data.color, data.angle = energy, color, math.radians(6)
        light = bpy.data.objects.new("Sun", data)
        scene.collection.objects.link(light)
        light.rotation_euler = (-Vector(direction)).to_track_quat("-Z", "Y").to_euler()
    tilt = math.radians(job["elevation"])
    data = bpy.data.cameras.new("Sprites")
    data.type = "ORTHO"
    data.ortho_scale = max(job["size"]) / job["pixels"]
    data.clip_end = 400.0
    camera = bpy.data.objects.new("Sprites", data)
    scene.collection.objects.link(camera)
    back = Vector((0.0, -math.cos(tilt), math.sin(tilt)))
    camera.location = Vector((0.0, 0.0, job["up"])) + back * 100.0
    camera.rotation_euler = (-back).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    return scene, tilt


def main(folder):
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    table, ground = load(folder / "model.glb")
    scene, tilt = stage(job)
    hips, bow, launch = where("body"), where("bow"), {}
    for sheet in job["sheets"]:
        for turn, yaw in job["turns"].items():
            table.rotation_euler = (0.0, 0.0, math.radians(yaw))
            for index, time in enumerate(sheet["times"]):
                frame = time * scene.render.fps
                ground.location = (0.0, 0.0, 0.0)
                scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
                bpy.context.view_layer.update()
                # Forward is -Y after import. An action on the spot keeps its own lunge and stagger.
                gone = -(table.matrix_world.inverted() @ hips()).y if sheet["travel"] else sheet["start_z"]
                ground.location = (0.0, gone, 0.0)
                scene.render.filepath = str(folder / "frames" / sheet["name"] / turn / f"{index:03}.png")
                bpy.ops.render.render(write_still=True)
                if bow and sheet["action"] == "shoot" and index == sheet["contact"]:
                    # Where the arrow leaves, in metres right of and above the feet as the camera sees them.
                    at = bow()
                    launch.setdefault(sheet["name"], {})[turn] = [round(at.x, 4), round(at.y * math.sin(tilt) + at.z * math.cos(tilt), 4)]
    (folder / "rendered.json").write_text(json.dumps({"blender": bpy.app.version_string, "launch_m": launch}), encoding="utf-8")


main(Path(sys.argv[sys.argv.index("--") + 1]))
