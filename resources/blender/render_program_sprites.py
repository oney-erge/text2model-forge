"""Render the frames that `program sprites` asked for. Runs inside Blender with one argument, the folder that holds
model.glb and job.json. See src/text2model_forge/asset_language/spriting.py."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    # The importer adds a display shape for bones, which would otherwise be rendered.
    for thing in [o for o in bpy.data.objects if o.name.startswith("Icosphere")]:
        bpy.data.objects.remove(thing, do_unlink=True)
    # The ground slides back under a walking figure, so the figure stays over the pivot.
    figure = [thing for thing in bpy.data.objects if thing.parent is None]
    ground = bpy.data.objects.new("Ground", None)
    bpy.context.scene.collection.objects.link(ground)
    for thing in figure:
        thing.parent = ground
    return ground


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
    # Without this every picture evaluates and uploads the whole figure again, also when only the view has changed.
    render.use_persistent_data = True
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
    sky.inputs[0].default_value = (*job["light"]["sky"]["color"], 1.0)
    sky.inputs[1].default_value = job["light"]["sky"]["strength"]
    scene.world = world
    # The camera and the lamps go around the figure together, so every direction is lit from the same side of the screen.
    # A turning figure would look the same, but its skin would have to be bent again for every direction.
    orbit = bpy.data.objects.new("Orbit", None)
    scene.collection.objects.link(orbit)
    for lamp in job["light"]["suns"]:
        data = bpy.data.lights.new("Sun", "SUN")
        data.energy, data.color, data.angle = lamp["strength"], lamp["color"], math.radians(6)
        light = bpy.data.objects.new("Sun", data)
        scene.collection.objects.link(light)
        light.rotation_euler = (-Vector(lamp["towards"])).to_track_quat("-Z", "Y").to_euler()
        light.parent = orbit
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
    camera.parent = orbit
    scene.camera = camera
    return scene, orbit, tilt


def main(folder):
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    ground = load(folder / "model.glb")
    scene, orbit, tilt = stage(job)
    hips, bow, launch = where("body"), where("bow"), {}
    for sheet in job["sheets"]:
        for index, time in enumerate(sheet["times"]):
            frame = time * scene.render.fps
            ground.location = (0.0, 0.0, 0.0)
            scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
            # Forward is -Y after import. An action on the spot keeps its own lunge and stagger.
            ground.location = (0.0, -hips().y if sheet["travel"] else sheet["start_z"], 0.0)
            for turn, yaw in job["turns"].items():
                orbit.rotation_euler = (0.0, 0.0, -math.radians(yaw))
                scene.render.filepath = str(folder / "frames" / sheet["name"] / turn / f"{index:03}.png")
                bpy.ops.render.render(write_still=True)
                if bow and sheet["action"] == "shoot" and index == sheet["contact"]:
                    # Where the arrow leaves, in metres right of and above the feet as the camera sees them.
                    at = orbit.matrix_world.inverted() @ bow()
                    launch.setdefault(sheet["name"], {})[turn] = [round(at.x, 4), round(at.y * math.sin(tilt) + at.z * math.cos(tilt), 4)]
    (folder / "rendered.json").write_text(json.dumps({"blender": bpy.app.version_string, "launch_m": launch}), encoding="utf-8")


main(Path(sys.argv[sys.argv.index("--") + 1]))
