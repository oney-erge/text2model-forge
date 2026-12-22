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


def show(seconds):
    scene = bpy.context.scene
    frame = seconds * scene.render.fps
    scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))


def tip(name):
    """What a hand holds and its far end in its own frame. The grip is the origin, so that is the point farthest from it."""
    thing = bpy.data.objects.get(name)
    if thing is None or thing.type != "MESH":
        return None
    return thing, max((v.co for v in thing.data.vertices), key=lambda co: co.length).copy()


class Trail:
    """The streak a blade leaves in the air: the strip its outer half swept over during the last moments."""

    STEPS = 16

    def __init__(self, look):
        self.look = look
        self.blades = [held for name in look["parts"] if (held := tip(name))]
        self.paint = bpy.data.materials.new("Trail")
        self.paint.use_nodes = True
        self.paint.surface_render_method = "BLENDED"
        self.paint.use_backface_culling = False
        nodes, links = self.paint.node_tree.nodes, self.paint.node_tree.links
        nodes.clear()
        clear, light, mix, shade, out = (nodes.new(f"ShaderNode{kind}") for kind in ("BsdfTransparent", "Emission", "MixShader", "Attribute", "OutputMaterial"))
        light.inputs[0].default_value = (*look["color"], 1.0)
        shade.attribute_name = "shade"
        links.new(shade.outputs["Fac"], mix.inputs[0])
        links.new(clear.outputs[0], mix.inputs[1])
        links.new(light.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs[0])

    def follow(self, sheets, ground):
        """Where every blade goes in every attack. The figure is hidden meanwhile, because only its bones matter here."""
        self.paths = {}
        for sheet in sheets:
            if sheet.get("swing"):
                ground.location = (0.0, sheet["start_z"], 0.0)
                self.paths[sheet["name"]] = self.path(sheet)
        # Fast means fast for this figure. A sword drawn back behind a shield is slow beside its own cut.
        top = max((v for found in self.paths.values() for *_, pace in found for v in pace), default=0.0)
        self.top = max(top, 1e-6)

    def path(self, sheet):
        start, end = sheet["swing"]
        step = self.look["seconds"] / self.STEPS
        count = math.ceil((end - start) / step) + 1
        skins = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
        for thing in skins:
            thing.hide_viewport = True
        seen = [[] for _ in self.blades]
        for i in range(count):
            show(min(end, start + i * step))
            for path, (thing, end_point) in zip(seen, self.blades):
                path.append((thing.matrix_world @ (0.45 * end_point), thing.matrix_world @ end_point))
        for thing in skins:
            thing.hide_viewport = False
        return [(start, step, path, [0.0] + [(b[1] - a[1]).length for a, b in zip(path, path[1:])]) for path in seen]

    def strip(self, sheet, time):
        """The strips that hang in the air at this moment, or nothing while the blades are slow."""
        points, faces, shades = [], [], []
        for start, step, path, pace in self.paths.get(sheet["name"], []):
            last = min(len(path) - 1, round((time - start) / step))
            rows = [i for i in range(last - self.STEPS, last + 1) if i >= 0]
            if len(rows) < 2:
                continue
            base = len(points)
            for i in rows:
                fresh = 1 - (last - i) / self.STEPS
                points.extend(path[i])
                shades.extend((0.0, self.look["strength"] * fresh * (pace[i] / self.top) ** 2))
            faces.extend((base + 2 * k, base + 2 * k + 1, base + 2 * k + 3, base + 2 * k + 2) for k in range(len(rows) - 1))
        if max(shades, default=0.0) < 0.02:
            return None
        mesh = bpy.data.meshes.new("Trail")
        mesh.from_pydata(points, [], faces)
        mesh.attributes.new("shade", "FLOAT", "POINT").data.foreach_set("value", shades)
        mesh.materials.append(self.paint)
        thing = bpy.data.objects.new("Trail", mesh)
        bpy.context.scene.collection.objects.link(thing)
        return thing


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
    hips, bow, weapon = where("body"), where("bow"), tip("weapon")
    launch, tips = {}, {}
    trail = Trail(job["trail"]) if job.get("trail") else None
    solid = [o for o in bpy.data.objects if o.type == "MESH"]

    def seen(point):
        """Metres right of and above the feet as the camera sees them."""
        at = orbit.matrix_world.inverted() @ point
        return [round(at.x, 4), round(at.y * math.sin(tilt) + at.z * math.cos(tilt), 4)]

    def shoot(sheet, index, ending=""):
        for turn, yaw in job["turns"].items():
            orbit.rotation_euler = (0.0, 0.0, -math.radians(yaw))
            scene.render.filepath = str(folder / "frames" / sheet["name"] / turn / f"{index:03}{ending}.png")
            bpy.ops.render.render(write_still=True)
            yield turn

    if trail:
        trail.follow(job["sheets"], ground)
    for sheet in job["sheets"]:
        for index, time in enumerate(sheet["times"]):
            ground.location = (0.0, 0.0, 0.0)
            show(time)
            # Forward is -Y after import. An action on the spot keeps its own lunge and stagger.
            ground.location = (0.0, -hips().y if sheet["travel"] else sheet["start_z"], 0.0)
            for turn in shoot(sheet, index):
                if index == sheet["contact"]:
                    # Where the arrow leaves, or the far end of the weapon when its blow lands or its spell goes out.
                    if bow and sheet["action"] == "shoot":
                        launch.setdefault(sheet["name"], {})[turn] = seen(bow())
                    elif weapon and sheet["action"] == "swing":
                        tips.setdefault(sheet["name"], {})[turn] = seen(weapon[0].matrix_world @ weapon[1])
            if trail and (strip := trail.strip(sheet, time)):
                # Pictures of their own, so the figure keeps its outline and still covers what is behind it.
                for thing in solid:
                    thing.is_holdout = True
                for _ in shoot(sheet, index, "_trail"):
                    pass
                for thing in solid:
                    thing.is_holdout = False
                bpy.data.objects.remove(strip, do_unlink=True)
    (folder / "rendered.json").write_text(json.dumps({"blender": bpy.app.version_string, "launch_m": launch, "tip_m": tips}), encoding="utf-8")


main(Path(sys.argv[sys.argv.index("--") + 1]))
