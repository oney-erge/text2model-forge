"""Render the frames that `program sprites` asked for. Runs inside Blender with one argument, the folder that holds
model.glb and job.json. See src/text2model_forge/asset_language/spriting.py.

Most of the time of a small picture is a fixed cost, whatever it shows. So the figure is copied, once for each
direction, and one large picture shows them all."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def load(path):
    """The figure in a collection that only its copies show, under an empty that can slide."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    # The importer adds a display shape for bones, which would otherwise be rendered.
    for thing in [o for o in bpy.data.objects if o.name.startswith("Icosphere")]:
        bpy.data.objects.remove(thing, do_unlink=True)
    figure = bpy.data.collections.new("Figure")
    ground = bpy.data.objects.new("Ground", None)
    for thing in list(bpy.data.objects):
        for home in thing.users_collection:
            home.objects.unlink(thing)
        figure.objects.link(thing)
        # The ground slides back under a walking figure, so the figure stays over the pivot.
        if thing.parent is None and thing is not ground:
            thing.parent = ground
    return figure, ground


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

    def __init__(self, look, figure):
        self.look, self.figure = look, figure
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
        self.figure.objects.link(thing)
        return thing


def apart(places, rays, reach):
    """How far behind the nearest copy each one stands, so that no lamp throws the shadow of one on another.

    `places` are right and up, `rays` point at the lamps as the camera sees them, and `reach` is as wide as the figure.
    The camera has no perspective, so none of this shows. The copies stay as close as they can, because the steps along
    a shadow ray get coarse in a deep scene.
    """
    spots, tries = [], [side * k * reach / 2 for k in range(2 * len(places) + 1) for side in (1, -1)]
    for place in places:
        def clear(depth):
            """The smallest distance between one of the copies and the line from the other one to a lamp."""
            gaps = [reach]
            for spot in spots:
                step = [a - b for a, b in zip((*place, depth), spot)]  # noqa: B023
                for ray in rays:
                    gaps.append(math.sqrt(max(0.0, sum(s * s for s in step) - sum(s * r for s, r in zip(step, ray)) ** 2)))
            return min(gaps)

        spots.append((*place, max(tries, key=clear)))
    nearest = max(spot[2] for spot in spots)
    return [nearest - spot[2] for spot in spots]


class Stage:
    """The camera, the lamps and a copy of the figure for every cell of the picture."""

    def __init__(self, job, figure):
        self.figure, self.turns, (self.columns, self.rows) = figure, job["turns"], job["grid"]
        self.size, self.pixels = job["size"], job["pixels"]
        self.scene = scene = bpy.context.scene
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = job["samples"]
            scene.eevee.shadow_step_count = job["shadow_steps"]
        render = scene.render
        # Without this every picture uploads the whole figure again, also the parts that have not moved.
        render.use_persistent_data = True
        render.resolution_percentage = 100
        render.film_transparent = True
        # These pictures are read once and deleted, so packing them tightly would only cost time.
        render.image_settings.file_format = "TIFF"
        render.image_settings.color_mode = "RGBA"
        render.image_settings.color_depth = "8"
        render.image_settings.tiff_codec = "PACKBITS"
        # The painted colors come out as they are. The default filmic curve greys them.
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        world = bpy.data.worlds.new("Sprites")
        world.use_nodes = True
        sky = world.node_tree.nodes["Background"]
        sky.inputs[0].default_value = (*job["light"]["sky"]["color"], 1.0)
        sky.inputs[1].default_value = job["light"]["sky"]["strength"]
        scene.world = world
        for lamp in job["light"]["suns"]:
            data = bpy.data.lights.new("Sun", "SUN")
            data.energy, data.color, data.angle = lamp["strength"], lamp["color"], math.radians(6)
            light = bpy.data.objects.new("Sun", data)
            scene.collection.objects.link(light)
            light.rotation_euler = (-Vector(lamp["towards"])).to_track_quat("-Z", "Y").to_euler()
        tilt = math.radians(job["elevation"])
        # The camera's own axes. The last one points back at it.
        self.right, self.above = Vector((1.0, 0.0, 0.0)), Vector((0.0, math.sin(tilt), math.cos(tilt)))
        self.back = Vector((0.0, -math.cos(tilt), math.sin(tilt)))
        self.eye = job["up"] * math.cos(tilt)
        # What turns a place into metres right and up as the camera sees it, for every direction.
        yaws = [math.radians(yaw) for yaw in self.turns.values()]
        self.view = np.array([
            [(math.cos(yaw), math.sin(yaw) * math.sin(tilt)) for yaw in yaws],
            [(-math.sin(yaw), math.cos(yaw) * math.sin(tilt)) for yaw in yaws],
            [(0.0, math.cos(tilt)) for _ in yaws],
        ])
        lamps = [Vector(lamp["towards"]).normalized() for lamp in job["light"]["suns"]]
        self.rays = [[lamp.dot(axis) for axis in (self.right, self.above, self.back)] for lamp in lamps]
        data = bpy.data.cameras.new("Sprites")
        data.type = "ORTHO"
        camera = bpy.data.objects.new("Sprites", data)
        scene.collection.objects.link(camera)
        camera.location = Vector((0.0, 0.0, job["up"])) + self.back * 100.0
        camera.rotation_euler = (-self.back).to_track_quat("-Z", "Y").to_euler()
        scene.camera = camera
        self.copies = []
        for _ in range(self.columns * self.rows):
            copy = bpy.data.objects.new("Copy", None)
            copy.instance_type, copy.instance_collection = "COLLECTION", figure
            scene.collection.objects.link(copy)
            self.copies.append(copy)

    def seen(self, points):
        """Metres right of and above the feet as the camera sees them, for every direction the figure turns to."""
        return np.tensordot(points, self.view, 1)

    def points(self):
        """Every corner of the figure as it stands now."""
        graph, points = bpy.context.evaluated_depsgraph_get(), []
        for thing in self.figure.objects:
            if thing.type == "MESH":
                shape = thing.evaluated_get(graph)
                found = np.empty(3 * len(shape.data.vertices), np.float32)
                shape.data.vertices.foreach_get("co", found)
                place = np.array(shape.matrix_world)
                points.append(found.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3])
        return np.concatenate(points)

    def groups(self):
        """Which directions share a picture, and the cell of each. A figure that leaves its cell would show in the next
        one, so it gets a picture of its own."""
        many = self.columns * self.rows
        if many == 1:
            return [{turn: (0, 0, 0.0)} for turn in self.turns]
        width, height = (side / self.pixels for side in self.size)
        points, inside = self.points(), list(self.turns)
        # The ball around the figure, on the axis it turns about. Mostly that already fits.
        middle = float(points[:, 2].min() + points[:, 2].max()) / 2
        radius = float(np.linalg.norm(points - np.float32((0.0, 0.0, middle)), axis=1).max())
        if 2 * radius >= width or 2 * (radius + abs(middle * self.view[2, 0, 1] - self.eye)) >= height:
            furthest = np.abs(self.seen(points) - (0.0, self.eye)).max(axis=0)
            inside = [turn for turn, (right, up) in zip(self.turns, furthest) if 2 * right < width and 2 * up < height]
        # Rounded up, so the copies keep their places from one moment to the next.
        reach = math.ceil(4 * radius) / 2
        cells = [(i % self.columns, i // self.columns) for i in range(many)]
        depths = apart([(column * width, -row * height) for column, row in cells], self.rays, reach)
        cells = [(*cell, depth) for cell, depth in zip(cells, depths)]
        together = [dict(zip(inside[i:i + many], cells)) for i in range(0, len(inside), many)]
        return together + [{turn: (0, 0, 0.0)} for turn in self.turns if turn not in inside]

    def shoot(self, path):
        """Show this moment from every direction. Returns the picture and the corner where each direction is."""
        width, height = self.size
        found = {}
        for number, group in enumerate(self.groups()):
            columns, rows = (self.columns, self.rows) if len(group) > 1 else (1, 1)
            file = path.with_name(f"{path.name}_{number}.tif")
            for copy in self.copies[len(group):]:
                copy.hide_render = True
            for copy, (turn, (column, row, depth)) in zip(self.copies, group.items()):
                copy.hide_render = False
                copy.location = (
                    self.right * ((column - (columns - 1) / 2) * width / self.pixels)
                    + self.above * (((rows - 1) / 2 - row) * height / self.pixels) - self.back * depth
                )
                copy.rotation_euler = (0.0, 0.0, math.radians(self.turns[turn]))
                found[turn] = [file.name, column * width, row * height]
            render = self.scene.render
            render.resolution_x, render.resolution_y = columns * width, rows * height
            view = self.scene.camera.data
            view.ortho_scale = max(columns * width, rows * height) / self.pixels
            view.clip_end = 400.0 + max(depth for *_, depth in group.values())
            render.filepath = str(file)
            bpy.ops.render.render(write_still=True)
        return found


def main(folder):
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    figure, ground = load(folder / "model.glb")
    stage = Stage(job, figure)
    hips, bow, weapon = where("body"), where("bow"), tip("weapon")
    frames, launch, tips = {}, {}, {}
    trail = Trail(job["trail"], figure) if job.get("trail") else None
    solid = [o for o in figure.objects if o.type == "MESH"]

    def marked(point):
        return {turn: [round(v, 4) for v in place] for turn, place in zip(job["turns"], stage.seen(point).tolist())}

    if trail:
        trail.follow(job["sheets"], ground)
    for sheet in job["sheets"]:
        moments = frames.setdefault(sheet["name"], [])
        for index, time in enumerate(sheet["times"]):
            path = folder / "frames" / f"{sheet['name']}_{index:03}"
            ground.location = (0.0, 0.0, 0.0)
            show(time)
            # Forward is -Y after import. An action on the spot keeps its own lunge and stagger.
            ground.location = (0.0, -hips().y if sheet["travel"] else sheet["start_z"], 0.0)
            pictures = [stage.shoot(path)]
            if index == sheet["contact"]:
                # Where the arrow leaves, or the far end of the weapon when its blow lands or its spell goes out.
                if bow and sheet["action"] == "shoot":
                    launch[sheet["name"]] = marked(bow())
                elif weapon and sheet["action"] == "swing":
                    tips[sheet["name"]] = marked(weapon[0].matrix_world @ weapon[1])
            if trail and (strip := trail.strip(sheet, time)):
                # Pictures of their own, so the figure keeps its outline and still covers what is behind it.
                for thing in solid:
                    thing.is_holdout = True
                pictures.append(stage.shoot(path.with_name(path.name + "_trail")))
                for thing in solid:
                    thing.is_holdout = False
                bpy.data.objects.remove(strip, do_unlink=True)
            moments.append(pictures)
    (folder / "rendered.json").write_text(
        json.dumps({"blender": bpy.app.version_string, "frames": frames, "launch_m": launch, "tip_m": tips}), encoding="utf-8")


main(Path(sys.argv[sys.argv.index("--") + 1]))
