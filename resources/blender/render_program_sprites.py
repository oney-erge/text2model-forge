"""Render the frames that `program sprites` asked for. Runs inside Blender with one argument, the folder that holds
model.glb and job.json. See src/text2model_forge/asset_language/spriting.py.

Most of the time of a small picture is a fixed cost, whatever it shows. So the figure is copied, once for each
direction, and one large picture shows them all."""

import json
import math
import sys
import time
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


def corners(things):
    """Every corner of these things as they stand now, in the world, one array for each."""
    graph, found = bpy.context.evaluated_depsgraph_get(), []
    for thing in things:
        shape = thing.evaluated_get(graph)
        own = np.empty(3 * len(shape.data.vertices), np.float32)
        shape.data.vertices.foreach_get("co", own)
        place = np.array(shape.matrix_world)
        found.append(own.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3])
    return found


def spread(times, spans, clock, far):
    """Move the frames of a sheet to where the figure has moved equally far from each one to the next.

    `times` are the frames at an even pace. `spans` are the stretches whose two ends stay where they are, such as the
    wind-up of a blow from its first frame to the one on which it lands. `far` is how far the figure has moved in all
    at each moment of `clock`. Returns the new times, and for each frame the seconds in which the figure is nearer to
    it than to the frames beside it. A stretch in which nothing moves keeps its even pace.
    """
    def at(moment):
        """How far the figure has moved by then."""
        for i in range(1, len(clock)):
            if clock[i] >= moment:
                return far[i - 1] + (far[i] - far[i - 1]) * max(0.0, moment - clock[i - 1]) / (clock[i] - clock[i - 1])
        return far[-1]

    def reach(distance):
        """The first moment at which it has moved this far."""
        for i in range(1, len(clock)):
            if far[i] >= distance and far[i] > far[i - 1]:
                return clock[i - 1] + (clock[i] - clock[i - 1]) * max(0.0, distance - far[i - 1]) / (far[i] - far[i - 1])
        return clock[-1]

    moments = list(times)
    for first, last in spans:
        begin, end = at(times[first]), at(times[last])
        if end > begin:
            for i in range(first + 1, last):
                moments[i] = reach(begin + (end - begin) * (i - first) / (last - first))
    marks = [at(moment) for moment in moments]
    # A picture gives way to the next one when the figure is half way between the two.
    edges = [reach((a + b) / 2) if b > a else (now + then) / 2 for a, b, now, then in zip(marks, marks[1:], moments, moments[1:])]
    edges = [moments[0], *edges, moments[-1]]
    return moments, [b - a for a, b in zip(edges, edges[1:])]


# Fourteen ways out of a point: along the axes and along the diagonals.
AROUND = [Vector(way) for way in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), *((a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)))]


class Watch:
    """What no picture says by itself: how far the figure moves between two moments, and how much of what it holds
    the rest of it covers."""

    def __init__(self, figure, held, count):
        self.things = [o for o in figure.objects if o.type == "MESH"]
        self.tall = float(np.ptp(np.concatenate(corners(self.things))[:, 2])) or 1.0

        def part(thing):
            """The held part a thing belongs to: itself, or what it hangs from."""
            while thing and thing.name not in held:
                thing = thing.parent
            return thing.name if thing else None

        owners = [part(thing) for thing in self.things]
        # Every corner counts by the surface around it, so a fine mesh weighs no more than a coarse one of its size.
        graph, places, areas = bpy.context.evaluated_depsgraph_get(), corners(self.things), []
        for thing, points in zip(self.things, places):
            shape = thing.evaluated_get(graph).data
            shape.calc_loop_triangles()
            ends = np.empty(3 * len(shape.loop_triangles), np.int32)
            shape.loop_triangles.foreach_get("vertices", ends)
            a, b, c = (points[ends[i::3]] for i in range(3))
            size = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
            areas.append(np.bincount(ends, np.repeat(size, 3), len(points)))
        whole = sum(float(area.sum()) for area in areas) or 1.0
        self.shares = np.concatenate(areas) / whole
        # The points of a held part that are asked about: spread evenly over its surface.
        self.asked = {}
        for name in held if count else ():
            mine = [i for i, owner in enumerate(owners) if owner == name]
            total = np.cumsum(np.concatenate([areas[i] for i in mine])) if mine else np.zeros(0)
            if not len(total) or total[-1] <= 0:
                continue
            picks = np.searchsorted(total, total[-1] * (np.arange(count) + 0.5) / count)
            starts = np.cumsum([0] + [len(areas[i]) for i in mine])
            points = [(self.things[mine[k]], int(pick - starts[k])) for pick in picks.tolist() for k in [int(np.searchsorted(starts, pick, "right")) - 1]]
            self.asked[name] = points, [thing for thing, owner in zip(self.things, owners) if owner != name]

    def far(self, clock):
        """How far the surface of the figure has moved in all at each of these moments, in metres."""
        total, before, found = 0.0, None, []
        for moment in clock:
            show(moment)
            now = np.concatenate(corners(self.things))
            if before is not None:
                total += float(self.shares @ np.linalg.norm(now - before, axis=1))
            found.append(total)
            before = now
        return found

    def seen(self, towards):
        """For each held part and each of these ways to the camera, how many of its points nothing else of the figure covers."""
        graph, found = bpy.context.evaluated_depsgraph_get(), {}
        for name, (points, others) in self.asked.items():
            places = [thing.matrix_world @ thing.evaluated_get(graph).data.vertices[index].co for thing, index in points]
            free = [[True] * len(places) for _ in towards]
            for other in others:
                into = other.matrix_world.inverted()
                turn, own = into.to_3x3(), [into @ place for place in places]
                for clear, way in zip(free, towards):
                    ray = turn @ way
                    for i, place in enumerate(own):
                        if clear[i] and other.ray_cast(place, ray, depsgraph=graph)[0]:
                            clear[i] = False
            found[name] = [sum(clear) for clear in free]
        return found

    def sunk(self, deep):
        """For each held part, how many of its points lie inside something else of the figure, deeper than the share `deep` of the
        figure's height: a point is inside what closes around it on every side."""
        deep *= self.tall
        graph, found = bpy.context.evaluated_depsgraph_get(), {}
        for name, (points, others) in self.asked.items():
            places = [thing.matrix_world @ thing.evaluated_get(graph).data.vertices[index].co for thing, index in points]
            under = [False] * len(places)
            for other in others:
                into = other.matrix_world.inverted()
                turn, size = into.to_3x3(), max(other.matrix_world.to_scale())
                rays = [(turn @ way).normalized() for way in AROUND]
                for i, place in enumerate(places):
                    if under[i]:
                        continue
                    own, near = into @ place, None
                    for ray in rays:
                        hit, spot, _, _ = other.ray_cast(own, ray, depsgraph=graph)
                        if not hit:
                            near = None
                            break
                        far = (spot - own).length * size
                        near = far if near is None else min(near, far)
                    under[i] = near is not None and near > deep
            found[name] = sum(under)
        return found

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
        # No copy shows the figure yet, and Blender moves only what stands in the scene.
        home = bpy.context.scene.collection.children
        home.link(self.figure)
        for sheet in sheets:
            if sheet.get("swing"):
                ground.location = (0.0, sheet["start_z"], 0.0)
                self.paths[sheet["name"]] = self.path(sheet)
        home.unlink(self.figure)
        # Fast means fast for this figure, and for as long as a streak hangs in the air. A sword drawn back behind a shield
        # is slow beside its own cut, and a jerk of one frame does not make the cut look slow.
        top = max((sum(pace[i:i + self.STEPS]) for found in self.paths.values() for *_, pace in found for i in range(len(pace))), default=0.0)
        self.top = max(top / self.STEPS, 1e-6)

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
            last = round((time - start) / step)
            rows = [i for i in range(last - self.STEPS, last + 1) if 0 <= i < len(path)]
            if len(rows) < 2:
                continue
            base = len(points)
            for i in rows:
                fresh = 1 - (last - i) / self.STEPS
                points.extend(path[i])
                shades.extend((0.0, self.look["strength"] * fresh * min(1.0, pace[i] / self.top) ** 4))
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


class Marks:
    """Shows every part of the figure in the flat color that marks it."""

    def __init__(self, colors, figure):
        self.paint = bpy.data.materials.new("Marks")
        self.paint.use_nodes = True
        nodes, links = self.paint.node_tree.nodes, self.paint.node_tree.links
        nodes.clear()
        mark, light, out = (nodes.new(f"ShaderNode{kind}") for kind in ("Attribute", "Emission", "OutputMaterial"))
        mark.attribute_name = "mark"
        links.new(mark.outputs["Color"], light.inputs[0])
        links.new(light.outputs[0], out.inputs[0])

        def color(thing):
            """Its own, or that of what it hangs from. It is an object of a rigid figure or a bone of a skinned one."""
            while thing and thing.name not in colors:
                thing = thing.parent
            return colors[thing.name] if thing else (0.0, 0.0, 0.0)

        self.worn = {}
        for thing in [o for o in figure.objects if o.type == "MESH"]:
            shape = thing.data
            if not shape.materials:
                shape.materials.append(None)
            self.worn[shape] = list(shape.materials)
            marks = np.ones((len(shape.vertices), 4), np.float32)
            rig = next((m.object for m in thing.modifiers if m.type == "ARMATURE"), None)
            if rig:
                bones = [color(rig.data.bones.get(group.name)) for group in thing.vertex_groups]
                for row, vertex in zip(marks, shape.vertices):
                    held = [(g.weight, bones[g.group]) for g in vertex.groups]
                    whole = sum(weight for weight, _ in held) or 1.0
                    row[:3] = [sum(weight * bone[i] for weight, bone in held) / whole for i in range(3)]
            else:
                marks[:, :3] = color(thing)
            shape.attributes.new("mark", "FLOAT_COLOR", "POINT").data.foreach_set("color", marks.ravel())

    def show(self, on):
        # On the shapes themselves: the override of the view layer does not reach the copies of a figure in Blender 4.5.
        for shape, own in self.worn.items():
            for i, paint in enumerate(own):
                shape.materials[i] = self.paint if on else paint
        # These are shares and not colors for the eye.
        bpy.context.scene.view_settings.view_transform = "Raw" if on else "Standard"


def grid(size, directions, largest, most):
    """How many directions stand side by side and one above the other in one picture."""
    width, height = size
    across = max(1, min(2 ** math.ceil(math.log2(directions) / 2), largest // width))
    down = max(1, min(math.ceil(directions / across), largest // height))
    while across * down > 1 and across * down * width * height > most:
        across, down = (across, down - 1) if down >= across else (across - 1, down)
    return across, down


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


def light(job):
    """The renderer and the lamps, which are the same for every camera."""
    scene = bpy.context.scene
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
        sun = bpy.data.objects.new("Sun", data)
        scene.collection.objects.link(sun)
        sun.rotation_euler = (-Vector(lamp["towards"])).to_track_quat("-Z", "Y").to_euler()


class Stage:
    """One camera and a copy of the figure for every cell of its picture."""

    def __init__(self, job, figure):
        self.job, self.figure, self.turns, self.pixels = job, figure, job["turns"], job["pixels"]
        self.needs = (0, 0, 0)
        self.scene = scene = bpy.context.scene
        tilt = math.radians(job["elevation"])
        # The camera's own axes. The last one points back at it.
        self.right, self.above = Vector((1.0, 0.0, 0.0)), Vector((0.0, math.sin(tilt), math.cos(tilt)))
        self.back = Vector((0.0, -math.cos(tilt), math.sin(tilt)))
        # What turns a place into metres right and up as the camera sees it, for every direction.
        yaws = [math.radians(yaw) for yaw in self.turns.values()]
        self.view = np.array([
            [(math.cos(yaw), math.sin(yaw) * math.sin(tilt)) for yaw in yaws],
            [(-math.sin(yaw), math.cos(yaw) * math.sin(tilt)) for yaw in yaws],
            [(0.0, math.cos(tilt)) for _ in yaws],
        ])
        # The way to the camera as the figure would say it, for every direction it turns to.
        self.towards = [Vector(np.cross(self.view[:, i, 0], self.view[:, i, 1]).tolist()) for i in range(len(yaws))]
        lamps = [Vector(lamp["towards"]).normalized() for lamp in job["light"]["suns"]]
        self.rays = [[lamp.dot(axis) for axis in (self.right, self.above, self.back)] for lamp in lamps]
        data = bpy.data.cameras.new("Sprites")
        data.type = "ORTHO"
        camera = bpy.data.objects.new("Sprites", data)
        scene.collection.objects.link(camera)
        camera.rotation_euler = (-self.back).to_track_quat("-Z", "Y").to_euler()
        self.camera = camera
        self.copies = []
        for _ in self.turns:
            copy = bpy.data.objects.new("Copy", None)
            copy.instance_type, copy.instance_collection = "COLLECTION", figure
            scene.collection.objects.link(copy)
            self.copies.append(copy)

    def leave(self):
        """Another camera is next, and it would see these copies."""
        for copy in self.copies:
            copy.hide_render = True

    def seen(self, points):
        """Metres right of and above the feet as the camera sees them, for every direction the figure turns to."""
        return np.tensordot(points, self.view, 1)

    def points(self):
        """Every corner of the figure as it stands now."""
        return np.concatenate(corners([thing for thing in self.figure.objects if thing.type == "MESH"]))

    def cell(self, points):
        """How large the picture of one direction is, and where the feet are in it. A program that gives no size gets
        the smallest one that holds the figure in every direction."""
        if size := self.job.get("size"):
            up = self.job["up"] * math.cos(math.radians(self.job["elevation"])) * self.pixels
            return size, (size[0] / 2, size[1] / 2 + up)
        # Whole pixels of the finished frame, so the figure does not tremble from one frame to the next.
        grow = self.job["grow"]
        right, up = np.moveaxis(self.seen(points) * (self.pixels / grow), -1, 0)
        needs = [math.ceil(max(0.0, float(most))) + self.job["room"] for most in (np.abs(right).max(), up.max(), -up.min())]
        # It does not shrink during an action, so the copies keep their places from one moment to the next.
        self.needs = [max(pair) for pair in zip(self.needs, needs)]
        side, above, below = (grow * need for need in self.needs)
        if max(2 * side, above + below) > self.job["largest"]:
            raise ValueError("the picture is too large; use fewer pixels per metre")
        return (2 * side, above + below), (side, above)

    def groups(self, points, size, eye):
        """Which directions share a picture, and the cell of each. A figure that leaves its cell would show in the next
        one, so it gets a picture of its own."""
        columns, rows = grid(size, len(self.turns), self.job["largest"], self.job["most"])
        many = columns * rows
        if many == 1:
            return (1, 1), [{turn: (0, 0, 0.0)} for turn in self.turns]
        width, height = (side / self.pixels for side in size)
        inside = list(self.turns)
        # The ball around the figure, on the axis it turns about. Mostly that already fits.
        middle = float(points[:, 2].min() + points[:, 2].max()) / 2
        radius = float(np.linalg.norm(points - np.float32((0.0, 0.0, middle)), axis=1).max())
        if 2 * radius >= width or 2 * (radius + abs(middle * self.view[2, 0, 1] - eye)) >= height:
            furthest = np.abs(self.seen(points) - (0.0, eye)).max(axis=0)
            inside = [turn for turn, (right, up) in zip(self.turns, furthest) if 2 * right < width and 2 * up < height]
        # Rounded up, so the copies keep their places from one moment to the next.
        reach = math.ceil(4 * radius) / 2
        cells = [(i % columns, i // columns) for i in range(many)]
        depths = apart([(column * width, -row * height) for column, row in cells], self.rays, reach)
        cells = [(*cell, depth) for cell, depth in zip(cells, depths)]
        together = [dict(zip(inside[i:i + many], cells)) for i in range(0, len(inside), many)]
        return (columns, rows), together + [{turn: (0, 0, 0.0)} for turn in self.turns if turn not in inside]

    def shoot(self, path):
        """Show this moment from every direction. Returns the picture of each one, its cell in there and its feet in
        that cell."""
        points = self.points()
        (width, height), feet = self.cell(points)
        eye = (feet[1] - height / 2) / self.pixels
        self.scene.camera = self.camera
        self.camera.location = self.above * eye + self.back * 100.0
        several, groups = self.groups(points, (width, height), eye)
        found = {}
        for number, group in enumerate(groups):
            columns, rows = several if len(group) > 1 else (1, 1)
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
                found[turn] = [file.name, column * width, row * height, width, height, *feet]
            render = self.scene.render
            render.resolution_x, render.resolution_y = columns * width, rows * height
            view = self.camera.data
            view.ortho_scale = max(columns * width, rows * height) / self.pixels
            view.clip_end = 400.0 + max(depth for *_, depth in group.values())
            render.filepath = str(file)
            bpy.ops.render.render(write_still=True)
        return found


def main(folder):
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    figure, ground = load(folder / "model.glb")
    light(job)
    stages = {}
    hips, bow, weapon = where("body"), where("bow"), tip("weapon")
    frames, launch, tips = {}, {}, {}
    trail = Trail(job["trail"], figure) if job.get("trail") else None
    marks, masks = Marks(job["masks"], figure) if job.get("masks") else None, {}
    solid = [o for o in figure.objects if o.type == "MESH"]
    watch, lasts, seen, sunk, spent = Watch(figure, job.get("held", ()), job.get("seen_points", 0)), {}, {}, {}, {"motion": 0.0, "seen": 0.0}
    began = time.perf_counter()

    def marked(stage, point):
        return {turn: [round(v, 4) for v in place] for turn, place in zip(stage.turns, stage.seen(point).tolist())}

    if trail:
        trail.follow(job["sheets"], ground)
    for sheet in job["sheets"]:
        for other in stages.values():
            other.leave()
        view = sheet.get("view")
        if (name := json.dumps(view)) not in stages:
            stages[name] = Stage({**job, **view} if view else job, figure)
        stage, moments = stages[name], frames.setdefault(sheet["name"], [])
        stage.needs = (0, 0, 0)
        even, between = sheet["times"], job.get("moments_between", 0)
        if sheet.get("spans") and between:
            # An action that plays once has its frames where the figure moves. A blow is over in a moment, and at an
            # even pace it would get one picture while the pose after it gets many.
            start = time.perf_counter()
            ground.location = (0.0, sheet["start_z"], 0.0)
            clock = [a + (b - a) * i / between for a, b in zip(even, even[1:]) for i in range(between)] + [even[-1]]
            sheet["times"], lasts[sheet["name"]] = spread(even, sheet["spans"], clock, watch.far(clock))
            spent["motion"] += time.perf_counter() - start
        covered = seen.setdefault(sheet["name"], {name: {turn: [] for turn in stage.turns} for name in watch.asked})
        within = sunk.setdefault(sheet["name"], {name: [] for name in watch.asked})
        release = sheet.get("release")
        if release and weapon is None:
            raise ValueError("release needs a weapon mesh")
        for index, moment in enumerate(sheet["times"]):
            path = folder / "frames" / f"{sheet['name']}_{index:03}"
            ground.location = (0.0, 0.0, 0.0)
            show(moment)
            # Forward is -Y after import. An action on the spot keeps its own lunge and stagger.
            ground.location = (0.0, -hips().y if sheet["travel"] else sheet["start_z"], 0.0)
            detached = release and release["detach"] and index >= sheet["contact"] and moment < release["back_s"]
            if release:
                weapon[0].hide_render = bool(detached)
            pictures = [stage.shoot(path)]
            start = time.perf_counter()
            for name, free in watch.seen(stage.towards).items():
                for turn, count in zip(stage.turns, free):
                    covered[name][turn].append(0 if detached and name == release["part"] else count)
            for name, count in (watch.sunk(job["inside"]) if job.get("inside") else {}).items():
                within[name].append(0 if detached and name == release["part"] else count)
            spent["seen"] += time.perf_counter() - start
            if index == sheet["contact"]:
                # Where the arrow leaves, or the far end of the weapon when its blow lands or its spell goes out.
                if release:
                    point = weapon[0].matrix_world.translation if release["origin"] == "grip" else weapon[0].matrix_world @ weapon[1]
                    launch[sheet["name"]] = marked(stage, point)
                elif bow and sheet["action"] == "shoot":
                    launch[sheet["name"]] = marked(stage, bow())
                elif weapon and sheet["action"] == "swing":
                    tips[sheet["name"]] = marked(stage, weapon[0].matrix_world @ weapon[1])
            if marks:
                marks.show(True)
                masks.setdefault(sheet["name"], []).append(stage.shoot(path.with_name(path.name + "_mask")))
                marks.show(False)
            if release:
                weapon[0].hide_render = False
            if trail and (strip := trail.strip(sheet, moment)):
                # Pictures of their own, so the figure keeps its outline and still covers what is behind it.
                for thing in solid:
                    thing.is_holdout = True
                pictures.append(stage.shoot(path.with_name(path.name + "_trail")))
                for thing in solid:
                    thing.is_holdout = False
                bpy.data.objects.remove(strip, do_unlink=True)
            moments.append(pictures)
    spent = {key: round(seconds, 2) for key, seconds in {**spent, "whole": time.perf_counter() - began}.items()}
    (folder / "rendered.json").write_text(json.dumps({
        "blender": bpy.app.version_string, "frames": frames, "masks": masks, "launch_m": launch, "tip_m": tips,
        "lasts": lasts, "seen": seen, "sunk": sunk, "seen_points": job.get("seen_points", 0), "spent_s": spent,
    }), encoding="utf-8")


main(Path(sys.argv[sys.argv.index("--") + 1]))
