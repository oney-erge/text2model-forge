"""Render evaluated articulation frames from arrays, with parts coloured by behaviour.

Run: blender --background --factory-startup --python articulation_render_frames.py --
     --frames FRAMES.npz --out NEW_DIR [--size 512] [--views front,left,back,right] [--select 0,8,16]

FRAMES.npz holds ``rest`` (N,3), ``faces`` (F,3), ``frames`` (T,N,3) and optional ``labels`` (N,)
with 0 body, 1 rigid prop, 2 cloth or rod, 3 other secondary. The camera frames the union of all
selected frames, so poses are comparable across a strip. Output: one PNG per frame and view plus
``render.json``. These are diagnostics, not product renders.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

COLOURS = {0: (0.78, 0.78, 0.76, 1.0), 1: (0.25, 0.55, 0.95, 1.0), 2: (0.95, 0.55, 0.2, 1.0), 3: (0.5, 0.8, 0.4, 1.0)}
# Direction from the subject to the camera. Subjects face -Y with their left side on +X (Blender).
VIEWS = {"front": (0.0, -1.0, 0.0), "back": (0.0, 1.0, 0.0), "left": (1.0, 0.0, 0.0), "right": (-1.0, 0.0, 0.0),
         "three_quarter": (0.7, -0.7, 0.25)}


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--views", default="front,left,back")
    parser.add_argument("--select", default="")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def main():
    args = _args()
    if args.out.exists():
        raise ValueError("output directory must be new")
    data = np.load(args.frames, allow_pickle=False)
    rest, faces, frames = data["rest"], data["faces"].astype(np.int64), data["frames"]
    labels = data["labels"] if "labels" in data.files else np.zeros(len(rest), dtype=np.int64)
    selected = [int(x) for x in args.select.split(",") if x.strip()] or list(range(len(frames)))
    views = [v for v in args.views.split(",") if v]
    args.out.mkdir(parents=True)

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    mesh = bpy.data.meshes.new("evaluated")
    mesh.from_pydata(rest.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("evaluated", mesh)
    bpy.context.scene.collection.objects.link(obj)
    attribute = mesh.color_attributes.new("part", "FLOAT_COLOR", "POINT")
    colours = np.array([COLOURS.get(int(label), COLOURS[3]) for label in labels], dtype=np.float32)
    attribute.data.foreach_set("color", colours.ravel())
    for polygon in mesh.polygons:
        polygon.use_smooth = True

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.display.shading.show_cavity = True
    scene.render.resolution_x = scene.render.resolution_y = args.size
    scene.render.film_transparent = False
    scene.world = scene.world or bpy.data.worlds.new("world")
    scene.display.shading.background_type = "VIEWPORT" if hasattr(scene.display.shading, "background_type") else "THEME"
    scene.render.image_settings.file_format = "PNG"

    used = frames[selected]
    low, high = used.reshape(-1, 3).min(axis=0), used.reshape(-1, 3).max(axis=0)
    centre = (low + high) / 2
    radius = float(np.linalg.norm(high - low)) / 2 or 1.0
    camera_data = bpy.data.cameras.new("camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = radius * 2.1
    camera = bpy.data.objects.new("camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    written = []
    co = np.empty(len(rest) * 3)
    for frame in selected:
        co[:] = frames[frame].ravel()
        mesh.vertices.foreach_set("co", co)
        mesh.update()
        for view in views:
            # VIEWS gives the direction from the subject to the camera; the camera looks back along it.
            direction = Vector(VIEWS[view]).normalized()
            camera.location = Vector(centre.tolist()) + direction * radius * 4
            camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
            path = args.out / f"frame_{frame:03d}_{view}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            written.append(str(path))
    (args.out / "render.json").write_text(json.dumps({"frames": selected, "views": views, "files": written,
                                                     "size": args.size, "camera": "orthographic, shared bounds"}, indent=2),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
