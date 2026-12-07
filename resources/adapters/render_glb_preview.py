"""Render a few frames of an animated GLB with Cycles on the CPU (a textured preview; never the GPU).

Run: blender --background --factory-startup --python render_glb_preview.py -- --glb FILE.glb --out NEW_DIR
     [--frames 8] [--size 320] [--samples 12]

The GLB is imported into an empty scene. A camera at a three-quarter front view frames the mesh over the whole
animation (forward is -Y, up is +Z), with a sun and a soft world light. Frames evenly spaced over the action go to
``NEW_DIR/frame_NN.png``; ``NEW_DIR/preview.json`` records what was rendered. Used by
``resources/training/forge_motion/deliver.py``; it is a preview, not a check.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--samples", type=int, default=12)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def _cpu_cycles(scene, size: int, samples: int) -> None:
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons.get("cycles")
    if preferences is not None:
        preferences.preferences.compute_device_type = "NONE"   # no CUDA/OptiX device: the CPU renders
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"


def _bounds(meshes, frames) -> tuple[Vector, Vector]:
    """The 1st to 99th percentile of the posed vertices over the frames: a few stray vertices (unweighted ones left
    at the origin) must not shrink the character in the picture, as a bounding box lets them."""
    xs, ys, zs = [], [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        depsgraph.update()
        for obj in meshes:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            step = max(1, len(mesh.vertices) // 4000)
            for n in range(0, len(mesh.vertices), step):
                point = evaluated.matrix_world @ mesh.vertices[n].co
                xs.append(point.x)
                ys.append(point.y)
                zs.append(point.z)
            evaluated.to_mesh_clear()

    def pick(values, share):
        values = sorted(values)
        return values[min(len(values) - 1, max(0, round(share * (len(values) - 1))))]

    low = Vector((pick(xs, 0.01), pick(ys, 0.01), pick(zs, 0.01)))
    high = Vector((pick(xs, 0.99), pick(ys, 0.99), pick(zs, 0.99)))
    return low, high


def main() -> None:
    args = _args()
    args.glb, args.out = args.glb.resolve(), args.out.resolve()   # Blender reads relative render paths its own way
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("output directory must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb))
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("the GLB holds no mesh")
    materials = sorted({m.name for o in meshes for m in o.data.materials if m})
    matte = None
    for obj in meshes:
        # Generated meshes can carry inconsistent normals, which Cycles shades as black specks: point them all
        # outward (the preview only; the GLB is untouched).
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        if obj.data.has_custom_normals:          # the GLB's stored normals would override the recomputed ones
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        bpy.ops.object.shade_smooth()
        obj.select_set(False)
        if not obj.data.materials or not any(obj.data.materials):
            if matte is None:
                matte = bpy.data.materials.new("preview_matte")
                matte.use_nodes = True
                shader = matte.node_tree.nodes["Principled BSDF"]
                shader.inputs["Base Color"].default_value = (0.72, 0.70, 0.66, 1.0)
                shader.inputs["Roughness"].default_value = 0.7
            obj.data.materials.clear()
            obj.data.materials.append(matte)
    start, end = 1, 1
    for obj in scene.objects:
        animation = obj.animation_data
        if animation and animation.action:
            start, end = int(animation.action.frame_range[0]), int(animation.action.frame_range[1])
            break
    count = max(1, args.frames)
    frames = sorted({round(start + (end - start) * n / max(count, 1)) for n in range(count)})
    low, high = _bounds(meshes, frames)
    centre, extent = (low + high) / 2, max((high - low).length, 1e-3)
    camera = bpy.data.objects.new("preview_camera", bpy.data.cameras.new("preview_camera"))
    scene.collection.objects.link(camera)
    camera.data.lens = 50
    direction = Vector((0.55, -1.0, 0.35)).normalized()            # front-right, a little above; the rig faces -Y
    camera.location = centre + direction * extent * 1.6
    camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    sun = bpy.data.objects.new("preview_sun", bpy.data.lights.new("preview_sun", type="SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0.0, math.radians(30))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("preview_world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.82, 0.84, 0.88, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
    scene.world = world
    _cpu_cycles(scene, args.size, args.samples)
    written = []
    for n, frame in enumerate(frames):
        scene.frame_set(frame)
        scene.render.filepath = str(args.out / f"frame_{n:02d}.png")
        bpy.ops.render.render(write_still=True)
        written.append(scene.render.filepath)
    (args.out / "preview.json").write_text(json.dumps({"glb": str(args.glb), "frames": frames, "device": "CPU",
                                                       "engine": "CYCLES", "samples": args.samples, "files": written,
                                                       "bounds": [list(low), list(high)], "materials": materials,
                                                       "textured": bool(materials)},
                                                      indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
