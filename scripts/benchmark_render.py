"""Micro-benchmark: how long one review render takes per engine and sample count, and how noisy it is.

    blender --background --factory-startup --python scripts/benchmark_render.py -- MESH.glb OUT_DIR [SIZE]

The pipeline compares renders of the mesh before and after cleanup, so a cheaper setting is only usable if two
renders of the same mesh come out (almost) identical; the "repeat_diff" column measures exactly that. The GL
renderer string says whether Blender is drawing on the GPU or in software.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector


def setup(mesh_path: str, size: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=mesh_path)
    scene = bpy.context.scene
    objects = [o for o in scene.objects if o.type == "MESH"]
    corners = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    low = Vector(tuple(min(c[i] for c in corners) for i in range(3)))
    high = Vector(tuple(max(c[i] for c in corners) for i in range(3)))
    center, extents = (low + high) / 2, high - low
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.image_settings.file_format = "PNG"
    scene.world = bpy.data.worlds.new("w")
    scene.world.color = (0.015, 0.018, 0.023)
    camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(extents.x, extents.z) * 1.24
    scene.collection.objects.link(camera)
    scene.camera = camera
    radius = max(extents) * 2.4
    camera.location = center + Vector((0, -1, 0)) * radius
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    for name, direction, energy in (("key", Vector((1.5, -2.0, 2.2)), 1100.0), ("fill", Vector((-1.5, 1.0, 1.2)), 650.0)):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
        light.data.energy, light.data.size = energy, 4.0
        light.location = center + direction.normalized() * radius
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(light)
    material = bpy.data.materials.new("diag")
    material.diffuse_color = (0.20, 0.38, 0.16, 1.0)
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = material.diffuse_color
    material.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.82
    bpy.context.view_layer.material_override = material
    return scene


def engine_id() -> str:
    engines = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    return next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if e in engines)


def render(scene, path: Path) -> float:
    scene.render.filepath = str(path)
    started = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return time.perf_counter() - started


def pixel_diff(a: Path, b: Path) -> float:
    first, second = bpy.data.images.load(str(a)), bpy.data.images.load(str(b))
    pa, pb = list(first.pixels[:]), list(second.pixels[:])
    bpy.data.images.remove(first)
    bpy.data.images.remove(second)
    changed = sum(1 for i in range(0, len(pa), 4) if max(abs(pa[i + c] - pb[i + c]) for c in range(3)) > 0.08)
    return changed / (len(pa) / 4)


def configure(scene, mode: str) -> None:
    if mode.startswith("eevee"):
        scene.render.engine = engine_id()
        scene.eevee.taa_render_samples = int(mode.split("-")[1])
    elif mode == "workbench":
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.render_aa = "8"
    elif mode.startswith("cycles"):
        _, device, samples = mode.split("-")
        scene.render.engine = "CYCLES"
        scene.cycles.samples = int(samples)
        scene.cycles.use_denoising = False
        if device == "gpu":
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for kind in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = kind
                except TypeError:
                    continue
                prefs.get_devices()
                found = [d for d in prefs.devices if d.type == kind]
                if found:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    scene.cycles.device = "GPU"
                    return
            raise RuntimeError("no OptiX or CUDA device")
        scene.cycles.device = "CPU"


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1:]
    mesh, out, size = args[0], Path(args[1]), int(args[2]) if len(args) > 2 else 512
    out.mkdir(parents=True, exist_ok=True)
    scene = setup(mesh, size)
    try:
        import gpu

        gl = f"{gpu.platform.vendor_get()} | {gpu.platform.renderer_get()}"
    except Exception as exc:  # background mode without a GPU context
        gl = f"unavailable: {exc}"
    results = {"mesh": mesh, "size": size, "gl_renderer": gl, "blender": bpy.app.version_string, "modes": []}
    reference = None
    for mode in ("eevee-64", "eevee-16", "eevee-4", "eevee-1", "workbench", "cycles-gpu-16", "cycles-gpu-4", "cycles-cpu-4"):
        try:
            configure(scene, mode)
            first = render(scene, out / f"{mode}-a.png")
            second = render(scene, out / f"{mode}-b.png")
            row = {
                "mode": mode, "first_s": round(first, 2), "repeat_s": round(second, 2),
                "repeat_diff": round(pixel_diff(out / f"{mode}-a.png", out / f"{mode}-b.png"), 4),
            }
            if reference is None:
                reference = out / f"{mode}-a.png"
            elif mode.startswith("eevee"):
                row["vs_eevee64_diff"] = round(pixel_diff(reference, out / f"{mode}-a.png"), 4)
        except Exception as exc:
            row = {"mode": mode, "error": f"{type(exc).__name__}: {exc}"[:200]}
        print("BENCH " + json.dumps(row), flush=True)
        results["modes"].append(row)
    print("BENCH-GL " + gl, flush=True)
    (out / "render_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


main()
