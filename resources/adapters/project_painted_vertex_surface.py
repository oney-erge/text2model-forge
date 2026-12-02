"""Project painted orbit views into persistent mesh-corner colors without per-frame AI."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import bpy
from mathutils import Vector
import numpy as np


ATTRIBUTE = "Text2ModelPaint"


def _arguments() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pose-action", default="idle")
    parser.add_argument("--pose-frame", type=int, default=1)
    return parser.parse_args(raw)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paint_material(name: str):
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.inputs["Roughness"].default_value = 0.78
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = ATTRIBUTE
    links.new(color.outputs["Color"], principled.inputs["Base Color"])
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])
    return material


def _ensure_uv(obj) -> None:
    mesh = obj.data
    existing = mesh.uv_layers.get("Text2ModelSurfaceUV")
    if existing is not None:
        mesh.uv_layers.remove(existing)
    mesh.uv_layers.new(name="Text2ModelSurfaceUV")
    mesh.uv_layers.active = mesh.uv_layers["Text2ModelSurfaceUV"]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(66.0), island_margin=0.02, correct_aspect=True
    )
    bpy.ops.object.mode_set(mode="OBJECT")


def _load_views(metadata: dict[str, object], folder: Path):
    loaded = []
    for record in metadata["views"]:
        index = int(record["index"])
        image = bpy.data.images.load(str(folder / f"painted_{index:02d}.png"), check_existing=False)
        width, height = int(image.size[0]), int(image.size[1])
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        depth_path = folder / f"depth_{index:02d}.png"
        if not depth_path.is_file():
            raise RuntimeError(f"Cannot safely project view {index}: its depth map is missing: {depth_path}")
        depth_image = bpy.data.images.load(str(depth_path), check_existing=False)
        depth_image.colorspace_settings.name = "Non-Color"
        if tuple(depth_image.size) != (width, height):
            raise RuntimeError(f"Depth map dimensions do not match view {index}")
        depth_pixels = np.empty(width * height * 4, dtype=np.float32)
        depth_image.pixels.foreach_get(depth_pixels)
        loaded.append(
            {
                "right": Vector(record["right"]),
                "up": Vector(record["up"]),
                "forward": Vector(record["forward"]),
                "camera": Vector(record["camera_location"]),
                "scale": float(record["ortho_scale"]),
                "width": width,
                "height": height,
                "pixels": pixels.reshape(height, width, 4),
                "depth": depth_pixels.reshape(height, width, 4)[:, :, 0],
                "depth_from_min": float(record["depth_from_min"]),
                "depth_from_max": float(record["depth_from_max"]),
                "depth_encoding": metadata.get("depth_encoding", "linear"),
            }
        )
    reference = metadata.get("reference_projection", {})
    if reference.get("status") == "registered":
        index = int(reference["view_index"])
        view = dict(loaded[index])
        image = bpy.data.images.load(str(folder / "reference_registered.png"), check_existing=False)
        width, height = int(image.size[0]), int(image.size[1])
        if (width, height) != (view["width"], view["height"]):
            raise RuntimeError("Registered reference dimensions do not match its camera")
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        view["pixels"] = pixels.reshape(height, width, 4)
        view["reference"] = True
        view["reference_facing"] = float(reference.get("facing", 0.35))
        loaded.append(view)
    return loaded


def _sample(view, positions: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every vertex: how face-on this view sees it (0 when it does not) and the color it would take."""
    facing = np.maximum(normals @ -np.asarray(view["forward"], dtype=np.float64), 0.0)
    relative = positions - np.asarray(view["camera"], dtype=np.float64)
    u = relative @ np.asarray(view["right"], dtype=np.float64) / view["scale"] + 0.5
    v = relative @ np.asarray(view["up"], dtype=np.float64) / view["scale"] + 0.5
    threshold = view.get("reference_facing", 0.35) if view.get("reference") else 0.01
    seen = (facing >= threshold) & (u >= 0.002) & (u <= 0.998) & (v >= 0.002) & (v <= 0.998)
    x = np.clip(np.rint(u * (view["width"] - 1)), 0, view["width"] - 1).astype(np.int64)
    y = np.clip(np.rint(v * (view["height"] - 1)), 0, view["height"] - 1).astype(np.int64)
    rgba = view["pixels"][y, x]
    seen &= rgba[:, 3] >= (0.99 if view.get("reference") else 0.2)
    # The renderer writes near=1 and far=0; a nearer surface has a *larger*
    # depth value. Compare in that encoding, with the same quantization and
    # rasterisation tolerance used by the atlas projection material.
    stored_depth = view["depth"][y, x]
    if view["depth_encoding"] == "srgb":
        stored_depth = np.power(stored_depth, 2.2)
    elif view["depth_encoding"] != "linear":
        raise RuntimeError(f"Unknown depth encoding: {view['depth_encoding']}")
    distance = relative @ np.asarray(view["forward"], dtype=np.float64)
    depth_range = view["depth_from_max"] - view["depth_from_min"]
    if depth_range <= 0:
        raise RuntimeError("Invalid depth range")
    expected_depth = 1.0 - (distance - view["depth_from_min"]) / depth_range
    # Concept colours must not leak through a nearby front surface. The
    # reference mask also removes depth edges, allowing a tighter tolerance
    # than the legacy generated-view projector's 0.03.
    depth_tolerance = 1.5 / 255 if view.get("reference") else 0.03
    seen &= (stored_depth > 0) & (stored_depth - expected_depth < depth_tolerance)
    return np.where(seen, facing**4, 0.0), rgba


def _project_object(obj, views) -> dict[str, float | int]:
    _ensure_uv(obj)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    evaluated_mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    if evaluated_mesh is None:
        raise RuntimeError(f"could not evaluate mesh for {obj.name}")
    if len(evaluated_mesh.vertices) != len(obj.data.vertices):
        evaluated.to_mesh_clear()
        raise RuntimeError(f"evaluated topology changed for {obj.name}")
    try:
        count = len(evaluated_mesh.vertices)
        local = np.empty(count * 3, dtype=np.float32)
        evaluated_mesh.vertices.foreach_get("co", local)
        direction = np.empty(count * 3, dtype=np.float32)
        evaluated_mesh.vertices.foreach_get("normal", direction)
    finally:
        evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    positions = local.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    normals = direction.reshape(-1, 3).astype(np.float64) @ np.linalg.inv(matrix[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    # The most face-on view wins; averaging opposite sides would smear details and make the result depend on order.
    confidence = np.zeros(count)
    colors = np.zeros((count, 4), dtype=np.float32)
    reference_vertices = 0
    for view in views:
        weight, rgba = _sample(view, positions, normals)
        # A safe, visible concept pixel always wins over a generated view.
        better = weight > 0 if view.get("reference") else weight > confidence
        confidence[better] = weight[better]
        colors[better] = rgba[better]
        if view.get("reference"):
            reference_vertices += int(np.count_nonzero(better))

    # Vertices no camera saw (counted below, and gated) take the mean painted colour rather than a marker colour,
    # which showed as green blotches in the delivered asset.
    covered = confidence > 0
    fill = [*colors[covered, :3].mean(axis=0), 1.0] if covered.any() else [0.5, 0.5, 0.5, 1.0]
    colors[~covered] = np.asarray(fill, dtype=np.float32)

    existing = obj.data.color_attributes.get(ATTRIBUTE)
    if existing is not None:
        obj.data.color_attributes.remove(existing)
    attribute = obj.data.color_attributes.new(name=ATTRIBUTE, type="BYTE_COLOR", domain="CORNER")
    vertex_of_loop = np.empty(len(obj.data.loops), dtype=np.int32)
    obj.data.loops.foreach_get("vertex_index", vertex_of_loop)
    corners = colors[vertex_of_loop]
    # The painted PNG pixels are sRGB-encoded. ``color`` takes linear values, so writing them there encoded them
    # twice and the delivered model came out pale and washed out.
    attribute.data.foreach_set("color_srgb", corners.ravel())
    luminance = corners[:, :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    obj.data.materials.clear()
    obj.data.materials.append(_paint_material(f"Text2Model Projected {obj.name}"))
    obj["text2model_surface_projection"] = "comfyui_multiview_vertex_color_v1"
    return {
        "vertices": len(obj.data.vertices),
        "reference_vertices": reference_vertices,
        "loops": len(obj.data.loops),
        "mean_confidence": float(confidence.mean()) if count else 0.0,
        "uncovered_vertices": int(count - covered.sum()),
        "minimum_luminance": float(luminance.min()) if len(luminance) else 0.0,
        "mean_luminance": float(luminance.mean()) if len(luminance) else 0.0,
        "maximum_luminance": float(luminance.max()) if len(luminance) else 0.0,
    }


def main() -> int:
    args = _arguments()
    error_path = args.report.resolve().parent / "painted_vertex_projection_error.txt"
    if error_path.is_file():
        error_path.unlink()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    armature = bpy.data.objects.get("Text2ModelShortBipedRig")
    if armature is not None:
        action = next(
            (item for item in bpy.data.actions if item.name.lower() == args.pose_action.lower()), None
        )
        if action is None:
            raise RuntimeError(f"pose action not found: {args.pose_action}")
        armature.animation_data_create()
        armature.animation_data.action = action
    bpy.context.scene.frame_set(args.pose_frame)
    bpy.context.view_layer.update()
    views = _load_views(metadata, args.views.resolve())
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render]
    if not meshes:
        raise RuntimeError("paint projection found no visible meshes")
    records = {obj.name: _project_object(obj, views) for obj in meshes}
    if armature is not None:
        armature.animation_data.action = None
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    failures = []
    if any(record["mean_luminance"] < 0.04 for record in records.values()):
        failures.append("projected_surface_too_dark")
    if any(record["uncovered_vertices"] / max(record["vertices"], 1) > 0.08 for record in records.values()):
        failures.append("too_many_uncovered_vertices")
    report = {
        "schema_version": 1,
        "stage": "painted_vertex_projection",
        "method": "comfyui_multiview_vertex_color_v1",
        "metadata": str(args.metadata.resolve()),
        "painted_views": str(args.views.resolve()),
        "output": str(output),
        "output_sha256": _sha256(output),
        "objects": records,
        "hard_failures": failures,
        "automatic_gate_passed": not failures,
    }
    args.report.resolve().write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError("painted vertex projection failed: " + ", ".join(failures))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
        if "--report" in raw:
            report = Path(raw[raw.index("--report") + 1]).resolve()
            (report.parent / "painted_vertex_projection_error.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        raise
