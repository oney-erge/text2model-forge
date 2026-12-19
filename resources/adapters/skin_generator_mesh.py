"""Deliver the 3D generator's own textured mesh, moving on the skeleton the chain built for its cleaned copy.

    blender --background --factory-startup --python skin_generator_mesh.py -- \
        --rigged character.glb --generator candidate.glb --output out.glb --report report.json

The chain cleans a generated mesh (which drops its UVs and texture) and paints the copy again from words. A textured
generator (TRELLIS.2) already made that surface from the approved picture, and the repaint lost it (19 December: a knight
with a blue shield and a clear helmet came out as blotches). Here the cleaned, rigged copy is only the *carrier* of the rig:
every vertex of the generator's mesh takes the skin weights of the nearest point on it, and plays the same actions. The
generator's geometry and texture are not edited.

The two meshes must be the same shape. The generator's file is turned about the vertical (0, 90, 180 or 270 degrees),
scaled to the copy's height and centred on it, and the distance from its points to the copy's surface is measured; a
file that is not the same shape is refused (exit 3) rather than skinned wrongly."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

NOT_THE_SAME_SHAPE = 3
MAX_MEAN = 0.012      # of the body's height: the mean distance from the generator's surface to the carrier's
MAX_P99 = 0.05        # and the 99th percentile (cleanup drops loose bits, so a few points are far)


def _world_points(obj) -> np.ndarray:
    points = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", points)
    matrix = np.array(obj.matrix_world)
    return points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def _join(objects: list):
    """One mesh object with its transforms applied."""
    bpy.ops.object.select_all(action="DESELECT")
    for item in objects:
        item.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    result = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return result


def _fit(detail_points: np.ndarray, carrier_points: np.ndarray, tree: BVHTree) -> tuple[Matrix, float, float]:
    """The yaw, scale and shift that lay the generator's mesh on the carrier, with the mean and 99th percentile distance
    (as shares of the carrier's height) over a sample of its points."""
    low, high = carrier_points.min(axis=0), carrier_points.max(axis=0)
    height = float(high[2] - low[2])
    sample = detail_points[:: max(1, len(detail_points) // 4000)]
    best = None
    for yaw in (0.0, 90.0, 180.0, 270.0):
        turn = np.array(Matrix.Rotation(math.radians(yaw), 3, "Z"))
        turned = detail_points @ turn.T
        t_low, t_high = turned.min(axis=0), turned.max(axis=0)
        scale = height / max(float(t_high[2] - t_low[2]), 1e-9)
        shift = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]) - scale * np.array(
            [(t_low[0] + t_high[0]) / 2, (t_low[1] + t_high[1]) / 2, t_low[2]])
        placed = sample @ turn.T * scale + shift
        distances = np.array([tree.find_nearest(point.tolist())[3] for point in placed]) / height
        mean, p99 = float(distances.mean()), float(np.percentile(distances, 99))
        if best is None or mean < best[2]:
            matrix = Matrix.Translation(shift.tolist()) @ Matrix.Scale(scale, 4) @ Matrix.Rotation(math.radians(yaw), 4, "Z")
            best = (matrix, yaw, mean, p99)
    return best[0], best[2], best[3]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rigged", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.rigged.resolve()))
    scene = bpy.context.scene
    armature = next(item for item in scene.objects if item.type == "ARMATURE")
    skinned = [item for item in scene.objects if item.type == "MESH" and any(m.type == "ARMATURE" for m in item.modifiers)]
    if not skinned:
        raise RuntimeError("the rigged file has no skinned mesh")
    armature.data.pose_position = "REST"
    bpy.context.view_layer.update()
    carrier = _join(skinned)

    before = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(args.generator.resolve()))
    added = [item for item in scene.objects if item not in before]
    parts = [item for item in added if item.type == "MESH"]
    if not parts:
        raise RuntimeError("the generator's file has no mesh")
    detail = _join(parts)
    for item in added:
        if item.type != "MESH" and item.name in bpy.data.objects:
            bpy.data.objects.remove(item, do_unlink=True)
    bpy.context.view_layer.update()

    carrier_points = _world_points(carrier)
    triangles = [list(polygon.vertices) for polygon in carrier.data.polygons]
    tree = BVHTree.FromPolygons(carrier_points.tolist(), triangles)
    matrix, mean, p99 = _fit(_world_points(detail), carrier_points, tree)
    report = {"mean_distance_h": round(mean, 5), "p99_distance_h": round(p99, 5), "max_mean": MAX_MEAN, "max_p99": MAX_P99,
              "vertices": len(detail.data.vertices), "triangles": sum(len(p.vertices) - 2 for p in detail.data.polygons)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if mean > MAX_MEAN or p99 > MAX_P99:
        args.report.write_text(json.dumps({**report, "used": False, "why": "not the same shape"}, indent=1), encoding="utf-8")
        print("NOT THE SAME SHAPE " + json.dumps(report))
        return NOT_THE_SAME_SHAPE
    detail.data.transform(matrix)
    detail.matrix_world = Matrix.Identity(4)

    # Every vertex takes the weights of the nearest point on the carrier's surface, barycentrically.
    bpy.ops.object.select_all(action="DESELECT")
    detail.select_set(True)
    carrier.select_set(True)
    bpy.context.view_layer.objects.active = carrier
    bpy.ops.object.data_transfer(use_reverse_transfer=False, data_type="VGROUP_WEIGHTS", vert_mapping="POLYINTERP_NEAREST",
                                 layers_select_src="ALL", layers_select_dst="NAME", mix_mode="REPLACE")
    bpy.context.view_layer.objects.active = detail
    bpy.ops.object.select_all(action="DESELECT")
    detail.select_set(True)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    unweighted = sum(1 for vertex in detail.data.vertices if not any(g.weight > 1e-4 for g in vertex.groups))
    report["unweighted_vertices"] = unweighted
    if unweighted:
        args.report.write_text(json.dumps({**report, "used": False, "why": "vertices without weight"}, indent=1), encoding="utf-8")
        raise RuntimeError(f"{unweighted} vertices got no weight from the rigged copy")

    bpy.data.objects.remove(carrier, do_unlink=True)
    detail.parent = armature
    detail.matrix_parent_inverse = armature.matrix_world.inverted()
    detail.modifiers.new("Armature", "ARMATURE").object = armature
    armature.data.pose_position = "POSE"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(args.output.resolve()), export_format="GLB", export_materials="EXPORT",
                              export_skins=True, export_animations=True, export_animation_mode="ACTIONS",
                              export_anim_single_armature=True, export_reset_pose_bones=True, export_anim_slide_to_zero=True,
                              export_rest_position_armature=True)
    args.report.write_text(json.dumps({**report, "used": True}, indent=1), encoding="utf-8")
    print("SKINNED " + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
