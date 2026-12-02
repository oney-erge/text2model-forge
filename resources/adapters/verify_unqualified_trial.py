"""Reimport a diagnostic GLB and measure whether its mesh actually moves."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=31)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.output.exists() or args.end <= args.start:
        raise ValueError("provide a new output path and an ordered frame interval")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    # Blender's importer may create helper meshes for bone display. Select
    # only meshes actually bound to an imported armature.
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and
              any(modifier.type == "ARMATURE" and modifier.object in armatures for modifier in obj.modifiers)]
    if not armatures or len(meshes) != 1 or not bpy.data.actions:
        raise ValueError("reimport did not contain one mesh, an armature and animation")
    obj = meshes[0]
    def frame_vertices(frame):
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", positions)
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
            return positions.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        finally:
            evaluated.to_mesh_clear()
    start, end = frame_vertices(args.start), frame_vertices(args.end)
    if start.shape != end.shape or not np.isfinite(start).all() or not np.isfinite(end).all():
        raise ValueError("reimported motion has inconsistent or nonfinite vertices")
    distance = np.linalg.norm(end - start, axis=1)
    report = {"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "armatures": len(armatures), "bones": sum(len(obj.data.bones) for obj in armatures),
              "actions": [action.name for action in bpy.data.actions], "vertices": len(start),
              "max_vertex_motion": float(distance.max()), "mean_vertex_motion": float(distance.mean()),
              "moving_vertices_over_1e-6": int(np.count_nonzero(distance > 1e-6)),
              "status": "motion_detected" if np.any(distance > 1e-6) else "no_motion_detected",
              "limitations": ["Reimport and vertex movement do not establish correct skinning, contact, or visual quality."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
