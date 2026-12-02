"""Apply an exactly matching, UV-unwrapped textured GLB to a loaded Blender master.

The target mesh, vertex groups, armature and actions remain in the master. Any
unmatched or ambiguous triangle aborts before an output file is published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uv_transfer_math import match_uvs


def arguments():
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--textured-glb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pose-action", default="idle")
    parser.add_argument("--pose-frame", type=int, default=1)
    return parser.parse_args(raw)


def arrays(obj, *, evaluated: bool):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    item = obj.evaluated_get(depsgraph) if evaluated else obj
    mesh = item.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph) if evaluated else item.data
    try:
        if len(mesh.vertices) != len(obj.data.vertices) or len(mesh.loops) != len(obj.data.loops):
            raise RuntimeError(f"Evaluated topology changed for {obj.name}")
        if len(mesh.loops) != 3 * len(mesh.polygons):
            raise RuntimeError(f"Texture transfer requires triangles: {obj.name}")
        counts = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", counts)
        if not np.all(counts == 3):
            raise RuntimeError(f"Texture transfer requires triangles: {obj.name}")
        positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", positions)
        matrix = np.asarray(item.matrix_world, dtype=np.float64)
        positions = positions.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        vertices = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", vertices)
        return positions, vertices.reshape(-1, 3)
    finally:
        if evaluated:
            item.to_mesh_clear()


def main():
    args = arguments()
    if not args.textured_glb.is_file():
        raise FileNotFoundError(args.textured_glb)
    targets = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render]
    if not targets or len({obj.data.as_pointer() for obj in targets}) != len(targets):
        raise RuntimeError("Expected renderable meshes with independent mesh data")
    rig = bpy.data.objects.get("Text2ModelShortBipedRig")
    if rig is not None:
        action = next((item for item in bpy.data.actions if item.name.lower() == args.pose_action.lower()), None)
        if action is None:
            raise RuntimeError(f"Pose action not found: {args.pose_action}")
        rig.animation_data_create()
        rig.animation_data.action = action
    bpy.context.scene.frame_set(args.pose_frame)
    bpy.context.view_layer.update()
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(args.textured_glb.resolve()))
    added = [obj for obj in bpy.context.scene.objects if obj not in before]
    sources = [obj for obj in added if obj.type == "MESH"]
    if len(sources) != 1:
        raise RuntimeError(f"Expected one textured source mesh, found {len(sources)}")
    source = sources[0]
    if not source.data.uv_layers.active or len(source.data.materials) != 1:
        raise RuntimeError("Textured source needs one material and an active UV map")
    source_positions, source_faces = arrays(source, evaluated=False)
    if sum(len(obj.data.polygons) for obj in targets) != len(source_faces):
        raise RuntimeError("Texture source triangle count differs from the original master")
    uv = np.empty(len(source.data.loops) * 2, dtype=np.float32)
    source.data.uv_layers.active.data.foreach_get("uv", uv)
    source_uv = uv.reshape(-1, 3, 2)
    # Calculate and validate all mappings before mutating any target.
    mappings = []
    all_source_faces = []
    for target in targets:
        positions, faces = arrays(target, evaluated=True)
        mapped, source_ids = match_uvs(positions, faces, source_positions, source_faces, source_uv,
                                       return_indices=True)
        mappings.append((target, mapped))
        all_source_faces.append(source_ids)
    used = np.concatenate(all_source_faces)
    if len(np.unique(used)) != len(source_faces):
        raise RuntimeError("UV transfer refused: source triangles were reused or omitted")
    material = source.data.materials[0]
    for node in material.node_tree.nodes if material.use_nodes else []:
        if node.bl_idname == "ShaderNodeUVMap":
            node.uv_map = "Text2ModelReferenceUV"
    for target, mapped in mappings:
        existing = target.data.uv_layers.get("Text2ModelReferenceUV")
        if existing is not None:
            target.data.uv_layers.remove(existing)
        layer = target.data.uv_layers.new(name="Text2ModelReferenceUV")
        target.data.uv_layers.active = layer
        layer.data.foreach_set("uv", mapped.ravel())
        target.data.materials.clear()
        target.data.materials.append(material)
        target.data.polygons.foreach_set("material_index", np.zeros(len(target.data.polygons), dtype=np.int32))
    for image in bpy.data.images:
        if image.source == "FILE" and image.has_data and not image.packed_file:
            image.pack()
    for obj in added:
        bpy.data.objects.remove(obj, do_unlink=True)
    if rig is not None:
        rig.animation_data.action = None
    bpy.context.scene.frame_set(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()))
    report = {"schema_version": 1, "method": "exact_triangle_uv_transfer_v1",
              "textured_sha256": hashlib.sha256(args.textured_glb.read_bytes()).hexdigest(),
              "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
              "objects": {target.name: {"vertices": len(target.data.vertices), "triangles": len(target.data.polygons)}
                          for target, _ in mappings}, "automatic_gate_passed": True}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
