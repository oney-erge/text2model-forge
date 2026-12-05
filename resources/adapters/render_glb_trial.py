"""Render a GLB as isolated multi-view evidence; no qualification is implied."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_worker as worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.output_dir.exists():
        raise ValueError("output directory must be new")
    if not args.input.is_file():
        raise ValueError("GLB input does not exist")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes or not any(len(obj.data.polygons) for obj in meshes):
        raise ValueError("GLB has no renderable mesh")
    args.output_dir.mkdir(parents=True)
    rendered = worker.render_diagnostics(args.output_dir, "candidate", size=args.size, render_materials=True)
    report = {"source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "mesh_objects": len(meshes), "vertices": sum(len(obj.data.vertices) for obj in meshes),
              "faces": sum(len(obj.data.polygons) for obj in meshes),
              "armatures": len([obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]),
              "views": [path.name for path in rendered], "status": "rendered_unqualified"}
    (args.output_dir / "render.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
