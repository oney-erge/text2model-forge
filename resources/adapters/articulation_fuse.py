"""Fuse a rigged asset into one statue for the fused-statue benchmark (plan §4, proof set).

Run: blender --background --factory-startup --python articulation_fuse.py -- --rig RIG.npz --out STATUE.npz
     [--voxel 0.008] [--pose-props]

RIG.npz is an ``articulation_blend_export.py`` export (vertices, faces, ...). All meshes are joined
and voxel-remeshed into one watertight surface at about a generator's resolution, the way
image-to-3D output welds a sword to its hand and a cape to its back. The statue's vertices go to
STATUE.npz; labels and weights are carried over in Python (``learn.autolabel.transfer_labels``).
No rendering: CPU only.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voxel", type=float, default=0.008, help="voxel size as a fraction of the asset's height")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.out.exists():
        raise ValueError("output already exists")
    data = np.load(args.rig, allow_pickle=False)
    vertices, faces = data["vertices"].astype(float), data["faces"].astype(int)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    mesh = bpy.data.meshes.new("statue")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("statue", mesh)
    bpy.context.scene.collection.objects.link(obj)
    height = float(np.ptp(vertices, axis=0).max()) or 1.0
    modifier = obj.modifiers.new("fuse", "REMESH")
    modifier.mode = "VOXEL"
    modifier.voxel_size = args.voxel * height
    modifier.use_smooth_shade = True
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    fused = evaluated.to_mesh()
    fused.calc_loop_triangles()
    co = np.empty(len(fused.vertices) * 3)
    fused.vertices.foreach_get("co", co)
    tris = np.empty(len(fused.loop_triangles) * 3, dtype=np.int64)
    fused.loop_triangles.foreach_get("vertices", tris)
    evaluated.to_mesh_clear()
    np.savez_compressed(args.out, vertices=co.reshape(-1, 3), faces=tris.reshape(-1, 3))
    report = {"statue": str(args.out), "source": str(args.rig), "voxel_fraction": args.voxel,
              "vertices": int(len(co) // 3), "triangles": int(len(tris) // 3), "source_vertices": int(len(vertices))}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
