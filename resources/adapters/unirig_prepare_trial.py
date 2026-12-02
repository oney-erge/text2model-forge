"""Prepare a frozen, triangulated Blender-space mesh for a UniRig comparison.

This mirrors UniRig's mesh preprocessing and emits a separate dataset; it
does not change the source mesh or mark the resulting rig as qualified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True, help="NPZ containing xyz and faces in Blender world coordinates")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-faces", type=int, help="Optional face limit; fail if simplification damages topology")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("output directory must be new")
    if args.target_faces is not None and args.target_faces < 100:
        raise ValueError("target face count must be at least 100")
    with np.load(args.mesh, allow_pickle=False) as data:
        vertices, faces = data["xyz"], data["faces"]
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("source vertices must be finite N x 3 coordinates")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("source faces must be valid nonempty triangle indices")
    def topology(candidate):
        ordered = np.sort(np.asarray(candidate.faces), axis=1)
        return {"duplicate_faces": int(len(ordered) - len(np.unique(ordered, axis=0))),
                "watertight": bool(candidate.is_watertight),
                "components": len(candidate.split(only_watertight=False))}

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    before = topology(mesh)
    simplified = args.target_faces is not None and len(mesh.faces) > args.target_faces
    if simplified:
        import fast_simplification
        points, triangles = fast_simplification.simplify(np.asarray(mesh.vertices), np.asarray(mesh.faces),
                                                        target_count=args.target_faces)
        mesh = trimesh.Trimesh(vertices=points, faces=triangles, process=False)
    after = topology(mesh)
    args.output_dir.mkdir(parents=True)
    report_path = args.output_dir / "preprocessing.json"
    record = {"source_sha256": hashlib.sha256(args.mesh.read_bytes()).hexdigest(), "source_vertices": len(vertices),
              "source_faces": len(faces), "result_vertices": len(mesh.vertices), "result_faces": len(mesh.faces),
              "method": "fast_simplification" if simplified else "original topology",
              "source_topology": before, "result_topology": after,
              "limitations": ["Topology checks cannot establish anatomical or motion suitability.",
                              "Source NPZ coordinates must match Blender world space."]}
    if (after["duplicate_faces"] > before["duplicate_faces"] or
            (before["watertight"] and not after["watertight"]) or after["components"] > before["components"]):
        record["status"] = "rejected_topology_regression"
        report_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise ValueError(f"simplification damaged topology; details saved to {report_path}")
    dataset = args.output_dir / "asset"
    dataset.mkdir()
    np.savez(dataset / "raw_data.npz", vertices=np.asarray(mesh.vertices, dtype=np.float32),
             vertex_normals=np.asarray(mesh.vertex_normals, dtype=np.float32), faces=np.asarray(mesh.faces, dtype=np.int64),
             face_normals=np.asarray(mesh.face_normals, dtype=np.float32), joints=None, skin=None, parents=None,
             names=None, matrix_local=None, tails=None, no_skin=None, path=None, cls=None)
    (args.output_dir / "items.txt").write_text("asset\n", encoding="utf-8")
    record["status"] = "prepared"
    if simplified:
        record["limitations"].append("Weights on simplified geometry require correspondence before transfer to the original.")
    report_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
