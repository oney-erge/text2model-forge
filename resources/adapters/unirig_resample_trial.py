"""Resample real UniRig predictions to its simplified input mesh for diagnosis.

Inputs are trusted local UniRig NPZ artifacts, which contain pickle-backed
parent lists. This creates a new experimental asset and does not transfer
weights to the original high-resolution mesh or qualify an animation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--skeleton", type=Path, required=True)
    parser.add_argument("--skin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    sys.path.insert(0, str(args.source.resolve()))
    from src.system.skin import reskin
    with np.load(args.skeleton, allow_pickle=True) as skeleton, np.load(args.skin, allow_pickle=False) as skin:
        vertices = np.asarray(skeleton["vertices"], dtype=np.float32)
        faces = np.asarray(skeleton["faces"], dtype=np.int64)
        joints = np.asarray(skeleton["joints"], dtype=np.float32)
        tails = np.asarray(skeleton["tails"], dtype=np.float32)
        parents = [None if value is None else int(value) for value in skeleton["parents"]]
        samples = np.asarray(skin["vertices"], dtype=np.float32)
        sample_weights = np.asarray(skin["skin"], dtype=np.float32)
        skin_joints = np.asarray(skin["joints"], dtype=np.float32)
    if sample_weights.shape != (len(samples), len(joints)) or not np.isfinite(sample_weights).all():
        raise ValueError("sampled skin weights do not match the predicted graph")
    if skin_joints.shape != joints.shape or not np.allclose(skin_joints, joints, atol=1e-4, rtol=0):
        raise ValueError("skin and skeleton joint coordinates disagree")
    weights = reskin(sampled_vertices=samples, vertices=vertices, parents=parents, faces=faces,
                     sampled_skin=sample_weights, sample_method="median", alpha=2.0, threshold=0.03)
    if not np.isfinite(weights).all() or np.any(weights < -1e-6) or not np.allclose(weights.sum(axis=1), 1, atol=1e-4):
        raise ValueError("resampled skin contains invalid or unnormalized weights")
    # Preserve the raw model resampling. Blender/glTF influence limits must be
    # measured and recorded as a separate transformation by the exporter.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, vertices=vertices, faces=faces, joints=joints, tails=tails,
                            parents=np.array([-1 if p is None else p for p in parents], dtype=np.int32), weights=weights)
    report = {"skeleton_sha256": hashlib.sha256(args.skeleton.read_bytes()).hexdigest(),
              "skin_sha256": hashlib.sha256(args.skin.read_bytes()).hexdigest(),
              "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
              "vertices": len(vertices), "bones": len(joints),
              "max_influences_over_1e-6": int(np.max((weights > 1e-6).sum(axis=1))),
              "limitations": ["Weights apply to the supplied model-input mesh and coordinate system; no transfer is established.",
                              "No semantic labels, attachment correctness, deformation or export quality established."]}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
