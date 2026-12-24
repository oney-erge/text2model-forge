"""Measure both walks from their exported GLBs after running stills.py.

python -m scripts.hybrid_equipment.audit --sources PAIR/old --out HYBRID
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from text2model_forge.articulation.delivered import Delivered, measure
from text2model_forge.asset_language.timing import _unpack_glb


def textures(raw):
    document, blob = _unpack_glb(raw)
    result = set()
    for image in document["images"]:
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        result.add(hashlib.sha256(blob[start : start + view["byteLength"]]).hexdigest())
    return result


def check_attachment(out, path, images):
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["output_sha256"]:
        raise ValueError("Build output changed")
    if textures(raw) != images[record["body_source"]] | images[record["weapon_source"]]:
        raise ValueError("Texture bytes changed")
    report = json.loads(
        (out / "stills" / f"{path.stem}-attachment.json").read_text(encoding="utf8")
    )
    if (
        report["parent"] != record["socket"]
        or report.get("sha256") != record["output_sha256"]
    ):
        raise ValueError("Attachment evidence does not match this build")
    positions = np.array([r["position"] for r in report["samples"]])
    scales = np.array([r["scale"] for r in report["samples"]])
    result = {
        "file": path.name,
        "sha256": record["output_sha256"],
        "blender_frames": len(positions),
        "socket": record["socket"],
        "maximum_gap": report["maximum_gap"],
        "max_scale_drift": float(np.ptp(scales, axis=0).max()),
        "grip_travel_per_axis": np.ptp(positions, axis=0).tolist(),
    }
    if (
        result["maximum_gap"] > 1e-5
        or result["max_scale_drift"] > 1e-5
        or max(result["grip_travel_per_axis"]) < 0.01
    ):
        raise ValueError("Attachment moved off the hand or did not move")
    return result


def audit(sources, out):
    images = {}
    for path in sources.glob("*-raw.glb"):
        raw = path.read_bytes()
        images[hashlib.sha256(raw).hexdigest()] = textures(raw)
    for path in sorted(out.glob("*.glb")):
        attachment = check_attachment(out, path, images)
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if "parent_revision" in record:
            base = json.loads(
                (out / f"{record['asset']}.json").read_text(encoding="utf8")
            )
            if (
                base["revision"] != record["parent_revision"]
                or base["body_buffer_sha256"] != record["body_buffer_sha256"]
            ):
                raise ValueError("Edit did not preserve the original animated body")
            continue
        old = sources / path.name
        asset = Delivered(path)
        frames = asset.frames("walk", 31)
        floor = frames[:, :, 1].min(axis=1)
        info = {
            "old_sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
            "old_including_held_item_worst_stretch": measure(old, carried=False)[
                "worst_stretch"
            ],
            "new_body_only_worst_stretch": measure(path, carried=False)[
                "worst_stretch"
            ],
            "method": "Worst fraction of edges stretched over twice their original length across "
            "24 equally spaced times. Different motion, body topology and rig. Equipment now separate.",
            "floor_y_range_for_31_samples": [float(floor.min()), float(floor.max())],
            "loop_end_max_gap": float(
                np.max(np.linalg.norm(frames[-1] - frames[0], axis=1))
            ),
            "motion_offset_max": float(
                np.max(np.linalg.norm(frames[8] - frames[0], axis=1))
            ),
            "body_triangles": len(asset.triangles),
            "attachment": attachment,
        }
        (out / f"{path.stem}-deformation.json").write_text(
            json.dumps(info, indent=2), encoding="utf8"
        )
        print(
            path.name,
            info["old_including_held_item_worst_stretch"],
            info["new_body_only_worst_stretch"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    audit(options.sources, options.out)
