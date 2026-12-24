"""Check a baked prop against skinned meshes and cloth throughout a handling performance.

    python scripts/check_carried_body.py TAKE --fps 60 --output body-contact.json

TAKE contains asset.glb and handling.json. This offline replay complements the
opening and release checks. A pass covers sampled poses only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from text2model_forge.asset_language.handling_audit import (
    _Tree, _matrices, _order, _record, _rigid, _skin, _world,
)
from text2model_forge.asset_language.timing import _read


def _candidates(points, faces, low, high):
    """Cull a triangle only if all three vertices lie beyond the same box plane."""
    outside = np.zeros(len(points), dtype=np.uint8)
    for axis in range(3):
        outside |= (points[:, axis] < low[axis]).astype(np.uint8) << (axis*2)
        outside |= (points[:, axis] > high[axis]).astype(np.uint8) << (axis*2+1)
    a, b, c = faces.T
    keep = (outside[a] & outside[b] & outside[c]) == 0
    return points[faces[keep]]


def _timeline(report, fps):
    if not isinstance(fps, int) or not 1 <= fps <= 240:
        raise ValueError("expected an integer rate of 1 to 240 Hz")
    event, = [e for e in report["events"] if e["phase"] == "perform"]
    start, end = event["start"], event["end"]
    if not 0 <= start < end <= report["seconds"] or not np.isfinite(end):
        raise ValueError("invalid performance interval")
    # Include both endpoints without adding a whole sample for clock roundoff.
    count = max(1, int(np.ceil((end-start)*fps-1.e-6)))
    return np.linspace(start, end, count+1)


def check(take: Path, fps: int = 60) -> dict:
    source = (take/"asset.glb").read_bytes()
    report = json.loads((take/"handling.json").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(source).hexdigest()
    if digest != report["asset_sha256"]:
        raise ValueError("asset differs from handling receipt")
    times = _timeline(report, fps)
    clip = _read(source, report["asset"])
    nodes = clip.doc["nodes"]
    prop, = [i for i, node in enumerate(nodes) if node.get("name") == report["part"]]
    actors = [i for i, node in enumerate(nodes) if "skin" in node and "mesh" in node]
    if not actors or prop in actors:
        raise ValueError("expected a rigid prop and a skinned actor")
    keys = clip.times[clip.tracks[prop, "translation"][0]]
    if times[0] < keys[0]-1.e-6 or times[-1] > keys[-1]+1.e-6:
        raise ValueError("performance extends beyond the baked prop track")
    geometry, labels = _rigid(clip, prop)
    order = _order(geometry)
    tree = _Tree(geometry, order)
    labels = labels[order]
    low, high = tree.bounds[-1]
    centers, rotations = _world(clip, prop, times)
    vertices = np.unique(geometry.reshape(-1, 3), axis=0)
    minimum = centers[:, 1] + (rotations[:, 1] @ vertices.T).min(axis=1)
    if not np.isfinite(minimum).all():
        raise ValueError("non-finite prop coordinates")

    findings = []
    surfaces = []

    def inspect(j, world, faces, name):
        local = (world-centers[j]) @ rotations[j]
        candidates = _candidates(local, faces, low[0], high[0])
        if len(candidates):
            other = _Tree(candidates, _order(candidates))
            _record(findings, float(times[j]), tree, labels, [(name, other)])

    for i in actors:
        node = nodes[i]
        surface = f"{i}/{node.get('name', 'mesh')}"
        primitives = clip.doc["meshes"][node["mesh"]]["primitives"]
        counts = clip.doc["accessors"]
        triangles = sum(counts[p["indices"]]["count"]//3 for p in primitives)
        if not triangles:
            raise ValueError(f"empty skinned surface {surface}")
        surfaces.append(dict(name=surface, triangles=triangles))
        # Bound transient skinning allocations on dense reconstructions.
        size = max(counts[p["attributes"]["POSITION"]]["count"] for p in primitives)
        block = min(24, max(1, 1_000_000//max(size, 1)))
        for first in range(0, len(times), block):
            t = times[first:first+block]
            transforms = _matrices(clip, i, t)
            for positions, faces in _skin(clip, i, t, transforms):
                for j, xyz in enumerate(positions, first):
                    inspect(j, xyz, faces, surface)

    # Cloth is animated by morphs on the torso, with no skin of its own.
    for i, node in enumerate(nodes):
        if "skin" in node or node.get("extras", {}).get("behaviour") != "cloth":
            continue
        from text2model_forge.asset_language.performance_cape import sample_cape
        posed, faces = sample_cape(clip, i, times)
        surface = f"{i}/{node['name']}"
        surfaces.append(dict(name=surface, triangles=len(faces)))
        p, r = _world(clip, i, times)
        for j, xyz in enumerate(posed):
            inspect(j, xyz @ r[j].T + p[j], faces, surface)

    k = int(minimum.argmin())
    passed = not findings and minimum[k] >= -1.e-6
    result = dict(source="asset.glb", sha256=digest, asset=report["asset"], part=report["part"],
                  interval_s=[float(times[0]), float(times[-1])], samples=len(times), fps=fps,
                  surfaces=surfaces, prop_triangles=len(geometry), findings=findings,
                  minimum_prop_y_m=float(minimum[k]), minimum_at_s=float(times[k]),
                  hit_frames=len({f["time_s"] for f in findings}),
                  passed=bool(passed), visual_approval=False,
                  method="Sampled triangle intersections in the prop frame and minimum prop height above y=0.")
    if not passed:
        result["remedy"] = "Inspect the reported pose, adjust the carried path or grip, and rebake the take."
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = check(args.take, args.fps)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
