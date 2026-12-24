"""Extract named, metric observations from an animated GLB for Forge calibration.

Use --marker NAME NODE for a joint center, --offset NAME NODE X Y Z for a
virtual marker in node-local metres and --vertex NAME NODE PRIMITIVE INDEX
for a measured skinned vertex. The latter includes exported morph targets.
--bind NAME NODE MARKER follows a local point initially coincident with
MARKER. This separates rigid bone travel from skin corrections.
Output axes are Forge Z-up. --origin subtracts a single rest position, never
motion. --fit PIVOT TIP ANCHOR... can be repeated for independent hinges.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from text2model_forge.asset_language.handling import _world
from text2model_forge.asset_language.handling_audit import _matrices
from text2model_forge.asset_language.joint_observations import fit_hinge
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.timing import _read
from text2model_forge.hashing import sha256_bytes


def _interval(clip, digest, interval, event, receipt):
    if event is not None:
        if receipt is None or interval is not None:
            raise ValueError("use either an interval or a named event with its receipt")
        if (receipt.get("asset_sha256") != digest
                or receipt.get("asset") != clip.doc["animations"][clip.index]["name"]):
            raise ValueError("receipt does not describe this GLB and clip")
        matches = [e for e in receipt["events"] if e["phase"] == event]
        if len(matches) != 1:
            raise ValueError("expected exactly one matching event")
        interval = [matches[0]["start"], matches[0]["end"]]
    elif receipt is not None:
        raise ValueError("a receipt requires --event")
    if interval is None:
        interval = [clip.grid[0], clip.grid[-1]]
    start, end = map(float, interval)
    if not (clip.grid[0]-1.e-6 <= start < end <= clip.grid[-1]+1.e-6):
        raise ValueError("time interval outside animation")
    return start, end


def _node(nodes, name):
    ids = [i for i, n in enumerate(nodes) if n.get("name") == name]
    if len(ids) != 1:
        raise ValueError(f"expected one node named {name}")
    return ids[0]


def _surface(clip, node, times, primitive, index):
    from scripts.check_handle_contact import _points, _rows

    doc = clip.doc
    owner = doc["nodes"][node]
    prim = doc["meshes"][owner["mesh"]]["primitives"][primitive]
    attrs = prim["attributes"]
    if primitive < 0 or not 0 <= index < doc["accessors"][attrs["POSITION"]]["count"]:
        raise ValueError("invalid vertex or primitive")
    if "skin" not in owner or "JOINTS_1" in attrs or "weights" in owner:
        raise ValueError("expected a skinned vertex with up to four weights and mesh-level morph defaults")
    rows = _rows(clip, node, prim, np.array([index]))
    if not np.isclose(rows[3].sum(), 1., atol=1.e-5):
        raise ValueError("non-normalized vertex weights")
    # Bound temporary joint storage for a long observation interval.
    return np.vstack([_points(clip, rows, t, _matrices(clip, node, t))[:, 0]
                      for t in np.array_split(times, (len(times)+63)//64)])


def observe(source: bytes, clip_name: str, *, markers=(), offsets=(), vertices=(), bindings=(), interval=None,
            event=None, receipt=None, samples=33, origin=None, fits=()):
    """Sample unscaled TRS nodes in a named STEP or LINEAR glTF animation."""
    if not 1 <= len(markers)+len(offsets)+len(vertices)+len(bindings) <= 160 or not 4 <= samples <= 4096:
        raise ValueError("expected 1–160 markers and 4–4096 samples")
    digest = sha256_bytes(source)
    clip = _read(source, clip_name)
    start, end = _interval(clip, digest, interval, event, receipt)
    times = np.linspace(start, end, samples)
    nodes = clip.doc["nodes"]
    children = [child for n in nodes for child in n.get("children", [])]
    if len(children) != len(set(children)):
        raise ValueError("ambiguous GLB joint parents")
    trajectories, definitions, poses = {}, {}, {}
    for mode, rows in (("joint", markers), ("offset", offsets), ("vertex", vertices), ("bind", bindings)):
        for name, joint, *args in rows:
            if name in trajectories or not re.fullmatch("[a-z][a-z0-9_.-]{0,47}", name):
                raise ValueError(f"invalid or duplicate marker {name}")
            idx = _node(nodes, joint)
            if mode == "vertex":
                params = list(map(int, args))
                xyz = _surface(clip, idx, times, *params)
            else:
                if idx not in poses:
                    poses[idx] = _world(clip, idx, times)
                xyz, rotation = poses[idx]
                if mode == "bind":
                    if args[0] not in trajectories:
                        raise ValueError("a rigid binding needs a previously defined marker")
                    initial = trajectories[args[0]][0] @ BASIS
                    params = (rotation[0].T @ (initial-xyz[0])).tolist()
                else:
                    params = list(map(float, args))
                if mode in ("offset", "bind"):
                    if not np.allclose(nodes[idx].get("scale", [1.]*3), 1.):
                        raise ValueError("offset needs a unit-scale frame")
                    xyz = xyz + rotation @ np.asarray(params)
            if not np.isfinite(xyz).all():
                raise ValueError("non-finite GLB observation")
            trajectories[name] = xyz @ BASIS.T
            definitions[name] = dict(mode=mode, node=joint, parameters=params)
            if mode == "bind":
                error = np.linalg.norm(trajectories[name]-trajectories[args[0]], axis=1)
                definitions[name].update(reference=args[0], max_separation_m=float(error.max()))
    if origin is not None:
        if origin not in trajectories:
            raise ValueError("unknown origin marker")
        delta = trajectories[origin][0]
        trajectories = {k: v-delta for k, v in trajectories.items()}
    frames = [{k: v[i].tolist() for k, v in trajectories.items()} for i in range(samples)]
    fitted = {}
    for spec in fits:
        if len(spec) < 5:
            raise ValueError("fit needs a pivot, distal marker and at least three anchors")
        pivot, tip, *anchors = spec
        if pivot in fitted:
            raise ValueError("duplicate hinge fit")
        try:
            fit = fit_hinge(frames, anchors=anchors, pivot=pivot, tip=tip)
        except ValueError as exc:
            raise ValueError(f"{pivot}: {exc}") from exc
        fitted[pivot] = dict(tip=tip, anchors=anchors, **fit)
    return dict(format="named3d", frames=frames, times_s=times.tolist(), fits=fitted,
                provenance=dict(source="GLB playback", source_sha256=digest, clip=clip_name, event=event,
                                units="metres", basis="Forge Z up", rest_origin=origin, markers=definitions),
                visual_approval=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("glb", type=Path)
    p.add_argument("--clip", required=True)
    p.add_argument("--marker", action="append", nargs=2, default=[], metavar=("NAME", "NODE"))
    p.add_argument("--offset", action="append", nargs=5, default=[], metavar=("NAME", "NODE", "X", "Y", "Z"))
    p.add_argument("--vertex", action="append", nargs=4, default=[], metavar=("NAME", "NODE", "PRIMITIVE", "INDEX"))
    p.add_argument("--bind", action="append", nargs=3, default=[], metavar=("NAME", "NODE", "MARKER"))
    p.add_argument("--samples", type=int, default=33)
    p.add_argument("--origin")
    p.add_argument("--fit", action="append", nargs="+", default=[], metavar="MARKER")
    p.add_argument("--interval", nargs=2, type=float)
    p.add_argument("--event")
    p.add_argument("--receipt", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        data = observe(args.glb.read_bytes(), args.clip, markers=args.marker, offsets=args.offset,
                       vertices=args.vertex, bindings=args.bind, interval=args.interval, event=args.event,
                       receipt=json.loads(args.receipt.read_bytes()) if args.receipt else None,
                       samples=args.samples, origin=args.origin, fits=args.fit)
        result = json.dumps(data, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as fp:
            fp.write(result+"\n")
    except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
        p.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
