"""Read-only comparisons of sprite builds, including optional held-object measurements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..hashing import sha256_file
from . import packing, timing
from .syntax import read


def _triangles(clip, primitive, vertices):
    """Indexed triangles in Forge's dense GLB format."""
    if primitive.get("mode", 4) != 4:
        raise ValueError("expected triangles")
    if "indices" not in primitive:
        return vertices.reshape(-1, 3, 3)
    acc = clip.doc["accessors"][primitive["indices"]]
    view = clip.doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4"}[acc["componentType"]])
    offset = acc.get("byteOffset", 0)
    if (acc["type"] != "SCALAR" or "sparse" in acc or view.get("buffer", 0) != 0 or view.get("byteStride", dtype.itemsize) != dtype.itemsize
            or min(offset, acc["count"]) < 0 or offset + dtype.itemsize * acc["count"] > view["byteLength"]):
        raise ValueError("expected dense triangle indices")
    indices = np.frombuffer(clip.blob, dtype=dtype, count=acc["count"], offset=view.get("byteOffset", 0) + offset)
    return vertices[indices.reshape(-1, 3)]


def _surface(triangles, centre):
    """Closest surface and generalized winding number around the fist. Open meshes may give fractional winding."""
    from trimesh.triangles import closest_point

    relative = triangles - centre
    distance = np.linalg.norm(closest_point(relative, np.zeros((len(relative), 3))), axis=1).min()
    a, b, c = (relative / np.maximum(np.linalg.norm(relative, axis=2, keepdims=True), 1e-10)).transpose(1, 0, 2)
    solid_angle = 2 * np.arctan2((a * np.cross(b, c)).sum(axis=1), 1 + (a * b + b * c + c * a).sum(axis=1))
    return float(distance), float(solid_angle.sum() / (4 * np.pi))


def grips(data: bytes, model: dict) -> list[dict]:
    """Measure the nearest prop vertex to each estimated fist centre on the clip grid.

    Distance to a vertex upper-bounds distance to the surface. A large distance is a cue
    to inspect the picture. An unoccupied second hand is normal for many actions.
    """
    from scipy.spatial import cKDTree

    from ..articulation.motion import quat_to_matrix
    from .embody import FIST, GRIP, PALM

    clip = timing._read(data, model["clip"])
    nodes = clip.doc["nodes"]
    named = {node["name"]: i for i, node in enumerate(nodes) if "name" in node}
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    height = model["joints"]["height"]
    centre = GRIP.T @ (0, -PALM * height, 0)
    moments = [p for p in model["intervals"] if "contact_s" in p]
    times = np.unique(np.r_[clip.grid, [p["contact_s"] for p in moments]])

    def transform(node):
        if "matrix" in nodes[node]:
            raise ValueError("expected a TRS joint")
        turn = quat_to_matrix(clip.sample(node, "rotation", times, (0, 0, 0, 1)))
        size = clip.sample(node, "scale", times, (1, 1, 1))
        return turn * size[..., None, :], clip.sample(node, "translation", times, (0, 0, 0))

    def world(node):
        moved = np.broadcast_to(centre, (len(times), 3))
        seen = set()
        while node is not None:
            if node in seen:
                raise ValueError("cyclic skeleton")
            seen.add(node)
            turn, at = transform(node)
            moved = np.einsum("...ij,...j->...i", turn, moved) + at
            node = parent.get(node)
        return moved

    results = []
    for item in model["equipment"]:
        slot = item["slot"]
        if slot not in ("weapon", "offhand", "bow"):
            continue
        right, left = named["hand_right"], named["hand_left"]
        hand, other = (right, left) if slot == "weapon" else (left, right)
        gear = named[slot]
        if parent.get(gear) != hand:
            raise ValueError(f"{slot} is not attached to the expected hand")
        mesh = clip.doc["meshes"][nodes[gear]["mesh"]]
        parts = [(p, timing._accessor(clip.doc, clip.blob, p["attributes"]["POSITION"], "VEC3")) for p in mesh["primitives"]]
        points = np.concatenate([v for _, v in parts])
        tree = cKDTree(points)
        turn, at = transform(gear)
        scale = np.linalg.norm(turn, axis=-2)
        if not np.allclose(scale, scale[..., :1]) or np.min(scale) <= 0:
            raise ValueError(f"{slot} needs a positive uniform scale")
        inverse = turn.swapaxes(-1, -2) / scale[..., :1, None] ** 2
        local = np.einsum("...ij,...j->...i", inverse, centre - at)
        primary = np.broadcast_to(tree.query(local)[0] * scale[..., 0], times.shape)
        # Carry the other fist into hand coordinates, then into the prop.
        support = world(other)
        chain, node = [], hand
        while node is not None:
            if node in chain:
                raise ValueError("cyclic skeleton")
            chain.append(node)
            node = parent.get(node)
        for node in reversed(chain):
            rotation, offset = transform(node)
            if not np.allclose(np.linalg.norm(rotation, axis=-2), 1):
                raise ValueError("expected an unscaled skeleton")
            support = np.einsum("...ji,...j->...i", rotation, support - offset)
        secondary = tree.query(np.einsum("...ij,...j->...i", inverse, support - at))[0] * scale[..., 0]
        # A fist far from every vertex may be outside a thin shaft or buried inside a wide club.
        worst = int(primary.argmax())
        triangles = np.concatenate([_triangles(clip, p, v) for p, v in parts])
        distance, winding = _surface(triangles, np.broadcast_to(local, (len(times), 3))[worst])
        radius = height * FIST
        results.append({
            "slot": slot, "samples": len(times), "fist_radius_m": round(radius, 5),
            "sample_s": round(float(times[worst]), 6), "winding": round(winding, 4),
            "surface_m": round(distance * float(np.broadcast_to(scale[..., 0], times.shape)[worst]), 5),
            "max_vertex_distance_m": round(float(primary.max()), 5),
            "origin_drift_m": round(float(np.linalg.norm(at - np.atleast_2d(at)[0], axis=-1).max()), 5),
            "other_hand_min_m": round(float(secondary.min()), 5),
            "contact": [{"phase": p["phase"], "primary_m": round(float(primary[i]), 5), "other_m": round(float(secondary[i]), 5)}
                        for p in moments for i in [np.searchsorted(times, p["contact_s"])]],
        })
    return results


def _inside(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"{name} outside {root}")
    return target


def _compare(folder, root, member, revision, measure):
    target = _inside(root, member["to"])
    work = json.loads(_inside(folder, "sprites.json").read_text(encoding="utf-8"))
    delivered = json.loads(_inside(target, "sprites.json").read_text(encoding="utf-8"))
    expected = dict(work)
    if "portrait" in member:
        expected.pop("portrait", None)
    differences = [f"manifest.{k}" for k in sorted(expected.keys() | delivered.keys())
                   if k not in expected or k not in delivered or expected[k] != delivered[k]]
    if work["revision"] != revision:
        differences.append("program.revision")
    model = _inside(folder, "model.glb")
    if sha256_file(model) != work["model_sha256"]:
        differences.append("model.glb")
    files = {s["file"] for s in work["sheets"]} | {s["mask"] for s in work["sheets"] if s.get("mask")}
    if work.get("portrait"):
        files.add(work["portrait"])
    elif "portrait" in member:
        differences.append("missing portrait")
    if not work["sheets"]:
        differences.append("missing sheets")
    for name in sorted(files):
        source = _inside(folder, name)
        game = _inside(root, member["portrait"]) if name == work.get("portrait") and "portrait" in member else _inside(target, name)
        if not source.is_file() or not game.is_file() or sha256_file(source) != sha256_file(game):
            differences.append(name)
    row = {"differences": differences, "images": len(files), "model_sha256": work["model_sha256"], "revision": work["revision"]}
    if measure:
        meta = json.loads(_inside(folder, "model.json").read_text(encoding="utf-8"))
        if meta.get("source_sha256") != work["model_sha256"] or "model.glb" in differences:
            differences.append("unverified grip source")
        elif meta.get("kit") == "embody-v1" and meta.get("clip"):
            row["grips"] = grips(model.read_bytes(), meta)
            row["binding"] = meta["binding"]["method"]
    return row


def audit(source: Path, work: Path, out: Path, *, only=None, measure=False) -> dict:
    """Compare saved sheets and masks byte for byte, including portraits placed separately."""
    if measure:
        from importlib.util import find_spec

        if find_spec("scipy") is None:
            raise ValueError("grip measurements require scipy. Install the handling extra")
    pack, members, _ = packing.members(source)
    rows = []
    for member in members:
        name = member["name"]
        if only and name not in only:
            continue
        program = read(member["program"])
        if not program.sheets:
            continue
        _inside(out, member["to"])
        try:
            row = _compare(_inside(work, f"sprites/{name}"), out, member, program.revision, measure)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            row = {"differences": [str(error)]}
        rows.append({"name": name, **row})
    if missing := sorted(set(only or ()) - {row["name"] for row in rows}):
        raise ValueError(f"no sprite program named {', '.join(missing)}")
    if not rows:
        raise ValueError("no sprite programs to compare")
    wrong = [row["name"] for row in rows if row["differences"]]
    return {"pack": pack, "status": "mismatch" if wrong else "matched", "mismatched": wrong, "members": rows}
