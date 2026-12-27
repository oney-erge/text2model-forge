"""Read-only comparisons of sprite builds, including optional held-object measurements."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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
    default = GRIP.T @ (0, -PALM * height, 0)
    centres = model.get("hands", {}).get("centres_m", {})
    right_centre, left_centre = (np.asarray(centres.get(side, default)) for side in ("right", "left"))
    moments = [p for p in model["intervals"] if "contact_s" in p]
    times = np.unique(np.r_[clip.grid, [p["contact_s"] for p in moments]])

    def transform(node):
        if "matrix" in nodes[node]:
            raise ValueError("expected a TRS joint")
        turn = quat_to_matrix(clip.sample(node, "rotation", times, (0, 0, 0, 1)))
        size = clip.sample(node, "scale", times, (1, 1, 1))
        return turn * size[..., None, :], clip.sample(node, "translation", times, (0, 0, 0))

    def world(node, centre):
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
        centre, support_centre = (right_centre, left_centre) if slot == "weapon" else (left_centre, right_centre)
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
        support = world(other, support_centre)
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


def review(rows):
    """Six largest excursions in units of the estimated fist radius. These need a look, not an automatic redraw."""
    ranked = []
    for row in rows:
        for g in row.get("grips", ()):
            radius = g["fist_radius_m"]
            score = max(g["surface_m"], g["origin_drift_m"]) / radius
            if score > 1:
                ranked.append({"name": row["name"], "slot": g["slot"], "radii": round(score, 3),
                               "surface_m": g["surface_m"], "fist_radius_m": radius, "origin_drift_m": g["origin_drift_m"]})
    return sorted(ranked, key=lambda r: -r["radii"])[:6]


def _image_difference(source, game):
    if not source.is_file():
        return "missing_work"
    if not game.is_file():
        return "missing_delivery"
    if sha256_file(source) == sha256_file(game):
        return None
    try:
        with Image.open(source) as left, Image.open(game) as right:
            if left.size == right.size and left.convert("RGBA").tobytes() == right.convert("RGBA").tobytes():
                return "encoding"
    except (OSError, ValueError):
        return "unreadable_image"
    return "pixels"


def _manifest_changes(work, delivered):
    fields = {k for k in work.keys() | delivered.keys() if k not in work or k not in delivered or work[k] != delivered[k]}
    changes = {}
    if "revision" in fields:
        changes["revision"] = ["manifest.revision"]
    if "sheets" in fields:
        def layout(doc):
            return [{k: v for k, v in sheet.items() if k not in ("alone", "loose")} for sheet in doc.get("sheets", [])]

        if layout(work) == layout(delivered):
            fields.remove("sheets")
            changes["measurements"] = ["manifest.sheets"]
    for k in sorted(fields - {"revision"}):
        group = "measurements" if k in ("measured_from", "faults") else "fingerprint" if k == "made_from" else "manifest"
        changes.setdefault(group, []).append(f"manifest.{k}")
    return changes


def _compare(folder, root, member, revision, measure):
    target = _inside(root, member["to"])
    source_manifest = _inside(folder, "sprites.json")
    destination_manifest = _inside(target, "sprites.json")
    if not source_manifest.is_file():
        return {"differences": ["sprites.json"], "changes": {"missing_work": ["sprites.json"]}}
    work = json.loads(source_manifest.read_text(encoding="utf-8"))
    expected = dict(work)
    if "portrait" in member:
        expected.pop("portrait", None)
    if destination_manifest.is_file():
        changes = _manifest_changes(expected, json.loads(destination_manifest.read_text(encoding="utf-8")))
    else:
        changes = {"missing_delivery": ["sprites.json"]}
    if work["revision"] != revision:
        changes.setdefault("revision", []).append("program.revision")
    model = _inside(folder, "model.glb")
    if not model.is_file():
        changes.setdefault("missing_work", []).append("model.glb")
    elif sha256_file(model) != work["model_sha256"]:
        changes["model"] = ["model.glb"]
    files = {s["file"] for s in work["sheets"]} | {s["mask"] for s in work["sheets"] if s.get("mask")}
    if work.get("portrait"):
        files.add(work["portrait"])
    elif "portrait" in member:
        changes.setdefault("missing_work", []).append("missing portrait")
    if not work["sheets"]:
        changes.setdefault("missing_work", []).append("missing sheets")
    for name in sorted(files):
        source = _inside(folder, name)
        game = _inside(root, member["portrait"]) if name == work.get("portrait") and "portrait" in member else _inside(target, name)
        if difference := _image_difference(source, game):
            changes.setdefault(difference, []).append(name)
    row = {"images": len(files), "model_sha256": work["model_sha256"], "revision": work["revision"]}
    if measure:
        try:
            meta = json.loads(_inside(folder, "model.json").read_text(encoding="utf-8"))
            if meta.get("source_sha256") != work["model_sha256"] or "model" in changes or not model.is_file():
                changes.setdefault("model", []).append("unverified grip source")
            elif meta.get("kit") == "embody-v1" and meta.get("clip"):
                row["grips"] = grips(model.read_bytes(), meta)
                row["binding"] = meta["binding"]["method"]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            changes["grip_error"] = [str(error)]
    if "measurements" in changes and set(changes) <= {"measurements", "fingerprint"}:
        changes["measurements_only"] = changes.pop("measurements") + changes.pop("fingerprint", [])
    return {**row, "differences": [item for group in changes.values() for item in group], "changes": changes}


def _contacts(folder, name, directions, pixels):
    """Keep the foot position and requested scale fixed across each contact. Never wrap a one-shot."""
    from .look_pages import _cell
    from .sheet_facts import frames_of

    manifest = json.loads(_inside(folder, "sprites.json").read_text(encoding="utf-8"))
    moves = [s for s in manifest["sheets"] if s.get("contact") is not None]
    order = directions or list(dict.fromkeys(s["direction"] for s in moves))
    for action in dict.fromkeys(s["sheet"] for s in moves):
        for direction in order:
            sheet = next((s for s in moves if s["sheet"] == action and s["direction"] == direction), None)
            info = {"sheet": action, "direction": direction}
            title = f"{name}   {action}   {direction}"
            if sheet is None:
                yield {**info, "missing": True}, _cell(Image.new("RGB", (320, pixels), "#34383d"), title, ["Missing direction"], "")
                continue
            _inside(folder, sheet["file"])
            frames = frames_of(folder, sheet)
            index = sheet["contact"]
            if not 0 <= index < len(frames):
                raise ValueError(f"{title} contact outside sheet")
            visible = {v["part"]: v["share"][index] for v in sheet.get("seen", [])}
            body = manifest.get("body_m")
            scale = f"{pixels}px body" if body else "native size"
            ratio = pixels / (sheet.get("pixels_per_metre", manifest["pixels_per_metre"]) * body) if body else 1
            width, height = [max(1, round(n * ratio)) for n in frames[index].size]
            if width * height > 4000000:
                raise ValueError(f"{title} preview too large")
            strip = Image.new("RGB", (3 * (width + 4), height + 4), "#34383d")
            ImageDraw.Draw(strip).rectangle((width + 4, 0, width * 2 + 7, height + 3), fill="#554d3e")
            for k in range(3):
                i = index + k - 1
                if sheet["loop"] or 0 <= i < len(frames):
                    frame = frames[i % len(frames)].resize((width, height), Image.Resampling.LANCZOS)
                    strip.paste(frame, (k * (width + 4) + 2, 2), frame)
            notes = [f"{scale} | before / contact / after", *(f"{k} visible at contact: {v:.0%}" for k, v in visible.items())]
            yield {**info, "contact": index, "visible": visible}, _cell(strip, title, notes, "")


def audit(source: Path, work: Path, out: Path, *, only=None, measure=False, contacts: Path | None = None, directions=None, body_pixels=76, production: Path | None = None) -> dict:
    """Compare saved sheets and masks byte for byte, including portraits placed separately."""
    if measure:
        from importlib.util import find_spec

        if find_spec("scipy") is None:
            raise ValueError("grip measurements require scipy. Install the handling extra")
    pack, members, _ = packing.members(source)
    if production:
        from .production import Profile

        profile = Profile.model_validate_json(production.read_bytes())
    if contacts:
        if not 8 <= body_pixels <= 512 or any(contacts.resolve().is_relative_to(p.resolve()) for p in (work, out)):
            raise ValueError("choose 8 to 512 body pixels and a new folder outside work and delivery")
        if contacts.exists():
            raise FileExistsError(contacts)
    rows, cells = [], []
    for member in members:
        name = member["name"]
        if only and name not in only:
            continue
        program = read(member["program"])
        if production:
            program = profile.apply(name, program)
        if not program.sheets:
            continue
        _inside(out, member["to"])
        try:
            row = _compare(_inside(work, f"sprites/{name}"), out, member, program.revision, measure)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            row = {"differences": [str(error)], "changes": {"error": [str(error)]}}
        if contacts and "images" in row:
            try:
                panels = list(_contacts(_inside(work, f"sprites/{name}"), name, directions, body_pixels))
                row["contacts"] = [info for info, _ in panels]
                cells.extend(cell for _, cell in panels)
            except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as error:
                row["contact_error"] = str(error)
        rows.append({"name": name, **row})
    if missing := sorted(set(only or ()) - {row["name"] for row in rows}):
        raise ValueError(f"no sprite program named {', '.join(missing)}")
    if not rows:
        raise ValueError("no sprite programs to compare")
    wrong = [row["name"] for row in rows if row["differences"]]
    result = {"pack": pack, "status": "mismatch" if wrong else "matched", "mismatched": wrong,
              "categories": dict(Counter(k for r in rows for k in r["changes"])), "members": rows}
    if measure:
        result["review"] = review(rows)
    if contacts:
        from .look_pages import _pages

        contacts.mkdir(parents=True, exist_ok=False)
        result["pages"] = _pages(cells, contacts, "contacts")
    return result
