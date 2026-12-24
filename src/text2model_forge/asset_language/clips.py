"""Create independently callable clips from an authored performance."""

from __future__ import annotations

import copy
import hashlib

import numpy as np

from .program import Program
from .timing import _pack_glb, _read


def split(program: Program, source: bytes, *, clip: str, root: str | None = None,
          horizontal_axes: str = "xz", in_place: bool = False):
    from .bindings import verify_weapon_motion

    original = _read(source, clip)
    verify_weapon_motion(program, original.doc, clip=clip)
    phases, duration = program.motion_phases()
    if abs(original.grid[-1] - duration) > 1e-5 or abs(original.grid[0]) > 1e-6:
        raise ValueError("animation clock does not match the authored program")
    metadata = original.doc["animations"][original.index].get("extras", {})
    if metadata.get("motion_phases") != [p.model_dump(mode="json") for p in phases]:
        raise ValueError("animation does not carry this program's phase intent")
    if metadata.get("program_revision", program.revision) != program.revision:
        raise ValueError("animation belongs to a different program revision")
    if any(mode != "LINEAR" for _, _, mode in original.tracks.values()):
        raise ValueError("clip extraction requires linear TRS tracks")
    doc = copy.deepcopy(original.doc)
    blob = bytearray(original.blob)
    root_node = None
    if root:
        matches = [i for i, node in enumerate(doc["nodes"]) if node.get("name") == root]
        if len(matches) != 1 or (matches[0], "translation") not in original.tracks:
            raise ValueError("root needs a unique translation track")
        root_node = matches[0]
    elif in_place:
        raise ValueError("in-place extraction requires the root node")
    axes = [0, 2] if horizontal_axes == "xz" else [0, 1]

    def store(values, kind):
        values = np.asarray(values, dtype="<f4")
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": values.nbytes})
        blob.extend(values.tobytes())
        entry = {"bufferView": view, "componentType": 5126, "count": len(values), "type": kind}
        if kind == "SCALAR":
            entry.update(min=[float(values.min())], max=[float(values.max())])
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    names = {animation.get("name") for animation in doc["animations"]}
    receipts = []
    for phase in phases:
        name = f"{clip}.{phase.name}"
        if name in names:
            raise ValueError(f"clip already exists: {name}")
        names.add(name)
        start, end = phase.start_fraction * duration, phase.end_fraction * duration
        grid = original.grid
        times = np.unique(np.r_[start, grid[(grid > start + 1e-6) & (grid < end - 1e-6)], end])
        local = times - start
        clock = store(local, "SCALAR")
        anim = {"name": name, "channels": [], "samplers": []}
        receipt = {"clip": name, "action": phase.intent.action, "target": phase.intent.target,
                   "start": start, "end": end, "duration_seconds": end - start,
                   "root_policy": "in_place" if in_place else "relative" if root else "original"}
        for node, path in original.tracks:
            values = original.sample(node, path, times, ())
            if node == root_node and path == "translation":
                values = values.copy()
                offsets = values[:, axes] - values[0, axes]
                receipt["horizontal_axes"] = horizontal_axes
                receipt["root_motion_local"] = np.column_stack((local, offsets)).tolist()
                vectors = np.zeros((len(local), 3))
                vectors[:, axes] = offsets
                receipt["root_motion_samples"] = [{"time": float(t), "x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
                                                  for t, v in zip(local, vectors)]
                receipt["root_delta_horizontal_m"] = float(np.linalg.norm(offsets[-1]))
                base = np.array(doc["nodes"][node].get("translation", [0., 0., 0.]))[axes]
                values[:, axes] = base if in_place else base + offsets
            anim["channels"].append({"sampler": len(anim["samplers"]), "target": {"node": node, "path": path}})
            if path == "weights":
                output = store(values.reshape(-1), "SCALAR")
            else:
                output = store(values, "VEC4" if path == "rotation" else "VEC3")
            anim["samplers"].append({"input": clock, "output": output,
                                     "interpolation": "LINEAR"})
        anim["extras"] = {"source_program_revision": program.revision, "phase": phase.model_dump(mode="json"),
                          "root_policy": receipt["root_policy"]}
        if program.tracks:
            # Preserve full context since travel and hinge state can depend on earlier phases.
            anim["extras"]["source_tracks"] = metadata["tracks"]
        doc["animations"].append(anim)
        receipts.append(receipt)
    doc["buffers"][0]["byteLength"] = len(blob)
    result = _pack_glb(doc, blob)
    for item in receipts:
        decoded = _read(result, item["clip"])
        if abs(decoded.grid[-1] - item["duration_seconds"]) > 1e-5:
            raise ValueError("exported phase duration changed")
    return result, {"status": "unreviewed_clips", "sha256": hashlib.sha256(result).hexdigest(),
                    "source_sha256": hashlib.sha256(source).hexdigest(), "clips": receipts}
