"""Sample Blender's evaluated skin. Run in a fresh background process without rendering.

blender -b --factory-startup --python-exit-code 1 -P scripts/check_flight_glb.py -- flight.glb slower.glb
"""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

FPS = 60
FEET = ("wrist_l", "wrist_r", "ankle_l", "ankle_r")
CONTACT_M = 0.00005


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(path, program=None):
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(
        digest == receipt["sha256"], f"GLB digest differs from receipt for {path.name}"
    )
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    require(
        (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON"), "invalid GLB"
    )
    doc = json.loads(data[20 : 20 + length])
    meta = doc["asset"]["extras"]
    require(
        meta["kit"] == "flight-v1" and meta["revision"] == receipt["revision"],
        "stale flight revision",
    )
    (anim,) = doc["animations"]
    require(anim["extras"]["intervals"] == receipt["intervals"], "stale intervals")
    require(anim["extras"].get("motion_phases") == receipt.get("motion_phases"), "stale motion intent")
    require(anim["extras"].get("tracks") == receipt.get("tracks"), "stale flight controls")
    binary = 28 + length
    surface = data[binary : binary + receipt["surface_bytes"]]
    require(
        hashlib.sha256(surface).hexdigest() == receipt["surface_sha256"],
        "surface digest differs",
    )
    clocks = {sampler["input"] for sampler in anim["samplers"]}
    require(len(clocks) == 1, "expected a shared flight animation clock")
    accessor = doc["accessors"][clocks.pop()]
    view = doc["bufferViews"][accessor["bufferView"]]
    require(accessor["type"] == "SCALAR" and accessor["componentType"] == 5126
            and view.get("byteStride", 4) == 4, "invalid animation clock")
    times = np.frombuffer(data, dtype="<f4", count=accessor["count"],
                          offset=binary + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)).astype(float)
    require(len(times) == receipt["samples"] and np.isfinite(times).all()
            and times[0] == 0 and np.all(np.diff(times) > 0)
            and abs(times[-1] - receipt["duration_seconds"]) < 1e-5, "invalid animation times")
    if program is not None:
        digest = hashlib.sha256(json.dumps(program, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
        require(digest == receipt["revision"], "wrong authored revision")
        require(program.get("tracks") == receipt.get("tracks"), "wrong authored controls")
        require(len(program["phases"]) == len(receipt["intervals"]), "missing authored phase")
        clock = 0.0
        for phase, item in zip(program["phases"], receipt["intervals"]):
            end = clock + phase["seconds"] / phase["rate"]
            require((item["phase"], item["action"], item.get("target")) ==
                    (phase["id"], phase["action"], phase["target"]), "wrong authored action or target")
            require(abs(item["start"] - clock) < 1e-8 and abs(item["end"] - end) < 1e-8,
                    "wrong authored interval")
            clock = end
    return receipt, times


def stances(contact, positions):
    """Follow the pad centroid from the first to last flat frame of every stance."""
    spans = np.flatnonzero(np.diff(np.r_[False, contact, False])).reshape(-1, 2)
    result = []
    for start, stop in spans:
        drift = np.linalg.norm(positions[start:stop, :2] - positions[start, :2], axis=1)
        result.append(
            {
                "first": int(start),
                "last": int(stop - 1),
                "max_slip_m": float(drift.max()),
            }
        )
    return result


def measure(path, program=None):
    report, keys = verify(path, program)
    grounded = [item["action"] for item in report["intervals"]] == ["walk"]
    if grounded:
        # Inspect interpolation independently of the solver and include the comparison grid.
        times = np.unique(np.r_[keys, (keys[:-1] + keys[1:]) / 2,
                                np.arange(0, keys[-1], 1 / FPS), report["duration_seconds"]])
    else:
        # Existing full flight evidence used the baked keys.
        times = keys
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = FPS, 1
    bpy.ops.import_scene.gltf(filepath=str(path))
    (arm,) = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    (mesh,) = [
        obj
        for obj in scene.objects
        if obj.type == "MESH" and obj.find_armature() == arm
    ]
    (action,) = bpy.data.actions
    begin, end = action.frame_range
    count = len(times)
    require(
        abs(begin) < 1e-4 and abs(end / FPS - report["duration_seconds"]) < 1e-5,
        "duration mismatch",
    )
    require(len(arm.pose.bones) == report["joint_count"], "joint count mismatch")

    # The Blender importer maps +Y to +Z and forward +Z to -Y.
    vertices = np.empty((len(mesh.data.vertices), 3), dtype=np.float32)
    mesh.data.vertices.foreach_get("co", vertices.ravel())
    require(
        np.allclose(mesh.matrix_world, np.eye(4), atol=1e-6),
        "unexpected surface transform",
    )
    pads = []
    for name in FEET:
        center = np.array(arm.matrix_world @ arm.data.bones[name].head_local)
        nearby = np.linalg.norm(vertices[:, :2] - center[:2], axis=1) < 0.35
        pad = np.flatnonzero(nearby & (np.abs(vertices[:, 2]) < 1e-5))
        require(len(pad) > 0, f"missing sole vertices for {name}")
        pads.append(pad)
    tips = [vertices[:, 0].argmax(), vertices[:, 0].argmin()]
    deps = bpy.context.evaluated_depsgraph_get()
    roots = np.empty((count, 3))
    feet = np.empty((count, len(pads), 3))
    heights = np.empty((count, 2))
    spans, floor = np.empty(count), np.empty(count)
    for frame, time in enumerate(times):
        frame_number = time * FPS
        integer = math.floor(frame_number)
        scene.frame_set(integer, subframe=frame_number - integer)
        rig = arm.evaluated_get(deps)
        roots[frame] = rig.matrix_world @ rig.pose.bones["body"].head
        obj = mesh.evaluated_get(deps)
        require(
            np.allclose(obj.matrix_world, np.eye(4), atol=1e-6),
            "surface moved outside armature",
        )
        obj.data.vertices.foreach_get("co", vertices.ravel())
        require(np.isfinite(vertices).all(), f"nonfinite vertex at frame {frame}")
        feet[frame] = [vertices[pad].mean(axis=0) for pad in pads]
        heights[frame] = vertices[tips, 2]
        spans[frame] = np.ptp(vertices[:, 0])
        floor[frame] = vertices[:, 2].min()

    forward = roots[0, 1] - roots[:, 1]
    rise = roots[:, 2] - roots[0, 2]
    planted = np.abs(feet[:, :, 2]) <= CONTACT_M
    contacts = {name: stances(planted[:, i], feet[:, i]) for i, name in enumerate(FEET)}
    max_slip = max(
        (row["max_slip_m"] for group in contacts.values() for row in group),
        default=None,
    )
    problems = []
    measured = {}
    if report.get("tracks"):
        # glTF +X remains Blender +X. Measure the evaluated root, independently
        # of the curve integrator, and compare the final direction modulo 360°.
        world = rig.matrix_world @ rig.pose.bones["body"].matrix
        bind = arm.matrix_world @ arm.data.bones["body"].matrix_local
        rotation = world @ bind.inverted()
        measured = dict(
            lateral_m=float(roots[-1, 0] - roots[0, 0]),
            horizontal_path_m=float(np.linalg.norm(np.diff(roots[:, :2], axis=0), axis=1).sum()),
            final_heading_deg=math.degrees(math.atan2(-rotation[0][1], rotation[1][1])),
        )
        if any(abs(measured[key] - report[key]) > .001 for key in ("lateral_m", "horizontal_path_m")):
            problems.append("horizontal flight path differs from export")
        if abs(math.remainder(measured["final_heading_deg"] - report["final_heading_deg"], 360)) > .001:
            problems.append("final heading differs from export")
    if (
        abs(forward[-1] - report["forward_m"]) > 1e-4
        or abs(rise.max() - report["root_rise_m"]) > 1e-4
    ):
        problems.append("root travel or rise differs from export")
    if floor.min() < -0.001:
        problems.append("skin below floor by more than 1 mm")
    if not all(contacts.values()) or max_slip > 0.001:
        problems.append("missing stance or stance slip above 1 mm")
    support_count = planted.sum(axis=1)
    takeoff = np.flatnonzero((support_count[:-1] > 0) & (support_count[1:] == 0)) + 1
    landing = np.flatnonzero((support_count[:-1] == 0) & (support_count[1:] > 0)) + 1
    if grounded:
        if len(takeoff) or len(landing) or min(support_count) < 2 or min(support_count[0], support_count[-1]) != 4:
            problems.append("walk loses ground support")
        if program is not None:
            phase = program["phases"][0]
            cycles = max(1, round(phase["seconds"] * 1.05))
            expected_travel = 1.26 * (cycles + 0.20 - 0.55)
            if abs(forward[-1] - expected_travel) > 0.0001:
                problems.append("walk does not travel the reference stride distance")
            step = times / (phase["seconds"] / phase["rate"]) * (cycles + 0.20)
            # Independent reference windows for the supported four-beat gait.
            for index, name in enumerate(FEET):
                center = 0.225 + (0.25 if name.startswith("wrist") else 0) + (0.50 if name.endswith("_l") else 0)
                expected = np.ones(count, dtype=bool)
                for cycle in range(cycles):
                    expected &= np.abs(step - (center + cycle)) >= 0.21
                if not np.all(planted[expected, index]):
                    problems.append(f"lost expected stance on {name}")
                for start, stop in np.flatnonzero(np.diff(np.r_[False, expected, False])).reshape(-1, 2):
                    slip = np.linalg.norm(feet[start:stop, index, :2] - feet[start, index, :2], axis=1).max()
                    if slip > 0.001:
                        problems.append(f"reference stance slips on {name}")
        first_swings = [np.flatnonzero(~planted[:, index]) for index in range(len(FEET))]
        if any(not len(swing) for swing in first_swings) or len({swing[0] for swing in first_swings if len(swing)}) != 4:
            problems.append("missing distinct footfalls")
    elif len(takeoff) != 1 or len(landing) != 1 or min(support_count[0], support_count[-1]) != 4:
        problems.append("expected a single flight between two four-foot stances")
    intervals = []
    for item in report["intervals"]:
        first, last = [int(np.argmin(abs(times - item[key]))) for key in ("start", "end")]
        section = slice(first, last + 1)
        support = support_count[section]
        record = dict(
            item,
            first_frame=first,
            last_frame=last,
            forward_m=float(forward[last] - forward[first]),
            min_contacts=int(support.min()),
            max_contacts=int(support.max()),
            lowest_vertex_m=float(floor[section].min()),
            max_span_m=float(spans[section].max()),
        )
        if item["action"] == "walk" and support.min() < 2:
            problems.append("fewer than two walking contacts")
        if item["action"] in ("takeoff", "land"):
            events = takeoff if item["action"] == "takeoff" else landing
            if not any(first <= frame <= last for frame in events):
                problems.append(f"missing ground transition in {item['action']}")
        if item["action"] == "fly":
            # Count high-to-low midline crossings, with both endpoints inside cruise.
            wing = heights[section].mean(axis=1) - roots[section, 2]
            middle = (wing.min() + wing.max()) / 2
            down = (
                np.flatnonzero((wing[:-1] > middle) & (wing[1:] <= middle)) + first + 1
            )
            record.update(
                downstroke_frames=down.tolist(),
                downstrokes=len(down),
                forward_m_s=record["forward_m"] / (times[last] - times[first]),
                tip_excursion_m=float(np.ptp(wing)),
                mean_beat_hz=float(1 / np.diff(times[down]).mean())
                if len(down) > 1
                else None,
            )
            if support.max() or floor[section].min() <= 0 or len(down) == 0:
                problems.append("missing clearance or wing strokes in cruise")
        intervals.append(record)
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == report["sha256"],
        "input changed during playback",
    )
    return {
        "file": path.name,
        **measured,
        "sha256": report["sha256"],
        "surface_sha256": report["surface_sha256"],
        "blender": bpy.app.version_string,
        "fps": FPS,
        "samples": count,
        "baked_keys": len(keys),
        "sample_times_seconds": times.tolist(),
        "vertex_count": len(vertices),
        "declared_seconds": report["duration_seconds"],
        "duration_seconds": end / FPS,
        "forward_m": float(forward[-1]),
        "root_rise_m": float(rise.max()),
        "lowest_vertex_m": float(floor.min()),
        "lowest_frame": int(floor.argmin()),
        "contact_threshold_m": CONTACT_M,
        "max_stance_slip_m": max_slip,
        "takeoff_frames": takeoff.tolist(),
        "touchdown_frames": landing.tolist(),
        "pad_vertices": {name: len(pad) for name, pad in zip(FEET, pads)},
        "folded_span_m": float(spans[0]),
        "max_span_m": float(spans.max()),
        "intervals": intervals,
        "stances": contacts,
        "problems": problems,
    }


if __name__ == "__main__":
    require(bpy.app.background, "use a fresh Blender background process")
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--program", type=Path, help="independent JSON program for a single GLB")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    require(not args.program or len(args.files) == 1, "supply one GLB with its program")
    expected = json.loads(args.program.read_text(encoding="utf-8-sig")) if args.program else None
    failed = False
    for source in args.files:
        result = measure(source.resolve(), expected)
        text = json.dumps(result, indent=2, allow_nan=False)
        if not args.dry_run:
            with source.with_suffix(".playback.json").open(
                "x", encoding="utf8"
            ) as stream:
                stream.write(text + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("stances", "sample_times_seconds")}))
        failed |= bool(result["problems"])
    require(not failed, "playback problems detected")
