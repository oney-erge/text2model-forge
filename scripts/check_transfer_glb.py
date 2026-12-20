"""Independently inspect the appended clip and evaluate its imported skin in Blender."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion


def read_glb(path):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length]), data[28 + length:], hashlib.sha256(data).hexdigest()


def run(source, result, rig_path, sample_fps=60):
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    receipt = json.loads(result.with_suffix(".json").read_text(encoding="utf-8"))
    a, binary, old_hash = read_glb(source)
    b, new_binary, new_hash = read_glb(result)
    assert old_hash == receipt["source_sha256"] and new_hash == receipt["sha256"]
    assert new_binary.startswith(binary)
    for section in ("nodes", "skins", "meshes", "images", "materials", "textures", "scenes"):
        assert a.get(section) == b.get(section), section
    assert b["animations"][:-1] == a.get("animations", [])
    clip = b["animations"][-1]
    phases = clip["extras"]["motion_phases"]
    assert clip["extras"]["program_revision"] == receipt["revision"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=str(result))
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    mesh = next(o for o in scene.objects if o.type == "MESH" and o.find_armature() == arm)
    animation = arm.animation_data
    for track in animation.nla_tracks:
        track.mute = True
    action = bpy.data.actions[clip["name"]]
    animation.action = action
    if action.slots:
        animation.action_slot = action.slots[0]
    # Find the actual imported rest basis using named joints and independent rig coordinates.
    rest = {}
    pending = {j["joint_id"]: j for j in rig["joints"]}
    while pending:
        ready = [name for name, j in pending.items() if j["parent_id"] is None or j["parent_id"] in rest]
        assert ready, "invalid hierarchy"
        for name in ready:
            joint = pending.pop(name)
            rest[name] = np.array(joint["translation"]) + rest.get(joint["parent_id"], np.zeros(3))
    local = np.array([arm.matrix_world @ arm.data.bones[name].head_local for name in rest])
    target = np.array(list(rest.values()))
    # Imported examples may carry a single constant axis conversion. Fit a proper rotation,
    # then reject an incompatible position, scale or reflected bind.
    u, _, vt = np.linalg.svd(local.T @ target)
    rest_basis = u @ vt
    rest_error = float(np.max(np.abs(local @ rest_basis - target)))
    # The automatic importer retains tiny Blender bind scales; the reader must
    # measure their numerical residual separately from the aligned control.
    tolerance = 1e-4 if receipt.get("inferred_rig") else 1e-5
    assert np.linalg.det(rest_basis) > 0 and rest_error < tolerance
    rest_vertices = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices]) @ rest_basis
    feet = list(receipt["sole_sites"])
    pads = {}
    for name in feet:
        descendants = [arm.data.bones[name], *arm.data.bones[name].children_recursive]
        groups = {mesh.vertex_groups[bone.name].index for bone in descendants if bone.name in mesh.vertex_groups}
        ids = np.array([v.index for v in mesh.data.vertices
                        if sum(g.weight for g in v.groups if g.group in groups) > .3])
        assert len(ids) >= 3, "missing imported sole"
        z = rest_vertices[ids, 2]
        pads[name] = ids[z <= np.quantile(z, .15)]
    times = np.unique(np.r_[np.arange(0, receipt["duration_seconds"], 1 / sample_fps), receipt["duration_seconds"]])
    vertices = np.empty((len(mesh.data.vertices), 3), dtype=np.float32)
    soles, floors, roots, spans = [], [], [], []
    deps = bpy.context.evaluated_depsgraph_get()
    root = next(j["joint_id"] for j in rig["joints"] if j["parent_id"] is None)
    def seek(time):
        frame = time * 60
        whole = int(frame)
        scene.frame_set(whole, subframe=frame-whole)
        posed = arm.evaluated_get(deps)
        return np.array(posed.matrix_world @ posed.pose.bones[root].head)
    # The Blender importer may bake a different basis into the animated pose than into
    # its rest data. Check the root channel against the GLB itself before measuring.
    channel = next(c for c in clip["channels"] if c["target"]["path"] == "translation"
                   and b["nodes"][c["target"]["node"]]["name"] == root)
    sampler = clip["samplers"][channel["sampler"]]

    def read_accessor(index, width):
        accessor = b["accessors"][index]
        view = b["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(new_binary, dtype="<f4", count=width * accessor["count"],
                             offset=offset).reshape(-1, width)

    clock = read_accessor(sampler["input"], 1).ravel()
    track = read_accessor(sampler["output"], 3)
    expected = np.column_stack([np.interp(times, clock, track[:, i]) for i in range(3)])
    # The root channel is local to its static parent, which may use a different
    # basis from the solver. Compute the accumulated transform from the GLB.
    parents = {child: i for i, n in enumerate(b["nodes"]) for child in n.get("children", [])}
    parent = parents.get(channel["target"]["node"])
    while parent is not None:
        node = b["nodes"][parent]
        if "matrix" in node:
            matrix = np.array(node["matrix"]).reshape(4, 4).T
        else:
            q = node.get("rotation", [0, 0, 0, 1])
            matrix = np.eye(4)
            matrix[:3, :3] = np.array(Quaternion((q[3], *q[:3])).to_matrix()) * node.get("scale", [1, 1, 1])
            matrix[:3, 3] = node.get("translation", [0, 0, 0])
        expected = expected @ matrix[:3, :3].T + matrix[:3, 3]
        parent = parents.get(parent)
    expected = expected[:, [0, 2, 1]] * [1, -1, 1]
    indices = [0, len(times) // 2, len(times) - 1]
    calibration = np.array([seek(times[i]) for i in indices])
    compatible = [basis for basis in (np.eye(3), rest_basis)
                  if np.max(np.abs(calibration @ basis - expected[indices])) < 1e-4]
    assert compatible, "animated root is inconsistent with GLB root channel"
    basis = compatible[0]
    for time in times:
        roots.append(seek(time) @ basis)
        obj = mesh.evaluated_get(deps)
        obj.data.vertices.foreach_get("co", vertices.ravel())
        matrix = np.array(obj.matrix_world)
        points = (vertices @ matrix[:3, :3].T + matrix[:3, 3]) @ basis
        floors.append(float(points[:, 2].min()))
        spans.append(float(np.ptp(points[:, 0])))
        soles.append([points[pads[name]].mean(axis=0) for name in feet])
    soles, floors, roots = map(np.asarray, (soles, floors, roots))
    assert np.max(abs(roots - expected)) < 1e-4, "root playback differs from raw animation"
    ground = receipt["ground_from_bind_m"]
    measurements = []
    for phase in phases:
        start, end = [phase[k] * times[-1] for k in ("start_fraction", "end_fraction")]
        selected = (times >= start - 1e-7) & (times <= end + 1e-7)
        indices = np.flatnonzero(selected)
        row = {"phase": phase["name"], "action": phase["intent"]["action"],
               "forward_m": float(roots[indices[0], 1] - roots[indices[-1], 1]),
               "min_surface_clearance_m": float(floors[selected].min() - ground),
               "max_wing_span_m": float(np.max(np.asarray(spans)[selected])),
               "worst_ground_frame": int(indices[np.argmin(floors[selected])])}
        if row["action"] == "walk":
            support = abs(soles[selected, :, 2] - ground) <= .001
            row["min_contacts_within_1mm"] = int(support.sum(axis=1).min())
            slip = {}
            for i, name in enumerate(feet):
                source_role = receipt["role_map"][name]
                center = .225 + .25 * source_role.startswith("wrist") + .50 * source_role.endswith("_l")
                cycles = max(1, round(phase["intent"]["seconds"] * 1.05))
                steps = (times[selected] - start) / (end - start) * (cycles + .20)
                stance = np.ones(len(steps), bool)
                for cycle in range(cycles):
                    stance &= abs(steps - center - cycle) >= .21
                points = soles[selected, i]
                spans_of_contact = np.flatnonzero(np.diff(np.r_[False, stance, False])).reshape(-1, 2)
                slip[name] = {"slip_m": max(float(np.linalg.norm(points[a:b, :2] - points[a, :2], axis=1).max())
                                           for a, b in spans_of_contact),
                              "height_error_m": float(abs(points[stance, 2] - ground).max())}
            row["expected_stance"] = slip
        measurements.append(row)
    return {"source_preserved": True, "imported_actions": [a.name for a in bpy.data.actions],
            "imported_bones": len(arm.data.bones), "rest_position_error_m": rest_error, "basis_to_solver": basis.tolist(),
            "rest_basis_to_solver": rest_basis.tolist(),
            "samples": len(times), "ground_m": ground, "intervals": measurements,
            "max_floor_penetration_m": float(max(0, ground - floors.min())),
            "status": "diagnostic; transfer not qualified"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("rig", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-fps", type=int, default=60)
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    report = run(arguments.source, arguments.result, arguments.rig, arguments.sample_fps)
    with arguments.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
