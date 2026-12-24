"""Simulate a separately authored cape and bake its deformations into a GLB clip."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.behaviour import ClothBehaviour
from ..articulation.capsules import fit_capsules, penetration
from ..articulation.motion import clip_world, rest_world
from ..articulation.physics import build_soft_body, simulate_soft_bodies
from .controls import Track, check_backend, control
from .material import linear_rgb
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _pack_glb, _read, _unpack_glb


def _cape_mesh(body, shoulders, rows=16, columns=12):
    centre = shoulders.mean(axis=0)
    width = abs(shoulders[0, 0] - shoulders[1, 0])
    height = np.ptp(body[:, 2])
    vertices = []
    # A smooth posterior envelope avoids short diagonal edges at a sudden change
    # of cross-section. The upper seam is held in the torso frame.
    posterior = []
    for r in range(rows + 1):
        v = r / rows
        z = centre[2] - 0.69 * height * v
        broad = width * (0.93 + 0.60 * v)
        local = body[
            (abs(body[:, 2] - z) < 0.05 * height)
            & (abs(body[:, 0] - centre[0]) < 0.7 * broad)
        ]
        posterior.append(
            float(np.quantile(local[:, 1], 0.94))
            if len(local)
            else centre[1] + 0.12 * height
        )
    envelope = np.convolve(
        np.pad(posterior, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid"
    )
    envelope = np.maximum(envelope, posterior)
    for r in range(rows + 1):
        v = r / rows
        z = centre[2] - 0.69 * height * v
        broad = width * (0.93 + 0.60 * v)
        back = envelope[r]
        for c in range(columns + 1):
            u = c / columns
            x = centre[0] + (u - 0.5) * broad
            y = back + 0.025 + 0.022 * (1 + v) * np.sin(6 * np.pi * u) ** 2
            vertices.append([x, y, z])
    faces = []
    for r in range(rows):
        for c in range(columns):
            a = r * (columns + 1) + c
            b = a + columns + 1
            faces.extend(((a, b, a + 1), (a + 1, b, b + 1)))
    pinned = np.arange(len(vertices)) <= columns
    return np.asarray(vertices), np.asarray(faces), pinned


def _normals(vertices, faces):
    triangles = vertices[faces]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    result = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(result, faces[:, i], face_normals)
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)


def _fit_neckline(vertices, pinned, shoulders, triangles):
    """Fit a smooth collar across the upper back. Pleats start below the seam."""
    from .cape_collision import rear_depth

    count = int(pinned.sum())
    # Upper arm joints measure shoulder span. Keep the pins over the torso
    # so that an arm crossing the seam cannot carry the garment with it.
    x = shoulders[:, 0].mean() + np.linspace(-.30, .30, count) * np.ptp(shoulders[:, 0])
    vertices[pinned, 0] = x
    depth = rear_depth(vertices[pinned], triangles)
    measured = np.isfinite(depth)
    if not measured.any():
        raise ValueError("cape neckline has no supporting back surface at shoulder height")
    # A bounded slope bridges small holes and avoids copying sharp creases.
    profile = np.interp(x, x[measured], depth[measured])
    rear = np.max(profile[:, None] - .20 * abs(x - x[:, None]), axis=0) + .009
    vertices[pinned, 1] = rear
    vertices[count:2 * count, 0] = .6 * vertices[count:2 * count, 0] + .4 * x
    gap = (rear - depth)[measured]
    return {
        "measured_pins": int(measured.sum()),
        "pins": count,
        "bind_surface_gap_m": [float(gap.min()), float(gap.max())],
    }


def _cloth_acceleration(program, part_id, frames, substeps):
    """Sample the authored forces at the solver clock, including the first settling pose."""
    phases, duration = program.motion_phases()
    times = np.linspace(0, duration, (frames - 1) * substeps + 1)
    acceleration = np.zeros((len(times), 3))
    for phase in phases:
        start, end = phase.start_fraction * duration, phase.end_fraction * duration
        active = (times >= start) & (times <= end)
        t = (times[active] - start) / (end - start)
        # The normalized rig faces -Y, with +X on the actor's left.
        for axis, channel in enumerate(("cloth.left", "cloth.back")):
            acceleration[active, axis] = control(program, phase.name, part_id, channel, t, default=0.)
    return acceleration


def _check_source(program, part_id, extras):
    """Allow only this cape's forces to differ from the previously animated body."""
    def other_tracks(tracks):
        return [t for t in tracks if t.part != part_id or not t.channel.startswith("cloth.")]

    if not program.tracks and not extras.get("tracks"):
        return
    body = other_tracks(program.tracks)
    if "tracks" in extras:
        previous = [Track.model_validate(t) for t in extras["tracks"]]
        valid = other_tracks(previous) == body and extras.get("program_revision") == program.model_copy(
            update={"tracks": previous}
        ).revision
    else:
        # Older GLBs carry the revision and phase intent without embedding the source tracks.
        valid = extras.get("program_revision") in {program.revision, program.model_copy(update={"tracks": body}).revision}
    phases = [p.model_dump(mode="json") for p in program.motion_phases()[0]]
    if not valid or extras.get("motion_phases") != phases:
        raise ValueError("cloth input has a different body or motion revision")


def bake_cape(program, source, rig, clip, part_id, *, surface_collision=False):
    """Use the existing particle solver, pinning a new cloth mesh to the shoulder joints."""
    check_backend(program, "reference")
    part = next((p for p in program.parts if p.id == part_id), None)
    if part is None or part.kind != "cloth":
        raise ValueError("program needs a cloth part")
    color = linear_rgb(part.paint)
    duration = program.motion_phases()[1]
    if abs((clip.frames - 1) / clip.fps - duration) > 1e-5:
        raise ValueError("cloth clock differs from the authored performance")
    doc, original = _unpack_glb(source)
    animation = _read(source, program.asset)
    tracks = [t for t in program.tracks if t.part == part_id and t.channel.startswith("cloth.")]
    _check_source(program, part_id, doc["animations"][animation.index].get("extras", {}))
    if any(n.get("name") == part_id for n in doc["nodes"]):
        raise ValueError("cloth already exists in the asset")
    if clip.joint_ids != [j.joint_id for j in rig.joints]:
        raise ValueError("cloth needs a matching body motion")
    body = []
    for node in doc["nodes"]:
        if "skin" not in node or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            body.append(
                _array(doc, original, primitive["attributes"]["POSITION"], 3) @ BASIS.T
            )
    body = np.concatenate(body)
    rest = rest_world(rig)
    index = {j.joint_id: i for i, j in enumerate(rig.joints)}
    shoulders_ids = ["clavicle_l", "clavicle_r"]
    if any(p not in index for p in [*shoulders_ids, "chest", "upper_arm_l", "upper_arm_r"]):
        raise ValueError("cape needs measured left and right shoulder pins")
    shoulders = rest[[index[p] for p in shoulders_ids], :3, 3]
    # Shoulder width is measured at the actual upper arms, not the inner collar joints.
    span = rest[[index["upper_arm_l"], index["upper_arm_r"]], :3, 3]
    shoulders[:, 0] = span[:, 0]
    vertices, faces, pinned = _cape_mesh(body, shoulders, rows=12, columns=10)
    if surface_collision:
        from .cape_collision import _body_triangles

        body_faces = _body_triangles(source, rig)[3]
        neckline = _fit_neckline(vertices, pinned, shoulders, body[body_faces])
    # The two shoulder attachments lie on the same torso garment seam. Following
    # independently rotating clavicles would tear the pinned row between them.
    pins = ["chest"]
    behaviour = ClothBehaviour(
        pin_joint_ids=pins, stretch=0.003, bend=0.15, damping=0.12
    )
    soft = build_soft_body(
        part_id,
        behaviour,
        vertices,
        faces,
        np.ones(len(vertices), bool),
        pinned,
        rig,
        rest,
    )
    # The fixed 30 Hz simulation is sampled independently of the 60 Hz body.
    motion = clip.resampled(30.0)
    world = clip_world(rig, motion)
    substeps = 24
    forces = None
    if tracks:
        forces = {part_id: _cloth_acceleration(program, part_id, motion.frames, substeps)}
    capsules = fit_capsules(rig, rest, body)
    excluded = {index[p] for p in pins} | {index[rig.joint(p).parent_id] for p in pins}
    simulated = simulate_soft_bodies(
        [soft],
        world,
        rest,
        motion.fps,
        capsules=capsules,
        substeps=substeps,
        external_acceleration=forces,
        iterations=8,
        tether_slack=0.005,
        excluded_capsule_joints={part_id: excluded},
    )[part_id]
    root = next(i for i, j in enumerate(rig.joints) if j.parent_id is None)
    root_node = next(
        i
        for i, n in enumerate(doc["nodes"])
        if n.get("name") == rig.joints[root].joint_id
    )
    inverse = np.linalg.inv(world[:, root])
    local = (
        np.einsum("tij,tnj->tni", inverse[:, :3, :3], simulated)
        + inverse[:, None, :3, 3]
    )
    rest_local = vertices - rest[root, :3, 3]
    surface_report = None
    if surface_collision:
        from .cape_exact import repair_exact_cape

        corrected, surface_report = repair_exact_cape(
            source,
            rig,
            clip,
            local,
            rest_local,
            faces,
            pinned,
            motion.fps,
            clip_name=program.asset,
        )
        if not surface_report["accepted_for_preview"]:
            from .cape_rear import rear_surface_projector

            first_report = surface_report
            projector, seam_targets, simulation_report = rear_surface_projector(
                source,
                rig,
                motion,
                world,
                vertices,
                pinned,
                soft.pin_joint,
                program.asset,
            )
            resimulated = simulate_soft_bodies(
                [soft],
                world,
                rest,
                motion.fps,
                substeps=substeps,
                external_acceleration=forces,
                iterations=12,
                tether_slack=0.005,
                pin_targets={part_id: seam_targets},
                surface_projectors={part_id: projector},
            )[part_id]
            retry = (
                np.einsum("tij,tnj->tni", inverse[:, :3, :3], resimulated)
                + inverse[:, None, :3, 3]
            )
            corrected, surface_report = repair_exact_cape(
                source,
                rig,
                clip,
                retry,
                rest_local,
                faces,
                pinned,
                motion.fps,
                clip_name=program.asset,
            )
            surface_report.update(
                initial_projection=first_report, surface_simulation=simulation_report
            )
            if not surface_report["accepted_for_preview"]:
                from .cape_exact import relax_garment_edges

                # Repair isolated edge strain against the accepted posterior
                # envelope, then independently recheck all triangle constraints.
                free_report = surface_report
                relaxed = relax_garment_edges(corrected, rest_local, faces, pinned)
                corrected, surface_report = repair_exact_cape(
                    source,
                    rig,
                    clip,
                    relaxed,
                    rest_local,
                    faces,
                    pinned,
                    motion.fps,
                    clip_name=program.asset,
                    seam_translation=True,
                )
                surface_report.update(
                    flexible_simulation=free_report,
                    surface_simulation=simulation_report,
                    edge_relaxation=True,
                )
        if surface_report["accepted_for_preview"]:
            local = corrected
            simulated = (
                np.einsum("tij,tnj->tni", world[:, root, :3, :3], local)
                + world[:, root, None, :3, 3]
            )
    normal = _normals(rest_local, faces)
    result = _append_cape(
        animation, part_id, color, root_node, rest_local, faces,
        np.linspace(0, duration, len(local)),
        ((pose-rest_local, _normals(pose, faces)-normal) for pose in local),
        np.eye(len(local), dtype=np.float32), program=program,
    )
    if surface_report is not None:
        from .cape_contact import check_cape_contact

        review = check_cape_contact(
            result, program.asset, part_id, rig, fps=surface_report["fps"], pinned=pinned
        )
        surface_report.update(
            post_export=review,
            neckline=neckline,
            must_check_triangle_overlap_after_export=False,
            accepted_for_preview=surface_report["accepted_for_preview"] and review["accepted_for_preview"],
        )
    else:
        _read(result, program.asset)
    edges = soft.edges
    lengths = np.linalg.norm(
        simulated[:, edges[:, 0]] - simulated[:, edges[:, 1]], axis=2
    )
    ratio = lengths / np.maximum(soft.edge_length, 1e-9)
    skin = world @ np.linalg.inv(rest)
    pin_matrices = skin[:, soft.pin_joint[pinned]]
    expected = (
        np.einsum("tnij,nj->tni", pin_matrices[..., :3, :3], vertices[pinned])
        + pin_matrices[..., :3, 3]
    )
    depths, _ = penetration(
        simulated[:, ~pinned],
        capsules,
        world,
        exclude=excluded,
        rest_points=vertices[~pinned],
        rest_world=rest,
    )
    report = {
        "status": "unreviewed simulated cloth",
        "part": part_id,
        "revision": program.revision,
        "sha256": hashlib.sha256(result).hexdigest(),
        "vertices": len(vertices),
        "frames": len(local),
        "fps": motion.fps,
        "max_pin_gap_m": float(
            np.linalg.norm(simulated[:, pinned] - expected, axis=2).max()
        ),
        "max_stretch_fraction": float(np.max(abs(ratio - 1))),
        "stretch_p99": float(np.percentile(abs(ratio - 1), 99)),
        "max_capsule_penetration_m": float(np.max(depths)),
        "max_morph_displacement_m": float(
            np.linalg.norm(local - rest_local, axis=2).max()
        ),
        "surface_collision": surface_report,
        "original_geometry_preserved": True,
    }
    if tracks:
        # Compare the delivered hem with the same row carried rigidly by the seam.
        # This subtracts whole-character motion while retaining gravity and cloth lag.
        hem = vertices[-int(pinned.sum()):]
        chest = skin[:, index["chest"]]
        rigid = chest[:, :3, :3] @ hem.mean(axis=0) + chest[:, :3, 3]
        offset = simulated[:, -len(hem):].mean(axis=1) - rigid
        report["cloth_controls"] = {
            "tracks": [t.model_dump(mode="json") for t in tracks],
            "peak_acceleration_m_s2": float(np.linalg.norm(forces[part_id], axis=1).max()),
            "hem_left_range_m": [float(offset[:, 0].min()), float(offset[:, 0].max())],
            "hem_back_range_m": [float(offset[:, 1].min()), float(offset[:, 1].max())],
        }
    return result, report


def _append_cape(animation, part_id, color, root_node, rest_local, faces, times, deltas,
                 weights, *, program=None):
    """Append a morph-animated garment and preserve the original geometry and clocks."""
    doc, original = animation.doc, animation.blob
    rest_normal = _normals(rest_local, faces)
    blob = bytearray(original)

    def store(values, kind, dtype, component, bounds=False):
        a = np.asarray(values, dtype=dtype)
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes}
        )
        blob.extend(a.tobytes())
        blob.extend(b"\0" * (-len(blob) % 4))
        entry = {
            "bufferView": view,
            "componentType": component,
            "count": len(a),
            "type": kind,
        }
        if bounds:
            entry.update(
                min=np.atleast_1d(a.min(axis=0)).tolist(),
                max=np.atleast_1d(a.max(axis=0)).tolist(),
            )
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    targets = []
    for position_delta, normal_delta in deltas:
        targets.append(
            {
                "POSITION": store(position_delta, "VEC3", "<f4", 5126, True),
                "NORMAL": store(
                    normal_delta, "VEC3", "<f4", 5126
                ),
            }
        )
    material = len(doc.setdefault("materials", []))
    doc["materials"].append(
        {
            "name": part_id,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [*color, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.88,
            },
        }
    )
    mesh = len(doc["meshes"])
    doc["meshes"].append(
        {
            "name": part_id,
            "weights": [0.0] * len(targets),
            "extras": {"targetNames": [f"cloth_pose_{i}" for i in range(len(targets))]},
            "primitives": [
                {
                    "attributes": {
                        "POSITION": store(rest_local, "VEC3", "<f4", 5126, True),
                        "NORMAL": store(rest_normal, "VEC3", "<f4", 5126),
                    },
                    "indices": store(faces.reshape(-1), "SCALAR", "<u2", 5123),
                    "material": material,
                    "targets": targets,
                    "extras": {"part_id": part_id},
                }
            ],
        }
    )
    node = len(doc["nodes"])
    doc["nodes"][root_node].setdefault("children", []).append(node)
    doc["nodes"].append(
        {
            "name": part_id,
            "mesh": mesh,
            "extras": {"part_id": part_id, "behaviour": "cloth"},
        }
    )
    anim = doc["animations"][animation.index]
    if program and (program.tracks or anim.get("extras", {}).get("tracks")):
        anim.setdefault("extras", {})["program_revision"] = program.revision
        if program.tracks:
            anim["extras"]["tracks"] = [t.model_dump(mode="json") for t in program.tracks]
        else:
            anim["extras"].pop("tracks", None)
        doc["asset"].setdefault("extras", {})["revision"] = program.revision
    clock = store(times, "SCALAR", "<f4", 5126, True)
    output = store(
        weights.reshape(-1), "SCALAR", "<f4", 5126
    )
    anim["channels"].append(
        {"sampler": len(anim["samplers"]), "target": {"node": node, "path": "weights"}}
    )
    anim["samplers"].append(
        {"input": clock, "output": output, "interpolation": "LINEAR"}
    )
    doc["buffers"][0]["byteLength"] = len(blob)
    return _pack_glb(doc, blob)
