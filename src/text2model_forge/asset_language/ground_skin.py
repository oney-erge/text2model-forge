"""Measure and correct foot clearance on the delivered skin rather than the joint heads."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _unpack_glb


def skin_primitives(data, rig):
    """Return the aligned skin's homogeneous vertices, rig indices and weights."""
    doc, blob = _unpack_glb(data)
    if len(doc.get("skins", [])) != 1:
        raise ValueError("floor measurement requires one verified skin")
    names = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    lookup = {j.joint_id: i for i, j in enumerate(rig.joints)}
    remap = np.array([lookup[n] for n in names])
    for n in doc["nodes"]:
        if n.get("skin") != 0 or "mesh" not in n:
            continue
        if any(key in n for key in ("matrix", "translation", "rotation", "scale")):
            raise ValueError("normalize the skin mesh node before measuring contacts")
        for p in doc["meshes"][n["mesh"]]["primitives"]:
            a = p["attributes"]
            if "JOINTS_1" in a or "WEIGHTS_1" in a:
                raise ValueError("contact measurement supports four skin influences")
            xyz = _array(doc, blob, a["POSITION"], 3) @ BASIS.T
            points = np.column_stack((xyz, np.ones(len(xyz))))
            slots = _array(doc, blob, a["JOINTS_0"], 4)
            if np.any(slots < 0) or np.any(slots >= len(remap)):
                raise ValueError("skin contains an invalid joint index")
            joints = remap[slots]
            weights = _array(doc, blob, a["WEIGHTS_0"], 4)
            if (
                not np.isfinite(xyz).all()
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
                or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-4)
            ):
                raise ValueError("skin weights are not normalized")
            yield points, joints, weights


def measure_floor(data, rig, clip):
    """Exact frame minima on every primitive, including each foot's weighted region."""
    lookup = {j.joint_id: i for i, j in enumerate(rig.joints)}
    matrices = clip_world(rig, clip) @ np.linalg.inv(rest_world(rig))
    minimum = np.full(clip.frames, np.inf)
    feet = {
        j.joint_id: np.full(clip.frames, np.inf)
        for j in rig.joints
        if j.semantic in {"foot_l", "foot_r"}
    }
    for points, joints, weights in skin_primitives(data, rig):
        foot_vertices = {
            name: (weights * (joints == lookup[name])).sum(axis=1) > 0.35
            for name in feet
        }
        # Vertices with the same four joint indices use identical transform rows.
        # Fold each influence into the homogeneous point once, then one matrix
        # product evaluates all heights without expanding transforms per vertex.
        order = np.lexsort(joints.T)
        changes = np.any(np.diff(joints[order], axis=0), axis=1)
        boundaries = np.r_[0, np.flatnonzero(changes) + 1, len(order)]
        for left, right in pairwise(boundaries):
            bones = joints[order[left]]
            for start in range(0, clip.frames, 256):
                section = slice(start, start + 256)
                rows = matrices[section][:, bones, 2, :].reshape(-1, 16)
                # Bound the temporary height matrix to 8 MiB, even for long clips.
                for first in range(left, right, 4096):
                    ids = order[first : min(first + 4096, right)]
                    weighted = points[ids, None, :] * weights[ids, :, None]
                    z = weighted.reshape(-1, 16) @ rows.T
                    minimum[section] = np.minimum(minimum[section], z.min(axis=0))
                    for name, mask in foot_vertices.items():
                        selected = mask[ids]
                        if selected.any():
                            feet[name][section] = np.minimum(
                                feet[name][section], z[selected].min(axis=0)
                            )
    if not np.isfinite(minimum).all() or any(
        not np.isfinite(v).all() for v in feet.values()
    ):
        raise ValueError("unmeasured delivered skin or foot")
    return minimum, feet


def _jump_evidence(phases, duration, fps, soles, clearance):
    """Measure flight and return to support on the delivered skinned boots."""
    records = []
    for phase in phases:
        if phase.intent.action != "jump":
            continue
        if len(soles) != 2:
            raise ValueError("jump evidence requires two measured feet")
        start = round(phase.start_fraction * duration * fps)
        stop = round(phase.end_fraction * duration * fps) + 1
        samples = np.stack(list(soles.values()), axis=1)[start:stop] - clearance
        low = samples.min(axis=1)
        # Use the longest uninterrupted two-boot clearance. An isolated
        # lifted toe or a late bounce must not inflate the flight time.
        spans = np.flatnonzero(np.diff(np.r_[False, low > 0.01, False])).reshape(-1, 2)
        first, end = max(spans.tolist(), key=lambda x: x[1] - x[0], default=(0, 0))
        airborne = end > first
        records.append(
            {
                "phase": phase.name,
                "samples": len(samples),
                "fps": fps,
                "flight_threshold_m": 0.01,
                "airborne_s": (end - first) / fps,
                "first_airborne_s": (start + first) / fps if airborne else None,
                "first_grounded_after_flight_s": (start + end) / fps
                if airborne and end < len(low)
                else None,
                "peak_lower_sole_clearance_m": float(low.max()),
                "end_sole_clearance_error_m": float(abs(samples[-1]).max()),
                "landed": bool(
                    airborne
                    and first > 0
                    and end < len(low)
                    and abs(samples[-1]).max() <= 0.005
                ),
            }
        )
    return records


def ground_skin(data, rig, clip, program, *, clearance=0.001, subsamples=2, constrain=None):
    """Correct delivered skin clearance at keys and intermediate rotation samples."""
    if subsamples not in (1, 2, 4):
        raise ValueError("floor subsamples must be 1, 2 or 4")
    source_frames = clip.frames
    source_fps = clip.fps
    if subsamples > 1:
        source = clip
        clip = clip.resampled(clip.fps * subsamples)
        feet = [j.joint_id for j in rig.joints if j.semantic in {"foot_l", "foot_r"}]
        if (
            source.contacts is not None
            and rig.family == "humanoid"
            and len(feet) == 2
            and set(source.contact_ids) == set(feet)
        ):
            from .walk_contact import refine_support

            clip = refine_support(data, rig, source, clip, subsamples, clearance)
        # A SLERP between two legal ball rotations can leave the reachable
        # cone. Constrain inserted keys before computing the floor response.
        if constrain is not None:
            clip = constrain(rig, clip)
    floor, _ = measure_floor(data, rig, clip)
    phases, duration = program.motion_phases()
    if abs((clip.frames - 1) / clip.fps - duration) > 1e-5:
        raise ValueError("floor correction requires the authored motion clock")
    times = np.arange(clip.frames) / clip.fps
    grounded = np.zeros(clip.frames, dtype=bool)
    for phase in phases:
        if phase.intent.action in {"walk", "run", "wait", "stop", "swing", "raise"}:
            grounded |= (times >= phase.start_fraction * duration - 1e-6) & (
                times <= phase.end_fraction * duration + 1e-6
            )
    correction = np.maximum(0.0, clearance - floor)
    correction[grounded] = clearance - floor[grounded]
    roots = clip.root_translation.copy()
    roots[:, 2] += correction
    repaired = replace(clip, root_translation=roots)
    # Linear root keys do not make the skin's trajectory linear: interpolated
    # joint rotations can lower a sole between two otherwise valid poses.
    intermediate = repaired.resampled(clip.fps * 2)
    sampled_floor, sampled_soles = measure_floor(data, rig, intermediate)
    needed = np.maximum(0.0, clearance - sampled_floor[1::2])
    lift = np.zeros(clip.frames)
    lift[:-1] = needed
    lift[1:] = np.maximum(lift[1:], needed)
    roots[:, 2] += lift
    repaired = replace(clip, root_translation=roots)
    # A common root translation lifts every vertex uniformly. Interpolation
    # between the added root keys is linear, even when the joints rotate.
    sampled_lift = np.empty(intermediate.frames)
    sampled_lift[::2] = lift
    sampled_lift[1::2] = (lift[:-1] + lift[1:]) * 0.5
    final_floor = sampled_floor + sampled_lift
    actual = final_floor[::2]
    actual_soles = {name: values[::2] + lift for name, values in sampled_soles.items()}
    jumps = _jump_evidence(
        phases,
        duration,
        intermediate.fps,
        {name: values + sampled_lift for name, values in sampled_soles.items()},
        clearance,
    )
    return repaired, {
        "status": "unreviewed delivered floor correction",
        "samples": clip.frames,
        "source_samples": source_frames,
        "source_fps": source_fps,
        "verification_samples": intermediate.frames,
        "verification_fps": intermediate.fps,
        "jumps": jumps,
        "max_penetration_before_m": float(max(0.0, -floor.min())),
        "max_penetration_after_m": float(max(0.0, -actual.min())),
        "max_interpolated_penetration_before_lift_m": float(
            max(0.0, -sampled_floor.min())
        ),
        "max_interpolated_penetration_after_m": float(max(0.0, -final_floor.min())),
        "max_interpolated_lift_m": float(lift.max()),
        "max_vertical_correction_m": float(abs(correction + lift).max()),
        "max_grounded_clearance_m": float(actual[grounded].max())
        if grounded.any()
        else None,
        "min_foot_clearance_m": {
            name: float(v.min()) for name, v in actual_soles.items()
        },
        "horizontal_root_preserved": bool(
            np.array_equal(clip.root_translation[:, :2], roots[:, :2])
        ),
    }
