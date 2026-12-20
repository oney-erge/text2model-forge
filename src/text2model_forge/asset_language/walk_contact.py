"""Plant the actual reconstructed humanoid soles through authored walk phases."""

from dataclasses import dataclass, replace

import numpy as np

from ..articulation.ik import two_bone_ik
from ..articulation.motion import clip_world, matrix_to_quat, quat_multiply, quat_slerp, rest_world
from ..articulation.retarget import _rotation_between
from .ground_skin import measure_floor, skin_primitives


@dataclass
class FootSurface:
    name: str
    points: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    sole: np.ndarray

    def observe(self, skin):
        posed = np.einsum(
            "tnkij,nk,nj->tni", skin[:, self.joints, :3, :], self.weights, self.points
        )
        return posed[:, self.sole].mean(axis=1), posed[:, :, 2].min(axis=1)


def foot_surfaces(data, rig):
    arrays = list(skin_primitives(data, rig))
    if not arrays:
        raise ValueError("walk contacts need a measured skin")
    points, joints, weights = [np.concatenate(items) for items in zip(*arrays)]
    # Atlas seams duplicate vertices. A surface centroid must not depend on UV cuts.
    _, unique = np.unique(np.round(points[:, :3], 6), axis=0, return_index=True)
    points, joints, weights = points[unique], joints[unique], weights[unique]
    feet = []
    for side in ("l", "r"):
        matches = [
            (i, j) for i, j in enumerate(rig.joints) if j.semantic == f"foot_{side}"
        ]
        if len(matches) != 1:
            raise ValueError("walk contacts need one measured foot on each side")
        index, joint = matches[0]
        selected = (weights * (joints == index)).sum(axis=1) > 0.35
        if selected.sum() < 3:
            raise ValueError(f"no measured sole for {joint.joint_id}")
        height = points[selected, 2]
        sole = height <= np.quantile(height, 0.15)
        if sole.sum() < 3:
            raise ValueError(f"insufficient sole samples for {joint.joint_id}")
        feet.append(
            FootSurface(
                joint.joint_id,
                points[selected],
                joints[selected],
                weights[selected],
                sole,
            )
        )
    return feet, float(np.ptp(points[:, 2]))


def _intervals(mask):
    frames = np.flatnonzero(mask)
    return (
        np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1) if len(frames) else []
    )


def _observe(feet, rig, clip):
    world = clip_world(rig, clip)
    skin = world @ np.linalg.inv(rest_world(rig))
    positions, heights = zip(*(foot.observe(skin) for foot in feet))
    return world, np.stack(positions, axis=1), np.stack(heights, axis=1)


def measure_walk_contacts(data, rig, clip, windows, clearance=0.001):
    """Measure the same locked sole windows on a differently sampled delivery clock."""
    feet, _ = foot_surfaces(data, rig)
    _, positions, heights = _observe(feet, rig, clip)
    lookup = {foot.name: i for i, foot in enumerate(feet)}
    times = np.arange(clip.frames) / clip.fps
    records = []
    for window in windows:
        side = lookup[window["foot"]]
        valid = (times >= window["start_s"] - 1e-6) & (times <= window["end_s"] + 1e-6)
        path = positions[valid, side, :2]
        if not len(path):
            raise ValueError("contact window misses the delivered motion clock")
        gap = heights[valid, side] - clearance
        arch = positions[valid, side, 2] - heights[valid, side]
        records.append(
            {
                **window,
                "samples": len(path),
                "max_slip_m": float(np.linalg.norm(path - path[0], axis=1).max()),
                "max_clearance_error_m": float(abs(gap).max()),
                "median_sole_center_above_lowest_m": float(np.median(arch)),
            }
        )
    return {
        "samples": clip.frames,
        "fps": clip.fps,
        "windows": records,
        "max_slip_m": max((r["max_slip_m"] for r in records), default=None),
        "max_clearance_error_m": max(
            (r["max_clearance_error_m"] for r in records), default=None
        ),
    }


def _level_stance(rig, clip, names, intervals):
    """Ease a planted boot toward its rest inclination, leaving toe-off and swing free."""
    world = clip_world(rig, clip)
    skin = world @ np.linalg.inv(rest_world(rig))
    ids = [j.joint_id for j in rig.joints]
    rotations = clip.rotations.copy()
    for side, interval in intervals:
        name = names[side]
        index = ids.index(name)
        parent = ids.index(rig.joints[index].parent_id)
        channel = clip.joint_ids.index(name)
        ramp = max(1, min(round(.1 * clip.fps), len(interval) // 3))
        release = max(ramp, min(round(.18 * clip.fps), len(interval) // 2))
        for frame in interval:
            # Start on an already loaded foot, but hand the final orientation
            # back to the authored pose for the transition to the next clip.
            enter = (frame - interval[0]) / ramp if interval[0] else 1.0
            leave = (interval[-1] - frame) / release
            t = min(1.0, enter, leave)
            up = skin[frame, index, :3, 2]
            if up[2] < 0.5:
                continue
            delta = _rotation_between(up, np.array([0., 0., 1.]))
            parent_basis = world[frame, parent, :3, :3]
            correction = matrix_to_quat(parent_basis.T @ delta @ parent_basis)
            # Reference fits have axis-aligned bind poses.
            local = clip.rotations[frame, channel]
            rotations[frame, channel] = quat_slerp(
                local, quat_multiply(correction, local), t * t * (3 - 2 * t)
            )
    return replace(clip, rotations=rotations)


def plant_walk(data, rig, clip, program, clearance=0.001):
    """Preserve horizontal root travel and solve observed walking support with foot IK."""
    phases, duration = program.motion_phases()
    times = np.arange(clip.frames) / clip.fps
    walking = np.zeros(clip.frames, bool)
    for phase in phases:
        if phase.intent.action == "walk":
            walking |= (times >= phase.start_fraction * duration - 1e-6) & (
                times <= phase.end_fraction * duration + 1e-6
            )
    if not walking.any():
        return clip, {"status": "no walk phase", "windows": []}
    if rig.family != "humanoid":
        raise ValueError("walk planting requires an observed humanoid rig")

    feet, height = foot_surfaces(data, rig)
    index = {j.joint_id: i for i, j in enumerate(rig.joints)}
    joint_rest = rest_world(rig)[:, :3, 3]
    chains = []
    for foot in feet:
        knee = rig.joint(foot.name).parent_id
        hip = rig.joint(knee).parent_id if knee else None
        if hip is None:
            raise ValueError("walk planting requires a two-link leg")
        ids = [index[hip], index[knee], index[foot.name]]
        reach = np.linalg.norm(np.diff(joint_rest[ids], axis=0), axis=1).sum()
        chains.append((ids[0], float(reach)))

    floor, _ = measure_floor(data, rig, clip)
    root = clip.root_translation.copy()
    root[walking, 2] += clearance - floor[walking]
    initial = replace(clip, root_translation=root)
    _, original, heights = _observe(feet, rig, initial)
    near_ground = heights - heights.min(axis=1, keepdims=True) <= 0.015 * height / 1.8
    flags = near_ground & walking[:, None]
    desired = original.copy()
    contacts = np.zeros_like(flags)
    windows = []
    selected_intervals = []
    for e, foot in enumerate(feet):
        for interval in _intervals(flags[:, e]):
            if len(interval) < max(3, round(0.06 * clip.fps)):
                continue
            desired[interval, e, :2] = np.median(original[interval, e, :2], axis=0)
            contacts[interval, e] = True
            selected_intervals.append((e, interval))
            windows.append(
                {
                    "foot": foot.name,
                    "start_s": float(times[interval[0]]),
                    "end_s": float(times[interval[-1]]),
                }
            )
    if not contacts.any(axis=0).all():
        raise ValueError(
            "each foot needs a sustained observed walking support interval"
        )

    # Blend the correction into nearby swing frames, including the transition
    # to the next phase. The closest support wins if two blend ranges overlap.
    blend = max(1, round(clip.fps * 0.1333))
    gain = contacts.astype(float)
    for e, interval in selected_intervals:
        for direction, boundary in ((-1, interval[0]), (1, interval[-1])):
            delta = desired[boundary, e, :2] - original[boundary, e, :2]
            for offset in range(1, blend + 1):
                k = boundary + offset * direction
                t = 1 - offset / (blend + 1)
                weight = t * t * (3 - 2 * t)
                if 0 <= k < clip.frames and weight > gain[k, e]:
                    gain[k, e] = weight
                    desired[k, e, :2] = original[k, e, :2] + delta * weight

    enabled = gain > 0
    total_drop = np.zeros(clip.frames)
    limit = 0.16 * min(reach for _, reach in chains)
    candidate = _level_stance(rig, initial, [f.name for f in feet], selected_intervals)
    for _ in range(6):
        world, centres, current_heights = _observe(feet, rig, candidate)
        targets = []
        drop = np.zeros(clip.frames)
        for e, (foot, (hip, reach)) in enumerate(zip(feet, chains)):
            position = world[:, index[foot.name], :3, 3]
            target = position + desired[:, e] - centres[:, e]
            target[contacts[:, e], 2] = (
                position[contacts[:, e], 2]
                + clearance
                - current_heights[contacts[:, e], e]
            )
            targets.append(target)
            delta = world[:, hip, :3, 3] - target
            allowed = np.sqrt(
                np.maximum(0, (reach * 0.985) ** 2 - np.sum(delta[:, :2] ** 2, axis=1))
            )
            drop = np.maximum(
                drop, np.where(contacts[:, e], np.maximum(0, delta[:, 2] - allowed), 0)
            )

        if drop.max() > 1e-8:
            envelope = drop.copy()
            for offset in range(1, min(blend, clip.frames)):
                w = 0.5 * (1 + np.cos(np.pi * offset / blend))
                envelope[offset:] = np.maximum(envelope[offset:], drop[:-offset] * w)
                envelope[:-offset] = np.maximum(envelope[:-offset], drop[offset:] * w)
            envelope = np.minimum(envelope, np.maximum(0, limit - total_drop))
            roots = candidate.root_translation.copy()
            roots[:, 2] -= envelope
            total_drop += envelope
            candidate = replace(candidate, root_translation=roots)
            enabled |= total_drop[:, None] > 1e-6
        for e, foot in enumerate(feet):
            candidate = two_bone_ik(
                candidate, rig, foot.name, targets[e], enabled[:, e].astype(float)
            )

    # The caller checks actual skin floor clearance again, including subframes.
    before = measure_walk_contacts(data, rig, initial, windows, clearance)
    after = measure_walk_contacts(data, rig, candidate, windows, clearance)
    if after["max_slip_m"] >= before["max_slip_m"] and before["max_slip_m"] > 0.005:
        raise ValueError("walk contact solve did not improve delivered stance")
    return candidate, {
        "status": "unreviewed observed walk planting",
        "windows": windows,
        "before": before,
        "after_ik": after,
        "max_reach_drop_m": float(total_drop.max()),
        "horizontal_root_preserved": bool(
            np.array_equal(
                clip.root_translation[:, :2], candidate.root_translation[:, :2]
            )
        ),
    }
