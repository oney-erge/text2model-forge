"""Fit joints to the body: pull each joint into the volume, to the centre of its cross-section.

Part of plan §4 G ("pull each joint inside the volume, towards the medial axis"). A joint is moved
only within the plane perpendicular to its bone, to the centroid of the solid cross-section it
belongs to (the connected component of the slice nearest the joint), so a limb joint lands in the
middle of its limb and a spine joint in the middle of the torso. Movement is bounded, recorded per
joint, and children keep their world positions unless they are moved themselves.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .contracts import ArticulationSpec
from .motion import rest_world
from .voxel_binding import voxelize


def _component(mask2d: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    seen = np.zeros_like(mask2d)
    if not mask2d[start]:
        return seen
    queue = deque([start])
    seen[start] = True
    while queue:
        i, j = queue.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < mask2d.shape[0] and 0 <= b < mask2d.shape[1] and mask2d[a, b] and not seen[a, b]:
                seen[a, b] = True
                queue.append((a, b))
    return seen


def centre_joints(spec: ArticulationSpec, vertices: np.ndarray, faces: np.ndarray, *, resolution: int = 96,
                  max_move_fraction: float = 0.08, radius_fraction: float = 0.25, skip: set[str] | None = None,
                  grid: dict | None = None, global_offset: bool = True) -> tuple[ArticulationSpec, dict]:
    """Return a spec whose joints sit at the centres of their body cross-sections, and a report.

    With ``global_offset``, a first pass measures every joint's displacement to its cross-section
    centre; when most joints agree (a rig shifted as a whole, as when equipment widened the
    bounding box it was placed in), the median offset is applied to the whole skeleton before the
    local pass.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    grid = grid or voxelize(vertices, faces, resolution)
    report_global = None
    if global_offset:
        _, first = _centre_pass(spec, vertices, grid, max_move_fraction=0.3, radius_fraction=0.35, skip=skip)
        shifts = np.array([m["shift"] for m in first["joints"].values() if m.get("moved", 0) > 0])
        height = float(np.ptp(vertices, axis=0).max()) or 1.0
        if len(shifts) >= max(3, len(spec.joints) // 3):
            # Consensus over joints: the shift most other joints agree with (within 4% of height).
            tolerance = 0.04 * height
            counts = [(np.linalg.norm(shifts - h, axis=1) < tolerance).sum() for h in shifts]
            best = shifts[int(np.argmax(counts))]
            inliers = np.linalg.norm(shifts - best, axis=1) < tolerance
            median = shifts[inliers].mean(axis=0)
            agreement = float(inliers.mean())
            if agreement >= 0.3 and np.linalg.norm(median) > 0.02 * height:
                root = next(j for j in spec.joints if j.parent_id is None)
                joints = [j.model_dump() for j in spec.joints]
                for data in joints:
                    if data["joint_id"] == root.joint_id:
                        data["translation"] = tuple(float(x) for x in np.asarray(data["translation"]) + median)
                spec = ArticulationSpec.model_validate({**spec.model_dump(), "joints": joints})
                report_global = {"offset": [round(float(x), 5) for x in median], "agreement": round(agreement, 3)}
    fitted, report = _centre_pass(spec, vertices, grid, max_move_fraction=max_move_fraction,
                                  radius_fraction=radius_fraction, skip=skip)
    report["global_offset"] = report_global
    return fitted, report


def _centre_pass(spec: ArticulationSpec, vertices: np.ndarray, grid: dict, *, max_move_fraction: float,
                 radius_fraction: float, skip: set[str] | None) -> tuple[ArticulationSpec, dict]:
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    height = float(np.ptp(vertices, axis=0).max()) or 1.0
    world = rest_world(spec)
    positions = world[:, :3, 3].copy()
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    children = spec.children()
    cells = np.argwhere(solid)
    centres = origin + (cells + 0.5) * size
    moved: dict[str, dict] = {}
    new_positions = positions.copy()
    for i, joint in enumerate(spec.joints):
        if skip and joint.joint_id in skip:
            continue
        kids = children[joint.joint_id]
        if kids:
            end = np.mean([positions[index[k]] for k in kids], axis=0)
            direction = end - positions[i]
            # Measure 30% into the bone, where the slice cuts the limb alone, not limb plus torso.
            probe = positions[i] + 0.3 * direction
            reach = 0.6 * float(np.linalg.norm(direction))
        elif joint.parent_id:
            direction = positions[i] - positions[index[joint.parent_id]]
            probe = positions[i]
            reach = 0.6 * float(np.linalg.norm(direction))
        else:
            direction = np.array([0.0, 0.0, 1.0])
            probe = positions[i]
            reach = radius_fraction * height
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
        trunk = joint.parent_id is None or (joint.group or "").split("_")[0] in {"spine", "head", "neck", "tail"}
        radius = radius_fraction * height if trunk else min(radius_fraction * height, max(reach, 4 * size))
        along = (centres - probe) @ direction
        in_plane = np.abs(along) <= size * 0.75
        radial = centres[in_plane] - probe - np.outer(along[in_plane], direction)
        near = np.linalg.norm(radial, axis=1) <= radius
        candidates = centres[in_plane][near]
        if len(candidates) < 3:
            moved[joint.joint_id] = {"status": "no cross-section found", "moved": 0.0}
            continue
        helper = np.array([1.0, 0, 0]) if abs(direction[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(direction, helper)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        relative = candidates - probe
        uv = np.stack([relative @ u, relative @ v], axis=1)
        grid2d = np.floor(uv / size).astype(int)
        low = grid2d.min(axis=0)
        shape2d = tuple(grid2d.max(axis=0) - low + 1)
        mask2d = np.zeros(shape2d, dtype=bool)
        mask2d[tuple((grid2d - low).T)] = True
        distance = np.linalg.norm(uv, axis=1)
        start = tuple(grid2d[np.argmin(distance)] - low)
        component = _component(mask2d, start)
        members = component[tuple((grid2d - low).T)]
        centroid = candidates[members].mean(axis=0)
        offset = centroid - probe
        shift = offset - (offset @ direction) * direction
        length = float(np.linalg.norm(shift))
        limit = max_move_fraction * height
        if length > limit:
            shift *= limit / length
        new_positions[i] = positions[i] + shift
        moved[joint.joint_id] = {"status": "inside" if bool(distance.min() < size) else "was_outside",
                                 "moved": round(float(np.linalg.norm(shift)), 5), "shift": shift.tolist(),
                                 "capped": bool(length > limit), "cross_section_voxels": int(members.sum())}
    joints = []
    for i, joint in enumerate(spec.joints):
        parent = new_positions[index[joint.parent_id]] if joint.parent_id else np.zeros(3)
        data = joint.model_dump()
        data["translation"] = tuple(float(x) for x in new_positions[i] - parent)
        if moved.get(joint.joint_id, {}).get("moved", 0.0) > 0:
            data["evidence_ids"] = [*joint.evidence_ids, "joint_fit:cross_section_centroid"]
        joints.append(data)
    fitted = ArticulationSpec.model_validate({**spec.model_dump(), "joints": joints})
    report = {"joints": moved, "moved_joints": sum(1 for m in moved.values() if m.get("moved", 0) > 0),
              "mean_move_fraction": float(np.mean([m.get("moved", 0) for m in moved.values()]) / height),
              "voxel_size": size}
    return fitted, report
