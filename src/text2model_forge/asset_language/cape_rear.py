"""A moving rear-surface collision field for the garment particle solver."""

from __future__ import annotations

import numpy as np

from ..articulation.motion import matrix_to_quat, quat_slerp, quat_to_matrix, rest_world
from .cape_collision import _body_triangles, rear_depth
from .skin_strain import apply_body_morphs, morph_body_positions


def _depth_grid(points, faces, origin, cell, size):
    # Triangle centers supplement the projected vertex field. A one-cell
    # conservative expansion gives the iterative solver clearance at seams.
    samples = np.concatenate((points, points[faces].mean(axis=1)))
    cells = np.floor((samples[:, [0, 2]] - origin) / cell).astype(int)
    inside = ((cells >= 0) & (cells < size)).all(axis=1)
    grid = np.full((size, size), -np.inf, np.float32)
    np.maximum.at(grid, tuple(cells[inside].T), samples[inside, 1])
    padded = np.pad(grid, 1, constant_values=-np.inf)
    return np.maximum.reduce(
        [padded[i : i + size, j : j + size] for i in range(3) for j in range(3)]
    )


def rear_surface_projector(
    source, rig, motion, world, vertices, pinned, pin_joint, clip_name
):
    """Return an animated collision field and surface-corrected seam targets."""
    points, joints, weights, faces = _body_triangles(source, rig)
    rest = rest_world(rig)
    body_skin = world @ np.linalg.inv(rest)[None]
    root = next(i for i, joint in enumerate(rig.joints) if joint.parent_id is None)
    root_world = world[:, root]
    rotations = matrix_to_quat(root_world[:, :3, :3])
    translations = root_world[:, :3, 3]
    skin = np.linalg.inv(root_world)[:, None] @ body_skin
    morphs = morph_body_positions(
        source, clip_name, np.arange(motion.frames) / motion.fps
    )
    height = float(np.ptp(points[:, 2]))
    cell = height / 100.0
    origin = -np.full(2, 1.1 * height)
    size = 220
    margin = 0.006
    maps = []
    seams = []
    drapes = []
    seam_shift = []
    chest = next(i for i, joint in enumerate(rig.joints) if joint.joint_id == "chest")
    centre = np.einsum(
        "ti,tij->tj", world[:, chest, :3, 3] - translations, root_world[:, :3, :3]
    )[:, 1]
    rear_limit = centre * 0.5 - height * 0.015
    for frame in range(motion.frames):
        frame_points = apply_body_morphs(points, morphs, frame)
        posed = np.einsum(
            "nkij,nk,nj->ni", skin[frame, joints, :3, :], weights, frame_points
        )
        maps.append(_depth_grid(posed, faces, origin, cell, size))
        matrices = body_skin[frame, pin_joint[pinned]]
        target = (
            np.einsum("nij,nj->ni", matrices[:, :3, :3], vertices[pinned])
            + matrices[:, :3, 3]
        )
        local = (target - translations[frame]) @ root_world[frame, :3, :3]
        depth = rear_depth(local, posed[faces])
        shift = np.clip(depth + margin - local[:, 1], 0., max(0., .02 * height - 1e-5))
        # Keep the whole neckline congruent even when one shoulder moves
        # behind it. Independent pin offsets can stretch a short seam edge.
        local[:, 1] += shift.max()
        seams.append(local @ root_world[frame, :3, :3].T + translations[frame])
        chest_matrix = skin[frame, chest]
        drape = vertices @ chest_matrix[:3, :3].T + chest_matrix[:3, 3]
        drape[:, 1] += shift.max()
        drapes.append(drape)
        seam_shift.append(float(shift.max()))
    maps = np.asarray(maps)
    drapes = np.asarray(drapes)
    drop = np.maximum(0.0, vertices[pinned, 2].mean() - vertices[:, 2])
    last = None
    matrix = translation = grid = drape = None
    bound = 0.0

    def project(position, free, frame, fraction):
        nonlocal last, matrix, translation, grid, bound, drape
        key = (frame, fraction)
        if last != key:
            nxt = min(frame + 1, motion.frames - 1)
            matrix = quat_to_matrix(
                quat_slerp(rotations[frame], rotations[nxt], fraction)
            )
            translation = (
                translations[frame] * (1 - fraction) + translations[nxt] * fraction
            )
            grid = maps[frame] if fraction <= 0 else np.maximum(maps[frame], maps[nxt])
            drape = drapes[frame] * (1 - fraction) + drapes[nxt] * fraction
            bound = rear_limit[frame] * (1 - fraction) + rear_limit[nxt] * fraction
            last = key
        local = (position[free] - translation) @ matrix
        # A shoulder-pinned hanging cape may swing, but cannot flip upward
        # through its own neckline. Bound the swing by its distance from it.
        guide = drape[free]
        reach = drop[free]
        local[:, 0] = np.clip(
            local[:, 0], guide[:, 0] - 0.40 * reach, guide[:, 0] + 0.40 * reach
        )
        local[:, 2] = np.minimum(local[:, 2], guide[:, 2] + 0.45 * reach)
        local[:, 1] = np.minimum(local[:, 1], guide[:, 1] + 0.70 * reach)
        cells = np.floor((local[:, [0, 2]] - origin) / cell).astype(int)
        inside = ((cells >= 0) & (cells < size)).all(axis=1)
        depth = np.full(len(local), bound)
        depth[inside] = np.maximum(depth[inside], grid[tuple(cells[inside].T)] + margin)
        local[:, 1] = np.maximum(local[:, 1], depth)
        position[free] = local @ matrix.T + translation
        return position

    return (
        project,
        np.asarray(seams),
        {
            "grid_cell_m": cell,
            "grid_size": size,
            "samples": motion.frames,
            "max_surface_seam_adjustment_m": max(seam_shift),
            "hanging_drape_constraint": True,
        },
    )
