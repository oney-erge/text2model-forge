"""Retarget a clip between skeletons whose rest poses differ (T-pose source, A-pose target...).

Joints are matched by semantic name (or an explicit map). For a matched target joint j driven by
source joint i, let A rotate the target's rest bone direction onto the source's. The target's
world rotation since rest is then ``D_t(t) = D_s(t) A``, so its bone points where the source's
bone points at every frame (twist is carried over as well as it can be). A source hand without
fingers has no direction: the target's hand then takes the A of its forearm. Unmatched target joints
follow their parent rigidly. The hips' path is scaled by the ratio of hip heights, also where a skeleton's
first bone is a marker on the floor. Contacts can be re-planted afterwards with ``ik.plant_contacts``.
"""
from __future__ import annotations

import numpy as np

from .contracts import ArticulationSpec
from .motion import MotionClip, clip_world, matrix_to_quat, rest_world


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * k @ k
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _align_children(target_dirs: list[np.ndarray], source_dirs: list[np.ndarray]) -> np.ndarray | None:
    """Rotation taking the target's child directions onto the source's (Kabsch on unit vectors).

    None when the directions do not span a plane, so a single-direction alignment is used instead.
    """
    t = np.array([d / max(np.linalg.norm(d), 1e-12) for d in target_dirs])
    s = np.array([d / max(np.linalg.norm(d), 1e-12) for d in source_dirs])
    if np.linalg.matrix_rank(t, tol=1e-3) < 2 or np.linalg.matrix_rank(s, tol=1e-3) < 2:
        return None
    u, _, vt = np.linalg.svd(t.T @ s)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _hips_stand(source: ArticulationSpec, target: ArticulationSpec, mapping: dict[str, str], s_rest: np.ndarray,
                t_rest: np.ndarray) -> np.ndarray | None:
    """What the pelvis of one standing person is to that of another: a turn about the vertical, from hip to hip. None for other bodies.

    Both skeletons rest upright, so neither pelvis is tipped there. Where a maker puts its centre says nothing about that: the lower
    back and the hip joints of the CMU skeleton begin in the centre of the hips, and lined up by the directions to them every CMU
    recording came onto another body with the hips tipped 65 degrees under an upright chest. An orc whose pelvis lies behind its legs
    was tipped by 57 in everything it did (26 December)."""
    if source.family != "humanoid" or target.family != "humanoid":
        return None
    s_index, t_index = ({j.joint_id: i for i, j in enumerate(spec.joints)} for spec in (source, target))
    hips = {j.semantic: j.joint_id for j in target.joints if j.semantic in ("thigh_l", "thigh_r") and j.joint_id in mapping}
    if len(hips) < 2:
        return None
    across = [rest[index[left], :2, 3] - rest[index[right], :2, 3] for rest, index, left, right in (
        (t_rest, t_index, hips["thigh_l"], hips["thigh_r"]), (s_rest, s_index, mapping[hips["thigh_l"]], mapping[hips["thigh_r"]]))]
    if min(np.linalg.norm(a) for a in across) < 1e-6:
        return None
    turn = np.arctan2(across[1][1], across[1][0]) - np.arctan2(across[0][1], across[0][0])
    return np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])


def semantic_map(source: ArticulationSpec, target: ArticulationSpec) -> dict[str, str]:
    """Target joint id -> source joint id for every semantic name both share.

    When several source joints carry one semantic name (CMU's ``lhipjoint`` and ``lfemur`` are both
    ``thigh_l``; ``upperback`` and ``thorax`` both ``chest``), the one whose own children carry the
    target joint's child names wins, then the deeper one: the femur, not the fixed pelvis-to-hip
    offset, must drive the thigh.
    """
    candidates: dict[str, list[str]] = {}
    for joint in source.joints:
        if joint.semantic:
            candidates.setdefault(joint.semantic, []).append(joint.joint_id)
    source_by_id = {j.joint_id: j for j in source.joints}
    source_children = source.children()
    target_by_id = {j.joint_id: j for j in target.joints}
    target_children = target.children()

    def score(source_id: str, target_id: str) -> int:
        wanted = {target_by_id[c].semantic for c in target_children[target_id]} - {None}
        have = {source_by_id[c].semantic for c in source_children[source_id]} - {None}
        return len(wanted & have)

    mapping = {}
    for joint in target.joints:
        options = candidates.get(joint.semantic or "", [])
        if options:
            # max keeps the first of equal scores; reversed() makes that the deeper (later) joint.
            mapping[joint.joint_id] = max(reversed(options), key=lambda s: score(s, joint.joint_id))
    return mapping


def _nearest_mapped(spec: ArticulationSpec, joint_id: str, mapping: dict[str, str]) -> list[str]:
    """The first mapped joint down each branch below ``joint_id``."""
    children, found, below = spec.children(), [], [joint_id]
    while below:
        for child in children[below.pop(0)]:
            (found if child in mapping else below).append(child)
    return found


def _bone_direction(spec: ArticulationSpec, world: np.ndarray, joint_id: str, mapped: set[str] | None = None) -> np.ndarray | None:
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    children = spec.children()[joint_id]
    preferred = [c for c in children if mapped is None or c in mapped] or children
    if not preferred:
        return None
    direction = np.mean([world[index[c], :3, 3] for c in preferred], axis=0) - world[index[joint_id], :3, 3]
    return direction if np.linalg.norm(direction) > 1e-9 else None


def _travellers(source: ArticulationSpec, target: ArticulationSpec, mapping: dict[str, str]) -> tuple[int, int]:
    """The joint of each skeleton whose path is the body's: the target's first bone and what drives it, else the two hips.

    Many characters begin with a bone on the floor that is no part of the body. Its height was taken for the hips': one 1.7 cm up
    gave a person a fiftieth of its travel, and one at 0 the metres of a body of another size (26 December)."""
    s_index, t_index = ({j.joint_id: i for i, j in enumerate(spec.joints)} for spec in (source, target))
    s_root, t_root = (next(i for i, j in enumerate(spec.joints) if j.parent_id is None) for spec in (source, target))
    for joint in (target.joints[t_root], *(j for j in target.joints if j.semantic == "pelvis")):
        if joint.joint_id in mapping:
            return s_index[mapping[joint.joint_id]], t_index[joint.joint_id]
    return s_root, t_root


def retarget(clip: MotionClip, source: ArticulationSpec, target: ArticulationSpec, *,
             mapping: dict[str, str] | None = None, scale_root: bool = True,
             reversed_chains: bool = False, relative: bool = False) -> tuple[MotionClip, dict]:
    """Return the clip on ``target`` plus a report of matched and unmatched joints.

    Both skeletons must use world-aligned binds (identity bind rotations), as every rig built by
    this package does; deltas are then world rotations since rest.

    ``reversed_chains``: where a target bone and its source bone point opposite ways at rest (a snake rig hung from its
    head mapped onto one rooted behind the neck), align the target to the reversed source direction. A body segment
    turns the same whichever end is its parent, so its rotation carries over; aligning to the forward direction would
    flip the segment end for end.

    ``relative``: each target bone keeps its own rest direction and turns by its source bone's rotation since rest,
    instead of taking the source bone's direction. For bodies built differently from their source: a kaiju driven by a
    person (data plan 11D) keeps its forward lean and zigzag legs; aligned, it stood upright with its tail on the floor.
    """
    for spec, label in ((source, "source"), (target, "target")):
        if any(not np.allclose(j.rotation_xyzw, (0.0, 0.0, 0.0, 1.0), atol=1e-6) for j in spec.joints):
            raise ValueError(f"{label} skeleton needs world-aligned binds (identity bind rotations)")
    mapping = mapping if mapping is not None else semantic_map(source, target)
    s_index = {j.joint_id: i for i, j in enumerate(source.joints)}
    t_index = {j.joint_id: i for i, j in enumerate(target.joints)}
    s_rest, t_rest = rest_world(source), rest_world(target)
    s_world = clip_world(source, clip)                                  # (T, Js, 4, 4)
    frames = clip.frames
    reverse = {v: k for k, v in mapping.items()}
    world_rotation = np.tile(np.eye(3), (frames, len(target.joints), 1, 1))
    order = []
    placed: set[str] = set()
    pending = list(target.joints)
    while pending:
        nxt = []
        for joint in pending:
            if joint.parent_id is None or joint.parent_id in placed:
                order.append(joint)
                placed.add(joint.joint_id)
            else:
                nxt.append(joint)
        pending = nxt
    alignments, turned = {}, {}
    parent_of = {joint.joint_id: joint.parent_id for joint in target.joints}
    for joint in order:
        j = t_index[joint.joint_id]
        source_id = mapping.get(joint.joint_id)
        if source_id is None:
            world_rotation[:, j] = world_rotation[:, t_index[joint.parent_id]] if joint.parent_id else np.eye(3)
            continue
        i = s_index[source_id]
        # Source rest rotation is identity in world-aligned binds; the delta is the world rotation.
        delta = s_world[:, i, :3, :3] @ s_rest[i, :3, :3].T
        if relative:
            alignments[joint.joint_id] = 0.0
            world_rotation[:, j] = delta
            continue
        d_target = _bone_direction(target, t_rest, joint.joint_id, set(mapping))
        d_source = None
        alignment = None
        child_targets = [c for c in target.children()[joint.joint_id] if c in mapping]
        if joint.semantic == "pelvis":
            # The spine may begin with a bone that nothing drives. The two thighs alone do not say which way is up.
            child_targets = _nearest_mapped(target, joint.joint_id, mapping)
            alignment = _hips_stand(source, target, mapping, s_rest, t_rest)
        if alignment is None and len(child_targets) >= 2:
            # Several mapped children (pelvis: spine and both hips) fix the joint's whole frame; their
            # mean direction alone leaves the roll about it free, which tilts the hips.
            alignment = _align_children(
                [t_rest[t_index[c], :3, 3] - t_rest[j, :3, 3] for c in child_targets],
                [s_rest[s_index[mapping[c]], :3, 3] - s_rest[i, :3, 3] for c in child_targets])
        if alignment is None and d_target is not None:
            if child_targets:
                child_sources = [mapping[c] for c in child_targets]
                d_source = np.mean([s_rest[s_index[c], :3, 3] for c in child_sources], axis=0) - s_rest[i, :3, 3]
            else:
                d_source = _bone_direction(source, s_rest, source_id)
        if alignment is None:
            if (reversed_chains and d_target is not None and d_source is not None
                    and float(np.dot(d_target, d_source)) < -0.3 * np.linalg.norm(d_target) * np.linalg.norm(d_source)):
                d_source = -d_source
            if d_target is not None and d_source is not None:
                alignment = _rotation_between(d_target, d_source)
            else:
                alignment = np.eye(3)
                if (joint.semantic or "").startswith("hand_"):
                    # Left as it was, a hand that hangs at rest was lowered once more with the arm of a source that rests in a T,
                    # and stood at a right angle to its forearm (25 December). A foot, a toe and a head keep to the world.
                    above = joint.parent_id
                    while above is not None and above not in turned:
                        above = parent_of[above]
                    alignment = turned.get(above, alignment)
        turned[joint.joint_id] = alignment
        alignments[joint.joint_id] = float(np.degrees(np.arccos(np.clip((np.trace(alignment) - 1) / 2, -1, 1))))
        world_rotation[:, j] = delta @ alignment
    local = np.empty_like(world_rotation)
    for joint in order:
        j = t_index[joint.joint_id]
        local[:, j] = world_rotation[:, j] if joint.parent_id is None else \
            np.swapaxes(world_rotation[:, t_index[joint.parent_id]], -1, -2) @ world_rotation[:, j]
    s_hips, t_hips = _travellers(source, target, mapping)
    ratio = 1.0
    if scale_root:
        s_height = s_rest[s_hips, 2, 3] - s_rest[:, 2, 3].min()
        t_height = t_rest[t_hips, 2, 3] - t_rest[:, 2, 3].min()
        ratio = float(t_height / s_height) if s_height > 1e-6 and t_height > 1e-6 else 1.0
    root_path = (s_world[:, s_hips, :3, 3] - s_rest[s_hips, :3, 3]) * ratio
    n = t_hips                                                          # the first bone goes where it brings the hips onto their path
    while target.joints[n].parent_id is not None:
        above = t_index[target.joints[n].parent_id]
        bone = t_rest[n, :3, 3] - t_rest[above, :3, 3]
        root_path = root_path + bone - world_rotation[:, above] @ bone
        n = above
    result = MotionClip(fps=clip.fps, joint_ids=[j.joint_id for j in target.joints], rotations=matrix_to_quat(local),
                        root_translation=root_path, name=clip.name, source=f"{clip.source}+retarget", licence=clip.licence)
    report = {"matched": len(mapping), "target_joints": len(target.joints),
              "unmatched_target": [j.joint_id for j in target.joints if j.joint_id not in mapping][:40],
              "root_scale": ratio, "rest_alignment_deg": {k: round(v, 1) for k, v in alignments.items()},
              "reverse_map_size": len(reverse)}
    return result, report
