"""Clip <-> tensor features shared by T2 and T3.

Per joint per frame (12 channels): delta rotation in 6D (6), position relative to the root (3) and
velocity (3). The root token's position channels carry the root's own trajectory relative to its
rest position, so global motion (travel, jumps, falls) is learnt too. Skeleton conditioning per
joint: rest offset to the parent (3), rest position relative to the root (3), depth, spectral
features (8) and flags (carries a rigid prop, part mass share) from the Behaviour Sheet.
"""
from __future__ import annotations

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import (MotionClip, clip_world, rest_world, rotation_6d, rotation_6d_to_quat)

CHANNELS = 12
SKELETON_CHANNELS = 3 + 3 + 1 + 8 + 2


def depths(spec: ArticulationSpec) -> np.ndarray:
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    result = np.zeros(len(spec.joints))
    for i, joint in enumerate(spec.joints):
        d, current = 0, joint.parent_id
        while current is not None:
            d += 1
            current = spec.joints[index[current]].parent_id
        result[i] = d
    return result


def graph_distances(spec: ArticulationSpec) -> np.ndarray:
    """Hop distances between joints on the skeleton tree."""
    count = len(spec.joints)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    neighbours = [[] for _ in range(count)]
    for i, joint in enumerate(spec.joints):
        if joint.parent_id is not None:
            p = index[joint.parent_id]
            neighbours[i].append(p)
            neighbours[p].append(i)
    result = np.full((count, count), count, dtype=np.int64)
    for start in range(count):
        result[start, start] = 0
        frontier = [start]
        while frontier:
            nxt = []
            for node in frontier:
                for other in neighbours[node]:
                    if result[start, other] > result[start, node] + 1:
                        result[start, other] = result[start, node] + 1
                        nxt.append(other)
            frontier = nxt
    return result


def spectral(spec: ArticulationSpec, k: int = 8) -> np.ndarray:
    count = len(spec.joints)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    adjacency = np.zeros((count, count))
    for i, joint in enumerate(spec.joints):
        if joint.parent_id is not None:
            adjacency[i, index[joint.parent_id]] = adjacency[index[joint.parent_id], i] = 1.0
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    _, vectors = np.linalg.eigh(laplacian)
    features = vectors[:, 1:k + 1]
    if features.shape[1] < k:
        features = np.pad(features, ((0, 0), (0, k - features.shape[1])))
    return features * np.sign(features[0:1] + 1e-12)


def skeleton_features(spec: ArticulationSpec, *, prop_flags: np.ndarray | None = None,
                      mass_share: np.ndarray | None = None) -> np.ndarray:
    """(J, SKELETON_CHANNELS) conditioning, scale-normalised by the skeleton's extent."""
    world = rest_world(spec)[:, :3, 3]
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    scale = float(np.ptp(world, axis=0).max()) or 1.0
    offsets = np.array([j.translation for j in spec.joints]) / scale
    relative = (world - world[root]) / scale
    count = len(spec.joints)
    flags = np.zeros((count, 2))
    if prop_flags is not None:
        flags[:, 0] = prop_flags
    if mass_share is not None:
        flags[:, 1] = mass_share
    return np.concatenate([offsets, relative, depths(spec)[:, None] / 16.0, spectral(spec), flags], axis=1).astype(np.float32)


def clip_features(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """(T, J, CHANNELS) features in spec joint order; positions normalised by skeleton extent."""
    order = [clip.joint_ids.index(j.joint_id) for j in spec.joints]
    world = clip_world(spec, clip)
    positions = world[..., :3, 3]
    scale = float(np.ptp(rest_world(spec)[:, :3, 3], axis=0).max()) or 1.0
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    rest_root = rest_world(spec)[root, :3, 3]
    relative = positions - positions[:, root:root + 1]
    relative[:, root] = positions[:, root] - rest_root
    velocity = np.zeros_like(positions)
    velocity[1:] = (positions[1:] - positions[:-1]) * clip.fps / scale
    rot6 = rotation_6d(clip.rotations[:, order])
    return np.concatenate([rot6, relative / scale, velocity], axis=-1).astype(np.float32)


ROOT_MODES = ("world", "heading")


def heading_yaw(features: np.ndarray, root: int) -> np.ndarray:
    """(T,) the root's facing about the up axis, 0 facing -Y (``deliver``'s convention): the ground projection of the root
    rotation's -Y column (the 6D features hold the matrix's first two columns)."""
    second = np.asarray(features[:, root, 3:6], dtype=np.float64)
    return np.arctan2(-second[:, 0], second[:, 1])


def _turn(xy: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """``xy`` (T, ..., 2) turned by ``angle`` (T,) about the up axis."""
    c, s = np.cos(angle), np.sin(angle)
    shape = (-1,) + (1,) * (xy.ndim - 2)
    c, s = c.reshape(shape), s.reshape(shape)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1)


def to_heading(features: np.ndarray, root: int) -> np.ndarray:
    """World features (``clip_features``) in the root's own heading frame (plan R2, 11 December): every joint's ground
    position relative to the root and every velocity turned by minus the root's facing, and the root's ground position
    dropped (its travel is its heading-frame velocity, the 9:11 channels). Run 9 walked straight but 4-22 degrees off its
    facing: in world features nothing tied the root's path to its rotation; here travel is stated in the facing frame,
    so a walk forward is forward wherever the body turns. Heights and rotations are unchanged."""
    out = np.array(features, dtype=np.float32, copy=True)
    yaw = heading_yaw(features, root)
    others = [j for j in range(out.shape[1]) if j != root]
    out[:, others, 6:8] = _turn(np.asarray(features[:, others, 6:8], np.float64), -yaw)
    out[:, :, 9:11] = _turn(np.asarray(features[:, :, 9:11], np.float64), -yaw)
    out[:, root, 6:8] = 0.0
    return out


def from_heading(features: np.ndarray, root: int, fps: float) -> np.ndarray:
    """Inverse of ``to_heading``: velocities and positions turned back by the root's facing, and the root's ground path
    integrated from its world velocity (frame 0 at the rest position; features are in skeleton extents, so a frame moves
    the root by velocity / fps)."""
    out = np.array(features, dtype=np.float32, copy=True)
    yaw = heading_yaw(features, root)
    others = [j for j in range(out.shape[1]) if j != root]
    out[:, others, 6:8] = _turn(np.asarray(features[:, others, 6:8], np.float64), yaw)
    velocity = _turn(np.asarray(features[:, :, 9:11], np.float64), yaw)
    out[:, :, 9:11] = velocity
    path = np.zeros((out.shape[0], 2))
    path[1:] = np.cumsum(velocity[1:, root] / float(fps), axis=0)
    out[:, root, 6:8] = path
    return out


CONTROL_ROOT_MAX_H = 0.05      # a control bone sits at the ground: within this share of the rig's height of its lowest joint


def control_root(spec: ArticulationSpec) -> str | None:
    """The id of a body-less control bone on top of the hierarchy, at the ground above the pelvis (as Quaternius' UAL and
    KayKit rigs have), else None. Every sampled human training clip has its pelvis on top (800 of 800), and run 7 barely
    moved the UAL mannequin through one: forward 0.02 h, 2.57 h with the pelvis on top (reviewer, 11 December)."""
    top = [j for j in spec.joints if j.parent_id is None]
    if len(top) != 1 or top[0].semantic:
        return None
    children = [j for j in spec.joints if j.parent_id == top[0].joint_id]
    if len(children) != 1 or children[0].semantic != "pelvis":
        return None
    rest = rest_world(spec)[:, :3, 3]
    index = next(n for n, j in enumerate(spec.joints) if j is top[0])
    if rest[index, 2] - rest[:, 2].min() > CONTROL_ROOT_MAX_H * (float(np.ptp(rest[:, 2])) or 1.0):
        return None
    return top[0].joint_id


def without_control_root(spec: ArticulationSpec) -> ArticulationSpec:
    """The rig with its control bone folded out (``control_root``): the pelvis on top, every rest position kept."""
    bone = control_root(spec)
    if bone is None:
        return spec
    top = next(j for j in spec.joints if j.joint_id == bone)
    if any(not np.allclose(j.rotation_xyzw, (0.0, 0.0, 0.0, 1.0), atol=1e-6) for j in spec.joints):
        return spec                                        # only world-aligned binds fold by adding translations
    joints = []
    for j in spec.joints:
        if j is top:
            continue
        if j.parent_id == bone:
            j = j.model_copy(update={"parent_id": None,
                                     "translation": tuple(float(a) + float(b) for a, b in zip(top.translation, j.translation))})
        joints.append(j)
    return spec.model_copy(update={"joints": joints})


def features_to_clip(spec: ArticulationSpec, features: np.ndarray, *, fps: float = 30.0, name: str = "generated",
                     source: str = "forge-t2", licence: str = "research") -> MotionClip:
    """Inverse of ``clip_features`` for rotations and the root trajectory.

    Features one joint short of a rig with a control bone were made on the rig without it (``without_control_root``): the
    bone goes back at rest, carrying the root path, so every body joint stays where the features put it."""
    bone = control_root(spec)
    if bone is not None and np.asarray(features).shape[1] == len(spec.joints) - 1:
        body = features_to_clip(without_control_root(spec), features, fps=fps, name=name, source=source, licence=licence)
        at = next(n for n, j in enumerate(spec.joints) if j.joint_id == bone)
        rotations = np.insert(body.rotations, at, np.array([0.0, 0.0, 0.0, 1.0]), axis=1)
        return MotionClip(fps=fps, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations,
                          root_translation=body.root_translation, name=name, source=source, licence=licence)
    scale = float(np.ptp(rest_world(spec)[:, :3, 3], axis=0).max()) or 1.0
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    rotations = rotation_6d_to_quat(np.asarray(features[..., :6], dtype=np.float64))
    root_translation = np.asarray(features[:, root, 6:9], dtype=np.float64) * scale
    return MotionClip(fps=fps, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations,
                      root_translation=root_translation, name=name, source=source, licence=licence)
