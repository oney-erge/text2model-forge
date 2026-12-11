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
