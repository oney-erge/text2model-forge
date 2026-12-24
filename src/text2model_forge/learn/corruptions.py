"""Automatic corruptions of good clips: the negatives the critic (T3) learns from (plan §4 T3).

Each corruption returns a damaged clip plus labels saying which frames and joints are bad and
why. Skeleton-level corruptions need only a clip; mesh-level ones (prop bending, cloth skinned to
the legs) change the binding and are produced by ``mesh_corruptions``. The corruptions are the
failures seen on 2 December: bending props, tearing cloth, skating feet, jitter, impossible
joints, motion too small to read, frozen limbs and pops.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import (MotionClip, axis_angle_to_quat, clip_world, joint_positions, quat_angle, quat_multiply,
                                   quat_normalize, rest_world, standing_height)
from ..articulation.skeletons import effectors, group_joints

KINDS = ("jitter", "limit_violation", "crushed_amplitude", "time_reversal", "frozen_limb", "foot_skate", "pop",
         "prop_bending", "cloth_skinned")


@dataclass
class Corruption:
    kind: str
    clip: MotionClip
    bad_frames: np.ndarray          # (T,) bool
    bad_joints: np.ndarray          # (J,) bool, in clip joint order
    severity: float
    note: str = ""


def _copy(clip: MotionClip, rotations=None, root=None, name_suffix="") -> MotionClip:
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids),
                      rotations=clip.rotations.copy() if rotations is None else rotations,
                      root_translation=clip.root_translation.copy() if root is None else root,
                      translations=None if clip.translations is None else clip.translations.copy(),
                      contacts=clip.contacts, contact_ids=list(clip.contact_ids), name=clip.name + name_suffix,
                      source=clip.source, licence=clip.licence)


def _scale(q: np.ndarray, factor: float | np.ndarray) -> np.ndarray:
    angle = quat_angle(q)
    axis = q[..., :3] * np.sign(q[..., 3:4] + 1e-12)
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.where(norm > 1e-9, axis / np.maximum(norm, 1e-12), np.array([1.0, 0, 0]))
    return axis_angle_to_quat(axis, angle * factor)


# Calibration for D3 (reviewer, 10 December; data plan 9.2). The 6 December reference check found jitter's low end
# invisible in stills and foot skate's drift in source units; a pop or a twist on a fingertip moves nothing anyone sees.
JITTER_RAD = (0.06, 0.15)
SKATE_STEP_H = (0.015, 0.04)         # random-walk step a frame, in body heights: at least 0.45 h/s, above the 0.4 h/s
                                     # stance-slide rule of the board review (data plan 11E)
MIN_REACH_H = 0.1                    # a pop or twist goes on a joint that carries at least this much body


def visible_joints(clip: MotionClip, spec: ArticulationSpec, *, height: float | None = None,
                   min_reach_h: float = MIN_REACH_H) -> list[int]:
    """Clip indices of the non-root joints whose rest subtree reaches at least ``min_reach_h`` body heights."""
    height = height or standing_height(spec)
    rest = joint_positions(rest_world(spec))
    spec_index = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
    children: dict[str, list[str]] = {}
    for joint in spec.joints:
        if joint.parent_id is not None:
            children.setdefault(joint.parent_id, []).append(joint.joint_id)
    chosen = []
    for k, joint_id in enumerate(clip.joint_ids):
        if spec.joint(joint_id).parent_id is None:
            continue
        stack, reach = list(children.get(joint_id, [])), 0.0
        while stack:
            child = stack.pop()
            reach = max(reach, float(np.linalg.norm(rest[spec_index[child]] - rest[spec_index[joint_id]])))
            stack += children.get(child, [])
        if reach >= min_reach_h * height:
            chosen.append(k)
    return chosen


def severity_h(clean: MotionClip, damaged: MotionClip, spec: ArticulationSpec, bad_joints: np.ndarray, *,
               height: float | None = None) -> float:
    """How far the damage moves the body: the largest shift of any joint in any frame, in body heights. An average
    over all joints hid a pop or a twist on one limb (D3 reference strips, 10 December); the eye sees the worst point."""
    height = height or standing_height(spec)
    a = joint_positions(clip_world(spec, clean))
    b = joint_positions(clip_world(spec, damaged))
    return float(np.linalg.norm(a - b, axis=-1).max() / height)


def corrupt(clip: MotionClip, spec: ArticulationSpec, kind: str, rng: np.random.Generator, *,
            height: float | None = None) -> Corruption:
    """One skeleton-level corruption of ``clip``. ``height``: the rig's standing height (measured when omitted)."""
    frames, joints = clip.rotations.shape[:2]
    bad_frames = np.zeros(frames, dtype=bool)
    bad_joints = np.zeros(joints, dtype=bool)
    position = {j: k for k, j in enumerate(clip.joint_ids)}
    movable = [k for k, j in enumerate(clip.joint_ids) if spec.joint(j).parent_id is not None]
    height = height or standing_height(spec)
    if kind in ("limit_violation", "pop"):
        movable = visible_joints(clip, spec, height=height) or movable
    if kind == "jitter":
        sigma = rng.uniform(*JITTER_RAD)
        noise_axis = rng.normal(size=(frames, joints, 3))
        noise = axis_angle_to_quat(noise_axis, rng.normal(scale=sigma, size=(frames, joints)))
        chosen = rng.random(joints) < 0.5
        rotations = clip.rotations.copy()
        rotations[:, chosen] = quat_multiply(rotations[:, chosen], noise[:, chosen])
        bad_frames[:] = True
        bad_joints[chosen] = True
        return Corruption(kind, _copy(clip, quat_normalize(rotations), name_suffix="+jitter"), bad_frames, bad_joints, sigma)
    if kind == "limit_violation":
        k = int(rng.choice(movable))
        start = int(rng.integers(0, max(frames - 4, 1)))
        stop = min(frames, start + int(rng.integers(4, max(5, frames // 2))))
        rotations = clip.rotations.copy()
        twist = axis_angle_to_quat(rng.normal(size=3), np.array(rng.uniform(1.2, 2.6)))
        rotations[start:stop, k] = quat_multiply(rotations[start:stop, k], np.tile(twist, (stop - start, 1)))
        bad_frames[start:stop] = True
        bad_joints[k] = True
        return Corruption(kind, _copy(clip, quat_normalize(rotations), name_suffix="+limits"), bad_frames, bad_joints, 1.0,
                          clip.joint_ids[k])
    if kind == "crushed_amplitude":
        factor = rng.uniform(0.05, 0.3)
        rotations = _scale(clip.rotations, factor)
        root = clip.root_translation[:1] + (clip.root_translation - clip.root_translation[:1]) * factor
        bad_frames[:] = True
        bad_joints[:] = True
        return Corruption(kind, _copy(clip, rotations, root, "+crushed"), bad_frames, bad_joints, 1 - factor)
    if kind == "time_reversal":
        bad_frames[:] = True
        root = clip.root_translation[::-1].copy()
        return Corruption(kind, _copy(clip, clip.rotations[::-1].copy(), root, "+reversed"), bad_frames, bad_joints, 0.5,
                          "semantic: wrong only against its caption")
    if kind == "frozen_limb":
        groups = sorted({spec.joint(j).group for j in clip.joint_ids if spec.joint(j).group})
        group = groups[int(rng.integers(len(groups)))] if groups else None
        members = [position[j] for j in group_joints(spec, group) if j in position] if group else movable[:3]
        rotations = clip.rotations.copy()
        rotations[:, members] = np.tile(rotations[:1, members], (frames, 1, 1))
        bad_frames[:] = True
        bad_joints[members] = True
        return Corruption(kind, _copy(clip, rotations, name_suffix="+frozen"), bad_frames, bad_joints, 1.0, str(group))
    if kind == "foot_skate":
        root = clip.root_translation.copy()
        drift = np.cumsum(rng.normal(scale=rng.uniform(*SKATE_STEP_H) * height, size=(frames, 2)), axis=0)
        root[:, :2] += drift
        feet = [position[e] for e in effectors(spec, "foot") + effectors(spec, "paw") if e in position]
        bad_frames[:] = True
        bad_joints[feet] = True
        return Corruption(kind, _copy(clip, root=root, name_suffix="+skate"), bad_frames, bad_joints,
                          float(np.abs(drift).max() / height))
    if kind == "pop":
        frame = int(rng.integers(1, max(frames - 1, 2)))
        rotations = clip.rotations.copy()
        k = int(rng.choice(movable))
        spike = axis_angle_to_quat(rng.normal(size=3), np.array(rng.uniform(0.6, 1.5)))
        rotations[frame, k] = quat_multiply(rotations[frame, k], spike)
        bad_frames[frame] = True
        bad_joints[k] = True
        return Corruption(kind, _copy(clip, quat_normalize(rotations), name_suffix="+pop"), bad_frames, bad_joints, 1.0)
    raise ValueError(f"{kind} needs a mesh: use mesh_corruptions")


def corruption_set(clip: MotionClip, spec: ArticulationSpec, *, seed: int = 0, per_kind: int = 1,
                   kinds: tuple[str, ...] = ("jitter", "limit_violation", "crushed_amplitude", "frozen_limb", "foot_skate", "pop")
                   ) -> list[Corruption]:
    rng = np.random.default_rng(seed)
    return [corrupt(clip, spec, kind, rng) for kind in kinds for _ in range(per_kind)]


def mesh_corruptions(spec: ArticulationSpec, weights: np.ndarray, part_masks: dict[str, np.ndarray],
                     body_weights: np.ndarray) -> dict[str, np.ndarray]:
    """Weight matrices that recreate the 2 December mesh failures, for rendering negatives.

    ``prop_bending``: rigid props take the body's proximity weights (the sword bends with the arm).
    ``cloth_skinned``: cloth and rods take the body's weights instead of physics (the cape tears
    with the legs).
    """
    result = {}
    bent = np.asarray(weights, dtype=np.float64).copy()
    skinned = bent.copy()
    for part in spec.parts:
        mask = part_masks.get(part.part_id)
        if mask is None or part.behaviour is None:
            continue
        if part.behaviour.behaviour in {"rigid_held", "rigid_mounted"}:
            bent[mask] = body_weights[mask]
        elif part.behaviour.behaviour in {"cloth", "rod"}:
            skinned[mask] = body_weights[mask]
    result["prop_bending"] = bent
    result["cloth_skinned"] = skinned
    return result
