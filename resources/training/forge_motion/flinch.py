"""Hit reactions on real standing people: a blow as a short damped push (23 December).

Games lay a hit over whatever the body is doing: the blow turns the trunk away from it, the head stays behind for a moment and
follows, the arms are thrown, the hips give way, and everything settles within a second while the feet stay where they stood. T2
had ten performances of it and passed 16% of its tries. This makes one from any standing clip, for a blow from any side.

First-party motion on the clip it is laid over; the clip's source and licence stay its own."""
from __future__ import annotations

import math

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.ik import plant_feet
from text2model_forge.articulation.motion import MotionClip, bind_matrices, clip_world, matrix_to_quat, topological_order
from text2model_forge.learn.curation.profile_d21 import _facing
from text2model_forge.learn.synth.rigs import body_scale

TRUNK = ("spine_01", "spine_02", "spine_03", "chest")
SIDES = {"backward": 180.0, "forward": 0.0, "to the left": 90.0, "to the right": -90.0}          # which way the body is pushed, from its facing


def _turn(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """World rotations (T, 3, 3) of ``angle`` (T,) radians about the unit ``axis``."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    s, c = np.sin(angle)[:, None, None], (1.0 - np.cos(angle))[:, None, None]
    return np.eye(3) + s * k + c * (k @ k)


def push(frames: int, at: float, rise: float) -> np.ndarray:
    """How far the push has carried at every frame: 0 before ``at``, 1 after ``rise`` frames, back near 0 after five times that."""
    t = np.clip((np.arange(frames) - at) / rise, 0.0, None)
    return t * np.exp(1.0 - t)


def flinch(spec: ArticulationSpec, clip: MotionClip, *, way: str, strength: float, at: int, rng: np.random.Generator) -> MotionClip:
    """``clip`` with a blow at frame ``at`` that pushes the body ``way`` (``SIDES``). ``strength``: 0 light, 1 heavy."""
    names = {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    order = [clip.joint_ids.index(joint.joint_id) for joint in spec.joints]
    world, h, frames = clip_world(spec, clip), body_scale(spec), clip.frames
    facing = _facing(spec, world[at:at + 1, :, :3, 3])[0]
    angle = math.radians(SIDES[way] + rng.uniform(-25.0, 25.0))
    toward = np.array([facing[0] * math.cos(angle) - facing[1] * math.sin(angle), facing[0] * math.sin(angle) + facing[1] * math.cos(angle), 0.0])
    toward /= np.linalg.norm(toward)
    bend = np.cross([0.0, 0.0, 1.0], toward)
    rise = rng.uniform(3.0, 5.0)
    body, late, later = push(frames, at, rise), push(frames, at + 2, rise * 1.2), push(frames, at + 3, rise * 1.5)
    trunk = math.radians(rng.uniform(12.0, 18.0) + strength * rng.uniform(12.0, 20.0))
    twist = math.radians(rng.uniform(-14.0, 14.0)) * (0.5 + strength)
    up = np.array([0.0, 0.0, 1.0])
    extra: dict[int, np.ndarray] = {}                                  # each joint's own added world turn, on top of its parent's
    spine = [names[s] for s in TRUNK if s in names]
    for n in spine:
        extra[n] = _turn(bend, trunk / len(spine) * body) @ _turn(up, twist / len(spine) * body)
    for name, share in (("neck", 0.4), ("head", 0.6)):                  # the head stays behind, then goes too far
        if name in names:
            extra[names[name]] = _turn(bend, trunk * share * (1.1 * late - 0.9 * push(frames, at, rise * 0.6)))
    for side in ("l", "r"):
        thrown = math.radians(rng.uniform(8.0, 22.0) + strength * rng.uniform(5.0, 25.0))
        for name, sign, wave in ((f"upper_arm_{side}", -1.0, late), (f"lower_arm_{side}", 1.0, later)):
            if name in names:
                extra[names[name]] = _turn(bend, sign * thrown * wave)
    bind, index = bind_matrices(spec), {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    added = np.tile(np.eye(3), (frames, len(spec.joints), 1, 1))
    target = np.empty((frames, len(spec.joints), 3, 3))
    delta = np.tile(np.eye(3), (frames, len(spec.joints), 1, 1))
    for n in topological_order(spec):
        joint = spec.joints[n]
        above = None if joint.parent_id is None else index[joint.parent_id]
        added[:, n] = (np.eye(3) if above is None else added[:, above]) @ extra.get(n, np.eye(3))
        target[:, n] = added[:, n] @ world[:, n, :3, :3]
        parent = np.eye(3) if above is None else target[:, above]
        delta[:, n] = np.swapaxes(parent @ bind[n, :3, :3], -1, -2) @ target[:, n]
    rotations = np.empty_like(clip.rotations)
    rotations[:, order] = matrix_to_quat(delta)
    given = (0.015 + 0.045 * strength * rng.uniform(0.6, 1.0)) * h
    root = clip.root_translation + given * body[:, None] * toward - (0.4 * given * late)[:, None] * up
    return plant_feet(MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=root,
                                 name=clip.name, source=clip.source, licence=clip.licence), spec)
