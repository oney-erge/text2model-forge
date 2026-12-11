"""Heading-frame features (plan R2, 11 December): travel stated in the root's own facing frame, so a walk forward is
forward wherever the body faces; the transform is exactly invertible."""
from __future__ import annotations

import numpy as np

from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply
from text2model_forge.learn.motion_features import clip_features, features_to_clip, from_heading, heading_yaw, to_heading
from text2model_forge.learn.synth.rigs import make_rig


def _walk(facing_deg: float, travel_deg: float, frames: int = 90, fps: float = 30.0, turn_deg_s: float = 0.0):
    """A body facing ``facing_deg`` (0: -Y) that travels at ``travel_deg``, optionally turning as it goes."""
    spec = make_rig("humanoid", seed=3)
    rest = MotionClip.rest(spec)
    t = np.arange(frames) / fps
    yaw = np.radians(facing_deg + turn_deg_s * t)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    turn = axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), yaw)
    rotations[:, root] = quat_multiply(turn, rotations[:, root])
    a = np.radians(travel_deg)
    path = np.repeat(rest.root_translation, frames, axis=0)
    path[:, 0] += np.sin(a) * 1.2 * t
    path[:, 1] -= np.cos(a) * 1.2 * t
    return spec, MotionClip(fps=fps, joint_ids=rest.joint_ids, rotations=rotations, root_translation=path), root


def test_the_facing_is_read_from_the_root_rotation() -> None:
    spec, clip, root = _walk(25.0, 25.0)
    assert np.allclose(np.degrees(heading_yaw(clip_features(spec, clip), root)), 25.0, atol=1e-4)


def test_a_walk_along_its_facing_travels_straight_ahead_in_the_heading_frame_and_a_crab_walk_sideways() -> None:
    for facing in (0.0, 40.0, -120.0):
        spec, clip, root = _walk(facing, facing)
        local = to_heading(clip_features(spec, clip), root)[1:, root, 9:11]
        assert np.allclose(local[:, 0], 0.0, atol=1e-4) and (local[:, 1] < 0).all()           # forward is -Y
    spec, crab, root = _walk(0.0, 15.0)
    local = to_heading(clip_features(spec, crab), root)[1:, root, 9:11]
    assert abs(np.degrees(np.arctan2(local[:, 0], -local[:, 1])).mean() - 15.0) < 0.5


def test_the_transform_inverts_exactly_and_decodes_the_same_motion_even_while_turning() -> None:
    spec, clip, root = _walk(10.0, 10.0, turn_deg_s=45.0)
    world = clip_features(spec, clip)
    world[:, root, 6:8] -= world[0, root, 6:8]                       # decoded paths start at the rest position
    back = from_heading(to_heading(world, root), root, clip.fps)
    assert np.allclose(back, world, atol=1e-4)
    a, b = features_to_clip(spec, world), features_to_clip(spec, back)
    assert np.allclose(a.root_translation, b.root_translation, atol=1e-4) and np.allclose(a.rotations, b.rotations)
