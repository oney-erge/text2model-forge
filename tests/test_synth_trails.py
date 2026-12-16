"""Procedural slithers, swims and landings (``learn.synth.trails``, data plan 15)."""
from __future__ import annotations

import numpy as np

from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply, rest_world
from text2model_forge.learn.synth import reference as R
from text2model_forge.learn.synth import trails
from text2model_forge.learn.synth.rigs import body_scale, make_rig


def test_a_slithering_body_follows_the_track_of_its_own_head():
    spec = make_rig("serpent", "L2", seed=3)
    line = trails.body_line(spec)
    length = np.linalg.norm(np.diff(rest_world(spec)[line][:, :3, 3], axis=0), axis=1).sum()
    for seed in range(4):
        clip, params = trails.slither(spec, np.random.default_rng(seed))
        world = clip_world(spec, clip)[..., :2, 3]
        track = world[:, line[0]]                                                    # where the head has been
        way = np.diff(track, axis=0)
        t = np.clip(((world[-1, line][:, None] - track[None, :-1]) * way[None]).sum(-1) / np.maximum((way * way).sum(-1), 1e-12), 0, 1)
        nearest = np.linalg.norm(world[-1, line][:, None] - (track[None, :-1] + t[..., None] * way[None]), axis=-1).min(axis=1)
        reached = np.linalg.norm(way, axis=1).sum()
        covered = np.arange(len(line)) * length / (len(line) - 1) < 0.9 * reached     # joints whose place the head has passed
        assert covered.sum() > len(line) // 2 and nearest[covered].max() < 0.04 * length, params
        assert track[-1, 1] < track[0, 1]                                             # forward is -y


def _crouched(spec, family):
    """A stand whose feet are off the rest pose's floor, so a landing has to put them down itself."""
    rest = MotionClip.rest(spec)
    rotations = rest.rotations.copy()
    for i, joint in enumerate(spec.joints):
        if joint.semantic in ("thigh_l", "thigh_r"):
            turn = axis_angle_to_quat(np.array([[1.0, 0.0, 0.0]]), np.array([1.0]))
            rotations[:, i] = quat_multiply(turn, rotations[:, i])
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=np.repeat(rotations, 30, axis=0), root_translation=np.zeros((30, 3)))


def _flap(spec):
    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations, 30, axis=0)
    wave = 0.6 * np.sin(np.linspace(0, 4 * np.pi, 30))
    for i, joint in enumerate(spec.joints):
        if (joint.semantic or "").startswith("wing_shoulder"):
            turn = axis_angle_to_quat(np.tile([0.0, 1.0, 0.0], (30, 1)), wave)
            rotations[:, i] = quat_multiply(turn, rotations[:, i])
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=np.zeros((30, 3)))


def test_a_landing_starts_high_and_ends_standing_on_the_ground():
    spec = make_rig("bird", "L2", seed=2)
    h = body_scale(spec)
    clip, params = trails.land(spec, np.random.default_rng(1), "bird", {"flap": _flap(spec), "glide": _flap(spec)}, _crouched(spec, "bird"))
    soles = [next(i for i, j in enumerate(spec.joints) if j.joint_id == f) for f in R.soles_of(spec, "bird")]
    low = clip_world(spec, clip)[:, soles, 2, 3].min(axis=1)
    touched = int(params["touch_s"] * 30) + 2
    assert low[0] > 0.5 * h and np.abs(low[touched:]).max() < 0.01 * h


def test_the_same_seed_gives_the_same_motion():
    spec, fish, bird = make_rig("serpent", "L2", seed=3), make_rig("marine", "L2", seed=3), make_rig("bird", "L2", seed=2)
    flights = {"flap": _flap(bird), "glide": _flap(bird)}
    for make in (lambda s: trails.slither(spec, s), lambda s: trails.swim(fish, s),
                 lambda s: trails.land(bird, s, "bird", flights, _crouched(bird, "bird"))):
        first, second = make(np.random.default_rng(5))[0], make(np.random.default_rng(5))[0]
        assert np.array_equal(first.rotations, second.rotations) and np.array_equal(first.root_translation, second.root_translation)
