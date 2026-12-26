"""The tremble goes, the motion stays (24 December: hands and feet of every delivered clip buzzed by 2 to 4 mm, recordings by 0.2)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import calm, deliver  # noqa: E402
from forge_motion.check import check  # noqa: E402
from forge_motion.movement import limits_for, load_band, movement_numbers, size_of  # noqa: E402
from text2model_forge.articulation.ik import plant_feet, two_bone_ik  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, standing_height  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

SPEC = make_rig("humanoid", "L2", seed=1)
AT = {j.semantic: n for n, j in enumerate(SPEC.joints) if j.semantic}


def _moving(noise_deg=0.0, seed=0):
    """Four seconds: an arm that swings slowly, stops, and strikes out within a fifth of a second; noise on every joint."""
    t = np.arange(120)
    rng = np.random.default_rng(seed)
    angles = np.zeros((120, len(SPEC.joints), 3))
    angles[:, AT["upper_arm_l"], 0] = 0.5 * np.sin(2 * np.pi * t / 60)
    angles[:, AT["upper_arm_r"], 0] = 1.6 / (1 + np.exp(-(t - 60) / 1.2))
    half = (angles + np.radians(noise_deg) * rng.standard_normal(angles.shape)) / 2
    size = np.linalg.norm(half, axis=-1, keepdims=True)
    turns = np.concatenate([np.where(size > 1e-12, np.sin(size) / np.maximum(size, 1e-12), 1.0) * half, np.cos(size)], axis=-1)
    path = np.zeros((120, 3)) + np.radians(noise_deg) * 0.3 * rng.standard_normal((120, 3))
    return MotionClip(fps=30, joint_ids=[j.joint_id for j in SPEC.joints], rotations=turns, root_translation=path)


def _apart(first, second):
    return np.degrees(2 * np.arccos(np.clip(np.abs((first.rotations * second.rotations).sum(-1)), 0, 1)))


def _fastest(clip, part):
    q = clip.rotations[:, AT[part]]
    return np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1))).max()


def test_the_noise_goes_and_a_quick_strike_keeps_its_speed():
    clean, noisy = _moving(), _moving(0.8)
    done = calm.without_tremble(noisy)
    still = [n for n in range(len(SPEC.joints)) if n not in (AT["upper_arm_l"], AT["upper_arm_r"])]
    assert np.median(_apart(done, clean)[:, still]) < 0.35 * np.median(_apart(noisy, clean)[:, still])
    assert np.median(_apart(done, clean)[:, AT["upper_arm_l"]]) < 0.6 * np.median(_apart(noisy, clean)[:, AT["upper_arm_l"]])
    assert _fastest(done, "upper_arm_r") > 0.9 * _fastest(clean, "upper_arm_r")
    assert movement_numbers(SPEC, done)["jerk"] < 0.1 * movement_numbers(SPEC, noisy)["jerk"]


def test_a_clip_without_noise_comes_back_as_it_was():
    clean = _moving()
    done = calm.without_tremble(clean)
    assert _apart(done, clean).max() < 0.02 and np.abs(done.root_translation - clean.root_translation).max() < 1e-9
    short = MotionClip(fps=30, joint_ids=clean.joint_ids, rotations=clean.rotations[:8], root_translation=clean.root_translation[:8])
    assert calm.without_tremble(short) is short


def test_what_is_handed_over_is_calm():
    done = deliver.finish_for_delivery(SPEC, "wave", _moving(0.8))
    assert movement_numbers(SPEC, done)["jerk"] < 0.15 * movement_numbers(SPEC, _moving(0.8))["jerk"]


def test_a_foot_that_is_planted_does_not_throw_the_knee_over():
    """The knee of a sampled clip can be bent to the far side of its limits; the plant threw it across in one frame."""
    shin = next(j for j in SPEC.joints if j.semantic == "calf_l")
    foot = next(j for j in SPEC.joints if j.semantic == "foot_l")
    assert shin.kind == "revolute"
    clip = MotionClip.rest(SPEC, frames=60)
    far = -0.6 if shin.upper > -shin.lower else 0.6                             # past the limit on the short side
    axis = np.asarray(shin.axis) / np.linalg.norm(shin.axis)
    clip.rotations[:, AT["calf_l"]] = [*(axis * np.sin(far / 2)), np.cos(far / 2)]
    there = joint_positions(clip_world(SPEC, clip))[:, AT["foot_l"]]
    weights = np.clip((np.arange(60) - 20) / 4, 0, 1) * np.clip((45 - np.arange(60)) / 4, 0, 1)
    moved = two_bone_ik(clip, SPEC, foot.joint_id, there + [0.02 * standing_height(SPEC), 0, 0], weights)
    assert max(_fastest(moved, "calf_l"), _fastest(moved, "thigh_l")) < 15.0
    held = joint_positions(clip_world(SPEC, moved))[30, AT["foot_l"]]
    assert np.linalg.norm(held - there[30] - [0.02 * standing_height(SPEC), 0, 0]) < 0.01 * standing_height(SPEC)      # and the foot is where it should be
    assert plant_feet(moved, SPEC).frames == 60


def test_a_leg_stored_half_a_turn_round_is_turned_back_before_it_is_handed_over(monkeypatch):
    from forge_motion import untwist

    seen = []
    keep = untwist.limbs_turned_back
    monkeypatch.setattr(untwist, "limbs_turned_back", lambda spec, clip: seen.append(1) or keep(spec, clip))
    deliver.finish_for_delivery(SPEC, "wave", _moving())
    assert seen


def test_a_small_step_in_one_frame_is_carried_over_a_few():
    clip = _moving()
    half = np.radians(40.0) / 2
    clip.rotations[70:, AT["lower_arm_l"]] = [np.sin(half), 0, 0, np.cos(half)]         # 40 degrees at once: under the 60 of a cut
    done = deliver.finish_for_delivery(SPEC, "wave", clip)
    assert _fastest(clip, "lower_arm_l") > 39 and _fastest(done, "lower_arm_l") < 16


def test_a_calm_creature_is_not_held_to_a_drawn_curve():
    band = load_band()
    bird = make_rig("bird", seed=1)
    quiet = band["humanoid"]["actions"]["idle"]["jerk"]
    assert band["bird"]["actions"]["idle"]["jerk"] < 1.0 <= quiet == limits_for(band, "bird", "idle")["jerk"]
    assert limits_for(band, "bird", "fly_flap")["jerk"] == band["bird"]["actions"]["fly_flap"]["jerk"]      # a real limit stays
    assert limits_for(band, "humanoid", "kick")["jerk"] == band["humanoid"]["actions"]["kick"]["jerk"]
    snake = make_rig("serpent", seed=1)
    assert size_of(snake) > 3.0 and limits_for(band, "serpent", "strike", size_of(snake))["jerk"] > 3.0 * quiet
    breathes = MotionClip.rest(bird, frames=90)
    angle = np.radians(2.0) * np.sin(np.arange(90) / 5) + np.radians(0.03) * np.random.default_rng(0).standard_normal(90)
    breathes.rotations[:, 0] = np.stack([np.sin(angle / 2), 0 * angle, 0 * angle, np.cos(angle / 2)], axis=1)
    assert "shakes" not in {fault["fault"] for fault in check(bird, breathes, "idle")["faults"]}
