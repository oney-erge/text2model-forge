"""Training windows from animated creature files (``learn.synth.packs``, data plan 15), on the generator's own rigs."""
from __future__ import annotations

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply
from text2model_forge.learn.synth import packs as P
from text2model_forge.learn.synth.rigs import body_scale, make_rig


def _turning(spec, semantic, angles, *, clip=None, axis=(1.0, 0.0, 0.0)):
    """The rest pose (or ``clip``) with one joint turned by ``angles`` radians, one a frame."""
    base = clip or MotionClip.rest(spec)
    rotations = np.repeat(base.rotations[:1], len(angles), axis=0)
    column = next(i for i, j in enumerate(spec.joints) if j.semantic == semantic)
    turn = axis_angle_to_quat(np.tile(axis, (len(angles), 1)), np.asarray(angles, dtype=np.float64))
    rotations[:, column] = quat_multiply(turn, rotations[:, column])
    return MotionClip(fps=30.0, joint_ids=list(base.joint_ids), rotations=rotations, root_translation=np.zeros((len(angles), 3)))


def test_one_cycle_cuts_two_cycles_to_one():
    spec = make_rig("humanoid", "L2", seed=1)
    t = np.arange(61)
    legs = _turning(spec, "thigh_l", 0.8 * np.sin(2 * np.pi * t / 30))
    both = _turning(spec, "thigh_r", 0.8 * (np.cos(2 * np.pi * t / 30) - 1), clip=legs)
    both.rotations[:, :] = np.where(np.arange(len(spec.joints))[None, :, None] ==
                                    next(i for i, j in enumerate(spec.joints) if j.semantic == "thigh_l"), legs.rotations, both.rotations)
    cut = P.one_cycle(both)
    assert cut.frames == 31
    once = _turning(spec, "thigh_l", np.linspace(0, 1.0, 40))                       # it never comes back: kept whole
    assert P.one_cycle(once).frames == 40


def test_a_one_shot_returns_to_the_idle_clip_whatever_the_file_calls_it(tmp_path, monkeypatch):
    spec = make_rig("quadruped", "L2", seed=1)
    roles = {j.semantic: j.joint_id for j in spec.joints if j.semantic}
    idle = _turning(spec, "neck_01", np.zeros(30))
    bite = _turning(spec, "neck_01", np.linspace(0, 0.6, 20))                       # it ends with the neck down
    reference = {"rig": "test/wolf", "spec": spec, "clips": {"Armature|Bite": bite, "Armature|Idle": idle}, "licence": "CC0 1.0",
                 "roles": roles, "family": "quadruped", "tidy": True}
    source = P.Source("wolf", reference, "A wolf", {"source_id": "poly-pizza", "licence": "CC0 1.0"},
                      actions={"Armature|Bite": "bite", "Armature|Idle": "idle"})
    monkeypatch.setattr(P.v3, "accept", lambda *a, **k: (True, [], {}))             # the lead-in is what is tested here
    made = P._variant((str(tmp_path), "quadruped", source, "Armature|Bite", "bite", "quadruped-own-wolf", "train", None, True, 7))
    assert made["ok"] and made["row"]["lineage"]["params"]["lead_idle"] == "test/wolf:Armature|Idle"
    with np.load(tmp_path / made["row"]["file"], allow_pickle=False) as data:
        neck = data["rotations"][:, next(i for i, j in enumerate(spec.joints) if j.semantic == "neck_01")]
    assert 2 * np.degrees(np.arccos(min(abs(neck[-1, 3]), 1.0))) < 2.0              # back up, not frozen in the bite


def _lifted(spec, heights):
    rest = MotionClip.rest(spec)
    path = np.zeros((len(heights), 3))
    path[:, 2] = heights
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations, len(heights), axis=0),
                      root_translation=path)


def test_onto_the_floor_lowers_a_hanging_body_and_never_pushes_a_joint_under():
    spec = make_rig("humanoid", "L2", seed=1)
    h = body_scale(spec)
    heights = np.full(60, 0.6 * h)
    heights[25:30] = 0.1 * h                                                         # a few frames already near the floor
    low = clip_world(spec, P.onto_the_floor(spec, _lifted(spec, heights)))[..., 2, 3].min(axis=1)
    assert low.min() >= 0.04 * h - 1e-6                                              # nothing under the margin
    assert low[:10].max() < 0.1 * h                                                  # and the hanging frames came down


def test_hangs_refuses_a_death_whose_hips_stay_up():
    spec = make_rig("humanoid", "L2", seed=1)
    h = body_scale(spec)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    hips = clip_world(spec, _lifted(spec, [0.0]))[0, root, 2, 3]
    assert "hips" in P.hangs(spec, _lifted(spec, np.full(20, 0.3 * h - hips)), "die")
    assert P.hangs(spec, _lifted(spec, np.full(20, 0.1 * h - hips)), "die") == ""
    assert P.hangs(spec, _lifted(spec, np.full(20, 0.3 * h - hips)), "punch") == ""  # only lying and crawling are held to it


def _walker(spec, rig, angles):
    roles = {j.semantic: j.joint_id for j in spec.joints if j.semantic}
    clip = _turning(spec, "thigh_l", angles)
    return {"rig": rig, "spec": spec, "clips": {"Walk": clip}, "licence": "CC0 1.0", "roles": roles, "family": "humanoid"}


def test_two_copies_of_one_animation_are_one_performance():
    spec = make_rig("humanoid", "L2", seed=1)
    swing = 0.5 * np.sin(np.linspace(0, 2 * np.pi, 31))
    sources = [P.Source(k, _walker(spec, f"test/{k}", swing), "A person", {}, actions={"Walk": "walk_forward"}) for k in ("a", "b")]
    other = P.Source("c", _walker(spec, "test/c", -1.5 * swing), "A person", {}, actions={"Walk_B": "walk_forward"})
    other.reference["clips"] = {"Walk_B": other.reference["clips"]["Walk"]}           # one leg moves differently, under another name
    assert P.mark_repeats([*sources, other], "humanoid") == 1
    assert sources[1].same_as == {"Walk": "test/a:Walk"} and not sources[0].same_as and not other.same_as
    named = [P.Source(k, _walker(spec, f"test/{k}", swing), "A person", {}, actions={"Walk": "walk_forward"}) for k in ("d", "e")]
    named[0].same_as["Walk"] = "review:walk"                                         # an earlier set already named it
    P.mark_repeats(named, "humanoid")
    assert named[1].same_as["Walk"] == "review:walk"


@pytest.mark.parametrize(("name", "action"), [("CharacterArmature|Duck", "crouch"), ("Idle", "idle"), ("Robot_Jump", "jump"),
                                              ("Death_A", "die"), ("Melee_Block", "block")])
def test_a_persons_clip_name_says_the_action(name, action):
    assert P.person_clip(name)[0] == action


@pytest.mark.parametrize("name", ["Idle_Weapon", "Idle_Sword", "Melee_2H_Idle", "Crouching", "Sit_Chair_Down", "Death_A_Pose"])
def test_a_persons_clip_that_shows_no_action_is_not_used(name):
    assert P.person_clip(name) is None
