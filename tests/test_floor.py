"""Toes and bodies stay out of the floor (24 December: 21% of the release's clips of people had the toes in it)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import deliver, floor  # noqa: E402
from forge_motion.check import check  # noqa: E402
from forge_motion.floor import above_the_floor  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, rest_world, standing_height  # noqa: E402
from text2model_forge.learn.synth.judge import body_scale  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

MADE_UP = make_rig("humanoid", "L2", seed=0)                                          # its toes are right under the ankles
SPEC = MADE_UP.model_copy(update={"joints": [j.model_copy(update={"translation": (j.translation[0], -0.14, j.translation[2])})
                                             if j.semantic in ("toe_l", "toe_r") else j for j in MADE_UP.joints]})
AT = {j.semantic: n for n, j in enumerate(SPEC.joints) if j.semantic}
FLOOR, HEIGHT = rest_world(SPEC)[:, 2, 3].min(), standing_height(SPEC)


def _nod(part, angle):
    """Turns of ``part`` about the body's side-to-side axis (positive: what lies in front goes down), in the bone's own frame."""
    rest, angle = rest_world(SPEC), np.asarray(angle)
    ahead = (rest[AT["toe_l"], :3, 3] - rest[AT["foot_l"], :3, 3]) * [1, 1, 0]
    axis = rest[AT[part], :3, :3].T @ (np.cross([0, 0, 1], ahead) / np.linalg.norm(ahead))
    return np.concatenate([np.sin(angle / 2)[:, None] * axis, np.cos(angle / 2)[:, None]], axis=1)


def _clip(turns: dict, drop=0.0) -> MotionClip:
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (90, len(SPEC.joints), 1))
    for part, quats in turns.items():
        rotations[:, AT[part]] = quats
    travel = np.zeros((90, 3))
    travel[:, 2] = -np.asarray(drop) * HEIGHT
    return MotionClip(fps=30, joint_ids=[j.joint_id for j in SPEC.joints], rotations=rotations, root_translation=travel)


def _height(clip, part):
    return (clip_world(SPEC, clip)[:, AT[part], 2, 3] - FLOOR) / HEIGHT


def _fastest(clip):
    q = clip.rotations
    return np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1))).max()


def test_toes_that_dip_are_laid_on_the_floor_and_nothing_else_moves():
    dips = _clip({"foot_l": _nod("foot_l", 0.6 * np.sin(np.linspace(0, np.pi, 90)) ** 2)})
    assert _height(dips, "toe_l").min() < -0.03
    laid = above_the_floor(SPEC, dips)
    assert _height(laid, "toe_l").min() > -0.02
    before, after = clip_world(SPEC, dips)[..., :3, 3], clip_world(SPEC, laid)[..., :3, 3]
    still = [n for n, j in enumerate(SPEC.joints) if n != AT["toe_l"] and j.parent_id != SPEC.joints[AT["toe_l"]].joint_id]
    assert np.abs(before[:, still] - after[:, still]).max() < 1e-9
    assert _fastest(laid) < _fastest(dips) + 6.0                                     # it comes and goes gradually
    assert np.allclose(laid.rotations[[0, -1]], dips.rotations[[0, -1]], atol=1e-3)


def test_a_foot_whose_toes_point_down_past_the_vertical_is_turned_one_way():
    # The toes of a kneeling foot swing through straight down: raised one frame and laid back the next, it flipped by up to 180 degrees.
    foot = rest_world(SPEC)[AT["toe_l"], :3, 3] - rest_world(SPEC)[AT["foot_l"], :3, 3]
    down = np.pi / 2 - np.arctan2(-foot[2], np.hypot(foot[0], foot[1]))
    past = _clip({"foot_l": _nod("foot_l", down + 0.35 * np.sin(np.linspace(0, 6 * np.pi, 90)))}, np.full(90, -0.02))
    assert _height(past, "toe_l").min() < -0.02
    done = above_the_floor(SPEC, past)
    assert _height(done, "toe_l").min() > -0.015 and _fastest(done) < _fastest(past) + 8.0


def test_a_body_a_little_too_low_is_lifted_and_a_broken_one_is_left_to_the_checker():
    low = _clip({}, 0.15 * np.hanning(90))
    lifted = above_the_floor(SPEC, low)
    assert _height(low, "foot_l").min() < -0.07 and min(_height(lifted, part).min() for part in AT) > -0.03
    assert np.abs(np.diff(lifted.root_translation[:, 2], n=2)).max() < 0.001 * HEIGHT         # it comes and goes without a kink
    # Legs up in the air and the hips far under the floor: lifted, it would be a sitter balancing on nothing.
    seated = _clip({f"thigh_{side}": _nod(f"thigh_{side}", np.full(90, -1.9)) for side in "lr"})
    broken = _clip({f"thigh_{side}": _nod(f"thigh_{side}", np.full(90, -1.9)) for side in "lr"}, _height(seated, "pelvis").min() + 0.3 * np.hanning(90))
    assert above_the_floor(SPEC, broken) is broken
    assert "through the floor" in {fault["fault"] for fault in check(SPEC, broken, "fall")["faults"]}


def test_a_sound_pose_at_a_wrong_height_is_lifted_however_deep():
    sunk = _clip({}, 0.5 * np.hanning(90))                             # upright, but half a body height down with its feet: no pose is broken
    assert "through the floor" in {fault["fault"] for fault in check(SPEC, sunk, "idle")["faults"]}
    lifted = above_the_floor(SPEC, sunk)
    assert min(_height(lifted, part).min() for part in AT) > -0.03
    assert "through the floor" not in {fault["fault"] for fault in check(SPEC, lifted, "idle")["faults"]}


def test_a_toe_under_the_ankle_is_no_foot_to_tilt():
    under = MotionClip.rest(MADE_UP, frames=60)
    under.root_translation[:, 2] -= 0.08 * HEIGHT
    lifted = above_the_floor(MADE_UP, under)
    assert np.allclose(lifted.rotations, under.rotations) and (lifted.root_translation[:, 2] > under.root_translation[:, 2] + 0.04).all()


def test_a_clip_above_the_floor_and_a_body_without_a_floor_come_back_as_they_are():
    stands = _clip({})
    assert above_the_floor(SPEC, stands) is stands
    fish = make_rig("marine", seed=2)
    under = MotionClip.rest(fish, frames=30)
    under.root_translation[:, 2] -= 0.5
    assert above_the_floor(fish, under) is under


@pytest.mark.parametrize("family", ["quadruped", "arthropod", "serpent"])
def test_a_creature_is_lifted_as_a_whole_and_no_paw_is_tilted(family):
    creature = make_rig(family, seed=2)
    under = MotionClip.rest(creature, frames=60)
    under.root_translation[:, 2] -= 0.4 * body_scale(creature)
    lifted = above_the_floor(creature, under)
    low = clip_world(creature, lifted)[..., 2, 3].min() - rest_world(creature)[:, 2, 3].min()
    assert low > -0.021 * body_scale(creature) and np.array_equal(lifted.rotations, under.rotations)
    if family != "serpent":
        assert "through the floor" in {fault["fault"] for fault in check(creature, under, "idle")["faults"]}


@pytest.mark.parametrize("action, kept", [("crouch", True), ("swim", False)])
def test_delivery_keeps_the_toes_out_of_the_floor(monkeypatch, action, kept):
    seen = []
    monkeypatch.setattr(floor, "above_the_floor", lambda spec, clip: seen.append(1) or clip)
    deliver.finish_for_delivery(SPEC, action, _clip({}))
    assert bool(seen) is kept
