"""A person's legs do not pass through each other (26 December): the owner saw it in the first seconds of the launch video."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import check as C  # noqa: E402
from forge_motion.deliver import finish_for_delivery  # noqa: E402
from forge_motion.legs import APART_H, _legs, _measured, apart, crossing  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply, standing_height  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

SPEC = make_rig("humanoid", seed=4)
AT = {joint.semantic: n for n, joint in reversed(list(enumerate(SPEC.joints)))}


def _walk(inward: float, *, swing: float = 22.0, sit: bool = False) -> MotionClip:
    """Legs that swing past each other, each turned ``inward`` degrees toward the other one."""
    frames, time = 90, np.arange(90) / 30
    clip = MotionClip.rest(SPEC, frames)
    for sign, side in ((1.0, "l"), (-1.0, "r")):
        ahead = sign * np.radians(swing) * np.sin(2 * np.pi * time)
        turn = axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), ahead - (np.radians(85) if sit else 0.0))
        turn = quat_multiply(axis_angle_to_quat(np.tile([0.0, 1.0, 0.0], (frames, 1)), np.full(frames, sign * np.radians(inward))), turn)
        clip.rotations[:, AT[f"thigh_{side}"]] = turn
    return clip


def _closest(clip: MotionClip) -> float:
    return float(np.linalg.norm(_measured(SPEC, clip, _legs(SPEC))[2], axis=1).min() / standing_height(SPEC))


def test_shins_that_go_through_each_other_pass_beside_each_other() -> None:
    crossed = _walk(9.0)
    assert crossing(SPEC, crossed).sum() > 5
    mended = apart(SPEC, crossed)
    assert not crossing(SPEC, mended).any() and _closest(mended) > 0.95 * APART_H
    before, after = clip_world(SPEC, crossed)[..., :3, 3], clip_world(SPEC, mended)[..., :3, 3]
    feet = [AT["foot_l"], AT["foot_r"]]
    assert np.abs(before[:, feet, 1] - after[:, feet, 1]).max() < 0.01 * standing_height(SPEC)                 # the step stays as long as it was
    above = [n for n, joint in enumerate(SPEC.joints) if (joint.semantic or "").startswith(("spine", "chest", "head", "upper_arm"))]
    np.testing.assert_allclose(before[:, above], after[:, above], atol=1e-9)
    sideways = after[:, feet, 0] - before[:, feet, 0]
    assert np.abs(np.diff(sideways, axis=0)).max() < 0.01 * standing_height(SPEC)                              # it comes and goes slowly


def test_legs_that_are_apart_or_folded_stay_as_they_are() -> None:
    wide = _walk(-4.0)
    assert apart(SPEC, wide) is wide and not crossing(SPEC, wide).any()
    sitting = _walk(9.0, sit=True)
    assert apart(SPEC, sitting) is sitting and not crossing(SPEC, sitting).any()                               # a sitting person may cross the legs
    dog = make_rig("quadruped", seed=1)
    lying = MotionClip.rest(dog, 5)
    assert apart(dog, lying) is lying and not crossing(dog, lying).any()


def test_the_checker_names_it_and_delivery_mends_it() -> None:
    brush = _walk(9.0)                                                  # shins that meet for a frame are a brush
    assert "legs through each other" not in [fault["fault"] for fault in C.check(SPEC, brush)["faults"]]
    crossed = _walk(9.0, swing=5.0)
    named = [fault["fault"] for fault in C.check(SPEC, crossed)["faults"]]
    assert "legs through each other" in named
    handed = finish_for_delivery(SPEC, "walk_forward", crossed)
    assert "legs through each other" not in [fault["fault"] for fault in C.check(SPEC, handed)["faults"]]
    assert _closest(handed) == pytest.approx(APART_H, abs=0.03)
