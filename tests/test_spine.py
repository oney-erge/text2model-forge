"""Two bones of the back that turn over against each other (26 December): every joint was in its place, and a mannequin's chest was wrung."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import check as C  # noqa: E402
from forge_motion.manifest import retarget_window  # noqa: E402
from forge_motion.spine import _along, twists, untwisted  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

SPEC = make_rig("humanoid", "L2", seed=1)


def _turned(degrees: float, undone: bool, *, last: bool = False) -> tuple[MotionClip, str]:
    """A bow in which one bone of the back is turned about its own length, and the next one back if ``undone``."""
    chain = {n: link for n, link in _along(SPEC).items() if link[2] == 1}
    n = (max if last else min)(chain)
    after, way, _ = chain[n]
    clip = MotionClip.rest(SPEC, 60)
    clip.rotations[:, n] = axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (60, 1)), np.radians(np.linspace(0, 25, 60)))
    spin = axis_angle_to_quat(np.tile(way, (60, 1)), np.full(60, np.radians(degrees)))
    clip.rotations[:, n] = quat_multiply(clip.rotations[:, n], spin)
    if undone:
        rest = np.tile(SPEC.joints[after].rotation_xyzw, (60, 1))
        flip = np.array([-1.0, -1.0, -1.0, 1.0])
        clip.rotations[:, after] = quat_multiply(rest * flip, quat_multiply(spin * flip, quat_multiply(rest, clip.rotations[:, after])))
    return clip, SPEC.joints[n].joint_id


def _named(clip: MotionClip) -> list[str]:
    return [fault["fault"] for fault in C.check(SPEC, clip)["faults"]]


@pytest.mark.parametrize("degrees", [180.0, 120.0, -150.0])
def test_a_turn_that_the_next_bone_undoes_is_taken_out_and_nothing_moves(degrees) -> None:
    wrung, bone = _turned(degrees, undone=True)
    assert "twisted" in _named(wrung) and twists(SPEC, wrung)[bone].max() > 100
    mended = untwisted(SPEC, wrung)
    assert max(turn.max() for turn in twists(SPEC, mended).values()) < 1.0 and "twisted" not in _named(mended)
    before, after = clip_world(SPEC, wrung), clip_world(SPEC, mended)
    assert np.abs(before[..., :3, 3] - after[..., :3, 3]).max() < 1e-6
    at = [joint.joint_id for joint in SPEC.joints].index(bone)
    others = [n for n in range(len(SPEC.joints)) if n != at]
    assert np.abs(before[:, others, :3, :3] - after[:, others, :3, :3]).max() < 1e-6


def test_moved_onto_another_body_the_back_is_not_wrung() -> None:
    wrung, _ = _turned(180.0, undone=True)
    other = make_rig("humanoid", seed=4)
    moved, _ = retarget_window(SPEC, wrung, other, by_leg=True, gate=False)
    assert max(turn.max() for turn in twists(other, moved).values()) < 45


def test_a_head_that_is_really_turned_round_stays_and_is_named() -> None:
    clip, bone = _turned(170.0, undone=False, last=True)
    assert untwisted(SPEC, clip) is clip
    fault = next(f for f in C.check(SPEC, clip)["faults"] if f["fault"] == "twisted")
    assert fault["joint"] == bone and fault["to_s"] == pytest.approx(2.0)
    calm, _ = _turned(50.0, undone=False, last=True)
    assert untwisted(SPEC, calm) is calm and "twisted" not in _named(calm)
