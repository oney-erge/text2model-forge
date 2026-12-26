"""Fingers nobody animated are bent a little, and to a fist for a blow (26 December)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.deliver import finish_for_delivery  # noqa: E402
from forge_motion.hands import close_hands  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, rest_world  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

LONG = ("index", "middle", "ring", "pinky")


def _with_fingers(palm_bones: bool = False, fingers: tuple[str, ...] = LONG):
    """A person whose arms are stretched out to the sides, the palms down, with three bones a finger; ``palm_bones``: a first one inside the palm."""
    rig = make_rig("humanoid", seed=4)
    world, joints = rest_world(rig), list(rig.joints)
    for side, out in (("l", 1.0), ("r", -1.0)):
        n = next(i for i, j in enumerate(rig.joints) if j.semantic == f"hand_{side}")
        turn = world[n, :3, :3].T
        for k, finger in enumerate(fingers):
            sideways = np.array([0.0, -0.03 + 0.02 * k, 0.0])                             # the index finger ahead: a person faces -y
            steps = [np.array([0.08 * out, 0.0, 0.0]) + sideways, *[np.array([0.03 * out, 0.0, 0.0])] * 2]
            if palm_bones:
                steps = [np.zeros(3), *steps]
            parent = rig.joints[n].joint_id
            for number, step in enumerate(steps, 1):
                first = number == 1
                joints.append(rig.joints[n].model_copy(update={
                    "joint_id": f"{finger}{number}{side}", "parent_id": parent, "semantic": f"{finger}_0{number}_{side}" if number < 4 else None, "kind": "ball", "axis": None,
                    "lower": None, "upper": None, "translation": tuple(turn @ step if first else step),
                    "rotation_xyzw": tuple(matrix_to_quat(turn)) if first else (0.0, 0.0, 0.0, 1.0)}))
                parent = f"{finger}{number}{side}"
    return rig.model_copy(update={"joints": joints})


def _tips(spec, clip) -> dict[str, np.ndarray]:
    at = {j.joint_id: n for n, j in enumerate(spec.joints)}
    moved, rest = clip_world(spec, clip)[0, :, :3, 3], rest_world(spec)[:, :3, 3]
    last = 4 if "index4l" in at else 3
    return {side: moved[at[f"middle{last}{side}"]] - rest[at[f"middle{last}{side}"]] for side in "lr"}


@pytest.mark.parametrize("palm_bones", [False, True])
def test_the_fingers_bend_towards_the_palm_and_further_for_a_punch(palm_bones: bool) -> None:
    spec = _with_fingers(palm_bones)
    clip = MotionClip.rest(spec, 5)
    loose, fist = (_tips(spec, close_hands(spec, action, clip)) for action in ("walk_forward", "punch"))
    for side, out in (("l", 1.0), ("r", -1.0)):
        assert loose[side][2] < -0.005 and fist[side][2] < -0.005                         # down: where the palm is
        assert -0.02 < out * loose[side][0] <= 0.0 and out * fist[side][0] < -0.03        # a fist comes back towards the wrist


def test_fingers_that_move_and_a_hand_that_does_not_tell_its_palm_are_left_alone() -> None:
    spec = _with_fingers()
    clip = MotionClip.rest(spec, 5)
    n = clip.joint_ids.index("middle2l")
    clip.rotations[:, n] = [0.0, np.sin(0.2), 0.0, np.cos(0.2)]
    assert np.array_equal(close_hands(spec, "punch", clip).rotations[:, n], clip.rotations[:, n])
    one = _with_fingers(fingers=("index",))
    still = MotionClip.rest(one, 5)
    assert close_hands(one, "punch", still) is still
    dog = make_rig("quadruped", seed=11)
    walks = MotionClip.rest(dog, 5)
    assert close_hands(dog, "punch", walks) is walks


def test_a_delivered_punch_has_a_fist() -> None:
    spec = _with_fingers()
    n = [j.joint_id for j in spec.joints].index("index1r")
    made = finish_for_delivery(spec, "punch", MotionClip.rest(spec, 40))
    assert np.degrees(2 * np.arccos(abs(made.rotations[20, n, 3]))) > 60.0
