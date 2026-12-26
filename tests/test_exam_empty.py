"""An exam rule must refuse a clip that shows nothing (reviewer, 22 December): before, a body that never moved passed a creature's
walk forward, and one degree of noise a frame passed a thrust, a punch, a kick and a claw."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import exam_rules as R  # noqa: E402
from forge_motion.direct import actions_for  # noqa: E402
from forge_motion.exam_empty import empty_clips, wrongly_passed  # noqa: E402
from text2model_forge.articulation.contracts import ArticulationSpec  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402

FAMILIES = ("humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod")


def _floor_bone(spec: ArticulationSpec) -> ArticulationSpec:
    """The skeleton as many artists export it: a root bone on the floor, the pelvis under it."""
    data = spec.model_dump()
    root = next(j for j in data["joints"] if j["parent_id"] is None)
    low = min(0.0, *(0.0 for _ in data["joints"]))
    bone = {**root, "joint_id": "floor_root", "semantic": None, "kind": "ball" if root["kind"] == "ball" else root["kind"], "translation": [0.0, 0.0, low]}
    bone["rotation_xyzw"], root["parent_id"] = [0.0, 0.0, 0.0, 1.0], "floor_root"
    return ArticulationSpec.model_validate({**data, "joints": [bone, *data["joints"]]})


@pytest.mark.parametrize("family", FAMILIES)
def test_no_rule_takes_a_clip_that_shows_nothing(family) -> None:
    assert wrongly_passed(make_rig(family, seed=3), family, actions_for(family), R.score) == {}


def test_a_person_with_a_bone_on_the_floor_does_not_sit_by_standing_still() -> None:
    spec = _floor_bone(make_rig("humanoid", seed=3))
    assert R.body_root(spec) == 1
    assert wrongly_passed(spec, "humanoid", ("sit", "crouch", "idle", "turn", "walk_forward"), R.score) == {}


def _arm_thrown_out(spec, seconds: float):
    """The rest pose with one upper arm swung 100 degrees out and back over ``seconds``."""
    clip = empty_clips(spec)["still"]
    q = clip.rotations.copy()
    arm = R._find(spec, "upper_arm_r")
    n = int(seconds * clip.fps)
    angle = np.radians(100.0) * np.sin(np.linspace(0, np.pi, n)) / 2
    q[50:50 + n, arm, 0], q[50:50 + n, arm, 3] = np.sin(angle), np.cos(angle)
    return dataclasses.replace(clip, rotations=q)


def test_a_thrown_arm_passes_a_punch_and_the_same_arm_moved_slowly_does_not() -> None:
    spec = make_rig("humanoid", seed=3)
    assert R.score(spec, "humanoid", "punch", _arm_thrown_out(spec, 0.5))["pass"] is True
    assert R.score(spec, "humanoid", "punch", _arm_thrown_out(spec, 2.2))["pass"] is False


def test_a_shaking_clip_of_a_real_action_is_still_recognised() -> None:
    spec = make_rig("humanoid", seed=3)
    clip, shake = _arm_thrown_out(spec, 0.5), empty_clips(spec)["shake1"].rotations
    mixed = clip.rotations + shake * [1.0, 1.0, 1.0, 0.0]
    mixed /= np.linalg.norm(mixed, axis=-1, keepdims=True)
    assert R.score(spec, "humanoid", "punch", dataclasses.replace(clip, rotations=mixed))["pass"] is True


def test_the_empty_clips_are_what_they_say() -> None:
    spec = make_rig("quadruped", seed=3)
    clips = empty_clips(spec)
    assert {"still", "shake1", "shake4", "slide", "spin"} <= set(clips)
    travelled = clips["slide"].root_translation[-1] - clips["slide"].root_translation[0]
    assert np.isclose(np.linalg.norm(travelled), 2.4 * body_scale(spec))
    assert np.ptp(clips["still"].rotations, axis=0).max() == 0
