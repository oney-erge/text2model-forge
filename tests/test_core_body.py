"""T2 is asked about the body without fingers and floor bone, and its answer is carried back (22 December)."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.core_body import core_of, sample_clips, widen  # noqa: E402
from text2model_forge.articulation.contracts import ArticulationSpec  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, quat_multiply, quat_to_matrix  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

TURN = [0.5, 0.5, 0.5, 0.5]                                       # an artist's floor bone rarely stands straight


def _artists(fingers: int = 5, floor: bool = True) -> ArticulationSpec:
    """A person's skeleton with fingers and a turned floor bone, whose pelvis stands where it did."""
    data = make_rig("humanoid", seed=4).model_dump()
    joints = data["joints"]
    for side in ("l", "r"):
        hand = next(j for j in joints if j["semantic"] == f"hand_{side}")
        for n in range(fingers):
            for k in range(3):
                joints.append({**hand, "joint_id": f"finger{n}_{k}_{side}", "semantic": None,
                               "parent_id": hand["joint_id"] if k == 0 else f"finger{n}_{k - 1}_{side}",
                               "translation": [0.01 * n, 0.03, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]})
    if floor:
        pelvis = next(j for j in joints if j["parent_id"] is None)
        joints.insert(0, {**pelvis, "joint_id": "root", "semantic": None, "translation": [0.0, 0.0, 0.0], "rotation_xyzw": TURN})
        back = np.array([-TURN[0], -TURN[1], -TURN[2], TURN[3]])
        pelvis["parent_id"] = "root"
        pelvis["translation"] = (quat_to_matrix(back) @ np.asarray(pelvis["translation"])).tolist()
        pelvis["rotation_xyzw"] = quat_multiply(back, np.asarray(pelvis["rotation_xyzw"], float)).tolist()
    return ArticulationSpec.model_validate({**data, "joints": joints})


def _moving(spec: ArticulationSpec, seed: int = 0) -> MotionClip:
    rng = np.random.default_rng(seed)
    rotations = np.concatenate([rng.normal(size=(12, len(spec.joints), 3)) * 0.2, np.ones((12, len(spec.joints), 1))], axis=-1)
    return MotionClip(fps=30, joint_ids=[j.joint_id for j in spec.joints], rotations=rotations,
                      root_translation=np.cumsum(rng.normal(size=(12, 3)) * 0.02, axis=0))


@pytest.mark.parametrize("floor", [True, False])
def test_the_whole_skeleton_moves_exactly_as_the_core_does(floor) -> None:
    whole = _artists(floor=floor)
    core = core_of(whole)
    assert len(core.spec.joints) == len(whole.joints) - 30 - floor and (core.floor == "root") is floor
    clip = _moving(core.spec)
    there = joint_positions(clip_world(core.spec, clip))
    back = widen(core, clip)
    here = joint_positions(clip_world(whole, back))
    names = [j.joint_id for j in whole.joints]
    kept = [names.index(j.joint_id) for j in core.spec.joints]
    assert np.abs(here[:, kept] - there).max() < 1e-9
    fingers = [n for n, name in enumerate(names) if name.startswith("finger")]
    assert np.allclose(back.rotations[:, fingers], [0, 0, 0, 1])


def test_a_body_without_them_a_single_hand_tip_and_a_creature_go_through_unchanged() -> None:
    for spec in (make_rig("humanoid", seed=4), _artists(fingers=1, floor=False), make_rig("dragon", seed=4)):
        core = core_of(spec)
        assert core.same and core.spec is spec
        clip = _moving(spec)
        assert widen(core, clip) is clip


def test_the_model_is_asked_about_the_core_and_every_request_gets_its_own_skeleton_back(monkeypatch) -> None:
    from forge_motion import features

    whole, plain, asked = _artists(), make_rig("humanoid", seed=4), []

    def fake(model, meta, stats, requests, **settings):
        asked.extend(len(r["spec"].joints) for r in requests)
        return [np.zeros((12, len(r["spec"].joints), 12)) for r in requests]

    monkeypatch.setitem(sys.modules, "forge_motion.train", types.SimpleNamespace(generate_batch=fake))      # no torch here
    monkeypatch.setattr(features, "features_to_clip", lambda spec, feature, **k: MotionClip.rest(spec, 12))
    clips = sample_clips(None, {"licence": {"use": "x"}}, {}, [dict(spec=s, prompt="a", seed=1) for s in (whole, plain, whole)], source="t", frames=12)
    assert asked == [len(whole.joints) - 31, len(plain.joints), len(whole.joints) - 31]
    assert [len(c.joint_ids) for c in clips] == [len(whole.joints), len(plain.joints), len(whole.joints)]
