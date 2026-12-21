"""An actor changes the physical realization, never the shared movement."""

import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import rest_world
from text2model_forge.asset_language.body_frame import BodyFrame, sternum
from text2model_forge.asset_language.cast import cast, declarations, evaluate
from text2model_forge.asset_language.hand_fit import _NORMALS, _separation
from text2model_forge.asset_language.retarget import fingerprint
from text2model_forge.asset_language.syntax import read
from text2model_forge.cli import main
from text2model_forge.learn.synth.rigs import make_rig

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "asset-language"
SCRIPT = EXAMPLES / "transfer" / "duet.cast"
SCORE = EXAMPLES / "armour" / "plate-tracks.forge"


def test_rehearsal_catches_cast_miss_before_cloth_or_unity(tmp_path):
    from text2model_forge.asset_language.cast import screen_path

    path = tmp_path / "two.cast"
    path.write_text("cast 1\nperform hero\nlimit all grip.rms 0.05 arm\n"
                    "limit hero blade.rms 3 deg\nlimit all sole.slip 3 mm\n")
    sample = dict(arm_m=.5, rms_grip_error_m=.0251, rms_aim_error_deg=2.)
    checks = screen_path(path, "hero", sample)
    assert [(c["metric"], c["passed"]) for c in checks] == [("grip.rms", False), ("blade.rms", True)]
    with pytest.raises(ValueError, match="no actor"):
        screen_path(path, "other", sample)


def test_cast_preserves_the_whole_score_on_separate_actors(tmp_path):
    folder = tmp_path / "cast"
    assert main(["program", "cast", str(SCRIPT), "--score", str(SCORE), "--out", str(folder)]) == 0
    receipt = json.loads((folder / "cast.json").read_bytes())
    src = read(SCORE)
    assert receipt["status"] == "compiled" and not receipt["visual_approval"]
    assert receipt["movement_sha256"] == fingerprint(src)
    for name, socket in (("wayfarer", "hand_l"), ("sentinel", "hand_r")):
        program = read(folder / (name + ".forge"))
        assert program.parts[1].socket == socket
        assert program.phases == src.phases and program.tracks == src.tracks and program.motion == src.motion
        assert fingerprint(program) == receipt["movement_sha256"]
    with pytest.raises(FileExistsError):
        cast(SCRIPT, SCORE, folder, [])
    with pytest.raises(ValueError, match="one --take"):
        cast(SCRIPT, SCORE, tmp_path / "partial", [["sentinel", "a", "b", "c"]])


@pytest.mark.parametrize("bad", [
    "perform ../escape", "perform x", "limit x grip.rms 2 mm", "limit x mount.drift nan mm",
    "limit y blade.rms 1 deg", "limit x sole.slip -1 mm", "limit x spell 5 deg",
    "limit all blade.rms 2 deg", "perform all", "limit x blade.rms inf deg",
])
def test_cast_invalid_syntax(bad):
    with pytest.raises(ValueError):
        declarations("cast 1\nperform x\nlimit all blade.rms 2 deg\n" + bad)


def test_cloth_is_required_only_for_actors_with_the_constraint():
    actors, limits = declarations(SCRIPT.read_text())
    metrics = {"mount.drift": 0., "sole.slip": 0., "grip.rms": .05, "blade.rms": 3.}
    assert all(c["passed"] for c in evaluate(actors[0], metrics, limits))
    with pytest.raises(ValueError, match="no measurement"):
        evaluate(actors[1], metrics, limits)
    result = evaluate(actors[1], dict(metrics, **{"cloth.strain": 18.}), limits)
    assert result[-1]["excess"] == 3. and not result[-1]["passed"]


def test_actor_frame_uses_anatomical_origin_and_mirrors_exactly():
    rig = make_rig("humanoid", "L1")
    ids = [j.joint_id for j in rig.joints]
    bind = rest_world(rig)
    world = np.stack([bind, bind])
    world[1, :, :3, 3] += [.5, .2, -.3]
    origin = sternum(bind[ids.index("pelvis"), :3, 3],
                     bind[[ids.index("upper_arm_" + s) for s in "lr"], :3, 3].mean(axis=0))
    grip = np.array([[.35, .7, -.2], [.25, .3, .1]])
    aim = np.array([[0., 1., 0.], [1., 0., 0.]])
    for side, sign in [("l", 1), ("r", -1)]:
        frame = BodyFrame.measure(rig, world, "hand_" + side)
        g, d = frame.project(grip, aim)
        np.testing.assert_allclose(frame.origin[0], origin, atol=1e-12)
        np.testing.assert_allclose(frame.origin[1]-origin, [.5, .2, -.3])
        assert np.sign(g[0, 0] - origin[0]) == sign
        np.testing.assert_allclose(frame.recover(g, d), (grip, aim))


def test_support_planes_exclude_an_empty_box_corner_but_enclose_the_entire_surface():
    vertices = np.vstack((np.eye(3), -np.eye(3))) * .03
    bounds = (vertices @ _NORMALS.T).max(axis=0)
    assert np.all(_separation(vertices, bounds) <= 0)
    gaps = _separation(np.array([[.025, .025, 0], [.01, .01, .005], [.031, 0, 0]]), bounds)
    assert gaps[0] > .002 and gaps[1] < 0 and 0 < gaps[2] < .002


def test_self_contact_ignores_neighbors_and_detects_fold():
    from text2model_forge.asset_language.cape_contact import _self_intersections

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                         [.25, .25, -1], [.25, .25, 1], [.2, .3, 1]])
    faces = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6]])
    assert _self_intersections(vertices[faces], faces) == 1
    vertices[4:, 2] += 2
    assert _self_intersections(vertices[faces], faces) == 0


def test_sided_thumb_opposition_moves_pad_and_preserves_wrist():
    from text2model_forge.asset_language.digits import FINGERS, oppose

    for sign in (1, -1):
        guides = {"thumb_02": np.array([0., 0., 0.]), "thumb_03": np.array([0., sign*.03, 0.])}
        for i, name in enumerate(FINGERS):
            guides[name + "_01"] = np.array([.08, -sign*.02*i, 0.])
            guides[name + "_03"] = np.array([.15, -sign*.02*i, 0.])
        vertices = np.array([[0., sign*.055, 0.], [-.05, 0., 0.]])
        center = np.array([.07, 0., .02])
        moved, mobility = oppose(vertices, vertices, np.zeros(2), guides, center, .019, sign)
        assert mobility[0] > .99 and mobility[1] == 0.
        assert sign*moved[0, 1] > 0 and moved[0, 2] > 0
        assert np.linalg.norm(moved[0] - center) < np.linalg.norm(vertices[0] - center)
        np.testing.assert_allclose(moved[1], vertices[1])
