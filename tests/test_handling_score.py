"""Handling instructions are shared. Contact and release timing belong to the bake."""
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.handling_score import aperture, finger_weights, parse_handling
from text2model_forge.asset_language.handling import _continuous, _world
from text2model_forge.asset_language.timing import _Clip
from text2model_forge.asset_language.drop_motion import _launches

SCORE = (Path(__file__).parents[1]/"examples/asset-language/handling/draw.forge").read_text()
POWER = (Path(__file__).parents[1]/"examples/asset-language/handling/power.forge").read_text()


def test_new_grasp_retains_performance_timing():
    score = parse_handling(POWER)
    assert score.intervals(5.6) == parse_handling(SCORE).intervals(5.6)
    assert score.grasp.exit == (0., 2., 1.)
    assert score.grasp.couple == (.2, .5)
    assert score.grasp.links == (.45, .32, .23)


@pytest.mark.parametrize("old,new", [
    ("0.45 0.32", "0.55 0.32"), ("0.20 0.50", "0.5 0.2"),
    ("0 2 1", "0 2 -1"), ("exit grip", "exit world"), ("113 76", "nan 45"),
    ("fan deg", "fan rad"), ("7 12 17 22", "7 12 17"),
])
def test_reject_invalid_grasp_frame_or_chain(old, new):
    with pytest.raises(ValueError):
        parse_handling(POWER.replace(old, new))


def test_contact_timing_and_articulated_interpolation():
    plan = parse_handling(SCORE)
    spans = plan.intervals(5.6)
    assert [e["phase"] for e in spans] == ["open", "grip", "retract", "perform", "release", "drop"]
    assert spans[-1]["end"] == pytest.approx(9.95)
    t = np.linspace(0, spans[-1]["end"], 1195)
    u = aperture(t, spans)
    assert np.all(u[t<.4] == 1)
    assert np.all(np.diff(u[t<2.]) <= 1.e-10)
    assert np.allclose(u[(t>1.3)&(t<7.35)], 0)
    assert np.all(np.diff(u[t>7.]) >= -1.e-10)
    assert np.all(u[t>8.15] == 1)
    levels = np.linspace(0., 1., 9)
    w = finger_weights(levels, u)
    assert np.all((w>0).sum(axis=1) <= 2)
    assert np.all(w >= 0) and np.all(w.sum(axis=1) <= 1)
    np.testing.assert_allclose(w@levels[1:], u, atol=1e-12)


def test_editing_grip_moves_motion_without_changing_gravity_or_the_performance():
    baseline = parse_handling(SCORE).intervals(5.6)
    slow = parse_handling(SCORE.replace("0.85", "1.45")).intervals(5.6)
    assert slow[1]["start"] == baseline[1]["start"]
    for old, new in zip(baseline[1:], slow[1:]):
        assert new["end"] == pytest.approx(old["end"]+.6)
    assert parse_handling(SCORE.replace("perform 1", "perform 0.5")).intervals(5.6)[3]["end"] == pytest.approx(12.95)


@pytest.mark.parametrize("old,new", [
    ("open weapon", "drop weapon"), ("grip weapon", "grip other"),
    ("release weapon", "release"), ("perform 1", "perform nan"),
    ("retract rack", "retract sword"), ("1.8", "-2"),
    ("0.85", "inf"), ("0.45", "0.001"), ("handling 1","handling 2"),
    ("1.8", "1.8\\nperform 1")])
def test_handling_refuses_invalid_state_transition_or_timing(old, new):
    with pytest.raises(ValueError):
        parse_handling(SCORE.replace(old,new))


def test_world_sampling_rotates_offset_and_preserves_quaternion_hemisphere():
    doc = {"nodes":[{"translation":[1,2,3],"children":[1]}, {"translation":[1,0,0]}]}
    keys = np.array([0.,1.])
    rot = np.array([[0.,0.,0.,1.], [0.,0.,1.,0.]])
    clip = _Clip(doc, b"", 0, {0:keys}, {(0,"rotation"):(0,rot,"LINEAR")})
    positions, _ = _world(clip, 1, np.array([0.,.5,1.]))
    np.testing.assert_allclose(positions, [[2,2,3],[1,3,3],[0,2,3]], atol=1e-8)
    q = np.array([[0.,0.,0.,1.], [0.,0.,0.,-1.], [0.,0.,0.,1.]])
    assert np.all(_continuous(q)[:,3] == 1.)
    doc["nodes"][1]["children"] = [0]
    with pytest.raises(ValueError):
        _world(clip, 1, keys)


@pytest.mark.parametrize("normal", [np.eye(3)[0], np.eye(3)[1], -np.eye(3)[1]])
def test_release_candidates_are_outward_and_scale_with_measured_radius(normal):
    speeds = np.array(list(_launches(normal,.019)))
    assert np.all(speeds@normal > 0.)
    np.testing.assert_allclose(np.array(list(_launches(normal,.019/4))), speeds/2)


def test_shaft_exit_directions_follow_the_grip_frame():
    normal, shaft, _ = np.eye(3)
    rotation = np.roll(np.eye(3), 1, axis=0)
    gravity_count = len(list(_launches(normal, .019)))
    def axial(n, s):
        return np.array(list(_launches(n, .019, s)))[gravity_count:]
    candidates = axial(normal, shaft)
    assert np.all(candidates @ normal > 0.)
    assert (candidates @ shaft).min() < 0 < (candidates @ shaft).max()
    np.testing.assert_allclose(axial(rotation @ normal, rotation @ shaft), candidates @ rotation.T)
    with pytest.raises(ValueError, match="shaft"):
        axial(normal, normal)
