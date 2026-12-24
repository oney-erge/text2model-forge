"""Physical controls compile to bounded continuous functions, independent of the renderer."""

import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, quat_to_matrix
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language.action_support import _jump
from text2model_forge.asset_language.controls import CHANNELS, combined_range, evaluate, orient_joints
from text2model_forge.asset_language.curves import describe_curves, fit_total
from text2model_forge.asset_language.motion_score import sample_program
from text2model_forge.asset_language.program import Patch, apply, compile_program
from text2model_forge.asset_language.syntax import expanded_source, parse, parse_patch, read
from text2model_forge.cli import main


EXAMPLES = Path(__file__).resolve().parents[1] / "examples/asset-language"
BASE = """asset 1 courier "Deliver the message"
part trunk skin - - human reference
part tool rigid_held trunk hand_l sword blue
phase runup walk trunk 2 1 approach
phase slash swing tool 1 1 cut
phase vault jump trunk 1.5 1 jump
motion tool auto
"""
HEIGHT = "track vault trunk jump.height height 0 .12 1 .12"
SHIFT = "track slash tool grip.forward arm 0 0 .3 -.12 .6 .15 1 0"


@pytest.mark.parametrize("bad", [
    HEIGHT.replace(" height ", " m "), HEIGHT.replace(".12", "nan"), HEIGHT.replace(".12", ".33"),
    HEIGHT.replace("1 .12", "1 .16"), HEIGHT.replace("vault", "slash"), HEIGHT.replace("trunk", "tool"),
    HEIGHT + "\n" + HEIGHT, SHIFT.replace(".6", ".301"), SHIFT.replace(".6", ".1"),
    SHIFT.replace("1 0", "1 .2"), SHIFT.replace("0 0", ".1 0"), SHIFT.replace("1 0", "1"),
    "track slash trunk drive.side leg 0 0 1 .01", "track vault trunk body.drop leg 0 0 1 0",
    "track runup trunk head.pitch deg 0 0 1 8", "track slash trunk body.drop leg 0 0 .03 -.09 1 0",
])
def test_invalid_program_fails_before_build(bad):
    with pytest.raises(ValueError):
        parse(BASE + bad)


def test_cubic_is_c1_bounded_and_integrable():
    t, = parse(BASE + SHIFT).tracks
    grid = np.linspace(0, 1, 20001)
    y = evaluate(t, grid)
    assert y.max() <= .15 + 1e-9 and y.min() >= -.12 - 1e-9
    assert evaluate(t, 1., "area") == pytest.approx(np.trapezoid(y, grid), abs=1e-8)
    # At a knot the second derivative can jump, so use a shorter difference there too.
    h = 1e-7
    numerical = (evaluate(t, grid+h) - evaluate(t, grid-h)) / (2*h)
    np.testing.assert_allclose(numerical, evaluate(t, grid, "rate"), atol=1e-6)
    for u, v in t.keys:
        assert evaluate(t, u) == pytest.approx(v)
        assert abs(evaluate(t, u, "rate")) < 1e-10


def test_combined_extrema_can_exceed_every_authored_key():
    t, = parse(BASE + "track slash tool grip.up arm 0 0 .4 .4 1 0").tracks
    # Two differently timed peaks give a new maximum strictly between both inner keys.
    other = ((0., 0.), (.6, .4), (1., 0.))
    low, high = combined_range(other, t)
    assert low == pytest.approx(0.) and high == pytest.approx(.8 * (3 * (5/6)**2 - 2 * (5/6)**3))
    assert high > .4 + evaluate(t, .6)


def test_revision_bound_tracks_change_only_the_relevant_dependencies():
    p = parse(BASE)
    patch = parse_patch(f"from {p.revision}\n{HEIGHT}")
    q = apply(p, patch)
    assert q == parse(BASE + HEIGHT)
    with pytest.raises(ValueError, match="stale"):
        apply(q, patch)
    with pytest.raises(ValueError, match="rebuild"):
        patch.require_reusable_motion(p)
    assert compile_program(q, p)["build"] == [
        "motion/vault", "timing/vault", "sequence", "contacts", "export", "inspect"
    ]
    with pytest.raises(ValueError, match="backend"):
        q.require_unscored("studio")
    assert apply(q, parse_patch(f"from {q.revision}\nuntrack vault trunk jump.height")) == p
    mage = read(EXAMPLES / "controls/wind-mage.forge")
    changed = apply(mage, parse_patch(f"from {mage.revision}\n" + mage.tracks[0].line().replace("2.5", "2.7")))
    assert compile_program(changed, mage)["build"] == ["simulate/cape", "export", "inspect"]


def test_rotate_tip_in_actor_axes_and_compose_targets_without_moving_other_phases():
    p = parse(BASE)
    q = parse(BASE + SHIFT + """
track slash tool aim.pitch deg 0 0 .6 30 1 0
track slash tool aim.yaw deg 0 0 .6 -10 1 0
track slash trunk body.turn deg 0 0 .6 5 1 0
track slash trunk guard.flex deg 0 66 .6 95 1 66
""")
    times = [0., 2., 2.6, 3., 4.5]
    a, b = sample_program(p, times), sample_program(q, times)
    np.testing.assert_allclose(b["grip"] - a["grip"], np.eye(5, 3, -1) * [0, .15, 0], atol=1e-8)
    assert b["turn"][2] - a["turn"][2] == pytest.approx(5.)
    assert b["guard.flex"][2] == pytest.approx(95)
    np.testing.assert_allclose(np.linalg.norm(b["aim"], axis=1), 1)
    np.testing.assert_allclose(a["aim"][[0, 1, 3, 4]], b["aim"][[0, 1, 3, 4]])
    x, y, z = a["aim"][2]
    f = np.cos(np.pi/6) * y - .5 * z
    assert b["aim"][2, 2] == pytest.approx(.5 * y + np.cos(np.pi/6) * z)
    assert b["aim"][2, 0] == pytest.approx(np.cos(np.pi/18) * x - np.sin(np.pi/18) * f)
    assert parse(expanded_source(q)).tracks == q.tracks


def test_joint_rotation_without_a_weapon_and_foot_tuck_without_changing_gravity():
    p = parse(BASE.split("motion tool")[0] + "track runup trunk head.pitch deg 0 10 1 0")
    rig = toy_warrior()["spec"]
    clip = MotionClip.rest(rig, frames=271, fps=60)
    result = orient_joints(p, rig, clip)
    i = clip.joint_ids.index("head")
    assert (quat_to_matrix(result.rotations[0, i]) @ [0., -1., 0.])[2] == pytest.approx(np.sin(np.radians(10)))
    np.testing.assert_array_equal(clip.rotations[120:], result.rotations[120:])
    times = np.linspace(0., 1.5, 91)
    lift = .2 * np.sin(np.pi * times/1.5)**4
    soles = np.column_stack([lift, lift])
    root, foot, _ = _jump(times, soles, lift, 2, requested_height=.1, tuck=0.)
    other, toes, _ = _jump(times, soles, lift, 2, requested_height=.1, tuck=.06)
    np.testing.assert_array_equal(root, other)
    assert (toes - foot).max() == pytest.approx(.12)


def test_area_solver_is_bounded_editable_and_independent_of_playback_rate(tmp_path, capsys):
    path = EXAMPLES / "flight/dragon-turn.forge"
    out = tmp_path / "fitted.forge"
    p = read(path)
    assert main(["program", "curves", str(path), "--total", "cruise", "body", "flight.speed",
                 "20", "--emit", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    q = apply(p, Patch.model_validate(result["fit"]["patch"]))
    assert q == read(out)
    quicker = apply(q, parse_patch(f"from {q.revision}\nrate cruise 1.5"))
    speed = next(t for t in describe_curves(quicker, 9)["curves"] if t["channel"] == "flight.speed")
    assert speed["phase_seconds"] == 3 and speed["playback_seconds"] == 2
    assert speed["integral_unit_seconds"][-1] == pytest.approx(20)
    r, details = fit_total(p, ("cruise", "wings", "wing.flap"), 3.)
    assert r != p and details["actual_total"] == pytest.approx(3.)
    assert details["unit"] == "cycles" and details["patch"]["base"] == p.revision
    for invalid in (100., float("nan"), -1.):
        with pytest.raises(ValueError):
            fit_total(p, ("cruise", "body", "flight.speed"), invalid)
    assert main(["program", "schema"]) == 0
    assert json.loads(capsys.readouterr().out)["channels"] == CHANNELS
