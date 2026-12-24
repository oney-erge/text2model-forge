"""One physical clock for navigation, a braced weapon and flight."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from text2model_forge.asset_language.action_support import ballistic
from text2model_forge.asset_language.navigation import _actions, plan, rotate
from text2model_forge.asset_language.performance import _bind, _parse, describe_performance
from text2model_forge.asset_language.syntax import parse

EXAMPLES = Path(__file__).resolve().parents[1]/"examples"/"asset-language"/"performance"
REQUEST = (EXAMPLES/"directions.txt").read_text(encoding="utf-8")
SCORE = (EXAMPLES/"duel.forge").read_text(encoding="utf-8")


def actor(hand):
    return parse(f"""asset 1 traveler "Move with a sword"
part traveler skin - - walker blue
part blade rigid_held traveler hand_{hand} sword steel
phase hit swing blade 1.35 1 "Swing"
motion blade auto
""")


def test_examples_describe_one_reproducible_performance():
    words = describe_performance(REQUEST)
    file = describe_performance(SCORE)
    canonical = describe_performance(file["score"])
    assert words["score_sha256"] == file["score_sha256"] == canonical["score_sha256"]
    assert words["seconds"] == pytest.approx(9.2)
    assert words["phases"] == file["phases"] == canonical["phases"]
    assert [p["verb"] for p in words["phases"]] == ["walk", "turn", "strike", "jump", "wait"]
    assert words["phases"][-1]["end"] == pytest.approx(1.)
    assert describe_performance("walk, then turn right, walk again")["phases"][1]["turn"] == -90


@pytest.mark.parametrize(("hand", "direction", "angle"), [("l", "left", 90), ("r", "right", -90)])
def test_steering_persists_through_brace_flight_and_hold(hand, direction, angle):
    recipe, info = _parse(REQUEST.replace("left", direction))
    program = _bind(actor(hand), recipe)
    assert program.motion.part == "blade"
    assert [p.target for p in program.phases] == ["traveler", "traveler", "blade", "traveler", "traveler"]
    times = np.linspace(0., info["seconds"], 1105)
    home = [[.14, .03], [-.14, -.02]]
    with pytest.raises(ValueError):
        plan(program, times, home, .84)
    route = plan(program, times, home, .84, performance=True)
    clip = SimpleNamespace(root_translation=np.zeros((len(times),3)))
    evidence = _actions(program, route, clip, 1.8, .84)
    assert evidence["braces"][0]["lead"] == direction
    assert np.allclose(np.degrees(route.yaw[times>=5.6]), angle)
    assert np.allclose(route.centre[times>=5.6], route.centre[-1])
    assert np.allclose(route.offsets[-1], home)
    world = route.centre[:,None] + rotate(route.yaw[:,None], route.offsets)
    measured = route.measure(world)
    assert measured["max_plant_slip_mm"] < 1.e-6
    assert measured["travel_m"] == pytest.approx(5*.54*.84)
    assert route.flight.any()
    assert not route.contact[route.flight].any()
    assert np.allclose(np.diff(clip.root_translation[route.flight,2], n=2)*120**2, -9.81)
    route.contact[0] = False
    with pytest.raises(ValueError, match="support"):
        route.measure(world)


@pytest.mark.parametrize("height,tuck", [(1.45, 0.), (1.8, .035), (2.1, .08)])
def test_feet_leave_and_return_at_rest_without_spending_the_last_knee_reserve(height, tuck):
    times = np.linspace(0., 2., 20001)
    z, lift, report = ballistic(times, 1., height, requested_height=.14,
                                tuck=tuck, continuous_soles=True)
    takeoff, landing = report["takeoff_s"], report["landing_s"]
    flight = (times>takeoff) & (times<landing)
    assert lift[~flight].max() == 0.
    assert lift.max() == pytest.approx(height*(.14+tuck))
    assert np.max((z-lift)[flight]) < 0.
    assert np.allclose(lift, lift[::-1])
    for time in (takeoff, landing):
        i = np.searchsorted(times, time)
        assert abs(lift[i]-lift[i-1])/(times[i]-times[i-1]) < .005
        assert abs(np.diff(z[i-2:i+2], n=2)).max() < 1.e-6


@pytest.mark.parametrize("instruction", [
    "grip, walk then teleport, release", "release, strike", "turn left 0 degrees",
    "walk 6 steps in 1 second", "wait 21 seconds", "turn right 180 degrees in 3 steps",
    "walk then grip then swing", "walk, walk, ", "jump and then fly", "wait for 2 seconds and spin",
])
def test_no_unsupported_or_unsafe_clause_is_silently_dropped(instruction):
    with pytest.raises(ValueError):
        describe_performance(instruction)


@pytest.mark.parametrize("line", [
    "prefer measured nan", "prefer measured 1.01", "prefer magic 1", "prefer measured 0\nprefer authored 0",
    "prefer measured 0.5\nprefer measured 0.1", "require sole.slip 3 deg", "require blade.rms 4 deg",
    "require sole.slip 1 mm\nrequire sole.slip 2 mm", "require grip.rms inf arm",
])
def test_limits_can_only_be_tightened(line):
    with pytest.raises(ValueError):
        describe_performance(f"performance 1\n{line}\ngrip\nstrike cut 1.4\nrelease")


def test_tracks_bind_to_roles_and_one_weight_can_override_defaults():
    recipe, info = _parse("""performance 1
prefer authored 1
require sole.slip 0.1 mm
grip
walk enter 2 steps 4
track enter body head.yaw deg 0 0 .5 -9 1 0
track enter weapon aim.pitch deg 0 0 .5 -6 1 0
strike cut 1.4 stagger -0.4
release""")
    assert info["preferences"] == {"measured":0., "authored":1.}
    assert info["constraints"][0]["limit"] == .1
    assert {t.part for t in _bind(actor("l"),recipe).tracks} == {"traveler", "blade"}
    with pytest.raises(ValueError):
        describe_performance(info["score"].replace("weapon aim.pitch", "body aim.pitch"))


def test_preflight_rejects_curves_faster_than_the_resolved_phase_clock():
    with pytest.raises(ValueError, match="closer than"):
        describe_performance("""performance 1
grip
walk enter 1 steps 4
track enter body head.yaw deg 0 0 .005 5 1 0
release""")


def test_release_finds_first_exit_clear_throughout_opening():
    from text2model_forge.asset_language.handling_audit import _clearance_frames

    # Earlier launch intersects a delayed thumb only between two prop keys.
    # A later clearance cannot be inferred from just the first free sample.
    def intersects(hand, prop):
        return (hand, prop) in {(3, 3), (4, 2), (7, 1)}

    assert _clearance_frames(4, intersects)[0] == 2
    assert _clearance_frames(4, lambda *_: True)[0] == 0
    assert _clearance_frames(4, lambda *_: False) == (4, 8)


def test_overlapping_release_preserves_gravity_clock():
    from text2model_forge.asset_language.drop_motion import flight_clock

    span = 1.8 + 34/120
    assert span*120 > 250
    clock = flight_clock(span, 120)
    assert len(clock) == 251
    assert clock[-1] == span
    assert np.allclose(np.diff(clock), 1./120)
    clock = flight_clock(1.803, 120)
    assert clock[-1] == 1.803 and np.allclose(np.diff(clock[:-1]), 1./120)
    assert 0 < clock[-1]-clock[-2] < 1./120


def test_gravity_during_release_must_be_recomputed_after_timing_edit():
    from dataclasses import replace
    from scripts.handling_studio import retiming_only
    from text2model_forge.asset_language.handling_score import parse_handling

    original = parse_handling((EXAMPLES.parent/"handling"/"digits.forge").read_text(encoding="utf-8"))
    assert retiming_only(replace(original, closing=.75), original, first_clear=True)
    assert not retiming_only(replace(original, releasing=1.1), original, first_clear=True)
    assert retiming_only(replace(original, releasing=1.1), original)


@pytest.mark.parametrize("error", ["unknown", "missing", "malformed", ""])
def test_local_proposal_cannot_approve_or_execute(error):
    from text2model_forge.asset_language.performance import propose_performance

    def respond(**options):
        assert options["temperature"] == 0
        assert "blade.rms" in options["messages"][0]["content"]
        assert options["messages"][-1]["content"] == "March and attack"
        score = {"missing":"", "malformed":"performance 1\ngrip\nfly up\nrelease"}.get(error, SCORE)
        return options["response_model"](score=score, unresolved="unknown action" if error=="unknown" else "")

    def plan_only():
        return SimpleNamespace(request=respond), "local"

    if error:
        with pytest.raises(ValueError):
            propose_performance("March and attack", plan_only)
    else:
        result = propose_performance("March and attack", plan_only)
        assert result["status"] == "draft" and result["model"] == "local"
        assert result["score"] == describe_performance(SCORE)["score"]


def test_phase_specific_prior_is_portable_and_cannot_change_limits():
    right = (EXAMPLES/"right.forge").read_text(encoding="utf-8")
    result = describe_performance(right)
    assert result["phases"][3]["measured"] == 0
    assert result["phases"][1]["turn"] == -60.
    assert result["preferences"]["measured"] == .8
    assert result["phases"] == describe_performance(result["score"])["phases"]
    assert result["constraints"][0]["limit"] == 1.
    for invalid in ["on cut", "on missing", "on vault\nprefer measured .5 on vault"]:
        with pytest.raises(ValueError):
            describe_performance(right.replace("on vault", invalid))


def test_phase_override_only_changes_its_own_interior():
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.articulation.synthetic import toy_warrior
    from text2model_forge.asset_language.locomotion import coordinate_body
    from text2model_forge.asset_language.motion_prior import apply_prior

    recipe, _ = _parse(SCORE)
    p = _bind(actor("r"), recipe)
    r = toy_warrior()["spec"]
    clip = coordinate_body(p, r, MotionClip.rest(r, frames=1105, fps=120), whole_body=True)
    mix, evidence = apply_prior(p, r, clip, 0., overrides={"walk1":.8})
    assert set(evidence["phases"]) == {"walk1"}
    assert not np.array_equal(clip.rotations[:288], mix.rotations[:288])
    assert np.array_equal(clip.rotations[288:], mix.rotations[288:])
    assert np.array_equal(clip.root_translation[288:], mix.root_translation[288:])
    disabled, info = apply_prior(p, r, clip, 1., overrides={"walk1":0., "turn2":0., "jump4":0.})
    assert disabled is clip and not info["phases"]


def test_one_signed_load_curve_controls_the_body_without_changing_support():
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.articulation.synthetic import toy_warrior
    from text2model_forge.asset_language.locomotion import coordinate_body

    source = (EXAMPLES/"drive.forge").read_text(encoding="utf-8")
    rig = toy_warrior()["spec"]

    def solve(text):
        recipe, plan_info = _parse(text)
        p = _bind(actor("r"), recipe)
        seconds = plan_info["seconds"]
        times = np.linspace(0, seconds, round(seconds*120)+1)
        clip = coordinate_body(p, rig, MotionClip.rest(rig, frames=len(times), fps=120), whole_body=True)
        route = plan(p, times, [[.12,0],[-.12,0]], .84, performance=True)
        _actions(p, route, clip, 1.8, .84)
        return clip, route, plan_info

    standard, route, _ = solve((EXAMPLES/"right.forge").read_text(encoding="utf-8"))
    edited, actual, info = solve(source)
    assert info["phases"][3]["measured"] == 0.
    assert info["score"] == describe_performance(info["score"])["score"]
    assert np.array_equal(actual.contact, route.contact)
    assert np.array_equal(standard.root_translation, edited.root_translation)
    assert np.array_equal(actual.lift, route.lift)
    for name in ("pelvis", "chest", "head", "clavicle_l", "upper_arm_l", "lower_arm_l"):
        i = edited.joint_ids.index(name)
        assert np.max(abs(standard.rotations[:,i]-edited.rotations[:,i])) > .001
    for name in ("upper_arm_r","lower_arm_r","foot_l","foot_r"):
        i = edited.joint_ids.index(name)
        assert np.array_equal(standard.rotations[:,i], edited.rotations[:,i])
    with pytest.raises(ValueError, match="conflicts"):
        describe_performance(source.replace("grip\n", "prefer measured 0.4 on vault\ngrip\n"))
