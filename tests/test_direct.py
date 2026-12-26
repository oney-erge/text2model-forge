"""From a request to one animation (``forge_motion.direct``): the reading, the choices, the joins, and no silent gaps."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _clip(spec, frames=60, *, ahead=0.0, turn_deg=0.0, arm=None):
    """The rest pose carried ``ahead`` metres the way it faces (-y), turning ``turn_deg``, an arm moving in ``arm`` (from, to)."""
    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    t = np.linspace(0, 1, frames)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    rotations[:, root] = quat_multiply(axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (frames, 1)), np.radians(turn_deg) * t), rotations[:, root])
    if arm:
        column = next(i for i, j in enumerate(spec.joints) if j.semantic == "upper_arm_r")
        swing = 1.5 * np.clip((np.arange(frames) - arm[0]) / (arm[1] - arm[0]), 0, 1)
        rotations[:, column] = quat_multiply(axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), swing), rotations[:, column])
    path = np.zeros((frames, 3))
    path[:, 1] = -ahead * t
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=path)


def test_a_request_is_read_in_order_with_its_counts_items_and_manner():
    seen = {}

    def ask(system, user, schema):
        seen.update(system=system, enum=schema["properties"]["steps"]["items"]["properties"]["action"]["enum"])
        return {"holding": ["shield"], "steps": [{"action": "walk_forward", "times": 1, "manner": "sneakily"},
                                                 {"action": "attack_strike", "times": 2}, {"action": "block", "times": 1, "manner": ""}]}

    steps = D.read_request("Sneak up, swing twice, then block.", "humanoid", holding=("sword",), ask=ask)
    assert [(s.action, s.times, s.style) for s in steps] == [("walk_forward", 1, "sneaky"), ("attack_strike", 2, "neutral"), ("block", 1, "neutral")]
    assert steps[0].holding == ("sword", "shield")
    assert all(f"- {name}: " in seen["system"] for name in seen["enum"])       # the reader sees the list it must choose from
    assert "walk_backward is stepping backwards without turning" in seen["system"]     # "turn around and walk back" (checked on the 9B)
    assert "trot" not in seen["enum"] and "trot" in D.actions_for("quadruped")
    with pytest.raises(ValueError, match="no action"):
        D.read_request("xyz", "humanoid", ask=lambda *a: {"holding": [], "steps": []})


def test_the_library_choice_follows_what_the_character_holds_and_how_it_should_move():
    order = lambda action, held, style="neutral": [r.key for r, _ in D.recipes_holding("humanoid", action, held, style)]  # noqa: E731
    strikes = order("attack_strike", ("sword", "shield"))
    assert strikes.index("strike_sword") < strikes.index("strike_dual") and strikes.index("strike_sword") < strikes.index("strike_greataxe")
    thrusts = order("attack_thrust", ("sword", "shield"))
    assert thrusts.index("thrust_dagger") < thrusts.index("thrust_spear")      # one hand and a blade, not two hands on a spear
    assert order("walk_forward", (), "sneaky")[0] == "walk_stealth"
    runs = dict((r.key, p) for r, p in D.recipes_holding("humanoid", "run", ()))
    assert runs["run_ninja"] > 0                                               # a ninja's run only when asked for


def test_the_next_step_faces_where_the_last_one_ended_and_takes_over_its_speed():
    spec = make_rig("humanoid", "L2", seed=1)
    whole = D.join(spec, [_clip(spec, turn_deg=90.0), _clip(spec, ahead=2.0)])
    assert np.degrees(D.facing(spec, whole, -1)) == pytest.approx(90.0, abs=1.0)
    moved = whole.root_translation[-1] - whole.root_translation[0]
    assert 1.4 < moved[0] < 2.1 and abs(moved[1]) < 0.1                    # ahead is now +x; it sets off from standing, not at full speed
    run, stop = _clip(spec, ahead=4.0), _clip(spec, frames=60)               # 4 m in 2 s, then standing
    steps = np.linalg.norm(np.diff(D.join(spec, [run, stop]).root_translation[:, :2], axis=0), axis=1) * 30
    slowing = int(((steps > 0.1) & (steps < 1.9)).sum())
    assert np.abs(np.diff(steps)).max() < 0.4 and slowing >= 8 and steps[-5:].max() < 0.05      # slows over frames, then stands


@pytest.mark.parametrize("lean", [0.0, 60.0, 110.0, -100.0])
def test_a_body_that_leans_far_still_faces_where_it_faces(lean):
    """26 December: an orc that leaned into a jog was read as facing backward, and stopped with its back to where it had come from."""
    spec = make_rig("humanoid", "L2", seed=1)
    clip = _clip(spec, turn_deg=40.0)
    before, _, at = D.hips_frame(spec, clip)
    across = np.swapaxes(before, 1, 2) @ np.array([1.0, 0.0, 0.0])                      # it leans before it is turned: about the line across the hips
    turn = clip.rotations[:, at].copy()
    clip.rotations[:, at] = quat_multiply(turn, axis_angle_to_quat(across, np.full(clip.frames, np.radians(lean))))
    assert np.degrees(D.headings(spec, clip))[[0, -1]] == pytest.approx([0.0, 40.0], abs=1.5)


def test_the_standing_around_an_action_is_cut_away():
    spec = make_rig("humanoid", "L2", seed=1)
    part = D.active_part(spec, _clip(spec, frames=120, arm=(50, 70)))
    assert 20 <= part.frames <= 40
    assert D.active_part(spec, _clip(spec, frames=30)).frames == 30


def test_the_clip_that_continues_best_is_taken_and_a_clean_stand_in_beats_a_rough_clip(monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    rough, clean = _clip(spec, arm=(10, 12)), _clip(spec, arm=(10, 30))

    def offered(spec_, step, **_):
        return [D.Candidate(rough, {"source": "capture"})] if step.action == "fall" else [D.Candidate(clean, {"source": "library"})]

    monkeypatch.setattr(D, "candidates", offered)
    monkeypatch.setattr(D, "roughness", lambda spec_, before, part, action, own=True: D.ROUGH if own else 0.0)
    got = D.direct(spec, [D.Step("fall")], references={})
    assert got["steps"][0]["shows"] == "die" and got["steps"][0]["choices"] == 2


def test_a_step_no_source_can_make_is_reported(monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    monkeypatch.setattr(D, "recipes_holding", lambda *a: [])
    monkeypatch.setattr(D, "captured_rows", lambda: [])
    got = D.direct(spec, [D.Step("climb")], references={})
    assert got["clip"] is None and got["steps"] == [{"action": "climb", "times": 1, "made": False}] and got["complete"] is False


@pytest.mark.parametrize(("source", "seam", "smooth"), [("library", False, True), ("capture", False, False), ("library", True, False)])
def test_a_swing_jerky_by_nature_is_smooth_when_its_joins_add_no_jerk(monkeypatch, source, seam, smooth):
    from types import SimpleNamespace

    spec = make_rig("humanoid", "L2", seed=1)
    monkeypatch.setattr(D, "candidates", lambda spec_, step, **_: [D.Candidate(_clip(spec, arm=(10, 30)), {"source": source})])
    monkeypatch.setattr(D, "judge", lambda *a, **k: SimpleNamespace(checks={"no_glitch": True, "smooth": False, "no_penetration": True}))
    monkeypatch.setattr(D, "seam_rough", lambda *a: seam)
    got = D.direct(spec, [D.Step("attack_strike", times=2), D.Step("block")], references={})
    assert got["checks"]["smooth"] is smooth and got["checks"]["no_glitch"] is True


def test_one_movement_read_as_repeated_steps_is_one_step_with_a_count_and_stand_up_finds_get_up():
    """Live, 17 December: 'Punch twice' came back as two punch steps, and 'stand up' as an action no source could make."""
    again = lambda *a: {"holding": [], "steps": [{"action": "punch", "times": 1}, {"action": "punch", "times": 1}, {"action": "kick", "times": 1}]}  # noqa: E731
    steps = D.read_request("Punch twice, then kick.", "humanoid", ask=again)
    assert [(s.action, s.times) for s in steps] == [("punch", 2), ("kick", 1)]
    mixed = lambda *a: {"holding": [], "steps": [{"action": "punch", "times": 2}, {"action": "kick", "times": 1}, {"action": "punch", "times": 1}]}  # noqa: E731
    assert [(s.action, s.times) for s in D.read_request("x", "humanoid", ask=mixed)] == [("punch", 2), ("kick", 1), ("punch", 1)]   # not adjacent: kept
    sneaky = lambda *a: {"holding": [], "steps": [{"action": "walk_forward", "manner": "sneakily"}, {"action": "walk_forward", "manner": ""}]}  # noqa: E731
    assert len(D.read_request("x", "humanoid", ask=sneaky)) == 2                                                                  # another manner: kept
    assert D.STAND_IN["stand_up"] == "get_up"


@pytest.mark.parametrize(("action", "source", "seam", "clean"),
                         [("gallop", "library", False, True), ("gallop", "library", True, False), ("gallop", "capture", False, False),
                          ("attack_strike", "library", False, False)])
def test_a_library_gaits_own_fast_feet_are_not_a_glitch_but_a_fast_join_or_any_other_fast_part_is(monkeypatch, action, source, seam, clean):
    """17 December: 'trot, then break into a gallop' failed on a gallop whose feet pass the glitch limit every stride."""
    from types import SimpleNamespace

    spec = make_rig("humanoid", "L2", seed=1)
    monkeypatch.setattr(D, "candidates", lambda spec_, step, **_: [D.Candidate(_clip(spec, arm=(10, 30)), {"source": source})])
    monkeypatch.setattr(D, "judge", lambda *a, **k: SimpleNamespace(checks={"no_glitch": False, "smooth": True, "no_penetration": True},
                                                                    numbers={"angular_speed_max": 40.0}))
    monkeypatch.setattr(D, "seam_rough", lambda *a: seam)
    got = D.direct(spec, [D.Step("idle"), D.Step(action)], references={})
    assert got["checks"]["no_glitch"] is (clean and True)


def test_a_join_that_turns_a_joint_faster_than_either_side_is_rough_even_between_fast_parts(monkeypatch):
    from types import SimpleNamespace

    spec = make_rig("humanoid", "L2", seed=1)
    tail, head = _clip(spec, frames=40), _clip(spec, frames=41)
    speeds = {40: 35.0, 41: 36.0}                              # both sides already pass the limit (30) on their own

    def judged(spec_, clip, **_):
        return SimpleNamespace(checks={"no_glitch": False, "smooth": True}, numbers={"angular_speed_max": speeds.get(clip.frames, joined)})

    monkeypatch.setattr(D, "judge", judged)
    monkeypatch.setattr(D, "cut", lambda clip, a, b: clip)
    joined = 40.0
    assert D.seam_rough(spec, tail, head, "gallop") is False   # 40 is not 1.25 times 36
    joined = 50.0
    assert D.seam_rough(spec, tail, head, "gallop") is True


def test_walking_on_the_spot_can_be_asked_for_and_is_made_in_place():
    """17 December: three new exam sentences ("walks as if on a treadmill") had no action to be read as."""
    assert "walk_in_place" in D.actions_for("humanoid") and "walk_in_place" not in D.actions_for("serpent")
    assert D.known_sentence("humanoid", "walk_in_place") == "A person walks in place."
    seen = {}
    steps = D.read_request("Walking on the spot without going anywhere.", "humanoid",
                           ask=lambda system, user, schema: seen.update(system=system) or {"holding": [], "steps": [{"action": "walk_in_place", "times": 1}]})
    assert [s.action for s in steps] == ["walk_in_place"] and "- walk_in_place: " in seen["system"]
    spec = make_rig("humanoid", "L2", seed=1)
    try:
        got = D.direct(spec, steps)
    except FileNotFoundError as missing:
        pytest.skip(f"the exported clip library is not on this machine: {missing}")
    assert got["complete"] and got["steps"][0]["source"] == "library"
    path = got["clip"].root_translation
    assert np.ptp(path[:, :2], axis=0).max() < 0.15 * 1.8                       # it stays where it is


def test_a_walk_on_the_spot_is_also_made_from_the_forward_walk_without_its_travel(monkeypatch):
    # The dragon's own cycle on the spot never lifted a foot; its forward walk does (21 December).
    spec = make_rig("humanoid", "L2", seed=1)
    walk, shuffle = _clip(spec, ahead=1.0), _clip(spec)
    monkeypatch.setattr(D, "recipes_holding", lambda family, action, holding, style="neutral": [(D.v3.RECIPES["humanoid"]["walk_forward"], 0.0)] if action == "walk_forward"
                        else [(D.library_recipes("humanoid", "walk_in_place")[0], 0.0)])
    monkeypatch.setattr(D.v3, "make_variant", lambda recipe, *a, **k: (walk if recipe.walk else shuffle, {}))
    monkeypatch.setattr(D.v3, "accept", lambda *a, **k: (True, "", {}))
    monkeypatch.setattr(D, "CAPTURED_ACTIONS", set())
    monkeypatch.setattr(D, "score", lambda spec, family, action, clip: {"pass": clip is not shuffle})        # the shuffle fails the rule
    got = D.candidates(spec, D.Step("walk_in_place"), references={}, rng=np.random.default_rng(0), on_rig={})
    assert [c.how["recipe"] for c in got] == ["walk_forward on the spot"]
    assert np.ptp(got[0].clip.root_translation[:, :2], axis=0).max() < 0.05 and np.ptp(walk.root_translation[:, 1]) > 0.9


def test_a_walk_is_on_the_spot_only_where_the_request_says_so():
    # 22 December: the small reader read "wave while walking" as walking on the spot, 3 of its 5 misses on two things at once.
    ask = lambda system, user, schema: {"holding": [], "steps": [{"action": "walk_in_place", "times": 1, "meanwhile": "wave"}]}  # noqa: E731
    action = lambda text: [(s.action, s.meanwhile) for s in D.read_request(text, "humanoid", ask=ask)]  # noqa: E731
    assert action("wave while walking") == [("walk_forward", "wave")]
    assert action("wave while walking in place") == action("walk on the spot and wave") == [("walk_in_place", "wave")]
