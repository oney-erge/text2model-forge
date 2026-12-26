"""Which way and how fast (21 December): "turn left" kept neither, so it could turn right."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from forge_motion.deliver import retime  # noqa: E402
from test_direct import _clip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

SPEC = make_rig("humanoid", "L2", seed=1)


def sideways(metres: float, frames: int = 60):
    clip = _clip(SPEC, frames)
    clip.root_translation[:, 0] += np.linspace(0, metres, frames)           # the character faces -y: +x is its left
    return clip


@pytest.mark.parametrize(("text", "actions", "expect"), [
    ("Turn left", "turn", [("left", "")]),
    ("Turn around", "turn", [("", "")]),
    ("Spin counterclockwise quickly", "turn", [("left", "fast")]),
    ("Turn around clockwise", "turn", [("right", "")]),
    ("Turn to the left or the right", "turn", [("", "")]),                                       # says both: says neither
    ("Strafe to the left, then block.", "strafe block", [("left", ""), ("", "")]),
    ("Turn left, then turn right slowly", "turn turn", [("left", ""), ("right", "slow")]),
    ("Turn, slowly, to the left, and wave", "turn wave", [("left", "slow"), ("", "")]),
    ("Raise your right hand and wave, then turn to the left", "wave turn", [("", ""), ("left", "")]),   # a hand is not a way
    ("Turn around with the left arm raised", "turn", [("", "")]),
    ("Punch with the left fist, then turn right away", "punch turn", [("", ""), ("", "")]),
    ("Run fast, then slowly turn around", "run turn", [("", "fast"), ("", "slow")]),
])
def test_the_words_give_each_step_its_way_and_speed(text, actions, expect) -> None:
    steps = D.with_way_and_speed(text, [D.Step(action) for action in actions.split()])
    assert [(s.direction, s.speed) for s in steps] == expect


def test_turning_left_then_right_stays_two_steps_and_turning_twice_stays_one() -> None:
    ask = lambda *_: {"holding": [], "steps": [{"action": "turn", "times": 1}, {"action": "turn", "times": 1}]}        # noqa: E731
    assert [s.direction for s in D.read_request("Turn left, then turn right.", "humanoid", ask=ask)] == ["left", "right"]
    twice = D.read_request("Turn around twice.", "humanoid", ask=ask)
    assert [(s.times, s.direction) for s in twice] == [(2, "")]


def test_the_way_a_clip_goes_is_the_characters_own_left_whichever_way_it_faces() -> None:
    assert D.way_of(SPEC, "strafe", sideways(1.0)) == "left" and D.way_of(SPEC, "strafe", sideways(-1.0)) == "right"
    assert D.way_of(SPEC, "strafe", sideways(0.01)) == ""
    for angle in (90.0, 180.0, 250.0):                                       # the same side step after the character has turned
        assert D.way_of(SPEC, "strafe", D.turned(SPEC, sideways(1.0), np.radians(angle))) == "left", angle
    assert D.way_of(SPEC, "turn", _clip(SPEC, turn_deg=90.0)) == "left" and D.way_of(SPEC, "turn", _clip(SPEC, turn_deg=-200.0)) == "right"
    assert D.way_of(SPEC, "turn", _clip(SPEC)) == ""


@pytest.mark.parametrize("asked", ["left", "right"])
def test_a_clip_that_goes_the_other_way_is_mirrored_and_a_clip_that_goes_nowhere_is_held_back(monkeypatch, asked) -> None:
    monkeypatch.setattr(D, "candidates", lambda *a, **k: [D.Candidate(_clip(SPEC, turn_deg=90.0), {"source": "library"})])
    out = D.direct(SPEC, [D.Step("turn", direction=asked)], references={})
    step = out["steps"][0]
    assert D.way_of(SPEC, "turn", out["clip"]) == asked and step["right_way"] is True and step.get("mirrored", False) is (asked == "right")
    both = [D.Candidate(_clip(SPEC), {"source": "library", "name": "still"}), D.Candidate(_clip(SPEC, turn_deg=90.0), {"source": "capture", "name": "turns"}, 1.0)]
    monkeypatch.setattr(D, "candidates", lambda *a, **k: both)
    assert D.direct(SPEC, [D.Step("turn", direction=asked)], references={})["steps"][0]["name"] == "turns"


def test_a_side_step_is_judged_on_the_seconds_that_are_used(monkeypatch) -> None:
    back = _clip(SPEC, 120)                                                  # right for two seconds, then further left
    back.root_translation[:, 0] += np.concatenate([np.linspace(0, -1.0, 60), np.linspace(-1.0, 3.0, 60)])
    monkeypatch.setattr(D, "candidates", lambda *a, **k: [D.Candidate(back, {"source": "capture"})])
    out = D.direct(SPEC, [D.Step("strafe", direction="left")], references={})
    assert D.way_of(SPEC, "strafe", out["clip"]) == "left" and out["steps"][0]["mirrored"] is True


def test_a_walk_asked_for_alone_keeps_all_its_seconds(monkeypatch) -> None:
    """26 December: two of the four seconds were thrown away, and "walks slowly forward" was a step and a half."""
    monkeypatch.setattr(D, "candidates", lambda spec, step, **k: [D.Candidate(_clip(SPEC, 120, ahead=2.0), {"source": "model"})])
    alone = D.direct(SPEC, [D.Step("walk_forward")], references={})
    assert alone["clip"].frames == 120 and alone["steps"][0]["seconds"] == 4.0
    then = D.direct(SPEC, [D.Step("walk_forward"), D.Step("jump")], references={})
    assert then["steps"][0]["seconds"] == 2.0
    assert D.direct(SPEC, [D.Step("walk_forward", times=2)], references={})["steps"][0]["seconds"] == 4.0
    assert D.direct(SPEC, [D.Step("idle", times=1)], references={})["clip"].frames == 120


def test_a_fall_asked_for_alone_begins_standing_and_ends_lying_still(monkeypatch) -> None:
    """26 December: cut like a blow, "collapses and dies" was over in 0.97 s and the checker called it shaking."""
    monkeypatch.setattr(D, "candidates", lambda spec, step, **k: [D.Candidate(_clip(SPEC, 120, arm=(30, 50)), {"source": "model"})])
    tight = D.active_part(SPEC, _clip(SPEC, 120, arm=(30, 50))).frames
    alone = D.direct(SPEC, [D.Step("die")], references={})["clip"].frames
    assert alone >= 50 + round(D.LIES_S * 30) and alone < 90 and tight < 40
    assert D.direct(SPEC, [D.Step("die"), D.Step("idle")], references={})["steps"][0]["seconds"] == pytest.approx(tight / 30, abs=0.01)
    assert D.direct(SPEC, [D.Step("wave")], references={})["clip"].frames == tight


def test_a_step_with_no_way_asked_keeps_its_clip_as_it_is(monkeypatch) -> None:
    monkeypatch.setattr(D, "candidates", lambda *a, **k: [D.Candidate(_clip(SPEC, turn_deg=-90.0), {"source": "library"})])
    step = D.direct(SPEC, [D.Step("turn")], references={})["steps"][0]
    assert "direction" not in step and "mirrored" not in step and "speed" not in step


def test_slow_lasts_longer_over_the_same_ground_and_gravity_keeps_its_own_pace(monkeypatch) -> None:
    clip = _clip(SPEC, 60, ahead=1.0)
    slow = retime(clip, 1.35)
    assert slow.frames == 81 and np.allclose(slow.root_translation[-1], clip.root_translation[-1])
    seen = {}
    monkeypatch.setattr(D, "candidates", lambda *a, **k: [D.Candidate(_clip(SPEC, 60, ahead=1.0), {"source": "library"})])
    monkeypatch.setattr(D, "shaped", lambda step, clip, spec, **_: seen.setdefault((step.action, step.speed), clip.frames) and [clip])
    for action, speed in (("walk_forward", "slow"), ("walk_forward", "fast"), ("walk_forward", ""), ("jump", "slow")):
        D.direct(SPEC, [D.Step(action, speed=speed)], references={})
    assert seen == {("walk_forward", "slow"): 81, ("walk_forward", "fast"): 45, ("walk_forward", ""): 60, ("jump", "slow"): 60}


def on_a_floor_bone(spec, clip):
    """The same body and motion under a first bone that lies on the floor and never turns, as game engines build them."""
    first = next(joint for joint in spec.joints if joint.parent_id is None)
    floor = first.model_copy(update={"joint_id": "floor_root", "semantic": None, "translation": (0.0, 0.0, 0.0), "rotation_xyzw": (0.0, 0.0, 0.0, 1.0)})
    hips = first.model_copy(update={"parent_id": "floor_root"})
    rig = spec.model_copy(update={"joints": [floor, hips, *(j for j in spec.joints if j is not first)]})
    still = np.tile([0.0, 0.0, 0.0, 1.0], (clip.frames, 1, 1))
    return rig, D.MotionClip(fps=clip.fps, joint_ids=["floor_root", *clip.joint_ids], rotations=np.concatenate([still, clip.rotations], axis=1),
                             root_translation=clip.root_translation, name="x")


def test_a_rig_whose_first_bone_never_turns_still_faces_where_its_hips_do(monkeypatch) -> None:
    rig, turns = on_a_floor_bone(SPEC, _clip(SPEC, turn_deg=180.0))
    _, walks = on_a_floor_bone(SPEC, _clip(SPEC, ahead=1.0))
    assert D.way_of(rig, "turn", turns) == "left" and abs(np.degrees(D.headings(rig, turns)[-1])) == pytest.approx(180.0, abs=1.0)
    whole = D.join(rig, [turns, walks])                                      # turn around, then walk: away from where it came
    path = whole.root_translation[-1] - whole.root_translation[turns.frames]
    plain = D.join(SPEC, [_clip(SPEC, turn_deg=180.0), _clip(SPEC, ahead=1.0)])
    assert np.allclose(path[:2], (plain.root_translation[-1] - plain.root_translation[turns.frames])[:2], atol=0.02)
    assert np.degrees(abs(D.headings(rig, whole)[-1])) == pytest.approx(180.0, abs=2.0)


@pytest.mark.parametrize(("family", "action", "options", "sentence"), [
    ("humanoid", "strafe", {}, "A person steps sideways to the left."), ("humanoid", "strafe", {"direction": "right"}, "A person steps sideways to the right."),
    ("humanoid", "turn", {}, "A person turns around, turning left."), ("humanoid", "turn", {"direction": "right"}, "A person turns around, turning right."),
    ("bird", "turn", {}, "A bird turns around, turning left."), ("serpent", "turn", {"direction": "right"}, "A snake turns around, turning right."),
    ("humanoid", "lie", {}, "A person lies asleep."), ("humanoid", "swim", {}, "A person swims."), ("humanoid", "stand_up", {}, "A person stands up from the ground."),
    ("humanoid", "shoot", {"holding": ("rifle",)}, "A person aims and fires a rifle."), ("humanoid", "shoot", {}, "A person aims and fires a pistol."),
    ("humanoid", "walk_forward", {}, "A person walks forward."), ("dragon", "bite", {}, D.known_sentence("dragon", "bite")),
])
def test_the_model_is_asked_in_words_it_was_taught(family, action, options, sentence) -> None:
    assert D.known_sentence(family, action, **options) == sentence and "sideways forward" not in sentence


def test_the_way_asked_reaches_the_models_sentence(monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(D, "animate", lambda spec, family, action, prompt, **k: asked.append(prompt) or {"clip": None})
    monkeypatch.setattr(D, "recipes_holding", lambda *a, **k: [])
    monkeypatch.setattr(D, "CAPTURED_ACTIONS", set())
    D.direct(SPEC, [D.Step("strafe", direction="right"), D.Step("turn", direction="left")], sample=lambda *a: None, references={})
    assert asked == ["A person steps sideways to the right.", "A person turns around, turning left."]


def test_a_creatures_walk_on_the_spot_is_its_walk_forward_without_the_travel(monkeypatch) -> None:
    from forge_motion import exam_coverage as C

    dog = make_rig("quadruped", seed=11)
    walk = _clip(dog, 60, ahead=1.0)
    asked = []
    monkeypatch.setattr(D, "recipes_holding", lambda *a, **k: [])
    monkeypatch.setattr(D, "animate", lambda spec, family, action, prompt, *, sample, **k: asked.append((prompt, sample(spec, prompt, 1))) or {"clip": None})
    D.candidates(dog, D.Step("walk_in_place"), references={}, rng=np.random.default_rng(0), on_rig={}, sample=lambda *a: walk)
    D.candidates(dog, D.Step("walk_forward"), references={}, rng=np.random.default_rng(0), on_rig={}, sample=lambda *a: walk)
    (sentence, made), (same, plain) = asked
    assert sentence == same == D.known_sentence("quadruped", "walk_forward") and plain is walk
    assert np.ptp(made.root_translation[:, :2], axis=0).max() < 0.05 < np.ptp(walk.root_translation[:, 1]) and C.as_asked is D.as_asked
    assert D.known_sentence("humanoid", "walk_in_place") == "A person walks in place." and D.as_asked("humanoid", "walk_in_place", walk) is walk


@pytest.mark.parametrize(("text", "sure", "action"), [
    ("march but do not advance an inch", True, "walk_in_place"), ("march but do not advance an inch", False, "walk_forward"),
    ("march but stay put", False, "walk_in_place"), ("keep stepping while remaining stationary", False, "walk_in_place"),
    ("march without gaining ground", False, "walk_in_place"), ("wave while walking", False, "walk_forward")])
def test_a_reader_that_is_sure_of_a_walk_on_the_spot_is_not_overruled(text, sure, action) -> None:
    """24 December: the words alone decided, and 862 of 1,230 requests for a walk on the spot walked away."""
    steps = D.read_request(text, "humanoid", ask=lambda *_: {"holding": [], "steps": [{"action": "walk_in_place", "times": 1}], "on_the_spot": sure})
    assert [step.action for step in steps] == [action]
