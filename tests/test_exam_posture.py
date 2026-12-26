"""Rules read from posture and travel (21 December) for actions nobody had judged, and scoring saved exam clips again."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import exam_coverage as C  # noqa: E402
from forge_motion.exam_posture import RULES, posture_numbers, posture_rule  # noqa: E402
from forge_motion.exam_rules import score  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, joint_positions, rest_world  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402

FRAMES, FPS = 90, 30.0
RAMP = np.clip((np.arange(FRAMES) - 20) / 40, 0, 1)            # still, then the change, then still


def about(axis: str, degrees) -> np.ndarray:
    """Quaternions (x, y, z, w) of turns about one axis."""
    half = np.radians(np.asarray(degrees, dtype=float)) / 2
    out = np.zeros((*half.shape, 4))
    out[..., "xyz".index(axis)], out[..., 3] = np.sin(half), np.cos(half)
    return out


def held(spec, *, tip=None, drop=None, travel=(0.0, 0.0)) -> MotionClip:
    """The rest pose, its root tipped forward by ``tip`` degrees and lowered by ``drop`` of its height over time."""
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    rest = joint_positions(rest_world(spec)).reshape(len(spec.joints), 3)
    height = rest[root, 2] - rest[:, 2].min()
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (FRAMES, len(spec.joints), 1))
    move = np.zeros((FRAMES, 3))
    if tip is not None:
        rotations[:, root] = about("x", np.broadcast_to(tip, FRAMES))
    if drop is not None:
        move[:, 2] = -np.broadcast_to(drop, FRAMES) * height
    move[:, :2] = np.outer(np.arange(FRAMES) / FPS, travel) * body_scale(spec)
    return MotionClip(fps=FPS, joint_ids=[joint.joint_id for joint in spec.joints], rotations=rotations, root_translation=move, name="x",
                      source="test", licence="commercial")


def test_a_still_standing_creature_idles_and_one_that_walks_off_or_lies_down_does_not() -> None:
    dog = make_rig("quadruped", seed=11)
    assert score(dog, "quadruped", "idle", held(dog))["rule"] == "posture-v1"
    assert score(dog, "quadruped", "idle", held(dog))["pass"] is True
    assert score(dog, "quadruped", "idle", held(dog, travel=(0.0, -0.5)))["pass"] is False
    assert posture_rule(dog, "quadruped", "sleep", held(dog))["pass"] is False             # standing still is not sleeping


def test_a_mark_on_the_floor_that_sinks_with_the_hips_is_not_the_ground() -> None:
    """26 December: many characters begin with a bone on the floor. A person who sat down pushed it 0.27 of the height under the ground,
    and every sit was refused: the hips "started" at 1.3 times their height."""
    person = make_rig("humanoid", seed=11)
    root = next(joint for joint in person.joints if joint.parent_id is None)
    height = float(joint_positions(rest_world(person)).reshape(len(person.joints), 3)[0, 2])
    mark = root.model_copy(update={"joint_id": "mark", "semantic": None, "translation": (0.0, 0.0, 0.0), "rotation_xyzw": (0.0, 0.0, 0.0, 1.0)})
    marked = person.model_copy(update={"joints": [mark, root.model_copy(update={"parent_id": "mark", "translation": (0.0, 0.0, height)}), *person.joints[1:]]})
    at = {joint.semantic: n for n, joint in enumerate(marked.joints)}

    def sits(spec) -> MotionClip:
        clip = held(spec)
        level, legs = 85.0 * RAMP, {joint.semantic: n for n, joint in enumerate(spec.joints)}
        for side in "lr":
            clip.rotations[:, legs[f"thigh_{side}"]], clip.rotations[:, legs[f"calf_{side}"]] = about("x", level), about("x", -level)
        p = joint_positions(rest_world(spec)).reshape(len(spec.joints), 3)
        thigh = float(np.linalg.norm(p[legs["calf_l"]] - p[legs["thigh_l"]]))
        clip.root_translation[:, 2] = -thigh * (1 - np.cos(np.radians(level)))
        return clip

    plain, with_mark = (posture_numbers(spec, sits(spec)) for spec in (person, marked))
    assert at["pelvis"] == 1 and plain["root_start_x"] == pytest.approx(1.0, abs=0.05)
    for name in ("root_start_x", "root_end_x", "head_end_x"):
        assert with_mark[name] == pytest.approx(plain[name], abs=0.02)


def test_a_person_who_goes_down_dies_one_who_starts_down_lies_and_the_way_back_is_getting_up() -> None:
    person = make_rig("humanoid", seed=11)
    down = dict(tip=90.0, drop=0.85)
    clips = {"stands": held(person), "lies": held(person, **down),
             "falls": held(person, tip=90 * RAMP, drop=0.85 * RAMP), "rises": held(person, tip=90 * RAMP[::-1], drop=0.85 * RAMP[::-1])}
    actions = ("die", "lie", "get_up", "sit")
    got = {name: [action for action in actions if posture_rule(person, "humanoid", action, clip)["pass"]] for name, clip in clips.items()}
    assert got == {"stands": [], "lies": ["lie"], "falls": ["die", "lie"], "rises": ["get_up"]}


def test_each_rule_answers_only_for_its_own_family_and_unreadable_actions_stay_unjudged() -> None:
    person, snake = make_rig("humanoid", seed=11), make_rig("serpent", seed=11)
    for family, action, spec in (("humanoid", "roar", person), ("humanoid", "cast", person), ("humanoid", "dance", person), ("humanoid", "crawl", person),
                                 ("serpent", "sleep", snake), ("serpent", "walk_in_place", snake)):
        assert (family, action) not in RULES and posture_rule(spec, family, action, held(spec)) is None
        assert score(spec, family, action, held(spec))["pass"] is None, (family, action)
    assert score(snake, "serpent", "idle", held(snake))["pass"] is True    # its rest height is zero: heights must not blow up
    flat = snake.model_copy(update={"joints": [j.model_copy(update={"translation": (*j.translation[:2], 0.0)}) for j in snake.joints]})
    clip = held(flat)
    clip.root_translation[:, 2] += 0.2 * RAMP * body_scale(flat)             # a snake lying flat that lifts itself
    assert posture_numbers(flat, clip)["root_end_x"] == pytest.approx(2.0, abs=0.05)


def test_steps_are_counted_by_the_second_so_a_short_loop_counts_as_a_long_one() -> None:
    # A stored clip is one cycle: counted by the clip, a dragon's and a spider's only walk in place were refused.
    dog = make_rig("quadruped", seed=11)
    long = held(dog)
    legs_up = 25.0 * np.sin(np.arange(FRAMES) / FPS * 2 * np.pi)              # one lift a second
    for n, joint in enumerate(dog.joints):
        if joint.joint_id.startswith(("front_upper_leg", "back_thigh")):
            long.rotations[:, n] = about("x", legs_up)
    short = MotionClip(fps=FPS, joint_ids=long.joint_ids, rotations=long.rotations[:30], root_translation=long.root_translation[:30], name="x",
                       source="test", licence="commercial")
    a, b = posture_numbers(dog, long), posture_numbers(dog, short)
    assert a["lifts"] > 2 * b["lifts"] > 0 and b["steps_s"] == pytest.approx(a["steps_s"], rel=0.35)


@pytest.mark.parametrize(("family", "action", "numbers", "ok"), [
    # The middle real clip of each action, and the action it was confused with before its rule was tightened.
    ("bird", "die", {"root_start_x": 1.0, "root_end_x": 0.47, "head_start_x": 1.0, "head_end_x": 0.27}, True),
    ("bird", "die", {"root_start_x": 6.0, "root_end_x": 1.0, "head_start_x": 4.0, "head_end_x": 0.2}, False),       # a dive or landing
    ("humanoid", "die", {"root_start_x": 0.95, "root_end_x": 0.32, "head_start_x": 0.95, "head_end_x": 0.23}, True),
    ("humanoid", "die", {"root_start_x": 0.75, "root_end_x": 0.57, "head_start_x": 0.79, "head_end_x": 0.71}, False),   # sits
    ("quadruped", "stand_up", {"root_start_x": 0.33, "root_end_x": 0.97, "head_end_x": 0.98}, True),
    ("quadruped", "stand_up", {"root_start_x": 1.0, "root_end_x": 1.0, "head_end_x": 0.98}, False),                  # already stood
    ("quadruped", "eat", {"head_down_s": 2.3, "range_h": 0.02, "root_min_x": 0.98, "move_h_s": 0.05}, True),
    ("quadruped", "eat", {"head_down_s": 0.0, "range_h": 0.01, "root_min_x": 0.99, "move_h_s": 0.03}, False),        # idles
    ("quadruped", "gallop", {"fewest_lifts": 7, "forward_h_s": 1.9, "move_h_s": 1.06}, True),
    ("quadruped", "gallop", {"fewest_lifts": 3, "forward_h_s": 0.2, "move_h_s": 0.59}, False),                       # turns on the spot, fast
    ("dragon", "walk_in_place", {"steps_s": 0.5, "fewest_lifts": 2, "range_h": 0.0, "root_min_x": 0.87}, True),
    ("dragon", "walk_in_place", {"steps_s": 0.25, "fewest_lifts": 1, "range_h": 0.03, "root_min_x": 0.87}, False),   # breathes fire
    ("humanoid", "jog", {"path_h_s": 0.83, "lifts": 9, "forward_h_s": 0.8, "root_med_x": 0.95}, True),
    ("humanoid", "jog", {"path_h_s": 0.36, "lifts": 4, "forward_h_s": 0.36, "root_med_x": 0.97}, False),             # walks
    ("humanoid", "strafe", {"side_share": 0.76, "path_h_s": 0.34, "lifts": 7, "root_med_x": 0.98}, True),
    ("humanoid", "strafe", {"side_share": 0.17, "path_h_s": 0.36, "lifts": 4, "root_med_x": 0.97}, False),           # walks ahead
])
def test_each_rule_accepts_its_middle_real_clip_and_refuses_its_lookalike(family, action, numbers, ok) -> None:
    assert bool(RULES[(family, action)](numbers)) is ok


def test_saved_exam_clips_are_judged_again_without_the_model_and_the_first_result_stays(tmp_path, monkeypatch) -> None:
    dog = make_rig("quadruped", seed=11)
    (tmp_path / "rig.json").write_text(dog.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(C, "data_root", lambda: tmp_path)
    monkeypatch.setattr(C, "load_exam_set", lambda _: ({"rigs": []}, {"dog": tmp_path / "rig.json"}, []))
    run = tmp_path / "run"
    clips = run / f"exam/{C.EXAM}/dog"
    clips.mkdir(parents=True)
    held(dog).save(clips / "a.npz")
    held(dog, travel=(0.0, -0.5)).save(clips / "b.npz")
    row = {"rig": "dog", "family": "quadruped", "action": "idle", "prompt": "A dog idles.", "rule": None, "by_seed": [None, None],
           "files": ["dog/b.npz", "dog/a.npz"]}
    roar = {**row, "action": "roar"}
    cells = {("quadruped", "idle"): {"windows": 60, "performances": 20}, ("quadruped", "roar"): {"windows": 9, "performances": 1}}
    first = {"run": "run", "rows": [row, roar], "summary": C.summarise([row, roar], cells)}
    (run / f"exam/{C.EXAM}.json").write_text(json.dumps(first), encoding="utf-8")
    again = C.rescore(run, log=lambda _: None)
    assert [r["by_seed"] for r in again["rows"]] == [[False, True], [None, None]] and again["rows"][0]["rule"] == "posture-v1"
    assert again["summary"]["judged_cells"] == 1 and again["summary"]["unjudged_cells"] == ["quadruped roar"]
    assert again["summary"]["cells"]["quadruped idle"]["performances"] == 20
    assert json.loads((run / f"exam/{C.EXAM}.json").read_text(encoding="utf-8")) == first
    assert (run / f"exam/{C.EXAM}-rescored.json").exists()
