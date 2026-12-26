"""The exam's rules for every family (``forge_motion.exam_rules``): decided rules only, unruled actions flagged."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.exam_rules import run_exam_set, score  # noqa: E402
from forge_motion.exam_release import evaluate, release_cases, write_page  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth import briefs as B  # noqa: E402
from text2model_forge.learn.synth.engine import synthesize  # noqa: E402
from text2model_forge.learn.synth.program import parse  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402

E = B.EXAMPLES


def _clip(family: str, example: dict, seed: int = 11):
    spec = make_rig(family, seed=seed)
    return spec, synthesize(parse(example)[0], spec)[0]


@pytest.mark.parametrize(("family", "example", "action", "rule", "ok"), [
    ("bird", E["bird"][0], "fly_flap", "d2.1", True),            # a flapping crow passes the flap rule
    ("bird", E["bird"][1], "fly_flap", "d2.1", False),           # a walking pigeon does not
    # The engine's "crouches, then lunges and bites" blends whole-body poses: its head moves 0.25 h/s against the hips,
    # where every library bite moves 1.0 h/s or more (bite-v1, 16 December). It passed the old any-end rule by travelling.
    ("quadruped", E["quadruped"][1], "bite", "bite-v1", False),
    ("quadruped", E["quadruped"][2], "bite", "bite-v1", False),  # a dog standing idle is not
    # The engine's spider takes steps of 0.17 body heights, 8 frames each: no wider and no slower than legs that only shake. Real
    # windows step 0.21 and more (22 December). It passed while a walk needed no step at all.
    ("arthropod", E["arthropod"][0], "walk_forward", "d2.1", False),
    ("humanoid", E["humanoid"][0], "walk_forward", "m1", True),
    ("humanoid", E["humanoid"][0], "idle", "m1", False),
])
def test_decided_rules_score_the_clip(family, example, action, rule, ok) -> None:
    spec, clip = _clip(family, example)
    verdict = score(spec, family, action, clip)
    assert verdict["rule"] == rule and verdict["pass"] is ok, verdict


@pytest.mark.parametrize(("family", "example", "action", "d6"), [
    ("humanoid", E["humanoid"][0], "dance", True),               # no dance rule yet: the D6 check only sees movement
    ("humanoid", E["humanoid"][2], "gesture", True),             # ... and so for a gesture
])
def test_unruled_actions_are_flagged_with_the_d6_check_as_information(family, example, action, d6) -> None:
    spec, clip = _clip(family, example)
    verdict = score(spec, family, action, clip)
    assert verdict["rule"] is None and verdict["pass"] is None and verdict["d6_action_check"] is d6, verdict


# --- the six creature rules (reviewer, 6 December): each must tell its positive clip from its negatives
def _gait(family: str, pattern: str, cycle: float, duty: float, **root) -> dict:
    return {"brief": "x", "rig": f"template:{family}", "duration_s": 2.0, "loop": True,
            "root": {"path": "line", "speed_h_s": 1.2, **root}, "gait": {"pattern": pattern, "cycle_s": cycle, "duty": duty, "lift_h": 0.06}}


def _held(family: str, pose: str) -> dict:
    return {"brief": "x", "rig": f"template:{family}", "duration_s": 1.6,
            "poses": [{"t": 0, "pose": "neutral"}, {"t": 1.2, "pose": pose}]}


def _flight(**extra) -> dict:
    return {"brief": "x", "rig": "template:bird", "duration_s": 2.0, **extra}


GLIDE_ROOT = {"path": "line", "speed_h_s": 3.0, "height_h": 1.5}
CREATURE_CASES = [
    # (family, action, program, passes)
    ("quadruped", "trot", _gait("quadruped", "trot", 0.5, 0.45), True),
    ("quadruped", "trot", _gait("quadruped", "walk", 0.8, 0.7), False),          # a four-beat walk
    ("quadruped", "trot", _gait("quadruped", "gallop", 0.4, 0.3), False),
    ("quadruped", "trot", {"brief": "x", "rig": "template:quadruped", "duration_s": 2.0}, False),   # standing
    ("quadruped", "sit", _held("quadruped", "sit"), True),
    ("quadruped", "sit", _held("quadruped", "lie"), False),
    ("quadruped", "sit", _held("quadruped", "crouch"), False),
    ("quadruped", "sit", _held("quadruped", "rear_up"), False),
    ("serpent", "slither", {"brief": "x", "rig": "template:serpent", "duration_s": 2.0, "loop": True,
                            "root": {"path": "line", "speed_h_s": 0.3}, "gait": {"pattern": "slither", "cycle_s": 1.0, "amplitude_deg": 40}}, True),
    ("serpent", "slither", {"brief": "x", "rig": "template:serpent", "duration_s": 2.0, "root": {"path": "line", "speed_h_s": 0.3}}, False),
    ("serpent", "slither", {"brief": "x", "rig": "template:serpent", "duration_s": 2.0, "loop": True,
                            "gait": {"pattern": "slither", "cycle_s": 1.0, "amplitude_deg": 40}}, False),   # a wave in place
    ("bird", "glide", _flight(root=GLIDE_ROOT, gait={"pattern": "glide", "cycle_s": 1.0}, poses=[{"t": 0, "pose": "wings_spread"}]), True),
    ("bird", "glide", _flight(root=GLIDE_ROOT, gait={"pattern": "flap", "cycle_s": 0.4, "amplitude_deg": 45}, poses=[{"t": 0, "pose": "wings_spread"}]), False),
    ("bird", "glide", _flight(root=GLIDE_ROOT), False),                                # wings folded
    ("bird", "glide", _flight(), False),                                                # standing on the ground
    ("bird", "dive", _flight(root={"path": "line", "speed_h_s": 3.0, "height_keys": [[0, 3.0], [2.0, 0.5]]},
                             poses=[{"t": 0, "pose": "wings_spread"}]), True),
    ("bird", "dive", _flight(), False),
    ("bird", "land", _flight(root={"path": "line", "speed_h_s": 1.0, "height_keys": [[0, 1.5], [1.5, 0.0], [2.0, 0.0]]},
                             gait={"pattern": "flap", "cycle_s": 0.4, "amplitude_deg": 45},
                             poses=[{"t": 0, "pose": "wings_spread"}, {"t": 1.6, "pose": "neutral"}]), True),
    ("bird", "land", _flight(root={"path": "line", "speed_h_s": 3.0, "height_keys": [[0, 3.0], [2.0, 0.5]]},
                             poses=[{"t": 0, "pose": "wings_spread"}]), False),       # a dive ends in the air
    ("bird", "land", _flight(), False),
]


@pytest.mark.parametrize(("family", "action", "program", "ok"), CREATURE_CASES,
                         ids=[f"{c[1]}-{n}-{'pass' if c[3] else 'fail'}" for n, c in enumerate(CREATURE_CASES)])
def test_each_creature_rule_separates_its_positive_clip_from_its_negatives(family, action, program, ok) -> None:
    spec = make_rig(family, seed=11)
    clip, _ = synthesize(parse(program)[0], spec)
    verdict = score(spec, family, action, clip)
    rule = "land-v2" if action == "land" else "creature-v2"
    assert verdict["rule"] == rule and verdict["pass"] is ok, (verdict["pass"], verdict["numbers"])


# --- the four humanoid rules (reviewer, night of 6 December): each must tell its positive clip from its negatives
def _human(**extra) -> dict:
    return {"brief": "x", "rig": "template:humanoid", "duration_s": 2.0, **extra}


def _hand(points: list[tuple[float, float]], hold_s: float = 0.2) -> list[dict]:
    return [{"effector": "hand_r", "t": t, "position_h": [x, -0.1, 0.55], "hold_s": hold_s, "ease_s": 0.1} for t, x in points]


def _keys(joint: str, pairs: list) -> dict:
    return {"joints": joint, "axis": "pitch", "curve": "keys", "keys": pairs}


TUCK_THIGH = [[0, 0], [0.5, 0], [0.7, -60], [1.4, -60], [1.6, 0], [2.0, 0]]
TUCK_KNEE = [[0, 0], [0.5, 0], [0.7, 100], [1.4, 100], [1.6, 0], [2.0, 0]]
STEPPING = {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.06}
WAVING = _hand([(0.2, -0.15), (0.5, -0.4), (0.8, -0.15), (1.1, -0.4), (1.4, -0.15), (1.7, -0.4)])
HUMANOID_CASES = [
    # (action, program, passes)
    ("jump", _human(plant_feet="none", root={"height_keys": [[0, 0], [0.5, 0], [0.9, 0.3], [1.3, 0], [2.0, 0]]}), True),
    ("jump", _human(plant_feet="none", root={"height_keys": [[0, 0], [0.9, 0.03], [2.0, 0]]}), False),   # barely leaves
    ("jump", _human(plant_feet="none", root={"height_keys": [[0, 0], [1.2, 0], [1.6, 0.3], [2.0, 0.3]]}), False),  # never lands
    ("jump", _human(plant_feet="none", root={"height_keys": [[0, 0], [0.9, 0], [1.0, 0.09], [1.1, 0], [2.0, 0]]}), False),  # too short
    ("jump", _human(plant_feet="none", layers=[_keys("thigh_?", TUCK_THIGH), _keys("calf_?", TUCK_KNEE)]), False),  # feet up, root still
    ("jump", E["humanoid"][0], False),                                                                   # a walk
    ("fall", E["humanoid"][2], True),
    ("fall", _human(poses=[{"t": 0, "pose": "neutral"}, {"t": 1.2, "pose": "crouch"}]), False),          # head stays up
    ("fall", _human(root={"height_keys": [[0, 0], [1.0, -0.4], [2.0, -0.4]]}), False),                   # a squat: head high
    ("fall", _human(poses=[{"t": 0, "pose": "lie_front"}, {"t": 2.0, "pose": "lie_front"}]), False),     # lying already
    ("fall", E["humanoid"][0], False),
    ("turn", _human(duration_s=3.0, root={"path": "circle", "speed_h_s": 0.0, "turn_deg": 180.0}, gait=STEPPING), True),
    ("turn", _human(duration_s=3.0, root={"path": "circle", "speed_h_s": 0.0, "turn_deg": 90.0}, gait=STEPPING), False),
    ("turn", _human(duration_s=3.0, plant_feet="none", root={"path": "circle", "speed_h_s": 0.0, "turn_deg": 180.0}),
     False),                                                                                            # no foot lifts
    ("turn", _human(duration_s=3.0, root={"path": "arc", "speed_h_s": 0.8, "turn_deg": 180.0}, gait=STEPPING), False),  # walks off
    ("turn", E["humanoid"][0], False),
    ("wave", _human(targets=WAVING), True),
    ("wave", _human(root={"path": "line", "speed_h_s": 0.8}, gait=STEPPING, targets=WAVING), False),     # waving while walking
    ("wave", _human(targets=_hand([(0.2, -0.25)], hold_s=1.6)), False),                                  # held, not swung
    ("wave", _human(), False),
    ("wave", E["humanoid"][0], False),
]


@pytest.mark.parametrize(("action", "program", "ok"), HUMANOID_CASES,
                         ids=[f"{c[0]}-{n}-{'pass' if c[2] else 'fail'}" for n, c in enumerate(HUMANOID_CASES)])
def test_each_humanoid_rule_separates_its_positive_clip_from_its_negatives(action, program, ok) -> None:
    spec = make_rig("humanoid", seed=11)
    clip, _ = synthesize(parse(program)[0], spec)
    verdict = score(spec, "humanoid", action, clip)
    assert verdict["rule"] == "humanoid-v1" and verdict["pass"] is ok, (verdict["pass"], verdict["numbers"])


def test_a_wave_has_to_keep_the_hand_up_for_half_a_second() -> None:
    spec = make_rig("humanoid", seed=11)
    clip, _ = synthesize(parse(_human(targets=WAVING))[0], spec)
    # The same wave at twice the speed, cut to 0.43 s: it swings twice, but the hand is up for less than half a second.
    brief = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations[::2][5:18],
                       root_translation=clip.root_translation[::2][5:18], name="brief wave")
    verdict = score(spec, "humanoid", "wave", brief)
    assert verdict["numbers"]["wave_swings"] >= 2 and verdict["numbers"]["hand_raised_s"] < 0.5, verdict["numbers"]
    assert verdict["pass"] is False


def test_the_humanoid_rules_are_only_for_humanoids_and_missing_hands_fail_cleanly() -> None:
    from forge_motion.exam_rules import humanoid_numbers, humanoid_rule

    spec = make_rig("quadruped", seed=11)
    clip, _ = synthesize(parse({"brief": "x", "rig": "template:quadruped", "duration_s": 1.0})[0], spec)
    assert humanoid_rule(spec, "quadruped", "turn", clip) is None
    # A rig with no hands measures None for them instead of crashing, and so fails the wave.
    numbers = humanoid_numbers(spec, clip)
    assert numbers["hand_raised_s"] is None and humanoid_rule(spec, "humanoid", "wave", clip)["pass"] is False


def test_a_dive_is_not_a_landing_and_the_rules_follow_the_families() -> None:
    spec = make_rig("bird", seed=11)
    dive_program = next(program for family, action, program, ok in CREATURE_CASES if action == "dive" and ok)
    dive = synthesize(parse(dive_program)[0], spec)[0]
    assert score(spec, "bird", "dive", dive)["pass"] is True and score(spec, "bird", "land", dive)["pass"] is False
    human = make_rig("humanoid", seed=11)
    walk = synthesize(parse(E["humanoid"][0])[0], human)[0]
    sit = score(human, "humanoid", "sit", walk)                              # a person has its own rule, not the creatures'
    assert sit["rule"] == "posture-v1" and sit["pass"] is False
    assert score(spec, "bird", "trot", dive)["rule"] != "creature-v2"        # trot is for four-legged families


def test_landing_rejects_buried_feet_even_if_the_descent_is_correct():
    from text2model_forge.learn.synth.rigs import body_scale

    spec = make_rig("bird", seed=11)
    program = next(program for family, action, program, ok in CREATURE_CASES if action == "land" and ok)
    land = synthesize(parse(program)[0], spec)[0]
    assert score(spec, "bird", "land", land)["pass"] is True
    offset = np.array([0., 0., .2 * body_scale(spec)])
    shifted_spec = spec.model_copy(update={"joints": [
        joint if joint.parent_id else joint.model_copy(update={"translation": tuple(np.array(joint.translation) + offset)})
        for joint in spec.joints]})
    same_world_motion = MotionClip(land.fps, land.joint_ids, land.rotations, land.root_translation - offset)
    assert score(shifted_spec, "bird", "land", same_world_motion)["pass"] is True
    for sinking in (slice(-1, None), slice(-10, -2)):
        root = land.root_translation.copy()
        root[sinking, 2] -= 0.2 * body_scale(spec)
        buried = MotionClip(land.fps, land.joint_ids, land.rotations, root)
        assert score(spec, "bird", "land", buried)["pass"] is False


def test_creature_rules_report_missing_joints_as_a_failure_not_a_crash() -> None:
    spec = make_rig("quadruped", seed=11, level="L1")        # no hind toes; feet still exist
    clip, _ = synthesize(parse(_gait("quadruped", "trot", 0.5, 0.45))[0], spec)
    assert score(spec, "quadruped", "trot", clip)["pass"] in (True, False)
    # A serpent has no feet: a rule that needs feet fails cleanly.
    serpent = make_rig("serpent", seed=11)
    flat, _ = synthesize(parse({"brief": "x", "rig": "template:serpent", "duration_s": 1.0})[0], serpent)
    from forge_motion.exam_rules import creature_rule

    assert creature_rule(serpent, "serpent", "dive", flat) is None           # not a serpent action


def test_the_exam_set_runner_counts_ruled_cells_and_lists_unruled_ones(tmp_path: Path) -> None:
    rigs, entries = tmp_path / "rigs", []
    rigs.mkdir()
    for rig_id, family in (("template-bird", "bird"), ("template-quadruped", "quadruped"), ("forge-l1-00", "humanoid")):
        path = rigs / f"{rig_id}.json"
        path.write_text(make_rig(family, seed=11).model_dump_json(), encoding="utf-8")
        entries.append({"id": rig_id, "family": family, "file": f"rigs/{rig_id}.json",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    exam = {"version": "exam-test", "seeds": [1, 2, 3], "rigs": entries,
            "prompts": {"bird": {"fly_flap": "A bird flies."}, "quadruped": {"trot": "A dog trots."},
                        "humanoid": {"dance": "A person dances."}}}
    (tmp_path / "exam_set.json").write_text(json.dumps(exam), encoding="utf-8")
    clips = tmp_path / "clips"
    for rig_id, family, action, example in (("template-bird", "bird", "fly_flap", E["bird"][0]),
                                            ("template-quadruped", "quadruped", "trot", _gait("quadruped", "trot", 0.5, 0.45)),
                                            ("forge-l1-00", "humanoid", "dance", E["humanoid"][0])):
        (clips / rig_id).mkdir(parents=True)
        for seed in (1, 2, 3):
            wrong = {"fly_flap": E["bird"][1], "trot": _gait("quadruped", "walk", 0.8, 0.7), "dance": E["humanoid"][0]}[action]
            _, clip = _clip(family, example if seed != 3 else wrong)           # seed 3 is the wrong motion
            clip.save(clips / rig_id / f"{rig_id}_{action}_{seed}.npz")
    result = run_exam_set(tmp_path, clips)
    assert result["counts"]["template-bird"]["fly_flap"] == {"rule": "d2.1", "pass": 2, "scored": 3, "unruled": 0}
    assert result["counts"]["template-quadruped"]["trot"] == {"rule": "creature-v2", "pass": 2, "scored": 3, "unruled": 0}
    assert result["ruled_cells_passing"] == {"template-bird/fly_flap": True, "template-quadruped/trot": True}
    assert result["unruled_actions"] == ["dance"] and result["counts"]["forge-l1-00"]["dance"]["unruled"] == 3
    assert (clips / "exam_rules.html").exists() and MotionClip.load(clips / "template-bird" / "template-bird_fly_flap_1.npz")


def test_release_exam_keeps_frozen_rigs_and_scores_holdout_cohorts_separately(tmp_path):
    spec, flap = _clip("bird", E["bird"][0])
    _, walk = _clip("bird", E["bird"][1])
    rig = tmp_path / "bird.json"
    rig.write_text(spec.model_dump_json(), encoding="utf-8")
    exam = {"rigs": [{"id": "bird", "family": "bird", "file": rig.name,
                      "sha256": hashlib.sha256(rig.read_bytes()).hexdigest()}],
            "prompts": {"bird": {"fly_flap": "A bird flies."}}}
    (tmp_path / "exam_set.json").write_text(json.dumps(exam), encoding="utf-8")
    np.savez(tmp_path / "native.npz", spec_json=spec.model_dump_json())

    base = {"rig": "native", "skeleton": "native", "action": "fly_flap", "family": "bird",
            "caption": "A bird flies.", "row_id": "row", "performance_id": "donor"}
    rows = [{**base, "split": "train"},
            {**base, "split": "test", "holdout": "rig"},
            {**base, "split": "test", "holdout": "performance", "action": "gesture", "caption": "A bird gestures."}]
    index = {"release_cache": {}, "clips": rows, "skeletons": {"native": {"file": "native.npz"}}}
    cases = release_cases(tmp_path, index, tmp_path)
    result = evaluate(cases, lambda case, seed: flap if case["cohort"] == "frozen D5" and seed != 3 else walk,
                      tmp_path / "report", seeds=(1, 2, 3), gifs=False)
    assert result["counts"] == {"frozen D5": {"pass": 1}, "rig": {"fail": 1}, "performance": {"visual review": 1}}
    assert [case["caption_seen_in_train"] for case in result["cases"]] == [True, False, True]
    report = tmp_path / "report" / "release-exam.html"
    write_page(report, result)
    assert "visual review" in report.read_text(encoding="utf-8")
    assert (report.parent / result["cases"][0]["rig_file"]).is_file()


def test_release_exam_previews_are_drawn_for_every_case(tmp_path):
    # M4 queue, 10 December: the final exam's GIFs are drawn by a process pool (one at a time they idled the GPU for
    # about 8 minutes between runs). Every case still gets its preview, named in its first sample.
    spec, flap = _clip("bird", E["bird"][0])
    cases = [{"cohort": "frozen D5", "rig": "bird", "family": "bird", "action": "fly_flap", "prompt": f"A bird flies {n}.",
              "spec": spec} for n in range(3)]
    result = evaluate(cases, lambda case, seed: flap, tmp_path / "report", seeds=(1,), gifs=True)
    previews = [case["samples"][0]["preview"] for case in result["cases"]]
    assert len(previews) == 3 and all((tmp_path / "report" / name).stat().st_size > 0 for name in previews)


# --------------------------------------------------------------------------- creature turn and hit (reviewer, 8 December)


def _quiet(spec, frames: int = 120) -> MotionClip:
    from text2model_forge.articulation.motion import quat_normalize

    rotations = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, len(spec.joints), 1))
    return MotionClip(fps=30.0, joint_ids=[j.joint_id for j in spec.joints], rotations=quat_normalize(rotations),
                      root_translation=np.zeros((frames, 3)))


def test_a_creature_turn_needs_sixty_degrees_and_may_walk_a_tight_arc_but_not_wander_off() -> None:
    from forge_motion.exam_rules import turn_rule
    from text2model_forge.learn.synth import creature_edits as E

    spec = make_rig("dragon", seed=1)
    turned, _ = E.turn(spec, _quiet(spec), "dragon", np.random.default_rng(0), turn_deg=90.0)
    assert turn_rule(spec, "dragon", "turn", turned)["pass"]
    assert not turn_rule(spec, "dragon", "turn", _quiet(spec))["pass"]                       # no turn
    small, _ = E.turn(spec, _quiet(spec), "dragon", np.random.default_rng(0), turn_deg=40.0)
    assert not turn_rule(spec, "dragon", "turn", small)["pass"]                              # under 60 degrees
    far = _quiet(spec)
    far.root_translation[:, 1] = -np.linspace(0, 3.0 * body_scale(spec), far.frames)
    far, _ = E.turn(spec, far, "dragon", np.random.default_rng(0), turn_deg=90.0)
    assert not turn_rule(spec, "dragon", "turn", far)["pass"]                                # walked 3 h: a curve, not a turn
    assert turn_rule(spec, "humanoid", "turn", turned) is None                               # people keep humanoid-v1


def test_a_hit_is_one_sharp_jolt_that_settles() -> None:
    from forge_motion.exam_rules import hit_rule
    from text2model_forge.learn.synth import creature_edits as E

    spec = make_rig("bird", seed=2)
    hit, _ = E.flinch(spec, _quiet(spec), "bird", np.random.default_rng(0))
    assert hit_rule(spec, "bird", "hit_react", hit)["pass"]
    assert not hit_rule(spec, "bird", "hit_react", _quiet(spec))["pass"]                     # nothing happens
    head = next(n for n, j in enumerate(spec.joints) if j.semantic == "head")
    from text2model_forge.articulation.motion import axis_angle_to_quat

    def head_turned(degrees: np.ndarray) -> MotionClip:
        clip = _quiet(spec)
        clip.rotations[:, head] = axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (clip.frames, 1)), np.radians(degrees))
        return clip

    t = np.arange(120) / 30.0
    assert not hit_rule(spec, "bird", "hit_react", head_turned(30 * np.sin(2 * np.pi * t)))["pass"]   # a sway: no spike
    tiny = np.zeros(120)
    tiny[60] = 0.5
    assert not hit_rule(spec, "bird", "hit_react", head_turned(tiny))["pass"]                # a spike too small to see
    stays = np.where(t > 2.0, 40.0, 0.0)
    assert not hit_rule(spec, "bird", "hit_react", head_turned(stays))["pass"]               # snaps away and stays: no settle
    assert hit_rule(spec, "bird", "bite", hit) is None


def _swinging(spec, *, walk_h_s=0.0, arm_deg=0.0, frames=60):
    """The rest pose carried forward at ``walk_h_s`` body heights a second, the right arm swung by ``arm_deg`` in 0.2 s."""
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply
    from text2model_forge.learn.synth.rigs import body_scale

    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    column = next(i for i, j in enumerate(spec.joints) if j.semantic == "upper_arm_r")
    angle = np.radians(arm_deg) * np.clip((np.arange(frames) - 20) / 6, 0, 1)
    rotations[:, column] = quat_multiply(axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), angle), rotations[:, column])
    path = np.zeros((frames, 3))
    path[:, 1] = -walk_h_s * body_scale(spec) * np.arange(frames) / 30.0
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=path)


def test_a_body_that_only_travels_is_not_a_weapon_swing():
    from forge_motion.exam_rules import score
    from text2model_forge.learn.synth.rigs import make_rig

    spec = make_rig("humanoid", "L2", seed=1)
    verdict = score(spec, "humanoid", "attack_strike", _swinging(spec, walk_h_s=2.0))
    assert verdict["rule"] == "strike-v1" and verdict["pass"] is False
    assert score(spec, "humanoid", "attack_strike", _swinging(spec, arm_deg=150.0))["pass"] is True


def test_a_fast_hand_that_waves_is_not_a_weapon_swing(monkeypatch):
    from forge_motion import exam_rules
    from text2model_forge.learn.synth.rigs import make_rig

    spec = make_rig("humanoid", "L2", seed=1)
    clip = _swinging(spec, arm_deg=150.0)
    real = exam_rules.humanoid_rule
    monkeypatch.setattr(exam_rules, "humanoid_rule", lambda s, f, a, c: {**real(s, f, a, c), "pass": True} if a == "wave" else real(s, f, a, c))
    verdict = exam_rules.score(spec, "humanoid", "attack_strike", clip)
    assert verdict["pass"] is False and verdict["numbers"]["waving_too"] is True


def _animal(spec, *, travel_h=0.0, neck_deg=0.0, sink_h=0.0, bob_h=0.0, frames=60):
    """The rest pose moved ``travel_h`` body heights forward and ``sink_h`` down over the clip, bobbing ``bob_h`` up and down
    three times a second, the neck bent ``neck_deg`` in 0.2 s."""
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply
    from text2model_forge.learn.synth.rigs import body_scale

    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    column = next(i for i, j in enumerate(spec.joints) if j.semantic == "neck_01")
    angle = np.radians(neck_deg) * np.clip((np.arange(frames) - 20) / 6, 0, 1)
    rotations[:, column] = quat_multiply(axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), angle), rotations[:, column])
    t = np.linspace(0, 1, frames)[:, None]
    bob = bob_h * np.sin(2 * np.pi * 3.0 * np.arange(frames) / 30.0)[:, None]
    path = np.hstack([np.zeros((frames, 1)), -travel_h * t, -sink_h * t + bob]) * body_scale(spec)
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=path)


@pytest.mark.parametrize(("changes", "passes"), [({"neck_deg": 150.0}, True), ({"travel_h": 3.0}, False),
                                                 ({"neck_deg": 150.0, "travel_h": 3.0}, False), ({"neck_deg": 150.0, "sink_h": 0.4}, False),
                                                 ({"bob_h": 0.12}, False)])
def test_a_bite_is_a_fast_head_on_a_body_that_stays_up_and_in_place(changes, passes):
    from forge_motion.exam_rules import score
    from text2model_forge.learn.synth.rigs import make_rig

    spec = make_rig("quadruped", "L2", seed=1)
    verdict = score(spec, "quadruped", "bite", _animal(spec, **changes))
    assert verdict["rule"] == "bite-v1" and verdict["pass"] is passes, verdict["numbers"]


def test_a_short_legged_person_runs_at_the_speed_of_its_legs(monkeypatch):
    """An orc whose legs are a third of its height was refused every run that passed on the body it was made on."""
    from forge_motion import exam_rules
    from forge_motion.manifest import leg_height

    person = make_rig("humanoid", seed=4)
    small = {"thigh": 1.0, "calf": 0.45, "foot": 0.45}                                     # the bones of the leg, to under half their length
    joints = [j.model_copy(update={"translation": tuple(small[j.semantic[:-2]] * x for x in j.translation)}) if (j.semantic or "")[:-2] in small else j for j in person.joints]
    orc = person.model_copy(update={"joints": joints})
    assert leg_height(person) > 0.5 > 0.45 > leg_height(orc)
    speed = {"at": 1.45}
    monkeypatch.setattr(exam_rules.profile_d21, "measure", lambda *_: {"speed_h_s": speed["at"], "flight_phase": True, "in_place": False, "d_f_h": 5.0})
    monkeypatch.setattr(exam_rules, "step_numbers", lambda *_: {"lifts": 12, "fewest_lifts": 6, "stride_h": 0.3})
    runs = lambda spec: score(spec, "humanoid", "run", MotionClip.rest(spec, 60))["pass"]      # noqa: E731
    assert runs(orc) and not runs(person)
    speed["at"] = 0.7                                                                       # and a walk stays a walk
    assert not runs(orc)
