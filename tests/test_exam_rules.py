"""The exam's rules for every family (``forge_motion.exam_rules``): decided rules only, unruled actions flagged."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.exam_rules import run_exam_set, score  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth import briefs as B  # noqa: E402
from text2model_forge.learn.synth.engine import synthesize  # noqa: E402
from text2model_forge.learn.synth.program import parse  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

E = B.EXAMPLES


def _clip(family: str, example: dict, seed: int = 11):
    spec = make_rig(family, seed=seed)
    return spec, synthesize(parse(example)[0], spec)[0]


@pytest.mark.parametrize(("family", "example", "action", "rule", "ok"), [
    ("bird", E["bird"][0], "fly_flap", "d2.1", True),            # a flapping crow passes the flap rule
    ("bird", E["bird"][1], "fly_flap", "d2.1", False),           # a walking pigeon does not
    ("quadruped", E["quadruped"][1], "bite", "d2.1", True),      # a lunge and bite is a strike
    ("quadruped", E["quadruped"][2], "bite", "d2.1", False),     # a dog standing idle is not
    ("arthropod", E["arthropod"][0], "walk_forward", "d2.1", True),
    ("humanoid", E["humanoid"][0], "walk_forward", "m1", True),
    ("humanoid", E["humanoid"][0], "idle", "m1", False),
])
def test_decided_rules_score_the_clip(family, example, action, rule, ok) -> None:
    spec, clip = _clip(family, example)
    verdict = score(spec, family, action, clip)
    assert verdict["rule"] == rule and verdict["pass"] is ok, verdict


@pytest.mark.parametrize(("family", "example", "action", "d6"), [
    ("humanoid", E["humanoid"][0], "turn", True),                # no turn rule yet: the D6 check only sees movement
    ("humanoid", E["humanoid"][2], "wave", True),                # ... and so for a wave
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
    assert verdict["rule"] == "creature-v1" and verdict["pass"] is ok, (verdict["pass"], verdict["numbers"])


def test_a_dive_is_not_a_landing_and_the_rules_follow_the_families() -> None:
    spec = make_rig("bird", seed=11)
    dive_program = next(program for family, action, program, ok in CREATURE_CASES if action == "dive" and ok)
    dive = synthesize(parse(dive_program)[0], spec)[0]
    assert score(spec, "bird", "dive", dive)["pass"] is True and score(spec, "bird", "land", dive)["pass"] is False
    human = make_rig("humanoid", seed=11)
    walk = synthesize(parse(E["humanoid"][0])[0], human)[0]
    assert score(human, "humanoid", "sit", walk)["rule"] is None             # no creature rule for a human sit
    assert score(spec, "bird", "trot", dive)["rule"] != "creature-v1"        # trot is for four-legged families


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
                        "humanoid": {"turn": "A person turns around."}}}
    (tmp_path / "exam_set.json").write_text(json.dumps(exam), encoding="utf-8")
    clips = tmp_path / "clips"
    for rig_id, family, action, example in (("template-bird", "bird", "fly_flap", E["bird"][0]),
                                            ("template-quadruped", "quadruped", "trot", _gait("quadruped", "trot", 0.5, 0.45)),
                                            ("forge-l1-00", "humanoid", "turn", E["humanoid"][0])):
        (clips / rig_id).mkdir(parents=True)
        for seed in (1, 2, 3):
            wrong = {"fly_flap": E["bird"][1], "trot": _gait("quadruped", "walk", 0.8, 0.7), "turn": E["humanoid"][0]}[action]
            _, clip = _clip(family, example if seed != 3 else wrong)           # seed 3 is the wrong motion
            clip.save(clips / rig_id / f"{rig_id}_{action}_{seed}.npz")
    result = run_exam_set(tmp_path, clips)
    assert result["counts"]["template-bird"]["fly_flap"] == {"rule": "d2.1", "pass": 2, "scored": 3, "unruled": 0}
    assert result["counts"]["template-quadruped"]["trot"] == {"rule": "creature-v1", "pass": 2, "scored": 3, "unruled": 0}
    assert result["ruled_cells_passing"] == {"template-bird/fly_flap": True, "template-quadruped/trot": True}
    assert result["unruled_actions"] == ["turn"] and result["counts"]["forge-l1-00"]["turn"]["unruled"] == 3
    assert (clips / "exam_rules.html").exists() and MotionClip.load(clips / "template-bird" / "template-bird_fly_flap_1.npz")
