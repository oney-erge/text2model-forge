"""Two things at once (``forge_motion.splice`` and the director's second action): the arm of one clip on the body of another."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from forge_motion import splice as S  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _clip(spec, frames=60, *, ahead=0.0, arm=None, leg=False):
    """The rest pose carried ``ahead`` metres, the right upper arm lifting over the frames ``arm`` (from, to), a thigh swinging if ``leg``."""
    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    column = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
    if arm:
        lift = 1.5 * np.clip((np.arange(frames) - arm[0]) / (arm[1] - arm[0]), 0, 1)
        rotations[:, column["upper_arm_r"]] = quat_multiply(axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), lift), rotations[:, column["upper_arm_r"]])
    if leg:
        swing = 0.6 * np.sin(np.linspace(0, 4 * np.pi, frames))
        rotations[:, column["thigh_l"]] = quat_multiply(axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), swing), rotations[:, column["thigh_l"]])
    path = np.zeros((frames, 3))
    path[:, 1] = -ahead * np.linspace(0, 1, frames)
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=path)


def test_the_acting_arm_goes_onto_the_other_clips_body_and_nothing_else_changes():
    spec = make_rig("humanoid", "L2", seed=1)
    walk, wave = _clip(spec, 120, ahead=2.0, leg=True), _clip(spec, 40, arm=(-10, 20))               # the wave starts and ends with its arm up
    chains = S.arm_chains(spec)
    assert set(chains) == {"l", "r"} and S.acting_arms(spec, wave) == ["r"] and S.acting_arms(spec, walk) == ["l", "r"]   # no hand travels: both
    got = S.spliced(spec, walk, wave)
    others = [n for n in range(len(spec.joints)) if n not in chains["r"]]
    assert np.array_equal(got.rotations[:, others], walk.rotations[:, others]) and np.array_equal(got.root_translation, walk.root_translation)
    start = round(S.LEAD_S * walk.fps)
    arm = chains["r"]
    assert not np.allclose(wave.rotations[0, arm], walk.rotations[start, arm])
    assert np.array_equal(got.rotations[:start + 1, arm], walk.rotations[:start + 1, arm])              # it starts as the base, with no jump
    assert np.allclose(got.rotations[start + 39, arm], walk.rotations[start + 39, arm])                   # and ends as the base: faded out, not cut
    assert np.allclose(got.rotations[start + 25, arm], wave.rotations[25, arm], atol=1e-6)                # and is the wave inside
    assert np.array_equal(got.rotations[start + 40:, arm], walk.rotations[start + 40:, arm])            # and the base again after it
    assert S.hand_travel(spec, got)["r"] > 0.3 > S.hand_travel(spec, got)["l"]
    short = S.spliced(spec, _clip(spec, 30, ahead=0.5), wave)                                             # a base shorter than the arm cuts the arm
    assert short.frames == 30 and S.hand_travel(spec, short)["r"] > 0.1


def test_an_arm_action_is_judged_on_a_still_body_that_carries_only_the_arms():
    spec = make_rig("humanoid", "L2", seed=1)
    moving = _clip(spec, 40, ahead=1.0, arm=(5, 20), leg=True)
    alone = S.arms_alone(spec, moving)
    arm = S.arm_chains(spec)["r"]
    rest = MotionClip.rest(spec, frames=40)
    others = [n for n in range(len(spec.joints)) if n not in arm]
    assert np.array_equal(alone.rotations[:, arm], moving.rotations[:, arm]) and np.array_equal(alone.rotations[:, others], rest.rotations[:, others])
    assert not alone.root_translation.any() and alone.frames == 40
    assert S.arm_chains(make_rig("serpent", "L2", seed=1)) == {}                                           # a snake has none


def test_the_reader_gives_a_step_its_second_action_and_the_legs_carry_it():
    def reader(answer):
        return lambda system, user, schema: {"holding": [], "steps": answer}

    seen = {}

    def ask(system, user, schema):
        seen.update(system=system, also=schema["properties"]["steps"]["items"]["properties"]["meanwhile"]["enum"])
        return {"holding": [], "steps": [{"action": "wave", "times": 1, "meanwhile": "walk_forward"}]}

    steps = D.read_request("wave while walking", "humanoid", ask=ask)
    assert [(s.action, s.meanwhile) for s in steps] == [("walk_forward", "wave")]                       # however it was read, the walk carries the wave
    assert "meanwhile" in seen["system"] and "" in seen["also"] and "wave" in seen["also"]
    turn_kick = D.read_request("kick while turning", "humanoid", ask=reader([{"action": "turn", "times": 1, "meanwhile": "kick"}]))
    assert [(s.action, s.meanwhile) for s in turn_kick] == [("turn", ""), ("kick", "")]                  # two things the legs do follow each other
    plain = D.read_request("walk", "humanoid", ask=reader([{"action": "walk_forward", "times": 1, "meanwhile": "walk_forward"}]))
    assert [(s.action, s.meanwhile) for s in plain] == [("walk_forward", "")]                             # the same action twice is one action
    twice = D.read_request("wave while walking, then walk", "humanoid", ask=reader([{"action": "walk_forward", "times": 1, "meanwhile": "wave"},
                                                                                     {"action": "walk_forward", "times": 1}]))
    assert [(s.action, s.meanwhile, s.times) for s in twice] == [("walk_forward", "wave", 1), ("walk_forward", "", 1)]   # not merged into one


def test_the_director_splices_the_arm_and_reports_a_second_action_it_cannot_make(monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    wave = _clip(spec, 90, arm=(10, 80))

    def offered(spec_, step, **_):
        legged = any(j.semantic == "thigh_l" for j in spec_.joints)
        clip = wave if step.action in ("wave", "attack_strike") else _clip(spec_, round(D.LOOP_S.get(step.action, 2.0) * step.times * 30), ahead=step.times, leg=legged)
        return [D.Candidate(clip, {"source": "library"})]

    monkeypatch.setattr(D, "candidates", offered)
    monkeypatch.setattr(D, "active_part", lambda spec_, clip, **_: clip)
    monkeypatch.setattr(D, "score", lambda spec_, family, action, clip: {"rule": "x", "pass": action != "attack_strike"})
    got = D.direct(spec, [D.Step("walk_forward", meanwhile="wave")], references={})
    step = got["steps"][0]
    assert step["meanwhile"] == "wave" and step["meanwhile_made"] is True and step["times"] == 1 and got["complete"] is True
    assert got["clip"].frames >= 90 + round(2 * D.LEAD_S * 30)                                            # the walk runs as long as the wave needs
    assert S.hand_travel(spec, got["clip"])["r"] > 0.3 and abs(got["clip"].root_translation[-1, 1]) > 1.0   # the arm of the wave on the walk's path
    plain = D.direct(spec, [D.Step("walk_forward")], references={})
    assert "meanwhile" not in plain["steps"][0] and S.hand_travel(spec, plain["clip"])["r"] < 0.05
    cannot = D.direct(spec, [D.Step("walk_forward", meanwhile="attack_strike")], references={})           # its arms alone do not show it
    assert cannot["steps"][0]["meanwhile_made"] is False and cannot["complete"] is False and cannot["clip"] is not None
    assert "arms alone" in cannot["steps"][0]["meanwhile_why"] and S.hand_travel(spec, cannot["clip"])["r"] < 0.05
    snake = D.direct(make_rig("serpent", "L2", seed=1), [D.Step("slither", meanwhile="bite")], references={})
    assert snake["steps"][0]["meanwhile_made"] is False and "no arms" in snake["steps"][0]["meanwhile_why"]
