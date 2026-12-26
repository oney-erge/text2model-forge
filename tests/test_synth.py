"""D6 synthetic motion (``learn.synth``, data-curation-plan 11A): rigs, programs, engine, judges, loop."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import clip_world, joint_positions
from text2model_forge.learn.curation.board import write_board
from text2model_forge.learn.synth import briefs as B
from text2model_forge.learn.synth.engine import mirror, resample, synthesize
from text2model_forge.learn.synth.judge import judge
from text2model_forge.learn.synth.llm import (Unavailable, call, extract_json, generator_messages, judge_messages,
                                              parse_verdict)
from text2model_forge.learn.synth.loop import load_clip, run_briefs
from text2model_forge.learn.synth.poses import POSES
from text2model_forge.learn.synth.program import SynthProgram, PoseKey, parse, validate
from text2model_forge.learn.synth.render import contact_sheet
from text2model_forge.learn.synth.rigs import SUBJECT_BODY, SYNTH_FAMILIES, body_scale, legs, make_rig

WALK = {"brief": "a person walks forward", "rig": "template:humanoid", "duration_s": 2.0, "loop": True,
        "root": {"path": "line", "speed_h_s": 0.8}, "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.06}}


@pytest.mark.parametrize("family", SYNTH_FAMILIES)
def test_every_family_has_a_grounded_rig(family: str) -> None:
    spec = make_rig(family, seed=4)
    rest = joint_positions(clip_world(spec, synthesize(SynthProgram(brief="x", rig="x", duration_s=0.5), spec)[0]))
    assert rest[..., 2].min() >= -1e-6
    assert body_scale(spec) > 0
    assert len(legs(spec)) == {"humanoid": 2, "bird": 2, "quadruped": 4, "dragon": 4, "serpent": 0, "arthropod": 8,
                               "marine": 0, "kaiju": 2, "floating": 0}[family]


@pytest.mark.parametrize("pose", ("pounce_ready", "lie"))
def test_a_dragons_hind_foot_stays_near_the_ground_in_a_crouch_and_a_lie(pose: str) -> None:
    # The dragon rig has no toes, so its hind foot is the hock itself. It inherited the quadruped's deeper stifle
    # bends and hung 0.138 h and 0.125 h above the ground (standing: 0.064 h); the review of 6 Dec re-authored both.
    spec = make_rig("dragon", seed=11)
    ids = [j.joint_id for j in spec.joints]

    def hind_foot_h(name: str) -> float:
        program = SynthProgram(brief=name, rig="x", duration_s=1.2, poses=[PoseKey(t=0, pose="neutral"), PoseKey(t=0.8, pose=name)])
        clip, report = synthesize(program, spec)
        assert report.max_clamp_deg == 0
        p = joint_positions(clip_world(spec, clip))[-1] / body_scale(spec)
        return float(p[ids.index("back_foot_r"), 2] - p[:, 2].min())

    assert hind_foot_h(pose) <= hind_foot_h("neutral") + 0.02


def test_programs_are_checked_in_plain_words() -> None:
    assert parse("{not json")[1][0].startswith("not valid JSON")
    program, problems = parse({**WALK, "gait": {"pattern": "gallop"}, "layers": [{"joints": "wing_*", "amp_deg": 5}]})
    assert program is not None and not problems
    issues = validate(program, make_rig("humanoid"))
    assert any("gallop" in i for i in issues) and any("wing_*" in i for i in issues)


def test_a_walk_travels_with_planted_feet_and_passes_the_code_judge() -> None:
    spec = make_rig("humanoid", seed=2)
    clip, report = synthesize(parse(WALK)[0], spec)
    verdict = judge(spec, clip, action="walk", report=report)
    assert verdict.passed, verdict.issues
    assert verdict.numbers["travel_h"] > 1.0 and verdict.numbers["planted_slide_h_s"] < 0.1


def test_a_placement_bone_under_the_pelvis_is_not_a_body_through_the_floor() -> None:
    """The Quaternius mannequin's ``root``: grounding a captured clip lowers it under the floor with the feet on it."""
    from text2model_forge.articulation.motion import MotionClip

    spec = make_rig("humanoid", seed=2)
    sunk = 0.06 * body_scale(spec)
    top = next(j for j in spec.joints if j.parent_id is None)
    marker = top.model_copy(update={"joint_id": "root", "parent_id": None, "kind": "fixed", "translation": (0.0, 0.0, 0.0),
                                    "rotation_xyzw": (0.0, 0.0, 0.0, 1.0), "semantic": None, "group": None})
    lifted = top.model_copy(update={"parent_id": "root", "translation": tuple(np.add(top.translation, (0.0, 0.0, sunk)))})
    marked = spec.model_copy(update={"joints": [marker] + [lifted if j is top else j for j in spec.joints]})
    rest = MotionClip.rest(marked)

    def held(drop: float) -> MotionClip:
        return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations, 30, axis=0),
                          root_translation=np.tile([0.0, 0.0, -drop], (30, 1)))

    z = clip_world(marked, held(sunk))[:, :, 2, 3]
    assert z[:, 0].max() < -0.05 * body_scale(spec) and z[:, 1:].min() > -0.01 * body_scale(spec)
    assert judge(marked, held(sunk), action="idle").checks["no_penetration"]           # the marker under, the feet on the floor
    assert not judge(marked, held(3 * sunk), action="idle").checks["no_penetration"]   # the body under the floor still fails


def test_a_gliding_body_is_caught() -> None:
    spec = make_rig("humanoid")
    clip, report = synthesize(parse({"brief": "glide", "rig": "x", "root": {"path": "line", "speed_h_s": 0.4}})[0], spec)
    verdict = judge(spec, clip, action="walk", report=report)
    assert not verdict.passed and any("glide" in issue for issue in verdict.issues)


def test_an_in_place_strike_that_glides_away_is_caught() -> None:
    # The pilot (5 Dec) accepted this program: a strike that slid 1.2 h forward on straight legs.
    pilot = {"brief": "a warrior swings a weapon down in a strike", "rig": "template:humanoid", "duration_s": 2.0,
             "root": {"path": "line", "speed_h_s": 0.6},
             "poses": [{"t": 0.0, "pose": "wind_up_overhead"}, {"t": 0.5, "pose": "strike_down"},
                       {"t": 1.2, "pose": "guard"}, {"t": 2.0, "pose": "guard"}]}
    spec = make_rig("humanoid")
    clip, report = synthesize(parse(pilot)[0], spec)
    verdict = judge(spec, clip, action="attack_strike", in_place=True, report=report)
    assert not verdict.checks["stays_in_place"] and any("stays where it is" in i for i in verdict.issues)
    clip, report = synthesize(parse({**pilot, "root": {"path": "still"}})[0], spec)
    verdict = judge(spec, clip, action="attack_strike", in_place=True, report=report)
    assert verdict.passed, verdict.issues


def test_repair_hints_name_the_fix() -> None:
    spec = make_rig("humanoid")
    program = parse({**WALK, "layers": [{"joints": "spine_01, spine_02", "amp_deg": 5}]})[0]
    assert any('["spine_01", "spine_02"]' in i for i in validate(program, spec))
    program = parse({**WALK, "layers": [{"joints": "upper_arm_l", "curve": "sine", "amp_deg": 90, "period_s": 0.2}]})[0]
    clip, report = synthesize(program, spec)
    verdict = judge(spec, clip, action="walk", report=report)
    assert not verdict.checks["no_glitch"] and any("upper_arm_l turns" in i for i in verdict.issues), verdict.issues


@pytest.mark.parametrize("family", SYNTH_FAMILIES)
def test_the_pose_library_stays_inside_joint_limits(family: str) -> None:
    spec = make_rig(family)
    for name in POSES[family]:
        program = SynthProgram(brief=name, rig="x", duration_s=1.2, poses=[PoseKey(t=0, pose="neutral"), PoseKey(t=0.8, pose=name)])
        report = synthesize(program, spec)[1]
        # A brief clamp of a few degrees mid-transition is harmless; a pose that fights its limits is not.
        assert report.max_clamp_deg <= 10.0 and sum(report.clamps.values()) <= 0.05 * 36 * len(spec.joints), (family, name)


@pytest.mark.parametrize(("family", "n"), [(f, n) for f, examples in B.EXAMPLES.items() for n in range(len(examples))])
def test_the_worked_examples_pass_the_code_judge(family: str, n: int) -> None:
    # The generator copies these; they must be clean on varied bodies.
    program = parse(B.EXAMPLES[family][n])[0]
    action = next((a for a, phrase in B.ACTION_TEXT.items() if phrase.split(",")[0] in program.brief), "other")
    action = "die" if "collapses" in program.brief else action
    for seed in (5, 23):
        spec = make_rig(family, seed=seed)
        clip, report = synthesize(program, spec)
        verdict = judge(spec, clip, action=action, in_place=action in B.IN_PLACE, report=report)
        assert verdict.passed, (program.brief, seed, verdict.issues)


def test_edit_mode_retimes_mirrors_and_chains_real_clips() -> None:
    spec = make_rig("humanoid")
    walk, _ = synthesize(parse(WALK)[0], spec)
    bank = {"walk": (spec, walk)}
    program = parse({"brief": "a mirrored slow walk, then walk again", "rig": "x", "base": "walk",
                     "edits": [{"op": "retime", "factor": 1.5}, {"op": "mirror"}, {"op": "chain", "clip": "walk", "transition_s": 0.3}]})[0]
    clip, report = synthesize(program, spec, resolve=bank.__getitem__)
    assert clip.frames == round(walk.frames * 1.5) + walk.frames - round(0.3 * 30)
    assert "edit mode" in report.notes[-1]
    twice = mirror(mirror(walk, spec), spec)
    assert np.allclose(twice.rotations, walk.rotations) and resample(walk, 31).frames == 31


def test_contact_sheet_renders(tmp_path: Path) -> None:
    spec = make_rig("quadruped")
    clip, _ = synthesize(parse(B.EXAMPLES["quadruped"][0])[0], spec)
    for layout in ("a", "b"):
        assert contact_sheet(spec, clip, tmp_path / f"{layout}.png", title="t", layout=layout).stat().st_size > 5000


def test_model_replies_are_read_robustly() -> None:
    assert json.loads(extract_json('<think>{"no": 1}</think>Sure:\n```json\n{"a": {"b": "}"}}\n```')) == {"a": {"b": "}"}}
    assert parse_verdict("the clip is fine")["verdict"] == "fail"
    verdict = parse_verdict('{"verdict": "PASS", "score": 9, "issues": [{"part": "tail", "frames": "1-3"}]}')
    assert verdict["verdict"] == "pass" and verdict["score"] == 5 and verdict["issues"][0]["part"] == "tail"
    # Forced choice: code decides; the judge must pick the brief's letter, see nothing broken and score at least 3.
    assert parse_verdict('{"choice": "b", "broken": false, "score": 3}', answer="B")["verdict"] == "pass"
    assert parse_verdict('{"choice": "C", "broken": false, "score": 5}', answer="B")["verdict"] == "fail"
    assert parse_verdict('{"choice": "B", "broken": "true", "score": 5}', answer="B")["verdict"] == "fail"
    assert parse_verdict('{"choice": "B", "broken": false, "score": 2}', answer="B")["verdict"] == "fail"
    assert parse_verdict('{"choice": "Option B)", "broken": false, "score": 4}', answer="B")["verdict"] == "pass"
    for reply in ("no idea", "[1, 2]", '"B"'):
        unreadable = parse_verdict(reply, answer="B")
        assert unreadable["verdict"] == "fail" and unreadable["choice"] == "" and not unreadable["matches_brief"]


def test_judge_options_hide_the_brief_among_distinct_actions() -> None:
    for family, action in [("quadruped", "trot"), ("humanoid", "attack_strike"), ("serpent", "slither"), ("bird", "fly_flap")]:
        brief = B.make_brief(family, action, 3)
        options, answer = B.choices(brief, salt="1a")
        truth = options["ABCDEFG".index(answer)]
        assert truth.endswith(B.ACTION_TEXT[action]) and options[-1] == B.NONE_OF_THESE and len(options) >= 4
        assert len(set(options)) == len(options) and (options, answer) == B.choices(brief, salt="1a")
        others = [a for a, phrase in B.ACTION_TEXT.items() for o in options if o != truth and o.endswith(phrase)]
        assert not any(B._confusable(action, other) for other in others), (action, others)


def test_briefs_are_seeded() -> None:
    a = B.sample_briefs(B.PILOT_CELLS, 3, seed=1)
    assert a == B.sample_briefs(B.PILOT_CELLS, 3, seed=1) and len({b.id for b in a}) == 6
    assert all(b.loop for b in a if b.action == "trot") and all(b.in_place for b in a if b.action == "attack_strike")


def test_briefs_keep_their_pilot_identity_and_add_variation() -> None:
    # The variation draws come after the rig seed: the pilot's brief 62 of the trot cell is unchanged.
    brief = B.make_brief("quadruped", "trot", 1729 * 100_000 + 62)
    assert (brief.id, brief.text, brief.rig_seed) == ("quadruped-trot-5227d7df29", "a fox trots forward, happily", 2679)
    assert brief.subject == "a fox" and any("cycle_s" in line for line in brief.variation)
    strikes = [B.make_brief("humanoid", "attack_strike", n) for n in range(40)]
    knobs = [sum(any(line in options for options in B.STRIKE.values()) for line in b.variation) for b in strikes]
    assert len({b.variation for b in strikes}) > 20 and set(knobs) == {4}
    for style, pick in (("slowly", min), ("quickly", max)):
        speeds = [float(B.variation("quadruped", "trot", style, B.random.Random(n))[0].split()[3]) for n in range(30)]
        low, high = B.GAIT_SPEED["trot"]
        assert all(low <= s <= high for s in speeds) and abs(pick(speeds) - (low if style == "slowly" else high)) < 0.3
    messages = generator_messages(brief.text, make_rig("quadruped", subject="a fox"), "template:quadruped:1:fox", [],
                                  variation=brief.variation)
    assert "Variation" in messages[-1]["content"] and brief.variation[0] in messages[-1]["content"]


def test_styles_fit_their_action_and_are_judged_blind() -> None:
    for family, action in [("humanoid", "attack_strike"), ("quadruped", "trot"), ("quadruped", "gallop"), ("humanoid", "die")]:
        briefs = [B.make_brief(family, action, n) for n in range(200)]
        styles = {b.style for b in briefs} - {""}
        assert styles and styles <= set(B.styles_for(action)), (action, styles)
        assert all(b.text.endswith(f", {b.style}") and B.STYLE_PROGRAM[b.style] in b.variation for b in briefs if b.style)
    assert "sneakily" not in B.styles_for("attack_strike") and "angrily" not in B.styles_for("trot")
    strikes = [B.make_brief("humanoid", "attack_strike", n) for n in range(50)]
    styled = next(b for b in strikes if b.style and b.style not in B.TIMING_STYLES)
    plain, timed = next(b for b in strikes if not b.style), next(b for b in strikes if b.style == "slowly")
    assert B.style_choices(timed) == ([], None)  # a contact sheet cannot show timing (11A item 10)
    options, answer = B.style_choices(styled, salt="1a")
    assert options["ABCD".index(answer)] == B.STYLE_LOOK[styled.style] and options[-1] == B.NO_STYLE
    kinds = {B.STYLE_KIND[s] for s, look in B.STYLE_LOOK.items() if look in options}
    assert len(options) == 4 and kinds == {"slow", "fast", "bright"} and (options, answer) == B.style_choices(styled, salt="1a")
    assert B.style_choices(plain) == ([], None)
    wrong = next(letter for letter in "ABCD" if letter != answer)
    reply = lambda style: json.dumps({"choice": "B", "style_choice": style, "broken": False, "score": 4})  # noqa: E731
    assert parse_verdict(reply(answer), answer="B", style_answer=answer)["verdict"] == "pass"
    assert parse_verdict(reply(wrong), answer="B", style_answer=answer)["verdict"] == "fail"
    assert parse_verdict(reply(wrong), answer="B")["verdict"] == "pass"  # no style asked, none checked
    text = judge_messages("humanoid", "x", [], ["a", "b"], options)[-1]["content"][0]["text"]
    assert "Style options:" in text and B.STYLE_LOOK[styled.style] in text


def test_no_styles_keeps_every_other_draw() -> None:
    styled = B.sample_briefs([("quadruped", "trot"), ("humanoid", "attack_strike")], 30)
    plain = B.sample_briefs([("quadruped", "trot"), ("humanoid", "attack_strike")], 30, styles=False)
    assert [(b.id, b.subject, b.rig_seed, b.grip) for b in styled] == [(b.id, b.subject, b.rig_seed, b.grip) for b in plain]
    assert any(b.style for b in styled) and not any(b.style for b in plain)
    assert not any(line in B.STYLE_PROGRAM.values() for b in plain for line in b.variation)


def test_code_checks_for_timing_grip_and_archery() -> None:
    quadruped, human = make_rig("quadruped", seed=11), make_rig("humanoid", seed=11)
    trot = B.EXAMPLES["quadruped"][0]
    for speed, style, ok in ((1.3, "slowly", True), (2.4, "slowly", False), (2.4, "quickly", True), (1.0, "quickly", False)):
        clip, report = synthesize(parse({**trot, "root": {**trot["root"], "speed_h_s": speed}})[0], quadruped)
        verdict = judge(quadruped, clip, action="trot", report=report, style=style)
        assert verdict.checks["style_speed"] is ok, (speed, style, verdict.numbers.get("root_speed_h_s"))
    two, one, bow = (parse(e)[0] for e in (B.EXAMPLES["humanoid"][3], B.EXAMPLES["humanoid"][1], B.EXAMPLES["humanoid"][4]))
    clip, report = synthesize(two, human)
    assert judge(human, clip, action="attack_strike", in_place=True, report=report, grip="two").checks["two_handed"]
    clip, report = synthesize(one, human)
    verdict = judge(human, clip, action="attack_strike", in_place=True, report=report, grip="two")
    assert not verdict.checks["two_handed"] and "guard_2h" in verdict.issues[-1]
    clip, report = synthesize(bow, human)
    assert judge(human, clip, action="shoot_bow", in_place=True, report=report).numbers["aim_hold_s"] >= 0.5
    clip, report = synthesize(one, human)
    verdict = judge(human, clip, action="shoot_bow", in_place=True, report=report)
    assert not verdict.checks["action"] and "held aim" in verdict.issues[-1]


def _hinge(spec, clip, joint_id: str) -> float:
    from text2model_forge.articulation.ik import _hinge_angle

    return float(np.degrees(_hinge_angle(clip.rotations[0, clip.joint_ids.index(joint_id)], spec.joint(joint_id).axis)))


def test_a_plant_far_from_the_animated_foot_releases_without_a_snap() -> None:
    """Board review, 9 December: walk_cautious locked a stance foot that ended 0.2 body heights behind its animated
    place and let it go over 3 frames, so the foot jumped. The release now eases at most 2 leg lengths a second."""
    from text2model_forge.articulation.ik import plant_contacts
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat

    spec = make_rig("humanoid", seed=3)
    ids = [j.joint_id for j in spec.joints]
    h, frames = body_scale(spec), 60
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (frames, len(ids), 1))
    axis = np.tile(np.asarray(spec.joint("calf_r").axis, float), (frames, 1))
    rotations[:, ids.index("calf_r")] = axis_angle_to_quat(axis, np.full(frames, np.radians(45)))    # slack in the leg
    rotations[:, ids.index("thigh_r")] = axis_angle_to_quat(axis, np.full(frames, np.radians(-25)))
    root = np.zeros((frames, 3))
    root[:, 1] = -np.linspace(0.0, 0.8, frames) * h               # the body glides 0.8 h in 2 s over a 1 s stance
    clip = MotionClip(fps=30.0, joint_ids=ids, rotations=rotations, root_translation=root)
    contacts = np.zeros((frames, 1), dtype=bool)
    contacts[5:35, 0] = True
    foot = joint_positions(clip_world(spec, plant_contacts(clip, spec, ["foot_r"], contacts, loop=False)))
    step = np.linalg.norm(np.diff(foot[:, ids.index("foot_r")], axis=0), axis=1) / h
    assert step.max() < 0.06                                       # 0.083 h a frame when released over 3 frames


def test_a_long_release_never_reaches_into_a_short_swing() -> None:
    """Board review, 9 December: a 12-frame release in a trot reached across the whole swing, so the foot drifted
    along the floor (3 h/s). A blend takes at most half the gap to the foot's next contact."""
    from text2model_forge.articulation.ik import plant_contacts
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat

    spec = make_rig("humanoid", seed=3)
    ids = [j.joint_id for j in spec.joints]
    h, frames = body_scale(spec), 40
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (frames, len(ids), 1))
    axis = np.tile(np.asarray(spec.joint("calf_r").axis, float), (frames, 1))
    rotations[:, ids.index("calf_r")] = axis_angle_to_quat(axis, np.full(frames, np.radians(45)))
    rotations[:, ids.index("thigh_r")] = axis_angle_to_quat(axis, np.full(frames, np.radians(-25)))
    root = np.zeros((frames, 3))
    root[:, 1] = -np.linspace(0.0, 1.5, frames) * h               # fast: large corrections ask for long blends
    clip = MotionClip(fps=30.0, joint_ids=ids, rotations=rotations, root_translation=root)
    contacts = np.zeros((frames, 1), dtype=bool)
    contacts[2:12, 0] = contacts[18:28, 0] = True                  # a 6-frame swing between two stances
    planted = plant_contacts(clip, spec, ["foot_r"], contacts, loop=False)
    k = ids.index("foot_r")
    animated = joint_positions(clip_world(spec, clip))[15, k]
    # The release and the next entry each take half the swing, so they meet in its middle with small weights there;
    # a 12-frame release left the foot 0.19 h off its animated place mid-swing.
    assert np.linalg.norm(joint_positions(clip_world(spec, planted))[15, k] - animated) < 0.08 * h


def _gliding_leg(frames: int, glide_h: float):
    """A humanoid whose right leg is bent and whose body glides ``glide_h`` body heights along -y over the clip."""
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat

    spec = make_rig("humanoid", seed=3)
    ids = [j.joint_id for j in spec.joints]
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (frames, len(ids), 1))
    axis = np.tile(np.asarray(spec.joint("calf_r").axis, float), (frames, 1))
    rotations[:, ids.index("calf_r")] = axis_angle_to_quat(axis, np.full(frames, np.radians(45)))
    rotations[:, ids.index("thigh_r")] = axis_angle_to_quat(axis, np.full(frames, np.radians(-25)))
    root = np.zeros((frames, 3))
    root[:, 1] = -np.linspace(0.0, glide_h, frames) * body_scale(spec)
    return spec, ids, MotionClip(fps=30.0, joint_ids=ids, rotations=rotations, root_translation=root)


def test_two_plants_a_frame_apart_do_not_throw_the_foot_across_the_stride() -> None:
    """23 December: a low, slow swing reads as contact, so a generated walk came out as two plants one frame apart with a
    whole stride between their lock points, and the foot crossed it in that frame (302 of T2's 1,320 exam clips). A plant
    now gives up the frames whose release does not fit into the swing beside it."""
    from text2model_forge.articulation.ik import plant_contacts

    spec, ids, clip = _gliding_leg(60, 0.8)
    h = body_scale(spec)
    contacts = np.zeros((60, 1), dtype=bool)
    contacts[5:30, 0] = contacts[31:58, 0] = True                  # the "swing" is frame 30 alone
    planted = plant_contacts(clip, spec, ["foot_r"], contacts, loop=False)
    foot = joint_positions(clip_world(spec, planted))[:, ids.index("foot_r")]
    assert (np.linalg.norm(np.diff(foot, axis=0), axis=1) / h).max() < 0.06     # 0.2 h in one frame before
    held = planted.contacts[:, 0]
    assert held.sum() >= 20 and not held[28:33].any()              # both stances are still planted, the swing is free
    still = np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1)[np.flatnonzero(held[1:] & held[:-1])] / h
    assert still.max() < 1e-3                                      # and a held foot does not move


def test_a_plant_does_not_pull_a_bent_leg_straight() -> None:
    """23 December: a lock point is as low as the foot ever is, and the body moves on above it. In 175 of T2's 1,320 delivered
    clips the knee, bent 10 to 40 degrees in the sample, was pulled to its limit and held dead straight for up to two seconds.
    A plant may stretch the leg as far as the animation does, beyond that softly, and never to the last of it."""
    from text2model_forge.articulation.ik import _hinge_angle, plant_contacts

    spec, ids, clip = _gliding_leg(60, 0.0)
    clip.root_translation[:, 2] = np.linspace(0.0, 0.25, 60) * body_scale(spec)       # the body rises over a held foot
    contacts = np.zeros((60, 1), dtype=bool)
    contacts[5:55, 0] = True
    planted = plant_contacts(clip, spec, ["foot_r"], contacts, loop=False)
    knee = ids.index("calf_r")
    bend = np.degrees([_hinge_angle(planted.rotations[t, knee], spec.joint("calf_r").axis) for t in range(30, 55)])
    assert bend.min() > 10.0                                       # 0.0 before: the limit
    assert np.abs(np.diff(bend)).max() > 0.02                      # and it goes on moving with the body


def test_a_plant_changes_the_bend_of_a_knee_and_leaves_the_rest_of_its_turn() -> None:
    """23 December: a sampled knee can be turned off its hinge a little. The solver wrote every planted knee as a pure hinge, so that turn
    was dropped in the frame a plant took hold and came back in the frame it let go (16 of T2's 330 creature clips held a limb dead
    still through it, and people's knees were thrown)."""
    from text2model_forge.articulation.ik import two_bone_ik
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply

    spec, ids, clip = _gliding_leg(20, 0.0)
    knee = ids.index("calf_r")
    foot_offset = np.asarray(next(j for j in spec.joints if j.parent_id == "calf_r").translation, float)
    off = axis_angle_to_quat(foot_offset, np.asarray(np.radians(35.0)))                    # the shin turned about its own length as well
    rotations = clip.rotations.copy()
    rotations[:, knee] = quat_multiply(rotations[:, knee], off)
    posed = MotionClip(fps=30.0, joint_ids=ids, rotations=rotations, root_translation=clip.root_translation)
    animated = joint_positions(clip_world(spec, posed))
    solved = two_bone_ik(posed, spec, "foot_r", animated[:, ids.index("foot_r")], np.concatenate([np.zeros(5), np.ones(10), np.zeros(5)]))
    turned = np.degrees(2 * np.arccos(np.abs((solved.rotations[:, knee] * posed.rotations[:, knee]).sum(-1)).clip(0, 1)))
    assert turned.max() < 0.5                                                              # asked to stay where it is, the knee stays as posed (35 before)
    assert np.abs(joint_positions(clip_world(spec, solved)) - animated).max() / body_scale(spec) < 1e-3


def _two_way_knee():
    """The gliding leg on a rig whose knee may fold either way, with the animation folding it the other way from frame 15."""
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat

    spec, ids, clip = _gliding_leg(30, 0.0)
    spec = spec.model_copy(update={"joints": [j.model_copy(update={"lower": -2.6}) if j.joint_id == "calf_r" else j for j in spec.joints]})
    rotations = clip.rotations.copy()
    axis = np.tile(np.asarray(spec.joint("calf_r").axis, float), (15, 1))
    rotations[15:, ids.index("calf_r")] = axis_angle_to_quat(axis, np.full(15, np.radians(-45)))
    rotations[15:, ids.index("thigh_r")] = axis_angle_to_quat(axis, np.full(15, np.radians(25)))
    clip = MotionClip(fps=30.0, joint_ids=ids, rotations=rotations, root_translation=clip.root_translation)
    return spec, ids, clip, joint_positions(clip_world(spec, clip))


def test_a_plant_that_ends_hands_the_knee_back_to_the_animation() -> None:
    """23 December: the solver follows its own last bend, which after a long plant can be the other way to fold the leg.
    At the end of the ease the knee jumped back to the animated side in one frame (T2's strafe clips). The bend now goes
    over to the posed one with the weight."""
    from text2model_forge.articulation.ik import two_bone_ik

    spec, ids, clip, animated = _two_way_knee()
    weights = np.concatenate([np.ones(20), [0.8, 0.6, 0.4, 0.2, 0.05], np.zeros(5)])
    solved = joint_positions(clip_world(spec, two_bone_ik(clip, spec, "foot_r", animated[:, ids.index("foot_r")], weights)))
    knee, h = solved[:, ids.index("calf_r")], body_scale(spec)
    assert np.linalg.norm(knee[25] - knee[24]) / h < 0.03          # 0.2 h in the frame after the ease before
    assert np.abs(solved[:20, ids.index("foot_r")] - animated[:20, ids.index("foot_r")]).max() / h < 1e-3   # held where it was asked


def test_a_new_plant_starts_from_the_posed_leg() -> None:
    """23 December: the bend of the last plant was kept as the reference of the next one, however long ago it ended, so a
    leg that the animation had since folded the other way was folded back for the whole plant (T2's dance clips)."""
    from text2model_forge.articulation.ik import two_bone_ik

    spec, ids, clip, animated = _two_way_knee()
    weights = np.concatenate([np.ones(10), np.zeros(10), np.ones(10)])
    solved = joint_positions(clip_world(spec, two_bone_ik(clip, spec, "foot_r", animated[:, ids.index("foot_r")], weights)))
    assert np.linalg.norm(solved[25, ids.index("calf_r")] - animated[25, ids.index("calf_r")]) / body_scale(spec) < 0.01


@pytest.mark.parametrize("family", ["quadruped", "dragon", "bird"])
def test_zigzag_legs_flex_the_natural_way(family: str) -> None:
    """Reviewer, 5 December (11A item 10): a raised foot target folds a stifle forward-flexed and a hock (or a bird's
    intertarsal joint) the other way, the hock ending further behind the stifle; a front elbow folds the paw forward.
    The template ranges were reversed before: the stifle could flex 10 degrees, so the IK bent it backwards."""
    from text2model_forge.articulation.ik import two_bone_ik
    from text2model_forge.articulation.motion import MotionClip, rest_world

    spec = make_rig(family, seed=11)
    ids = [j.joint_id for j in spec.joints]
    rest = joint_positions(rest_world(spec))
    identity = np.tile([0.0, 0.0, 0.0, 1.0], (1, len(ids), 1))
    still = MotionClip(fps=30, joint_ids=ids, rotations=identity, root_translation=np.zeros((1, 3)))
    lift = 0.12 * body_scale(spec)
    legs_ = [("back_foot_r", "back_calf_r", +1), ("front_foot_r", "front_lower_leg_r", -1)] if family != "bird" else [("foot_r", "calf_r", +1)]
    for effector, middle, flexion in legs_:
        target = rest[ids.index(effector)] + np.array([0.0, 0.0, lift])
        solved = two_bone_ik(still, spec, effector, target[None], np.ones(1))
        assert flexion * _hinge(spec, solved, middle) > 10.0, (effector, _hinge(spec, solved, middle))
        p = joint_positions(clip_world(spec, solved))[0]
        assert np.linalg.norm(p[ids.index(effector)] - target) < 1e-6 * body_scale(spec) + 1e-9, effector
        if flexion > 0:
            # The held foot angle flexes the hock (negative), and the hock moves further behind the stifle.
            assert _hinge(spec, solved, effector) < -5.0
            assert p[ids.index(effector), 1] - p[ids.index(middle), 1] > rest[ids.index(effector), 1] - rest[ids.index(middle), 1]


def _hands(spec, pose: str):
    clip, report = synthesize(SynthProgram(brief=pose, rig="x", duration_s=0.5, poses=[PoseKey(t=0, pose=pose)]), spec)
    p = joint_positions(clip_world(spec, clip))[0] / body_scale(spec)
    ids = [j.joint_id for j in spec.joints]
    return {name: p[ids.index(name)] for name in ("hand_l", "hand_r", "pelvis", "head")}, report


def test_two_handed_grips_and_archery_read_in_the_pose() -> None:
    strikes = [B.make_brief("humanoid", "attack_strike", n) for n in range(40)]
    assert {b.grip for b in strikes} == {"one", "two"}
    assert all(("two-handed" in b.text) == (b.grip == "two") and B.GRIP[b.grip] in b.variation for b in strikes)
    spec = make_rig("humanoid", seed=11)
    for pose in ("wind_up_overhead_2h", "strike_down_2h", "thrust_2h"):
        at, report = _hands(spec, pose)
        assert np.linalg.norm(at["hand_l"] - at["hand_r"]) < 0.12 and not report.clamps, pose
    at, _ = _hands(spec, "strike_down")
    assert np.linalg.norm(at["hand_l"] - at["hand_r"]) > 0.5
    drawn, report = _hands(spec, "bow_draw")
    assert not report.clamps and drawn["pelvis"][1] - drawn["hand_l"][1] > 0.35  # bow arm at the target (-Y)
    assert np.linalg.norm(drawn["hand_r"] - drawn["head"]) < 0.12  # draw hand at the face
    assert _hands(spec, "bow_release")[0]["hand_r"][1] > drawn["hand_r"][1]  # the draw hand moves back
    archery, two = B.make_brief("humanoid", "shoot_bow", 1), next(b for b in strikes if b.grip == "two")
    assert archery.in_place and B.examples_for(archery)[0]["brief"].startswith("an archer")
    assert "two-handed" in B.examples_for(two)[0]["brief"]
    for brief, action in ((archery, "shoot_bow"), (two, "attack_strike")):
        clip, report = synthesize(parse(B.examples_for(brief)[0])[0], spec)
        verdict = judge(spec, clip, action=action, in_place=True, report=report)
        assert verdict.passed, (action, verdict.issues)


def test_human_subjects_get_their_own_bodies() -> None:
    from text2model_forge.articulation.motion import rest_world

    def measure(subject: str | None) -> dict[str, float]:
        spec = make_rig("humanoid", subject=subject)
        rest, ids, h = joint_positions(rest_world(spec)), [j.joint_id for j in spec.joints], body_scale(spec)
        width = lambda a, b: abs(rest[ids.index(a), 0] - rest[ids.index(b), 0]) / h  # noqa: E731
        return {"shoulders": width("upper_arm_l", "upper_arm_r"), "hips": width("thigh_l", "thigh_r"),
                "legs": rest[ids.index("thigh_l"), 2] / h, "h": h, "ground": float(rest[..., 2].min())}

    person, woman, warrior, child = (measure(s) for s in (None, "a woman", "a warrior", "a child"))
    assert woman["shoulders"] < person["shoulders"] < warrior["shoulders"]
    assert woman["hips"] / woman["shoulders"] > person["hips"] / person["shoulders"]
    assert child["legs"] < person["legs"] and child["h"] < woman["h"] < person["h"] < warrior["h"]
    assert all(0.0 <= m["ground"] < 0.1 * m["h"] for m in (person, woman, warrior, child))  # ankles above the ground
    assert make_rig("humanoid", seed=3).model_dump_json() == make_rig("humanoid", seed=3, subject="a person").model_dump_json()


@pytest.mark.parametrize("subject", ["a child", "a woman", "a knight", "a warrior", "a soldier", "an old man", "a robot"])
def test_human_bodies_walk_and_strike(subject: str) -> None:
    spec = make_rig("humanoid", seed=7, subject=subject)
    clip, report = synthesize(parse(WALK)[0], spec)
    assert judge(spec, clip, action="walk", report=report).passed
    for example in B.EXAMPLES["humanoid"][3:]:
        clip, report = synthesize(parse(example)[0], spec)
        assert report.max_clamp_deg <= 10.0, (subject, example["brief"])


@pytest.mark.parametrize("subject", list(SUBJECT_BODY))
def test_subject_rigs_differ_stay_grounded_and_trot(subject: str) -> None:
    from text2model_forge.articulation.motion import joint_positions, rest_world

    spec = make_rig("quadruped", seed=7, subject=f"a {subject}")
    rest = joint_positions(rest_world(spec))
    assert rest[..., 2].min() >= -1e-6 and len(legs(spec)) == 4
    clip, report = synthesize(parse(B.EXAMPLES["quadruped"][0])[0], spec)
    verdict = judge(spec, clip, action="trot", report=report)
    assert verdict.passed, (subject, verdict.issues)
    for name in POSES["quadruped"]:
        program = SynthProgram(brief=name, rig="x", duration_s=1.2, poses=[PoseKey(t=0, pose="neutral"), PoseKey(t=0.8, pose=name)])
        assert synthesize(program, spec)[1].max_clamp_deg <= 10.0, (subject, name)


def test_subjects_get_their_own_proportions() -> None:
    from text2model_forge.articulation.motion import joint_positions, rest_world

    def shape(subject: str) -> float:
        spec = make_rig("quadruped", subject=subject)
        rest, ids = joint_positions(rest_world(spec)), [j.joint_id for j in spec.joints]
        return abs(rest[ids.index("chest"), 1] - rest[ids.index("pelvis"), 1]) / body_scale(spec)

    assert shape("a deer") < shape("a dog") < shape("a bear")
    base = make_rig("quadruped", seed=3)
    assert base.model_dump_json() == make_rig("quadruped", seed=3, subject="a dragon").model_dump_json()


class FakeModel:
    """A generator that returns a worked example, and a judge with a scripted verdict sequence."""

    def __init__(self, model: str, replies: list[str]):
        self.model, self.replies, self.calls = model, list(replies), 0

    def chat(self, messages, **kwargs) -> str:
        self.calls += 1
        return self.replies[min(self.calls - 1, len(self.replies) - 1)]


class FakeJudge(FakeModel):
    """A judge that picks the option containing ``sees`` and, when asked, the style option containing ``style``."""

    def __init__(self, model: str, sees: str, style: str = ""):
        super().__init__(model, [])
        self.sees, self.style = sees, style

    def chat(self, messages, **kwargs) -> str:
        self.calls += 1
        text = messages[-1]["content"][0]["text"]
        actions, _, styles = text.partition("Style options:")
        letter = next(line[0] for line in actions.splitlines() if line[1:3] == ") " and self.sees in line)
        style = next((line[0] for line in styles.splitlines() if line[1:3] == ") " and self.style and self.style in line), "")
        return json.dumps({"action_seen": self.sees, "choice": letter, "style_choice": style, "broken": False, "score": 4,
                           "issues": []})


def test_the_loop_accepts_after_repair_and_resumes(tmp_path: Path) -> None:
    trot = json.dumps(B.EXAMPLES["quadruped"][0])
    briefs = [B.make_brief("quadruped", "trot", 1)]
    generator = FakeModel("gen", ["not json at all", trot])
    judge_model = FakeJudge("judge", "trots forward")
    totals = run_briefs(briefs, tmp_path, generator, [judge_model], rounds=3, log=lambda _: None)
    assert totals["accepted"] == 1 and generator.calls == 2 and judge_model.calls == 2  # two looks
    accepted = next((tmp_path / "accepted").glob("quadruped/trot/*.npz"))
    meta = json.loads(accepted.with_suffix(".json").read_text("utf-8"))
    assert meta["synthetic"]["generator"] == "gen" and meta["synthetic"]["rounds"] == 2
    assert load_clip(accepted)[1].frames > 0 and accepted.with_suffix(".gif").exists()
    again = run_briefs(briefs, tmp_path, generator, [judge_model], log=lambda _: None)
    assert again["skipped"] == 1 and generator.calls == 2
    from text2model_forge.learn.synth.__main__ import _board

    page = _board(tmp_path).read_text("utf-8")
    assert "accepted" not in page and "rejected" not in page and (tmp_path / "board" / "media" / "c0001.gif").exists()
    assert json.loads((tmp_path / "board" / "answer_key.json").read_text("utf-8"))["c0001"]["loop"] == "accepted"


def test_the_loop_rejects_a_missed_style_and_says_why(tmp_path: Path) -> None:
    brief = B.make_brief("quadruped", "trot", 2)  # "a bear trots forward, sneakily"
    assert brief.style == "sneakily"
    trot = json.dumps(B.EXAMPLES["quadruped"][0])
    misreads = FakeJudge("judge", "trots forward", style="quick")
    assert run_briefs([brief], tmp_path, FakeModel("gen", [trot]), [misreads], rounds=1, log=lambda _: None)["rejected"] == 1
    record = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text("utf-8"))
    look = record["attempts"][0]["visual"][0]
    assert look["style_matches"] is False and look["style_answer"] in "ABC" and len(look["style_options"]) == 4
    reads = FakeJudge("judge", "trots forward", style=B.STYLE_LOOK["sneakily"])
    assert run_briefs([brief], tmp_path / "b", FakeModel("gen", [trot]), [reads], rounds=1, log=lambda _: None)["accepted"] == 1


def test_the_loop_rejects_when_the_judge_never_passes(tmp_path: Path) -> None:
    trot = json.dumps(B.EXAMPLES["quadruped"][0])
    fail = json.dumps({"choice": "E", "broken": False, "score": 2, "action_seen": "a dog standing",
                       "issues": [{"part": "legs", "frames": "1-10", "problem": "no trot", "change": "trot"}]})
    totals = run_briefs([B.make_brief("quadruped", "trot", 2)], tmp_path, FakeModel("gen", [trot]), [FakeModel("j", [fail])],
                        rounds=2, log=lambda _: None)
    assert totals["rejected"] == 1
    meta = json.loads(next((tmp_path / "rejected").glob("*/*/*.json")).read_text("utf-8"))
    assert any("no trot" in issue for issue in meta["last_issues"])
    record = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text("utf-8"))
    assert record["attempts"][0]["visual"][0]["answer"] in "ABCD" and len(record["attempts"][0]["visual"][0]["options"]) >= 4


def test_board_writes_cards(tmp_path: Path) -> None:
    page = write_board(tmp_path / "board", [{"id": "a", "media": "a.gif", "title": "<t>", "text": "x", "details": "{}"},
                                            {"id": "b", "media": "b.gif", "title": "u", "text": "y"}], title="B")
    text = page.read_text("utf-8")
    assert text.count('class="card"') == 2 and "&lt;t&gt;" in text and "bad_motion" in text


def test_a_busy_gpu_releases_the_other_models_and_retries() -> None:
    class Busy:
        def __init__(self, model: str, fails: int):
            self.model, self.fails, self.released = model, fails, 0

        def chat(self, messages, **kwargs) -> str:
            if self.fails:
                self.fails -= 1
                raise Unavailable(f"{self.model}: HTTP 503: Not enough memory")
            return "ok"

        def release(self) -> bool:
            self.released += 1
            return True

    generator, judge_model = Busy("gen", 2), Busy("judge", 0)
    assert call(generator, [], others=[judge_model], waits=(0, 0)) == "ok" and judge_model.released == 1
    with pytest.raises(Unavailable, match="Not enough memory"):
        call(Busy("gen", 9), [], others=[judge_model], waits=(0,))


def test_calibration_scores_a_judge_that_always_refuses(tmp_path: Path) -> None:
    from text2model_forge.learn.synth.calibrate import CASES, calibrate

    refuses = FakeModel("refuses", [json.dumps({"choice": "Z", "broken": False, "score": 3, "action_seen": "?"})])
    result = calibrate(refuses, tmp_path, log=lambda _: None)
    bad = sum(not case[-1] for case in CASES)
    assert result["bad_rejected"] == result["bad_looks"] == 2 * bad and result["agreement"] == 2 * bad
    assert result["fit_for_loop"] is False and (tmp_path / "calibration.json").exists()
    style = result["style"]
    assert style["bad_rejected"] == style["bad_looks"] == 6 and style["looks"] == 12 and style["fit"] is False


def test_calibration_uses_the_median_over_repeats_and_demands_every_bad_look_in_every_repeat(tmp_path: Path) -> None:
    """The same sheets get different answers between runs (6 December): the median decides, but a bad look let through
    in any repeat makes the judge unfit."""
    from text2model_forge.learn.synth import calibrate as C

    looks = 2 * len(C.CASES) + 2 * len(C.STYLE_CASES)

    class Scripted:
        """Refuses every look (a letter no option has) or, for a chosen repeat, answers "A" to everything."""

        model = "scripted"

        def __init__(self, answers_a_in):
            self.answers_a_in, self.calls = answers_a_in, 0

        def chat(self, messages, **kwargs) -> str:
            repeat = self.calls // looks + 1
            self.calls += 1
            if repeat in self.answers_a_in:
                return json.dumps({"choice": "A", "style_choice": "A", "broken": False, "score": 4, "action_seen": "?"})
            return json.dumps({"choice": "Z", "broken": False, "score": 3, "action_seen": "?"})

    # Refusing every look in every repeat: every bad look is rejected, but no good look passes.
    nothing = C.calibrate(Scripted(set()), tmp_path / "a", repeats=3, log=lambda _: None)
    assert [r["repeat"] for r in nothing["repeats"]] == [1, 2, 3] and nothing["bad_rejected"] == nothing["bad_looks"]
    assert nothing["fit_for_loop"] is False and nothing["unstable_looks"] == 0          # steady, so no unstable looks
    assert len(nothing["rows"]) == 3 * (looks)

    # In one repeat of three the judge answers "A" to everything: some looks flip verdict between repeats.
    mixed = C.calibrate(Scripted({2}), tmp_path / "b", repeats=3, log=lambda _: None)
    assert mixed["unstable_looks"] > 0 and mixed["repeats"][0]["agreement"] == mixed["repeats"][2]["agreement"]
    assert mixed["agreement"] == mixed["repeats"][0]["agreement"]       # the median ignores the one odd repeat


def test_fit_rule_is_the_median_agreement_and_every_bad_look_rejected() -> None:
    from text2model_forge.learn.synth.calibrate import _fit, _median

    repeats = [{"agreement": a, "bad_rejected": b, "bad_looks": 12} for a, b in ((25, 12), (23, 12), (24, 12))]
    assert _median([25, 23, 24]) == 24 and _median([1, 2, 3, 4]) == 2.5
    assert _fit(repeats, 28) == (24.0, 12, True)                      # median 24 of 28 = 86% >= 85%, every bad look rejected
    noisy = [{"agreement": a, "bad_rejected": b, "bad_looks": 12} for a, b in ((25, 12), (23, 12), (23, 12))]
    assert _fit(noisy, 28) == (23.0, 12, False)                       # median 23/28 = 82%: not fit
    leaky = [{"agreement": 27, "bad_rejected": b, "bad_looks": 12} for b in (12, 11, 12)]
    assert _fit(leaky, 28) == (27.0, 11, False)                       # one repeat let a bad look through: not fit


def test_styled_calibration_walks_read_as_walks() -> None:
    from text2model_forge.learn.synth.calibrate import STYLE_CASES, STYLED_WALKS

    spec = make_rig("humanoid", seed=11)
    for style, program in STYLED_WALKS.items():
        clip, report = synthesize(parse(program)[0], spec)
        assert judge(spec, clip, action="walk", report=report).passed and not report.clamps, style
    assert all(B.STYLE_KIND[shown] != B.STYLE_KIND[claimed] for shown, claimed in STYLE_CASES if shown != claimed)


def test_a_sheet_shows_the_whole_of_a_body_centred_on_its_hips(tmp_path, monkeypatch) -> None:
    import numpy as np

    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.synth import render
    from text2model_forge.learn.synth.rigs import body_scale, make_rig

    spec = make_rig("humanoid", seed=4)
    h, seen = body_scale(spec), []
    clip = MotionClip.rest(spec, 8)
    clip.root_translation[:, 2] -= 0.5 * h                       # hips near zero, feet far below it
    real = render.standing
    monkeypatch.setattr(render, "standing", lambda world, height: seen.append(real(world, height)) or seen[-1])
    render.contact_sheet(spec, clip, tmp_path / "sheet.png")
    assert seen[0][..., 2].min() == 0.0 and (tmp_path / "sheet.png").exists()
    ground = np.array([[[0.0, 0.0, -0.02 * h], [0.0, 0.0, h]]])
    assert render.standing(ground, h) is ground                    # a toe just under the ground stays where it is
