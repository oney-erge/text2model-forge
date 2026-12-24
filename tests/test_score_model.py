"""The editable weapon score is optional, revision-bound and scoped to named phases."""

import json

import pytest

from text2model_forge.asset_language.program import Program, apply, compile_program, key, recipes
from text2model_forge.asset_language.syntax import parse, parse_patch


LEGACY = """asset 1 warden "Advance and cut"
part torso skin - - soldier blue
part sabre rigid_held torso hand_l sword steel
phase advance walk torso 2 1 approach
phase strike swing sabre 1.3 1 cut
phase rest wait torso 0.4 1 settle
"""
SCORED = LEGACY + "motion sabre auto\n"
LOAD = "beat strike load 0.28 grip 0.8 0.3 0.1 aim 0.2 -0.4 0.9 turn -25 sink 0.06 lean 5\n"
CUT = "beat strike cut 0.54 grip 0.2 1.1 -0.3 aim 0.0 0.8 -0.6 turn 30 sink 0.1 lean 12\n"


def test_legacy_digests_and_json_do_not_change():
    p = parse(LEGACY)
    assert p.revision == "ee0cc952660fd74a52bc4e2722895e2d53bcab2ed4a9dfde575ca1d43071a18b"
    assert key(recipes(p)) == "a1adb213b371e9ec9514512d32325e6f30cf1b10df9aac3b1434fd61d3749f7c"
    assert "motion" not in p.model_dump()
    assert "motion" not in json.loads(p.model_dump_json())
    assert Program.model_validate(dict(p.model_dump(), motion=None)).revision == p.revision


@pytest.mark.parametrize("shape,profile", [
    ("sword", "sword"), ("flamberge", "sword"), ("mace", "mace"), ("staff", "staff"),
])
def test_profile_and_sparse_overrides_survive_round_trip(shape, profile):
    p = parse(SCORED.replace("sword", shape) + LOAD + CUT)
    assert p.motion.part == "sabre" and p.motion.profile == "auto"
    assert p.motion.resolve_profile(shape) == profile
    load, cut = p.motion.beats
    assert (load.phase, load.name, load.t) == ("strike", "load", 0.28)
    assert load.grip == (0.8, 0.3, 0.1) and load.aim == (0.2, -0.4, 0.9)
    assert (load.turn, load.sink, load.lean) == (-25, 0.06, 5)
    assert cut.name == "cut"
    assert p == parse(p.model_dump_json())
    assert p.revision == Program.model_validate(compile_program(p)["program"]).revision
    assert p.performance("0" * 64).program_revision == p.revision


def test_beats_have_phase_local_names_and_times():
    p = parse(SCORED + LOAD + LOAD.replace("strike", "advance") + CUT)
    assert [beat.phase for beat in p.motion.beats] == ["strike", "advance", "strike"]


def test_weapon_drives_every_phase_but_a_single_beat_only_changes_one_phase():
    legacy, default, override = map(parse, (LEGACY, SCORED, SCORED + LOAD))
    assert default.motion.beats == []
    assert default.revision != legacy.revision
    for before, after in [
        (legacy, default),
        (default, apply(default, parse_patch(f"from {default.revision}\nshape sabre mace"))),
    ]:
        graph = compile_program(after, before)
        assert all("motion/" + phase.id in graph["build"] for phase in before.phases)
        assert "rig/torso" in graph["reuse"]
    assert compile_program(override, default)["build"] == [
        "motion/strike", "timing/strike", "sequence", "contacts", "export", "inspect",
    ]
    painted = apply(override, parse_patch(f"from {override.revision}\npaint sabre gold"))
    assert compile_program(painted, override)["build"] == ["paint/sabre", "export", "inspect"]


def test_revision_bound_beat_patch_upserts_one_name_without_erasing_other_beats():
    p = parse(SCORED + CUT)
    patch = parse_patch(f"from {p.revision}\n" + LOAD)
    assert parse_patch(patch.model_dump_json()) == patch
    q = apply(p, patch)
    assert q == parse(SCORED + LOAD + CUT)
    r = apply(q, parse_patch(f"from {q.revision}\n" + LOAD.replace("-25", "-40")))
    assert r.motion.beats[0].turn == -40 and r.motion.beats[1] == q.motion.beats[1]
    assert q.motion.beats[0].turn == -25 and p == parse(SCORED + CUT)
    with pytest.raises(ValueError, match="stale"):
        apply(q, patch)
    for invalid in (LOAD.replace("strike", "missing"), LOAD.replace("0.28", "0.54")):
        with pytest.raises(ValueError):
            apply(q, parse_patch(f"from {q.revision}\n" + invalid))
    legacy = parse(LEGACY)
    with pytest.raises(ValueError, match="motion"):
        apply(legacy, parse_patch(f"from {legacy.revision}\n" + LOAD))


@pytest.mark.parametrize("source", [
    LEGACY + LOAD,
    SCORED + "motion sabre sword",
    SCORED.replace("sabre auto", "torso auto"),
    SCORED.replace("sabre auto", "absent auto"),
    SCORED.replace("sabre auto", "sabre knife"),
    SCORED.replace("hand_l", "waist"),
    SCORED.replace("sword", "knife"),
    SCORED.replace("advance walk", "advance run"),
    SCORED.replace("swing sabre", "swing other") + "part other rigid_held torso hand_r mace bronze",
    SCORED + LOAD.replace("strike", "absent"),
    SCORED + LOAD + CUT.replace("cut", "load"),
    SCORED + LOAD + CUT.replace("0.54", "0.28"),
    SCORED + CUT + LOAD,
    SCORED + LOAD.replace("aim", "angle"),
    SCORED + LOAD.replace("lean 5", ""),
    SCORED + LOAD.replace("sink 0.06 lean 5", "lean 5 sink 0.06"),
])
def test_invalid_score_structure(source):
    with pytest.raises(ValueError):
        parse(source)


@pytest.mark.parametrize("old,new", [
    ("0.28", "nan"), ("0.28", "1.01"), ("0.28", "-0.1"),
    ("0.8", "-1.1"), ("0.8", "1.8"), ("0.3", "-1"), ("0.3", "1.7"),
    ("0.1", "-1.7"), ("0.1", "1.6"), ("0.2 -0.4 0.9", "0 0 0"),
    ("-0.4", "1.1"), ("-0.4", "-inf"), ("-25", "61"), ("-25", "-61"),
    ("0.06", "0.23"), ("0.06", "-0.01"), ("lean 5", "lean -16"), ("lean 5", "lean 41"),
])
def test_invalid_numbers(old, new):
    with pytest.raises(ValueError):
        parse(SCORED + LOAD.replace(old, new))


def test_json_cannot_bypass_score_validation():
    raw = parse(SCORED + LOAD).model_dump(mode="json")
    for override in ({"aim": [0, 0, 0]}, {"turn": True}, {"t": "0.2"}, {"other": 5}):
        beat = dict(raw["motion"]["beats"][0], **override)
        with pytest.raises(ValueError):
            Program.model_validate(dict(raw, motion=dict(raw["motion"], beats=[beat])))


def _bound_fixture():
    """Exercise score metadata, attachment and edit routing on a small skinned clip."""
    from test_hand_fit import _fixture
    from text2model_forge.asset_language.props import attach_prop
    from text2model_forge.asset_language.rigid_shapes import make_prop
    from text2model_forge.asset_language.transfer import append_motion

    legacy, skinned, rig, clip = _fixture()
    p = Program.model_validate(dict(legacy.model_dump(), motion={"part": "weapon", "profile": "auto"}))
    animated, _ = append_motion(p, skinned, rig, clip, reconstruction=skinned)
    held, _ = attach_prop(p, animated, make_prop("staff", 1.44), "weapon")
    return p, held


def test_bound_score_cannot_reuse_old_poses_for_a_new_shape_or_beat(tmp_path):
    from text2model_forge.asset_language.projects import ProgramProject
    from text2model_forge.asset_language.props import construct_socket_donor, replace_prop
    from text2model_forge.asset_language.runtime import Interval, execute
    from text2model_forge.asset_language.timing import _unpack_glb

    p, data = _bound_fixture()
    project = ProgramProject(tmp_path, "scored")
    head = project.import_auto(p, data)
    assert "weapon" not in head["replaceable_parts"]
    interval = Interval.model_validate(next(b for b in head["bindings"] if b["kind"] == "interval"))
    beat = LOAD.replace("strike", "step")
    for change in (beat, "shape weapon sword", "rate step 0.8\n" + beat):
        edit = parse_patch(f"from {p.revision}\n" + change)
        with pytest.raises(ValueError, match="build-reference"):
            project.edit(edit, 0)
        if len(edit.edits) == 1:
            with pytest.raises(ValueError, match="build-reference"):
                execute(p, interval, data, patch=edit)
    assert project.show()["selected"] == head["selected"]
    patch = parse_patch(f"from {p.revision}\nshape weapon sword")
    child = apply(p, patch)
    donor = construct_socket_donor(child, data, "weapon")
    with pytest.raises(ValueError, match="build-reference"):
        replace_prop(p, patch, data, donor, child, "weapon")

    updated = project.edit(parse_patch(f"from {p.revision}\nrate step 0.8"), 0)
    new_program = Program.model_validate(updated["program"])
    new_data = project.artifact(updated["selected"])
    extras = _unpack_glb(new_data)[0]["animations"][0]["extras"]
    assert extras["weapon_motion"] == p.motion.model_dump(mode="json")
    assert extras["program_revision"] == new_program.revision
    assert project.actions(updated["selected"])[1]["clips"][0]["duration_seconds"] == pytest.approx(1.25)
    assert ProgramProject(tmp_path, "reimport").import_auto(new_program, new_data)["action_preview"]


def test_a_stale_score_cannot_be_rebound_by_matching_just_the_clock(tmp_path):
    from text2model_forge.asset_language.clips import split
    from text2model_forge.asset_language.projects import ProgramProject, digest
    from text2model_forge.asset_language.runtime import Interval
    from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb

    p, data = _bound_fixture()
    doc, binary = _unpack_glb(data)
    extras = doc["animations"][0]["extras"]
    extras.pop("program_revision")
    damaged = _pack_glb(doc, binary)
    with pytest.raises(ValueError, match="weapon motion"):
        split(p, damaged, clip=p.asset)
    changed = apply(p, parse_patch(f"from {p.revision}\n" + LOAD.replace("strike", "step")))
    forged = Interval(kind="interval", revision=changed.revision, source_sha256=digest(data),
                      phase="step", clip=p.asset, start_s=0., end_s=1.)
    project = ProgramProject(tmp_path, "stale")
    with pytest.raises(ValueError, match="weapon motion"):
        project.import_bound(changed, data, forged)
    with pytest.raises(ValueError, match="weapon motion"):
        project.import_auto(changed, data)
    extras["program_revision"] = changed.revision
    with pytest.raises(ValueError, match="weapon motion"):
        project.import_auto(changed, _pack_glb(doc, binary))


def test_standalone_score_retime_preserves_importable_metadata(tmp_path):
    from text2model_forge.asset_language.clips import split
    from text2model_forge.asset_language.projects import ProgramProject, digest
    from text2model_forge.asset_language.runtime import Interval, execute

    p, data = _bound_fixture()
    interval = Interval(kind="interval", revision=p.revision, source_sha256=digest(data),
                        phase="step", clip=p.asset, start_s=0., end_s=1.)
    patch = parse_patch(f"from {p.revision}\nrate step 0.8")
    child = apply(p, patch)
    result, report = execute(p, interval, data, patch=patch)
    assert report["receipt"]["result_sha256"] == report["binding"]["source_sha256"] == digest(result)
    assert split(child, result, clip=p.asset)[1]["clips"][0]["duration_seconds"] == pytest.approx(1.25)
    assert ProgramProject(tmp_path, "direct").import_auto(child, result)["action_preview"]
    with pytest.raises(ValueError, match="weapon motion"):
        execute(p, interval.model_copy(update={"end_s": 0.5}), data, patch=patch)
    with pytest.raises(ValueError, match="weapon motion"):
        execute(p, interval.model_copy(update={"source_sha256": digest(result)}), result, patch=patch)


def test_backends_without_weapon_kinematics_refuse_the_score(tmp_path):
    from test_hand_fit import _fixture
    from text2model_forge.asset_language.projects import ProgramProject
    from text2model_forge.asset_language.transfer import append_motion, preview, solve

    legacy, skinned, rig, clip = _fixture()
    p = Program.model_validate(dict(legacy.model_dump(), motion={"part": "weapon", "profile": "auto"}))
    for backend in ("armour", "flight", "blockout"):
        with pytest.raises(ValueError, match="build-reference"):
            ProgramProject(tmp_path, "kit").create(p, backend)
    with pytest.raises(ValueError, match="build-reference"):
        append_motion(p, skinned, rig, clip)
    with pytest.raises(ValueError, match="build-reference"):
        solve(p, rig)
    with pytest.raises(ValueError, match="build-reference"):
        preview(p, skinned, rig)


def _proposal(program, phase, beat, control, value):
    from text2model_forge.asset_language.syntax import ask
    from text2model_forge.localdeploy import LocalDeployStructuredClient

    contexts = []

    def send(payload):
        schema = payload["response_format"]["json_schema"]
        contexts.append(json.loads(payload["messages"][1]["content"]))
        if schema["name"] == "EditIntent":
            assert "beat" in schema["schema"]["properties"]["op"]["enum"]
            reply = {"op": "beat", "target": phase, "value": ""}
        else:
            assert schema["name"] == "BeatEdit"
            reply = {"name": beat, "control": control, "value": value}
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    patch = ask(program, "Lower the tip at contact", LocalDeployStructuredClient(sender=send), "local")
    return patch, contexts


def test_model_sees_one_resolved_phase_and_can_change_only_one_coordinate():
    from text2model_forge.asset_language.motion_score import resolve_beats

    p = parse(SCORED + LOAD)
    before = resolve_beats(p)
    patch, (selection, detail) = _proposal(p, "strike", "cut", "aim.up", 0.12)
    assert "beats" not in selection and "brief" not in detail and "parts" not in detail
    assert detail["beats"] == [b.model_dump(mode="json") for b in before["strike"]]
    assert len(patch.edits) == 1 and patch.edits[0].op == "beat"
    edited = apply(p, patch)
    assert [b.name for b in edited.motion.beats] == ["load", "cut"]
    cut = next(b for b in before["strike"] if b.name == "cut")
    cut.aim = (*cut.aim[:2], .12)
    assert resolve_beats(edited) == before


@pytest.mark.parametrize("phase,name,control,value", [
    ("sabre", "cut", "lean", 8),
    ("strike", "", "unknown", 0),
    ("strike", "cut", "sink", 1),
    ("strike", "cut", "t", 0),
    ("strike", "start", "turn", 5),
])
def test_model_cannot_change_an_invalid_target_range_or_join(phase, name, control, value):
    with pytest.raises(ValueError):
        _proposal(parse(SCORED), phase, name, control, value)
