"""One route across bodies, and regressions that a moving root alone cannot pass."""
import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language.controls import check_backend
from text2model_forge.asset_language.locomotion import Gait, audit_walk, coordinate_body, transfer
from text2model_forge.asset_language.motion_score import resolve_beats
from text2model_forge.asset_language.navigation import plan, quadruped, rotate
from text2model_forge.asset_language.program import apply, compile_program
from text2model_forge.asset_language.syntax import ask, exact_edit, expanded_source, parse, read

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/asset-language/locomotion"
BASE = "asset 1 go walking\npart body skin - - walker blue\n"


def test_short_pivot_form_supplies_enough_transfers_without_overriding_an_explicit_count():
    quarter = parse(BASE+"turn pivot body 3 90")
    assert quarter.phases[0].gait == Gait(turn=90, stride=0, steps=6)
    assert parse(BASE+"turn pivot body 4 -180").phases[0].gait.steps == 10
    assert parse(BASE+"turn pivot body 4 -180 steps 13").phases[0].gait.steps == 13
    with pytest.raises(ValueError):
        parse(BASE+"turn pivot body 1 -180")


def test_motion_score_can_be_edited_again_after_expansion():
    program = read(EXAMPLES / "armed.forge")
    assert parse(expanded_source(program)) == program
    patch = exact_edit(program, "set steps in approach to 6 and set swing in approach to 12")
    child = apply(program, patch)
    assert child.phases[0].gait == Gait(steps=6, swing=12)
    old, new = (resolve_beats(p)["approach"] for p in (program, child))
    assert len(new) == len(old)+1
    assert new[1].t == pytest.approx(1/6)
    assert np.ptp([b.grip[1] for b in new]) < np.ptp([b.grip[1] for b in old])
    report = compile_program(child, program)
    assert "motion/approach" in report["build"] and "shape/body" in report["reuse"]
    assert report["inspect"][0]["gait"]["swing"] == 12
    with pytest.raises(ValueError, match="stale"):
        apply(child, patch)


def test_model_only_changes_one_named_value_and_respects_constraints():
    program = read(EXAMPLES / "person.forge")

    class Selector:
        value = "swing 13"
        def request(self, response_model, messages, **kwargs):
            assert json.loads(messages[1]["content"])["gaits"]["enter"]["swing"] == 18
            return response_model(op="gait", target="enter", value=self.value)

    model = Selector()
    edit = ask(program, "less arm motion on the way in", model, "local")
    assert apply(program, edit) == apply(program, exact_edit(program, "set swing in enter to 13"))
    for model.value in ("lift nan", "turn 200", "unknown 10", "swing 3 steps 6", "lead up"):
        with pytest.raises(ValueError):
            ask(program, "change the first walk", model, "local")


@pytest.mark.parametrize("command", [
    "turn arc body 2 90 steps 4", "walk go body 2 lift nan", "walk go body 1 steps 6",
    "walk go body 2 lead up", "walk go body 2 swing 0 swing 12", "walk go body 2 stride 0",
    "walk go body 2\nphase walk2 walk body 1 1 walk",
    "phase stand wait body 1 1 still\ngait stand steps 4",
])
def test_invalid_gait_is_not_silently_ignored(command):
    with pytest.raises(ValueError):
        parse(BASE+command)


def test_legacy_score_retains_its_revision_and_gait_is_not_silently_lost():
    program = parse(BASE+"phase go walk body 2 1 walk")
    assert "gait" not in program.model_dump()["phases"][0]
    assert parse(expanded_source(program)).revision == program.revision
    route = read(EXAMPLES / "person.forge")
    with pytest.raises(ValueError, match="preview --body"):
        check_backend(route, "reference")
    with pytest.raises(ValueError, match="gait"):
        check_backend(route, "blockout")


def test_velocity_eases_and_feet_lift_before_travel():
    gait = Gait(steps=7)
    t = np.linspace(0, 1, 10001)
    _, distance, wave, weight, _ = gait.sample(t, 1)
    assert distance[[0,-1]] == pytest.approx([0,6])
    for signal in (distance, wave, weight):
        assert max(abs(np.diff(signal)[[0,-1]])) < .00001
    assert gait.first("l") == -gait.first("r")
    forward, rise = transfer(t)
    assert forward[[0,-1]] == pytest.approx([0,1])
    assert rise[[0,5000,-1]] == pytest.approx([0,1,0])
    assert max(forward[(rise<.04) & (t<.5)]) < .002


@pytest.mark.parametrize("angle", [90, -90])
@pytest.mark.parametrize("feet", [2,4])
def test_same_command_changes_heading_without_sliding_across_phase_joins(angle, feet):
    program = read(EXAMPLES / ("person.forge" if feet==2 else "dragon.forge"))
    if angle < 0:
        program = apply(program, exact_edit(program, "turn right 90 degrees in pivot"))
    times = np.linspace(0, 8, 961)
    home = np.array([[.2,-.3],[-.2,-.3],[.2,.4],[-.2,.4]])[:feet]
    route = plan(program,times,home,1.)
    actual = route.centre[:,None]+rotate(route.yaw[:,None],route.offsets)
    evidence = route.measure(actual)
    assert evidence["final_heading_deg"] == pytest.approx(angle)
    assert evidence["max_plant_slip_mm"] < 1e-7
    assert evidence["min_support"] == feet//2
    assert np.all(route.contact[[0,288,672,-1]])
    assert route.centre[-1] == pytest.approx([np.sign(angle)*2.7,2.7])
    assert route.centre[288] == pytest.approx(route.centre[672])


def test_dragon_solver_moves_head_and_tail_during_pivot():
    program = read(EXAMPLES / "dragon.forge")
    frames, report = quadruped(program, np.linspace(0,8,161))
    assert report["max_plant_error_mm"] < .01 and report["min_support"] >= 2
    def relative(i, name):
        return frames[i]["body"][:3,:3].T @ frames[i][name][:3,:3]
    for joint in ("head","tail8","elbow_l","knee_r"):
        assert not np.allclose(relative(0,joint),relative(80,joint))
    odd = apply(program,exact_edit(program,"set steps in enter to 5"))
    with pytest.raises(ValueError,match="even"):
        quadruped(odd,np.linspace(0,8,161))


def test_freezing_one_arm_fails_even_when_feet_and_root_keep_moving():
    rig = toy_warrior()["spec"]
    program = parse(BASE+"walk go body 2 steps 4 stride 0.5")
    clip = MotionClip.rest(rig,frames=121,fps=60)
    driven = coordinate_body(program,rig,clip)
    times = np.linspace(0,1,121)
    driven.root_translation[:,1] = -times
    from text2model_forge.articulation.motion import axis_angle_to_quat
    wave = program.phases[0].gait.sample(times, -1)[2]
    for name, sign in (("thigh_l",-1),("thigh_r",1)):
        driven.rotations[:,driven.joint_ids.index(name)] = axis_angle_to_quat([1,0,0],.45*sign*wave)
    before = audit_walk(program,rig,driven)
    assert before["passed"], before
    for joint in ("upper_arm_r","lower_arm_r","hand_r"):
        i = driven.joint_ids.index(joint)
        driven.rotations[:,i] = driven.rotations[0,i]
    after = audit_walk(program,rig,driven)
    assert not after["passed"] and "free arm" in after["issues"][0]


@pytest.mark.parametrize("kind", ["person", "dragon"])
def test_directions_work_offline_for_both_bodies(kind):
    from text2model_forge.asset_language.locomotion import directions

    template = read(EXAMPLES / f"{kind}.forge")
    request = ("Walk forward 6 steps in 2.4 seconds, turn left 90 degrees in 8 steps "
               "over 3.2 seconds, then walk 6 steps in 2.4 seconds.")
    program = directions(request, template)
    assert program.parts == template.parts
    assert [(p.gait,p.seconds) for p in program.phases] == [(p.gait,p.seconds) for p in template.phases]
    with pytest.raises(ValueError,match="unrecognized"):
        directions(request+" and jump", template)
    with pytest.raises(ValueError,match="plain ground"):
        directions(request, read(EXAMPLES / "armed.forge"))


def test_structured_directions_cannot_edit_the_body_or_skip_an_unresolved_action():
    from text2model_forge.asset_language.locomotion import directions

    template = read(EXAMPLES / "person.forge")
    class Model:
        unresolved = ""
        def request(self, response_model, **kwargs):
            return response_model(segments=[dict(action="turn", steps=8, seconds=3., degrees=-90.)],
                                  unresolved=self.unresolved)
    planner = Model()
    program = directions("a quarter turn to the right", template, lambda:(planner, "local"))
    assert program.phases[0].gait.turn == -90 and program.phases[0].gait.stride == 0
    assert program.parts == template.parts
    planner.unresolved = "roll"
    with pytest.raises(ValueError,match="unresolved"):
        directions("turn then roll", template, lambda:(planner,"local"))



def test_exported_root_moves_forward_and_keeps_world_anchors_with_offset_pelvis():
    from text2model_forge.asset_language.navigation import navigation_frame

    program = read(EXAMPLES / "person.forge")
    route = plan(program,np.linspace(0,8,481),[[.1,0],[-.1,0]],.9)
    origin = np.array([.02,-.07,.93])
    axes, offset = navigation_frame(route, origin)
    feet = np.zeros((481,2,3))
    feet[:,:,:2] = origin[:2] + route.offsets*[1,-1]
    delivered = feet @ axes.transpose(0,2,1) + offset[:,None]
    gltf_xz = delivered[:,:,[0,2]]-origin[[0,1]]*[1,-1]
    assert route.measure(gltf_xz)["max_plant_slip_mm"] < .001
    assert gltf_xz[-1].mean(axis=0) == pytest.approx([2.43,2.43])


def test_browser_preview_is_local_and_rejects_non_route_edits():
    from scripts.handling_studio import compile_route

    for code in ("turn pivot body 3 90 steps 8", "turn right 90 degrees in 8 steps over 3 seconds"):
        data, report = compile_route({"id":"@drake","code":code},{})
        assert data[:4] == b"glTF"
        assert abs(report["final_heading_deg"]) == pytest.approx(90.)
        assert report["min_support"] >= 2
    for key,code in [("../drake","walk 4 steps in 2 seconds"),("@drake","walk approach body 21"),
                     ("@drake","walk approach body 2\npart extra skin - - person green")]:
        with pytest.raises(ValueError):
            compile_route({"id":key,"code":code},{})


def test_short_directions_share_defaults_and_cannot_drop_other_verbs():
    from text2model_forge.asset_language.locomotion import directions

    for kind in ("dragon", "person"):
        base = read(EXAMPLES / f"{kind}.forge")
        p = directions("Walk, turn right, then walk again.", base)
        assert [a.gait.turn for a in p.phases] == [0, -90, 0]
        assert all(a.gait.steps == 6 for a in p.phases)
        assert directions("turn left 180°", base).phases[0].gait.steps == 10
        assert directions("walk for 3 seconds", base).phases[0].seconds == 3.
        with pytest.raises(ValueError, match="unrecognized"):
            directions("walk then jump", base)


def test_exported_gait_metadata_cannot_be_stripped_or_substituted():
    from text2model_forge.asset_language.bindings import verify_weapon_motion

    program = read(EXAMPLES / "person.forge")
    extra = dict(program_revision=program.revision,
                 gaits={p.id:p.gait.model_dump() for p in program.phases},
                 motion_phases=[p.model_dump(mode="json") for p in program.motion_phases()[0]])
    doc = {"animations":[{"name":program.asset, "extras":extra}]}
    verify_weapon_motion(program, doc)
    extra["gaits"]["pivot"]["turn"] = -90
    with pytest.raises(ValueError, match="gait"):
        verify_weapon_motion(program, doc)
    del extra["gaits"]
    with pytest.raises(ValueError, match="gait"):
        verify_weapon_motion(program, doc)


def test_carry_needs_the_matching_build_and_a_humanoid(tmp_path):
    from scripts.handling_studio import compile_route
    from text2model_forge.asset_language.navigation import _carry_route

    with pytest.raises(ValueError,match="fitted hand"):
        compile_route({"id":"@drake","code":"walk","carry":True},{})
    armed = read(EXAMPLES / "armed.forge")
    (tmp_path/"program.json").write_text(armed.model_dump_json())
    (tmp_path/"asset.glb").write_bytes(b"changed")
    (tmp_path/"build.json").write_text(json.dumps(dict(revision=armed.revision,asset_sha256="0"*64)))
    with pytest.raises(ValueError, match="verified"):
        _carry_route(read(EXAMPLES / "person.forge"), tmp_path)
    with pytest.raises(ValueError,match="plain ground"):
        _carry_route(armed, tmp_path)
