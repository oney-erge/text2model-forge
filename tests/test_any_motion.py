"""Contracts and behaviour of the any-asset, any-motion kernel (plan §4)."""
import math

import numpy as np
import pytest
from pydantic import ValidationError

from text2model_forge.articulation.behaviour import (ClothBehaviour, RigidHeldBehaviour, confirm_part, estimate_mass,
                                                     MATERIALS, region_digest)
from text2model_forge.articulation.blend_import import clip_from_poses, joint_named_overrides
from text2model_forge.articulation.compose import Binding, animate, proximity_weights, typed_binding
from text2model_forge.articulation.contracts import ArticulationSpec, Joint, MotionProgram, Part, StrikePredicate
from text2model_forge.articulation.director import (Asset, CurlFingers, DirectorProposal, DirectorState, ScaleAmplitude,
                                                    SetRootOffset, apply_operation, preset_proposer, realise_clip,
                                                    run_director)
from text2model_forge.articulation.ik import curl_fingers, two_bone_ik
from text2model_forge.articulation.joint_fit import centre_joints
from text2model_forge.articulation.metrics import calibrate, measure
from text2model_forge.articulation.motion import (MotionClip, axis_angle_to_quat, clip_world, matrix_to_quat, quat_to_matrix,
                                                  rest_world, rotation_6d, rotation_6d_to_quat, swing_twist)
from text2model_forge.articulation.physics import build_soft_body, colour_pairs, simulate_soft_bodies, tethers
from text2model_forge.articulation.roles import classify_rules, compile_program
from text2model_forge.articulation.skeletons import (FAMILIES, finger_support, fit_template, normalize_bone_name,
                                                     required_level, template)
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.articulation.voxel_binding import voxel_weights, voxelize


@pytest.fixture(scope="module")
def warrior():
    return toy_warrior()


def test_behaviour_must_match_part_kind_and_name_known_joints(warrior):
    spec = warrior["spec"]
    sword = RigidHeldBehaviour(socket_joint_id="hand_r", grip_point=(0, 0, 1), grip_axis=(0, 1, 0))
    with pytest.raises(ValidationError, match="implies kind rigid"):
        Part(part_id="sword", kind="deformable", confidence=0.5, behaviour=sword)
    bad = RigidHeldBehaviour(socket_joint_id="tentacle", grip_point=(0, 0, 1), grip_axis=(0, 1, 0))
    with pytest.raises(ValidationError, match="unknown joints"):
        ArticulationSpec.model_validate({**spec.model_dump(), "parts": [
            Part(part_id="sword", kind="rigid", confidence=0.5, behaviour=bad).model_dump()]})
    with pytest.raises(ValidationError, match="unit vector"):
        RigidHeldBehaviour(socket_joint_id="hand_r", grip_point=(0, 0, 1), grip_axis=(0, 2, 0))
    with pytest.raises(ValidationError):
        ClothBehaviour(pin_joint_ids=["chest"], stretch=0.9)


def test_geometry_confirms_thin_cloth_and_one_piece_props_only(warrior):
    v, f = warrior["vertices"], warrior["faces"]
    spec = warrior["spec"]
    joints = {j.joint_id: p for j, p in zip(spec.joints, rest_world(spec)[:, :3, 3])}
    cape = spec.parts[1].behaviour
    ok = confirm_part("cape", cape, v, f, warrior["part_masks"]["cape"], joint_positions=joints,
                      pin_mask=warrior["pin_masks"]["cape"])
    assert ok.status == "confirmed", ok.reasons
    # A chunk of torso is thick: declaring it cloth must not confirm. (A blade is geometrically a thin
    # slab too, which is why the semantic call belongs to the typer and geometry only refutes.)
    body = ~(warrior["part_masks"]["sword"] | warrior["part_masks"]["cape"])
    torso = body & (v[:, 2] > 1.15) & (v[:, 2] < 1.4) & (np.abs(v[:, 0]) < 0.17)
    wrong = confirm_part("torso", cape, v, f, torso, joint_positions=joints, pin_mask=torso)
    assert wrong.status == "unknown" and any("thin" in r for r in wrong.reasons)
    mass = estimate_mass(v, f, warrior["part_masks"]["sword"], MATERIALS["steel"])
    assert 0.5 < mass["mass_kg"] < 20
    assert len(region_digest(warrior["part_masks"]["sword"])) == 64


def test_templates_cover_every_family_and_levels_nest():
    for family in FAMILIES:
        sizes = [len(template(family, level)) for level in ("L1", "L2", "L3")]
        assert sizes == sorted(sizes)
    humanoid = {d.name for d in template("humanoid", "L2")}
    assert {"index_03_l", "thumb_01_r", "toe_l", "jaw"} <= humanoid
    assert not {"index_01_l"} & {d.name for d in template("humanoid", "L1")}
    dragon = {d.name for d in template("dragon", "L2")}
    assert {"wing_digit_1_02_l", "tail_10", "neck_04"} <= dragon


@pytest.mark.parametrize("name,expected", [
    ("mixamorig:LeftForeArm", "lower_arm_l"), ("mixamorig:Spine1", "spine_02"), ("mixamorig:RightToeBase", "toe_r"),
    ("DEF-thigh.R", "thigh_r"), ("spine_03", "chest"), ("LeftEar", "ear_l"), ("Cape_01", None), ("root", None),
])
def test_bone_names_normalise_to_the_vocabulary(name, expected):
    assert normalize_bone_name(name) == expected


def test_request_words_choose_the_detail_level():
    assert required_level("open three fingers of the hand holding the hammer") == "L2"
    assert required_level("walk forward") == "L1"
    assert required_level("blink both eyes") == "L3"


def test_joint_named_rigs_are_detected():
    names = ["hips", "shoulder_l", "elbow_l", "wrist_l", "hand_l", "hip_l", "knee_l", "ankle_l", "foot_l"]
    overrides = joint_named_overrides(names)
    assert overrides["shoulder_l"] == "upper_arm_l" and overrides["ankle_l"] == "foot_l" and overrides["foot_l"] == "toe_l"
    assert joint_named_overrides(["Hips", "LeftArm"]) == {}


def test_quaternion_helpers_round_trip():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(q[:, 3:4] < 0, -q, q)
    assert np.allclose(matrix_to_quat(quat_to_matrix(q)), q, atol=1e-9)
    assert np.allclose(np.abs(np.sum(rotation_6d_to_quat(rotation_6d(q)) * q, axis=1)), 1.0, atol=1e-9)
    swing, twist = swing_twist(axis_angle_to_quat(np.array([0, 0, 1.0]), np.array(0.7)), np.array([0, 0, 1.0]))
    assert abs(float(swing)) < 1e-9 and math.isclose(float(twist), 0.7, abs_tol=1e-9)


def test_blender_pose_matrices_convert_to_the_same_world_motion():
    names, parents = ["root", "arm", "hand"], [-1, 0, 1]
    heads = np.array([[0, 0, 1.0], [0.2, 0, 1.0], [0.5, 0, 1.0]])
    rest = np.tile(np.eye(4), (3, 1, 1))
    rest[:, :3, 3] = heads
    spec = ArticulationSpec(source_sha256="a" * 64, family="test", coordinate_system="z-up", joints=[
        Joint(joint_id=n, parent_id=names[p] if p >= 0 else None, kind="ball", confidence=1,
              translation=tuple(heads[i] - (heads[p] if p >= 0 else 0)), rotation_xyzw=(0, 0, 0, 1))
        for i, (n, p) in enumerate(zip(names, parents))])
    angle = np.linspace(0, 1.2, 5)
    poses = np.tile(rest, (5, 1, 1, 1))
    rot = quat_to_matrix(axis_angle_to_quat(np.tile([0, 0, 1.0], (5, 1)), angle))
    poses[:, 1, :3, :3] = rot
    poses[:, 2, :3, :3] = rot
    poses[:, 2, :3, 3] = heads[1] + np.einsum("tij,j->ti", rot, heads[2] - heads[1])
    clip = clip_from_poses(names, parents, rest, poses, fps=24, name="swing", source="test")
    world = clip_world(spec, clip)
    assert np.allclose(world[..., :3, 3], poses[..., :3, 3], atol=1e-9)


def test_typed_binding_keeps_props_rigid_and_untyped_weights_bend_them(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    typed = typed_binding(spec, v, f, warrior["part_masks"])
    animated = animate(spec, v, f, typed, warrior["clips"]["attack"], part_masks=warrior["part_masks"],
                       pin_masks=warrior["pin_masks"])
    report = measure(animated, program=warrior["programs"]["attack"]).by_key()
    assert report["rigidity_residual:sword"].worst_value < 1e-9
    assert report["socket_drift:sword"].worst_value < 1e-9
    assert report["pin_drift:cape"].worst_value < 1e-9
    assert report["rest_identity"].worst_value < 1e-9
    plain = Binding.from_dense(spec, proximity_weights(spec, rest_world(spec), v), [j.joint_id for j in spec.joints])
    untyped = animate(spec.model_copy(update={"parts": []}), v, f, plain, warrior["clips"]["attack"], physics=False)
    untyped.spec, untyped.part_masks, untyped.pin_masks = spec, warrior["part_masks"], warrior["pin_masks"]
    bad = measure(untyped, program=warrior["programs"]["attack"]).by_key()
    assert bad["rigidity_residual:sword"].verdict == "fail"
    assert bad["stretch_share:cape"].worst_value > report["stretch_share:cape"].worst_value


def test_uncalibrated_signals_never_pass_and_calibration_separates(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    typed = typed_binding(spec, v, f, warrior["part_masks"])
    animated = animate(spec, v, f, typed, warrior["clips"]["attack"], part_masks=warrior["part_masks"],
                       pin_masks=warrior["pin_masks"])
    report = measure(animated, program=warrior["programs"]["attack"])
    assert all(s.verdict in {"fail", "unknown"} for s in report.signals)
    good = [report] * 6
    worse = []
    for _ in range(6):
        clone = measure(animated, program=warrior["programs"]["attack"])
        for s in clone.signals:
            if s.name == "rigidity_residual":
                s.per_frame = s.per_frame + 0.05
        worse.append(clone)
    thresholds = calibrate(good, worse)
    assert thresholds.entries["rigidity_residual"].calibrated


def test_strike_predicate_needs_a_strike(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    typed = typed_binding(spec, v, f, warrior["part_masks"])
    program = MotionProgram(rig_sha256="a" * 64, action="attack", duration_seconds=1.2,
                            predicates=[StrikePredicate(effector_id="hand_r")])
    hit = measure(animate(spec, v, f, typed, warrior["clips"]["attack"], physics=False), program=program)
    still = measure(animate(spec, v, f, typed, MotionClip.rest(spec, frames=36), physics=False), program=program)
    assert hit.predicates[0]["satisfied"] is True
    assert still.predicates[0]["satisfied"] is False


def test_cloth_solver_holds_rest_without_gravity_and_tethers_limit_sag(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    world = rest_world(spec)
    body = build_soft_body("cape", spec.parts[1].behaviour, v, f, warrior["part_masks"]["cape"],
                           warrior["pin_masks"]["cape"], spec, world)
    for colour in body.edge_colours:
        pairs = body.edges[colour]
        assert len(np.unique(pairs)) == 2 * len(pairs)  # each class is vertex-disjoint
    anchor, length = tethers(body.rest, body.edges, body.pinned)
    assert np.all(length[body.pinned] == 0) and np.all(np.isfinite(length))
    clip = clip_world(spec, MotionClip.rest(spec, frames=8))
    result = simulate_soft_bodies([body], clip, world, 30.0)["cape"]
    distance = np.linalg.norm(result - result[:, body.tether_anchor], axis=2)
    assert np.all(distance <= body.tether_length[None] * 1.02 + 1e-9)
    assert np.allclose(result[:, body.pinned], body.rest[body.pinned], atol=1e-9)


def test_surface_projector_does_not_move_pins(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    world = rest_world(spec)
    body = build_soft_body("cape", spec.parts[1].behaviour, v, f, warrior["part_masks"]["cape"],
                           warrior["pin_masks"]["cape"], spec, world)
    clip = clip_world(spec, MotionClip.rest(spec, frames=3))
    bound = float(body.rest[:, 1].min())

    def project(position, free, frame, fraction):
        position[free, 1] = np.maximum(position[free, 1], bound)
        return position

    result = simulate_soft_bodies([body], clip, world, 30.0, settle_seconds=0.05,
                                  surface_projectors={"cape": project})["cape"]
    assert np.all(result[:, ~body.pinned, 1] >= bound)
    assert np.allclose(result[:, body.pinned], body.rest[body.pinned], atol=1e-9)


def test_greedy_colouring_is_proper():
    pairs = np.array([[0, 1], [1, 2], [2, 0], [2, 3]])
    colours = colour_pairs(pairs, 4)
    for members in colours:
        assert len(np.unique(pairs[members])) == 2 * len(members)
    assert sum(len(c) for c in colours) == len(pairs)


def test_two_bone_ik_reaches_and_respects_the_hinge(warrior):
    spec = warrior["spec"]
    clip = MotionClip.rest(spec, frames=3)
    world = clip_world(spec, clip)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    foot = world[:, index["foot_l"], :3, 3]
    target = foot + np.array([0.0, -0.1, 0.15])
    solved = two_bone_ik(clip, spec, "foot_l", target, np.ones(3))
    reached = clip_world(spec, solved)[:, index["foot_l"], :3, 3]
    assert np.linalg.norm(reached - target, axis=1).max() < 1e-3
    knee = spec.joint("calf_l")
    _, twist = swing_twist(solved.rotations[:, solved.joint_ids.index("calf_l")], np.asarray(knee.axis))
    assert np.all((twist >= knee.lower - 1e-9) & (twist <= knee.upper + 1e-9))


def test_director_applies_bounded_operations_and_never_relaxes(warrior):
    spec = warrior["spec"]
    state = DirectorState(spec=spec, base_clip=warrior["clips"]["attack"])
    louder = apply_operation(state, ScaleAmplitude(group="arm_r", factor=1.5), height=1.8)
    with pytest.raises(ValueError, match="cumulative amplitude"):
        apply_operation(apply_operation(louder, ScaleAmplitude(group="arm_r", factor=1.5), height=1.8),
                        ScaleAmplitude(group="arm_r", factor=1.5), height=1.8)
    with pytest.raises(ValidationError):
        ScaleAmplitude(group="arm_r", factor=3.0)
    lifted = apply_operation(state, SetRootOffset(dz_fraction=0.05), height=1.8)
    assert realise_clip(lifted).root_translation[0, 2] > realise_clip(state).root_translation[0, 2]
    with pytest.raises(ValueError, match="unknown finger"):
        apply_operation(state, CurlFingers(joint_ids=["index_01_l"], angle=1.0), height=1.8)


def test_director_loop_keeps_only_measured_improvements(warrior):
    asset = Asset(vertices=warrior["vertices"], faces=warrior["faces"], part_masks=warrior["part_masks"],
                  pin_masks=warrior["pin_masks"])
    calls = []

    def bad_then_unhelpful(state, report, history):
        calls.append(len(history))
        if len(history) == 0:
            return DirectorProposal(diagnosis="cites nothing", cause="x", evidence_ids=["invented"],
                                    operation=ScaleAmplitude(group="arm_r", factor=1.2))
        return DirectorProposal(diagnosis="make it worse", cause="predicate:strike", evidence_ids=["predicate:strike"],
                                operation=ScaleAmplitude(group="arm_r", factor=0.5))

    result = run_director(asset, DirectorState(spec=warrior["spec"], base_clip=warrior["clips"]["attack"]),
                          program=warrior["programs"]["attack"], proposer=bad_then_unhelpful, budget=4)
    outcomes = [h["outcome"] for h in result.history]
    assert outcomes[0] == "rejected"
    assert result.best_report.score() <= result.initial_score + 1e-9
    assert any(e["cause"] in {"x", "predicate:strike"} for e in result.escalations) or "kept" not in outcomes
    preset = preset_proposer(asset)
    assert preset is not None


def test_compiler_turns_requests_into_predicates_on_real_joints(warrior):
    spec = warrior["spec"]
    program, _ = compile_program(classify_rules("walk forward", spec), spec)
    assert {p.kind for p in program.predicates} >= {"gait", "loop"}
    assert set(program.predicates[0].effector_ids) == {"foot_l", "foot_r"}
    attack, _ = compile_program(classify_rules("swing the sword", spec), spec)
    assert attack.predicates[0].kind == "strike" and attack.predicates[0].effector_id == "hand_r"
    compiled = classify_rules("open three fingers of the hand holding the sword", spec)
    assert compiled.action == "fingers" and compiled.finger_count == 3 and compiled.held_part_id == "sword"
    program, notes = compile_program(compiled, spec)
    assert any("finger joints" in n for n in notes)  # L1 hands have no fingers: said, not faked


def test_finger_curls_move_only_named_fingers():
    landmarks = {"pelvis": (0, 0, 1.0), "spine_01": (0, 0, 1.1), "spine_02": (0, 0, 1.2), "chest": (0, 0, 1.3),
                 "neck": (0, 0, 1.5), "head": (0, 0, 1.6), "clavicle_r": (-0.05, 0, 1.45), "upper_arm_r": (-0.2, 0, 1.45),
                 "lower_arm_r": (-0.4, 0, 1.45), "hand_r": (-0.6, 0, 1.45)}
    for k, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        for s in (1, 2, 3):
            landmarks[f"{finger}_0{s}_r"] = (-0.62 - 0.03 * s, -0.04 + 0.02 * k, 1.45)
    defs = [d for d in template("humanoid", "L2") if d.name in landmarks]
    spec, _ = fit_template(defs, {k: np.array(v) for k, v in landmarks.items()}, source_sha256="b" * 64,
                           family="humanoid", level="L2")
    clip = MotionClip.rest(spec, frames=10)
    curled = curl_fingers(clip, spec, ["index_02_r", "index_03_r"], 1.0)
    moved = {j for j in curled.joint_ids if not np.allclose(curled.rotations[:, curled.joint_ids.index(j)],
                                                             clip.rotations[:, clip.joint_ids.index(j)])}
    assert moved == {"index_02_r", "index_03_r"}


def test_finger_support_counts_separate_fingers():
    from text2model_forge.articulation.synthetic import _tube

    blocks, faces, offset = [], [], 0
    palm_v, palm_f = _tube(np.array([0, 0, 0.0]), np.array([0, 0, 0.5]), 0.12)
    blocks.append(palm_v), faces.append(palm_f)
    offset += len(palm_v)
    for k in range(5):
        v, f = _tube(np.array([-0.1 + 0.05 * k, 0, 0.55]), np.array([-0.1 + 0.05 * k, 0, 1.0]), 0.015)
        blocks.append(v), faces.append(f + offset)
        offset += len(v)
    result = finger_support(np.concatenate(blocks), np.concatenate(faces), np.zeros(3), np.array([0, 0, 1.0]))
    assert result["status"] == "separable" and result["fingers"] == 5
    mitten = finger_support(palm_v, palm_f, np.zeros(3), np.array([0, 0, 1.0]))
    assert mitten["status"] in {"fused", "unknown"}


def test_joint_fit_pulls_an_offset_skeleton_back_inside(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    root = spec.joints[0]
    shifted = ArticulationSpec.model_validate({**spec.model_dump(), "joints": [
        {**j.model_dump(), "translation": tuple(np.asarray(j.translation) + ([0, -0.08, 0] if j.joint_id == root.joint_id else 0))}
        for j in spec.joints]})
    fitted, report = centre_joints(shifted, v, f, resolution=64)
    before = np.abs(rest_world(shifted)[:, 1, 3] - rest_world(spec)[:, 1, 3]).mean()
    after = np.abs(rest_world(fitted)[:, 1, 3] - rest_world(spec)[:, 1, 3]).mean()
    assert after < 0.5 * before, report


def test_voxel_weights_do_not_leak_between_legs(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    grid = voxelize(v, f, 48)
    assert grid["solid"].sum() > 0
    weights, report = voxel_weights(spec, v, f, resolution=48)
    assert np.allclose(weights.sum(axis=1), 1.0)
    names = [j.joint_id for j in spec.joints]
    left_shin = (v[:, 0] > 0.08) & (v[:, 2] < 0.45) & (v[:, 2] > 0.15)
    assert weights[left_shin][:, names.index("calf_r")].max() < 0.05


def test_import_reads_sides_from_the_body_not_the_names() -> None:
    # Reviewer, 5 December: Forge's short-biped rig names its -X limbs "_l" while it faces -Y.
    from text2model_forge.articulation.blend_import import anatomical_sides
    from text2model_forge.articulation.contracts import Joint

    def joints(names_and_x):
        return [Joint(joint_id=name, parent_id=None if n == 0 else "hips", translation=(0.0, 0.0, 0.0),
                      rotation_xyzw=(0.0, 0.0, 0.0, 1.0), semantic=semantic, kind="ball", confidence=0.8,
                      side=semantic[-1] if semantic[-2:] in ("_l", "_r") else None)
                for n, (name, semantic, _) in enumerate(names_and_x)]

    rig = [("hips", "pelvis", 0.0), ("hip_l", "thigh_l", -0.1), ("hip_r", "thigh_r", 0.1),
           ("wrist_l", "hand_l", -0.3), ("wrist_r", "hand_r", 0.3)]
    heads = np.array([[x, 0.0, 1.0] for _, _, x in rig])
    fixed, swapped = anatomical_sides(joints(rig), heads, np.array([0.0, -1.0, 0.0]))
    assert swapped and {j.joint_id: j.semantic for j in fixed}["hip_l"] == "thigh_r"
    assert {j.joint_id: j.side for j in fixed}["wrist_l"] == "r" and fixed[0].semantic == "pelvis"
    # The same rig facing +Y is anatomical as named: nothing changes.
    same, swapped = anatomical_sides(joints(rig), heads, np.array([0.0, 1.0, 0.0]))
    assert not swapped and [j.semantic for j in same] == [s for _, s, _ in rig]


def _helper_root_export(tmp_path):
    """A 3-bone body plus a 2-bone IK controller chain that is its own root (as in Quaternius's animal rigs)."""
    import json as _json

    names = ["Body", "Back", "Head", "IKFoot", "FootTip"]
    parents = [-1, 0, 1, -1, 3]
    heads = np.array([[0, 0, 1.0], [0, 0, 1.3], [0, 0, 1.6], [0.5, 0, 0.1], [0.5, 0, 0.0]])
    tails = heads + np.array([0, 0, 0.3])
    rest = np.tile(np.eye(4), (5, 1, 1))
    rest[:, :3, 3] = heads
    weights = np.zeros((4, 5))
    weights[0, 0], weights[1, 1], weights[2, 2], weights[3, 3] = 1.0, 1.0, 1.0, 1.0      # the last vertex follows the controller
    poses = np.tile(rest, (6, 1, 1, 1))
    poses[:, 3, 2, 3] += np.linspace(0, 0.2, 6)                 # the controller lifts; the main chain is baked and still
    path = tmp_path / "animal.npz"
    np.savez(path, vertices=np.zeros((4, 3)), faces=np.zeros((0, 3), dtype=int), bone_names=np.array(names),
             bone_parents=np.array(parents), bone_heads=heads, bone_tails=tails, bone_rest=rest, bone_deform=np.ones(5, bool),
             weights=weights, fps=np.array(24.0), action_0=poses)
    path.with_suffix(".json").write_text(_json.dumps({"actions": [{"key": "action_0", "name": "Walk"}]}), encoding="utf-8")
    return path


def test_unweighted_helper_bones_under_the_root_are_dropped(tmp_path):
    # Quaternius's animals keep IK pole targets under the main root; no vertex follows them and they swing below the
    # floor (board review, 9 December: they made 115 of 152 animal takes fail "below_ground").
    import json as _json

    from text2model_forge.articulation.blend_import import load_export

    names = ["Body", "Back", "Head", "PoleTarget"]
    parents = [-1, 0, 1, 0]
    heads = np.array([[0, 0, 1.0], [0, 0, 1.3], [0, 0, 1.6], [0.5, 0, -0.2]])
    rest = np.tile(np.eye(4), (4, 1, 1))
    rest[:, :3, 3] = heads
    weights = np.zeros((3, 4))
    weights[0, 1], weights[1, 2], weights[2, 1] = 1.0, 1.0, 1.0          # Body and PoleTarget carry no skin
    path = tmp_path / "animal.npz"
    np.savez(path, vertices=np.zeros((3, 3)), faces=np.zeros((0, 3), dtype=int), bone_names=np.array(names),
             bone_parents=np.array(parents), bone_heads=heads, bone_tails=heads + [0, 0, 0.3], bone_rest=rest,
             bone_deform=np.ones(4, bool), weights=weights, fps=np.array(24.0), action_0=np.tile(rest, (4, 1, 1, 1)))
    path.with_suffix(".json").write_text(_json.dumps({"actions": [{"key": "action_0", "name": "Walk"}]}), encoding="utf-8")
    assert [j.joint_id for j in load_export(path, family="quadruped")["spec"].joints] == names     # kept by default
    out = load_export(path, family="quadruped", drop_unweighted_leaves=True)
    # The pole target goes; then the skinless "Body" root has one child left, which becomes the root.
    assert [j.joint_id for j in out["spec"].joints] == ["Back", "Head"]
    assert out["spec"].joints[0].parent_id is None
    assert out["clips"]["Walk"].rotations.shape[1] == 2 and out["weights"].shape == (3, 2)


def test_main_root_only_keeps_the_baked_chain_and_folds_controller_weights(tmp_path):
    from text2model_forge.articulation.blend_import import load_export

    path = _helper_root_export(tmp_path)
    with pytest.raises(ValidationError):                         # by default a second root is still refused
        load_export(path, family="quadruped")
    out = load_export(path, family="quadruped", main_root_only=True)
    assert [j.joint_id for j in out["spec"].joints] == ["Body", "Back", "Head"]
    assert out["clips"]["Walk"].rotations.shape[1] == 3
    assert out["weights"].shape == (4, 3)
    assert np.allclose(out["weights"].sum(axis=1), 1.0)           # no vertex is left without a bone
    assert out["weights"][3, 0] == 1.0                            # the controller's vertex went to the nearest kept bone (Body)
