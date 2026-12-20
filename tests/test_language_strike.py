"""Held strikes must move the requested arm, not merely the torso."""

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world
from text2model_forge.asset_language.hand_fit import _local_surfaces
from text2model_forge.asset_language.strike import articulate_swings, measure_swing, windows
from text2model_forge.asset_language.syntax import parse


def _strike(side):
    program = parse(f'''asset 1 cut "Walk, strike, recover"
part body skin - - plate reference
part weapon rigid_held body hand_{side} sword steel
phase approach walk body 1 1 "Walk"
phase cut swing weapon 1.35 1 "Swing the sword"
phase recover wait body 1 1 "Hold"''')
    part = program.parts[-1]

    def joint(name, parent, xyz, kind="ball", **kwargs):
        return Joint(joint_id=name, parent_id=parent, kind=kind, confidence=1,
                     translation=xyz, rotation_xyzw=(0, 0, 0, 1), **kwargs)

    joints = [joint("pelvis", None, (0, 0, .9)), joint("chest", "pelvis", (0, 0, .4))]
    for label, sign in (("l", 1), ("r", -1)):
        joints.extend([
            joint(f"clavicle_{label}", "chest", (sign * .1, 0, .05),
                  axis=(sign, 0, 0), swing_limit=.35, twist_lower=-.52, twist_upper=.52),
            joint(f"upper_arm_{label}", f"clavicle_{label}", (sign * .095, 0, 0),
                  axis=(0, 0, -1), twist_lower=-1.4, twist_upper=1.4),
            joint(f"lower_arm_{label}", f"upper_arm_{label}", (0, 0, -.27), "revolute",
                  axis=(-1, 0, 0), lower=0, upper=2.61),
            joint(f"hand_{label}", f"lower_arm_{label}", (0, 0, -.26),
                  axis=(0, 0, -1), twist_lower=-.70, twist_upper=.70),
        ])
    rig = ArticulationSpec(family="humanoid", coordinate_system="right-handed z-up metres, front -y",
                           source_sha256="a" * 64, joints=joints)
    clip = MotionClip.rest(rig, 202, 60)
    clock = np.arange(clip.frames) / clip.fps
    frame = {"shaft": [0., -1., 0.], "hand_axis": [0., 0., -1.], "offset_m": [0., 0., -.085]}
    for label in ("l", "r"):
        clip.rotations[:, clip.joint_ids.index("lower_arm_" + label)] = axis_angle_to_quat([-1, 0, 0], .78)
    return program, part, rig, clip, clock, frame


def _measure(program, part, rig, clip, clock, frame):
    name, section = next(windows(program, part, clock))
    return measure_swing(name, section, part, rig, clip, clip_world(rig, clip), clock,
                         np.array(frame["offset_m"]), np.array(frame["shaft"]), .85, 1.8)


@pytest.mark.parametrize("side", ["l", "r"])
def test_frozen_arm_gets_hand_specific_strike_with_exact_phase_seams(side):
    program, part, rig, clip, clock, frame = _strike(side)
    solved, report = articulate_swings(rig, clip, program, part, frame)
    assert report[0]["source"] == "arm solve"
    outside = (clock <= 1) | (clock >= 2.35)
    np.testing.assert_allclose(solved.rotations[outside], clip.rotations[outside], atol=1e-10)
    np.testing.assert_array_equal(solved.root_translation, clip.root_translation)
    result = _measure(program, part, rig, solved, clock, frame)
    assert not result["reasons"]
    assert result["target_hand_travel_m"] > .7
    assert result["other_hand_travel_m"] == pytest.approx(0)
    assert result["grip_forward_of_chest_m"] > .4
    assert result["shaft_sweep_deg"] > 65
    assert result["wrist_range_deg"] > 30
    assert result["elbow_range_deg"] > 45
    assert result["attack_keys"] == 82


def test_already_articulated_arm_is_preserved_and_wrong_hand_refused():
    program, part, rig, clip, clock, frame = _strike("r")
    solved, _ = articulate_swings(rig, clip, program, part, frame)
    replay, report = articulate_swings(rig, solved, program, part, frame)
    assert report[0]["source"] == "authored arm"
    np.testing.assert_allclose(replay.rotations, solved.rotations, atol=1e-10)
    left, other, *_ = _strike("l")
    reasons = _measure(left, other, rig, replay, clock, frame)["reasons"]
    assert "target hand does not drive strike" in reasons


def test_torso_only_motion_cannot_qualify_as_a_swing():
    program, part, rig, clip, clock, frame = _strike("r")
    clip.rotations[:, 1] = axis_angle_to_quat([0, 0, 1], np.sin(12 * clock))
    result = _measure(program, part, rig, clip, clock, frame)
    assert result["shaft_sweep_deg"] > 60
    assert "elbow and wrist frozen during strike" in result["reasons"]
    assert "strike held too close to hip" in result["reasons"]
    assert "target hand does not drive strike" in result["reasons"]


def test_scored_hand_path_mirrors_and_rejects_a_frozen_or_misattached_blade():
    from text2model_forge.asset_language.program import WeaponMotion
    from text2model_forge.asset_language.weapon_path import solve_path
    from text2model_forge.asset_language.weapon_trace import measure

    trajectories = []
    for side in ("l", "r"):
        program, part, rig, clip, clock, frame = _strike(side)
        program = program.model_copy(update={"motion": WeaponMotion(part=part.id, profile="auto")})
        tilt = np.radians(20)
        frame["shaft"] = [0., -np.cos(tilt), -np.sin(tilt)]
        posed, report = solve_path(rig, clip, program, part, frame)
        assert report[0]["source"] == "weapon score"

        def readback(c, direction=1):
            return measure(program, rig, clip_world(rig, c), clock, np.array(frame["offset_m"]),
                           direction*np.array(frame["shaft"]), .85, dense=True)

        actual = readback(posed)
        assert not actual["reasons"], actual["worst"]
        assert "grip off scored path" in readback(clip)["reasons"]
        assert "blade off scored path" in readback(posed, -1)["reasons"]
        tip = np.array([s["tip_xyz_m"] for s in actual["samples"]])
        assert tip[65:120, 2].max() > tip[0, 2]+1.0
        assert tip[85:125, 1].min() < -1.1
        assert tip[95:130, 0].min() < -.4 and tip[75:130, 0].max() > .4
        trajectories.append(tip)
    np.testing.assert_allclose(trajectories[0]*[-1, 1, 1], trajectories[1], atol=1e-6)


def test_rehearsal_predicts_delivery_clock_and_refuses_stale_trace(tmp_path):
    import json

    from text2model_forge.asset_language.program import WeaponMotion
    from text2model_forge.asset_language.weapon_path import solve_path
    from text2model_forge.asset_language.weapon_trace import measure, rehearse

    program, part, rig, clip, _, frame = _strike("r")
    program = program.model_copy(update={"motion": WeaponMotion(part=part.id, profile="sword")})
    frame["shaft"] = [0., -np.cos(.35), -np.sin(.35)]
    posed, _ = solve_path(rig, clip, program, part, frame)
    delivered = posed.resampled(120)
    times = np.arange(delivered.frames)/120
    trace = measure(program, rig, clip_world(rig, delivered), times,
                    np.asarray(frame["offset_m"]), np.asarray(frame["shaft"]), .85, dense=True)
    (tmp_path/"program.json").write_text(program.model_dump_json())
    (tmp_path/"rig.json").write_text(rig.model_dump_json())
    (tmp_path/"grip-hand.json").write_text(json.dumps({"grip_frame": frame}))
    path = tmp_path/"weapon-path.json"
    path.write_text(json.dumps(trace))
    clip.save(tmp_path/"score-base.npz")
    result = rehearse(program, tmp_path)
    assert result["keyframes"] == delivered.frames
    assert result["beats"] == trace["beats"]

    from text2model_forge.asset_language.program import Patch, apply
    from text2model_forge.asset_language.syntax import parse_patch
    from text2model_forge.asset_language.weapon_tuning import sweep

    edited = apply(program, parse_patch(
        f"from {program.revision}\ntrack cut weapon grip.forward arm 0 0 .4 .4 .65 .4 1 0"
    ))
    chosen, trial = sweep(edited, tmp_path, "cut", "grip.forward", [.4, .65], [0, .03, 150])
    scores = trial["tuning"]["trials"]
    assert scores[-1]["reasons"] and trial["tuning"]["patch"]
    assert chosen == apply(edited, Patch.model_validate(trial["tuning"]["patch"]))
    assert trial["mean_loss"] == min(t["mean_loss"] for t in scores if not t["reasons"])
    assert "composed_target" in trial["beats"][0]
    assert chosen.parts == edited.parts and chosen.motion == edited.motion
    with pytest.raises(ValueError, match="interior"):
        sweep(edited, tmp_path, "cut", "grip.forward", [0.], [0])
    with pytest.raises(ValueError, match="support"):
        rehearse(apply(edited, parse_patch(f"from {edited.revision}\ntrack cut body stance.stagger leg 0 .4 1 .4")),
                 tmp_path)
    trace["revision"] = "0"*64
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="different builds"):
        rehearse(program, tmp_path)


def test_dense_attack_skinning_agrees_with_direct_weighted_transforms():
    rng = np.random.default_rng(219)
    vertices = np.column_stack((rng.normal(size=(87, 3)), np.ones(87)))
    joints = rng.integers(0, 9, size=(87, 4))
    weights = rng.dirichlet(np.ones(4), size=87)
    matrices = rng.normal(size=(163, 9, 4, 4))
    matrices[:, :, 3] = [0, 0, 0, 1]
    blocks = list(_local_surfaces(vertices, joints, weights, matrices, []))
    direct = np.einsum("tnkij,nk,nj->tni", matrices[:, joints, :3], weights, vertices)
    np.testing.assert_allclose(blocks, direct, atol=2e-6)
