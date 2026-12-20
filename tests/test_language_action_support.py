"""Measured boot contact from the last walk plant through attack, flight and recovery."""

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip
from text2model_forge.articulation.synthetic import attack_clip, toy_warrior, walk_clip
from text2model_forge.asset_language import ground_skin, walk_contact
from text2model_forge.asset_language.action_support import _jump
from text2model_forge.asset_language.syntax import parse


def test_cached_sole_measurements_match_full_linear_skinning_with_repeated_slots():
    rng = np.random.default_rng(1234)
    vertices = np.column_stack((rng.normal(size=(57, 3)), np.ones(57)))
    joints = rng.integers(0, 5, size=(57, 4))
    weights = rng.random((57, 4))
    weights[:, -1] = 0.0
    weights /= weights.sum(axis=1)[:, None]
    sole = vertices[:, 2] <= np.quantile(vertices[:, 2], 0.15)
    foot = walk_contact.FootSurface("boot", vertices, joints, weights, sole)
    skin = rng.normal(size=(129, 5, 4, 4))
    posed = np.einsum("tnkij,nk,nj->tni", skin[:, joints, :3], weights, vertices)
    centers, lowest = foot.observe(skin)
    np.testing.assert_allclose(centers, posed[:, sole].mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(lowest, posed[:, :, 2].min(axis=1), atol=1e-12)


def _performance(monkeypatch, hand_side="r", score=""):
    rig = toy_warrior()["spec"]
    clip = MotionClip.rest(rig, frames=241, fps=60)
    walk = walk_clip(rig, frames=61, fps=60, amplitude=0.6)
    clip.rotations[:61] = walk.rotations
    clip.root_translation[:61] = walk.root_translation
    clip.root_translation[61:, :2] = walk.root_translation[-1, :2]
    clip.rotations[60:121] = attack_clip(rig, frames=61, fps=60).rotations
    clip.root_translation[60:121, 0] += 0.055 * np.sin(np.linspace(0, 2 * np.pi, 61))
    clip.root_translation[145:186, 2] = 0.17 * np.sin(np.linspace(0, np.pi, 41)) ** 2
    program = parse(
        'asset 1 traveler "Go forward, strike, jump, settle."\n'
        'part body skin - - "traveler" reference\n'
        f"part blade rigid_held body hand_{hand_side} sword steel\n"
        'phase approach walk body 1 1 "Walk forward"\n'
        'phase strike swing blade 1 1 "Swing"\n'
        'phase leap jump body 1.5 1 "Jump"\n'
        'phase settle wait body 0.5 1 "Wait"\n'
        + score
    )
    points, owners = [[0, 0, 1.8, 1]], [0]
    for side, x in (("l", 0.12), ("r", -0.12)):
        for lateral, forward in ((-0.02, -0.1), (0.02, -0.1), (0.0, 0.02)):
            points.append([x + lateral, forward, 0.0, 1.0])
            owners.append(clip.joint_ids.index("foot_" + side))
    arrays = [(np.array(points), np.array(owners)[:, None], np.ones((len(points), 1)))]
    # The floor measurer accepts the four standard GLB influence slots.
    arrays = [
        (p, np.repeat(j, 4, axis=1), np.pad(w, ((0, 0), (0, 3)))) for p, j, w in arrays
    ]
    for module in (ground_skin, walk_contact):
        monkeypatch.setattr(module, "skin_primitives", lambda *_: arrays)
    return rig, clip, program


def test_walk_to_strike_and_jump_to_wait_share_anchors_and_keep_the_weapon_motion(
    monkeypatch,
):
    rig, clip, program = _performance(monkeypatch)

    solved, report = walk_contact.plant_walk(b"", rig, clip, program)
    delivered, ground = ground_skin.ground_skin(b"", rig, solved, program)
    assert "strike_stances" not in report
    replay = delivered.resampled(240)
    measured = walk_contact.measure_walk_contacts(b"", rig, replay, report["windows"])
    assert any(w["start_s"] < 1 and w["end_s"] > 2 for w in report["windows"])
    assert sum(w["end_s"] == 4 for w in report["windows"]) == 2
    assert measured["max_slip_m"] < 0.001
    assert measured["max_clearance_error_m"] < 0.001
    assert ground["max_interpolated_penetration_after_m"] == 0
    jump = ground["jumps"][0]
    assert jump["landed"] and 0.2 < jump["airborne_s"] < 0.6
    assert jump["peak_lower_sole_clearance_m"] > 0.1
    assert jump["end_sole_clearance_error_m"] < 0.001
    np.testing.assert_allclose(
        solved.root_translation[:, :2], clip.root_translation[:, :2]
    )
    arm = clip.joint_ids.index("upper_arm_r")
    np.testing.assert_allclose(
        delivered.rotations[::2, arm], clip.rotations[:, arm], atol=1e-10
    )


@pytest.mark.parametrize("side,lead", [("r", 1), ("l", 0)])
def test_scored_strike_steps_onto_weapon_side_and_drives_with_bent_knees(
    monkeypatch, side, lead
):
    rig, clip, program = _performance(
        monkeypatch,
        side,
        "motion blade auto\n"
        "beat strike load 0.30 grip 0.8 0.3 0.1 aim 0.2 -0.4 0.9 turn -25 sink 0.05 lean 5\n"
        "beat strike cut 0.55 grip 0.2 1.1 -0.3 aim 0 0.8 -0.6 turn 30 sink 0.1 lean 12\n",
    )
    solved, report = walk_contact.plant_walk(b"", rig, clip, program)
    feet, _ = walk_contact.foot_surfaces(b"", rig)
    _, soles, _ = walk_contact._observe(feet, rig, solved)
    load, cut = 78, 93
    # The advancing boot must settle before the cut, the support boot stays locked.
    assert soles[cut, lead, 1] < soles[cut, 1 - lead, 1] - 0.25
    assert solved.contacts[60:121, 1 - lead].all()
    assert solved.contacts[load:121].all()
    assert report["after_ik"]["max_slip_m"] < 0.001
    assert report["after_ik"]["max_clearance_error_m"] < 0.001
    (stance,) = report["strike_stances"]
    assert stance["lead_foot"] == "foot_" + side
    assert stance["support_foot"] == feet[1 - lead].name
    assert stance["support_planted"]
    assert stance["lead_ahead_m"] == pytest.approx(
        soles[cut, 1 - lead, 1] - soles[cut, lead, 1]
    )
    assert stance["peak_lead_knee_flexion_deg"] > 30
    assert stance["forward_drive_m"] > 0.05
    root = solved.root_translation
    shift = root - clip.root_translation
    assert shift[cut, 1] < shift[load, 1] - 0.05
    assert (1 - 2 * lead) * (shift[cut, 0] - shift[load, 0]) > 0.04
    assert root[cut, 2] < root[load, 2] - 0.02
    assert np.abs(np.diff(root[55:125], axis=0)).max() < 0.03
    np.testing.assert_allclose(shift[[0, 120, 240], :2], 0, atol=1e-7)
    _, jump = ground_skin.ground_skin(b"", rig, solved, program)
    assert jump["jumps"][0]["landed"]


def test_no_jump_is_invented_from_a_single_raised_boot():
    times = np.linspace(0.0, 1.5, 91)
    up = np.sin(times * np.pi / 1.5) * 0.2
    with pytest.raises(ValueError, match="two-foot lift"):
        _jump(times, np.column_stack((up, up * 0)), up, 1.8)


def test_strike_filters_a_one_frame_donor_lurch_without_losing_authored_travel(
    monkeypatch,
):
    rig, clip, program = _performance(monkeypatch, score="motion blade auto\n")
    # A 35 mm hitch at contact previously stacked on top of the forward drive.
    clip.root_translation[90, 1] -= 0.035
    solved, _ = walk_contact.plant_walk(b"", rig, clip, program)
    steps = np.diff(solved.root_translation[80:105, :2], axis=0)
    assert np.linalg.norm(steps, axis=1).max() < 0.018
    np.testing.assert_allclose(
        solved.root_translation[[0, 40, 140, 240], :2],
        clip.root_translation[[0, 40, 140, 240], :2],
    )


def test_flight_evidence_requires_both_feet_back_on_the_floor():
    program = parse(
        'asset 1 trial "Jump."\npart body skin - - trial gray\n'
        'phase leap jump body 1 1 "Jump"\n'
    )
    phases, duration = program.motion_phases()
    both = np.r_[np.zeros(10), np.full(40, 0.20), np.zeros(11)]
    one_unplanted = both.copy()
    one_unplanted[-1] = 0.03
    info = ground_skin._jump_evidence(
        phases, duration, 60, {"l": both, "r": one_unplanted}, 0
    )
    assert info[0]["airborne_s"] > 0.6
    assert not info[0]["landed"]
