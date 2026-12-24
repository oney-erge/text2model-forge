"""Checks use the same bind-local rotations and offsets as clip_world."""

import json

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.metrics import (
    DEFAULT_THRESHOLDS,
    AnimatedAsset,
    joint_limit_signal,
    local_rotations,
)
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, rest_world


def _rig():
    def link(name, parent, kind, **options):
        return Joint(joint_id=name, parent_id=parent, kind=kind, translation=(.03, -.2, .4),
                     rotation_xyzw=tuple(axis_angle_to_quat([0., 1., 0.], np.pi/3)), confidence=1., **options)

    return ArticulationSpec(
        source_sha256="1"*64, family="test", coordinate_system="right-handed z-up metres",
        joints=[
            link("palm", None, "fixed"),
            link("slider", "palm", "prismatic", axis=(0., 0., 1.), lower=0., upper=.04),
            link("hinge", "slider", "revolute", axis=(1., 0., 0.), lower=0., upper=np.pi),
            link("knuckle", "hinge", "ball", axis=(0., 1., 0.), twist_lower=-.2, twist_upper=.2),
            link("tip", "knuckle", "fixed"),
        ],
    )


def _evaluated(spec, clip):
    rest = rest_world(spec)
    return AnimatedAsset(spec, rest[:, :3, 3], np.empty((0, 3), int),
                         np.tile(rest[:, :3, 3], (clip.frames, 1, 1)), clip_world(spec, clip), rest, clip.fps)


@pytest.mark.parametrize("slot,axis,angle,excess", [
    (1, [1, 0, 0], .2, .2),    # A slider cannot rotate.
    (2, [0, 0, 1], .1, .1),    # Preserve even small off-axis errors in the measurement.
    (3, [0, 1, 0], .6, .4),    # A twist range is meaningful without a swing cone.
])
def test_standard_metrics_report_forbidden_rotations(slot, axis, angle, excess):
    spec = _rig()
    clip = MotionClip.rest(spec, frames=2)
    clip.rotations[1, slot] = axis_angle_to_quat(axis, angle)
    asset = _evaluated(spec, clip)
    signal = joint_limit_signal(asset, DEFAULT_THRESHOLDS, local_rotations(asset))
    assert signal.worst_value == pytest.approx(excess)


def test_exact_limits_root_travel_and_pi_endpoint():
    from text2model_forge.articulation.dof import audit_dof

    spec = _rig()
    clip = MotionClip.rest(spec, frames=4)
    clip.root_translation[:, 0] = [0., .05, .1, .2]
    clip.rotations[:, 2] = axis_angle_to_quat([1, 0, 0], np.linspace(0., np.pi, 4))
    clip.rotations[2:, 2] *= -1  # equivalent quaternion representation
    clip.translations = np.zeros((4, 5, 3))
    clip.translations[:, 1, 2] = [0., .01, .04, .01]
    report = audit_dof(spec, clip)
    json.dumps(report, allow_nan=False)
    assert report["passed"] and report["declared_dof"] == 5
    assert report["moving_joints"] == ["slider", "hinge"]
    assert report["incomplete_limits"] == ["knuckle"]
    assert report["joints"][2]["observed"]["twist_rad"] == pytest.approx([0., np.pi])


def test_slider_recovered_in_bind_frame_and_displacement_is_in_metres():
    from text2model_forge.articulation.dof import audit_dof
    from text2model_forge.articulation.metrics import joint_translation_signal

    spec = _rig()
    clip = MotionClip.rest(spec, frames=2)
    clip.root_translation[1, 2] = .9
    clip.translations = np.zeros((2, len(spec.joints), 3))
    clip.translations[1, 1] = [.03, 0., .08]
    result = audit_dof(spec, clip)
    assert not result["passed"] and result["joints"][1]["first_bad_frame"] == 1
    assert result["joints"][1]["excess_m"] == pytest.approx(.05)
    signal = joint_translation_signal(_evaluated(spec, clip), DEFAULT_THRESHOLDS)
    assert signal.unit == "metres"
    assert signal.worst_value == pytest.approx(.05)
    assert signal.details["worst_joint"] == "slider"


def test_pre_fk_audit_rejects_a_fixed_rotation_that_fk_would_discard():
    from text2model_forge.articulation.dof import audit_dof

    spec = _rig()
    clip = MotionClip.rest(spec, frames=2)
    clip.rotations[1, 4] = axis_angle_to_quat([1, 0, 0], .9)
    np.testing.assert_allclose(clip_world(spec, clip)[0], clip_world(spec, clip)[1])
    report = audit_dof(spec, clip)
    assert not report["passed"]
    assert report["joints"][4]["excess_rad"] == pytest.approx(.9)


def test_untracked_nodes_use_bind_and_unrecognized_or_invalid_tracks_are_rejected():
    from text2model_forge.articulation.dof import audit_dof

    spec = _rig()
    clip = MotionClip(fps=30., joint_ids=["tip", "hinge"], rotations=np.tile([0., 0., 0., 1.], (2, 2, 1)),
                      root_translation=np.zeros((2, 3)))
    assert [row["tracked"] for row in audit_dof(spec, clip)["joints"]] == [False, False, True, False, True]
    clip.joint_ids[0] = "unknown"
    with pytest.raises(ValueError, match="unknown"):
        audit_dof(spec, clip)
    clip.joint_ids[0] = "tip"
    clip.rotations[1, 0] = 0.
    with pytest.raises(ValueError, match="quaternion"):
        audit_dof(spec, clip)


def test_locked_twist_reduces_degrees_of_freedom_and_missing_axis_is_reported():
    from text2model_forge.articulation.dof import audit_dof

    spec = _rig()
    spec.joints[3] = spec.joints[3].model_copy(update={"swing_limit": .5, "twist_lower": 0., "twist_upper": 0.})
    clip = MotionClip.rest(spec, frames=2)
    clip.rotations[1, 3] = axis_angle_to_quat([0., 0., 1.], .8)
    report = audit_dof(spec, clip)
    assert report["declared_dof"] == 4
    assert report["joints"][3]["excess_rad"] == pytest.approx(.3)
    spec.joints[3] = spec.joints[3].model_copy(update={"axis": None})
    report = audit_dof(spec, clip)
    assert not report["passed"] and "axis" in " ".join(report["issues"])


def test_spine_projection_precedes_reaching_even_outside_a_strike():
    from text2model_forge.asset_language.weapon_path import _body
    from text2model_forge.articulation.dof import audit_dof

    spec = _rig()
    spec.joints = [spec.joints[0], spec.joints[3].model_copy(update={
        "joint_id": "chest", "parent_id": "palm", "swing_limit": .4,
    })]
    clip = MotionClip.rest(spec, frames=4)
    clip.rotations[1, 1] = axis_angle_to_quat([1., 0., 0.], .8)
    score = {"turn": np.zeros(4), "lean": np.zeros(4)}
    posed = _body(spec, clip, score, [], 1)
    assert audit_dof(spec, posed)["passed"]
    assert not audit_dof(spec, clip)["passed"]


def test_interpolating_two_legal_keys_can_leave_the_swing_cone():
    from text2model_forge.articulation.dof import audit_dof, project_rotations
    from text2model_forge.articulation.motion import quat_multiply

    spec = _rig()
    spec.joints[3] = spec.joints[3].model_copy(update={
        "swing_limit": .6, "twist_lower": -1., "twist_upper": 1.,
    })
    x, y, z = np.eye(3)
    clip = MotionClip.rest(spec, frames=2, fps=1.)
    for i, (axis, angle) in enumerate([(x, 1.), (z, -1.)]):
        clip.rotations[i, 3] = quat_multiply(axis_angle_to_quat(axis, .6), axis_angle_to_quat(y, angle))
    assert audit_dof(spec, clip)["passed"]
    dense = clip.resampled(2.)
    assert audit_dof(spec, dense)["joints"][3]["first_bad_frame"] == 1
    bounded = project_rotations(spec, dense)
    assert audit_dof(spec, bounded)["passed"]
    np.testing.assert_allclose(bounded.rotations[::2], clip.rotations, atol=1.e-12)


def test_projection_uses_local_joint_ids_and_preserves_unrelated_channels():
    from text2model_forge.articulation.dof import audit_dof, project_rotations

    spec = _rig()
    clip = MotionClip(fps=30., joint_ids=["knuckle", "slider", "hinge", "tip"],
                      rotations=np.tile([0., 0., 0., 1.], (2, 4, 1)), root_translation=np.zeros((2, 3)),
                      contacts=np.ones((2, 1), dtype=bool), contact_ids=["tip"], licence="fixture",
                      translations=np.zeros((2, 4, 3)))
    clip.translations[1, 1, 2] = .01
    clip.rotations[1, 0] = axis_angle_to_quat([0., 1., 0.], -.7)
    clip.rotations[1, 1] = axis_angle_to_quat([0., 0., 1.], .25)
    clip.rotations[1, 2] = axis_angle_to_quat([1., 0., 0.], np.pi)
    clip.rotations[1, 3] = axis_angle_to_quat([1., 0., 0.], .35)
    bounded = project_rotations(spec, clip)
    assert not audit_dof(spec, clip)["passed"]
    assert audit_dof(spec, bounded)["passed"]
    assert bounded.rotations[1, 0] == pytest.approx(axis_angle_to_quat([0., 1., 0.], -.2))
    assert bounded.rotations[1, 2] == pytest.approx(clip.rotations[1, 2])
    assert bounded.licence == "fixture" and bounded.contact_ids == ["tip"]
    assert np.array_equal(clip.translations, bounded.translations)
    assert np.array_equal(clip.contacts, bounded.contacts)
