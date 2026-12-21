"""The redundant arm rotation can change elbow placement without moving the tool."""

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.dof import audit_dof
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_angle
from text2model_forge.asset_language.weapon_path import _balance_elbow


def _arm(sign, twist):
    def joint(name, parent, translation, kind="ball", **kw):
        return Joint(joint_id=name, parent_id=parent, translation=translation, kind=kind,
                     confidence=1., rotation_xyzw=axis_angle_to_quat([0, 0, 1], sign*.17), **kw)

    chain = [
        joint("shoulder", "base", (.19*sign, 0, .4), axis=(0, 0, -1), swing_limit=2.),
        joint("hinge", "shoulder", (0, 0, -.27), "revolute", axis=(-1, 0, 0), lower=0., upper=2.),
        joint("palm", "hinge", (0, 0, -.21), axis=(0, 0, -1), swing_limit=.9,
              twist_lower=-twist, twist_upper=twist),
    ]
    base = joint("base", None, (0, 0, 1.))
    tool = joint("tip", "palm", (.25, -.8, -.12), "fixed")
    rig = ArticulationSpec(family="manipulator", coordinate_system="metres z-up",
                           source_sha256="0"*64, joints=[base, *chain, tool])
    clip = MotionClip.rest(rig, 91, 60.)
    # Channel order is intentionally independent of the joint hierarchy.
    clip.joint_ids.reverse()
    t = np.linspace(0, np.pi, clip.frames)
    clip.rotations[:, 4] = axis_angle_to_quat([0, 0, 1], t)
    clip.rotations[:, 3] = axis_angle_to_quat([0, 0, -1], sign*1.55*np.sin(t))
    clip.rotations[:, 2] = axis_angle_to_quat([-1, 0, 0], .9)
    clip.rotations[1::2, 3] *= -1
    return rig, clip, chain


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("twist", [.04, .7])
def test_elbow_relief_preserves_world_wrist_and_blade_at_every_key(side, twist):
    rig, clip, chain = _arm(side, twist)
    raw, before = clip.rotations.copy(), clip_world(rig, clip)
    _balance_elbow(rig, clip, chain, {"hand_axis": [0., 0., -1.]}, 2.)
    after = clip_world(rig, clip)
    np.testing.assert_allclose(after[:, 3:], before[:, 3:], atol=1.e-12)
    np.testing.assert_array_equal(clip.rotations[:, 2], raw[:, 2])
    np.testing.assert_allclose(after[[0, -1]], before[[0, -1]], atol=1.e-12)
    assert audit_dof(rig, clip)["passed"]
    assert np.linalg.norm(after[45, 2, :3, 3] - before[45, 2, :3, 3]) > .003
    assert quat_angle(clip.rotations[45, 3]) < quat_angle(raw[45, 3])
    assert np.min(np.sum(clip.rotations[1:]*clip.rotations[:-1], axis=-1)) > .99


def test_locked_wrist_cannot_trade_blade_direction_for_shoulder_relief():
    rig, clip, chain = _arm(1, 0.)
    before = clip_world(rig, clip)
    _balance_elbow(rig, clip, chain, {"hand_axis": [0., 0., -1.]}, 2.)
    np.testing.assert_allclose(clip_world(rig, clip), before, atol=1.e-12)
