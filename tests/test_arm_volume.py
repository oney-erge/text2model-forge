"""Pose-driven thumb-side and opposite-side sleeve support."""
import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, rest_world
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language.weapon_weights import _preserve_volume, refine_weapon_weights


@pytest.mark.parametrize("side", ["l", "r"])
def test_pose_fit_preserves_welds_and_resists_twist_shrinkage(side):
    pytest.importorskip("scipy")
    rig = toy_warrior()["spec"]
    names = [j.joint_id for j in rig.joints]
    upper = names.index("upper_arm_"+side)
    lower = names.index("lower_arm_"+side)
    chest = names.index("chest")
    base, end = rest_world(rig)[[upper, lower], :3, 3]
    axis = end-base
    axis /= np.linalg.norm(axis)
    a = np.cross(axis, [0., 1., 0.])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    center = base+.45*(end-base)
    points = np.stack([center+.03*a, center-.03*a, center+.03*b, center+.03*a])
    points = np.column_stack([points, np.ones(len(points))])
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    j = np.tile([upper, chest, 0, 0], (4, 1))
    w = np.tile([.65, .35, 0., 0.], (4, 1))
    edit = np.arange(4), j, w
    clip = MotionClip.rest(rig, frames=7)
    args = (rig, clip, "hand_"+side, points, j, w, faces, edit)
    assert _preserve_volume(*args) is edit
    clip.rotations[:, clip.joint_ids.index("upper_arm_"+side)] = axis_angle_to_quat(
        axis, np.linspace(0., 1.7, clip.frames))
    _, slots, values = _preserve_volume(*args)
    np.testing.assert_array_equal(slots, j)
    np.testing.assert_allclose(values[0], values[3])
    np.testing.assert_allclose(values.sum(axis=1), 1.)
    assert np.all(values >= 0.) and np.all(values[:, 0] > w[:, 0])
    # Cross section under linear blend of identity and the axial twist.
    def radius(v):
        return abs(v[:, 1]+v[:, 0]*np.exp(1.7j))
    assert np.all(radius(values) > radius(w))


def test_neutral_pose_cannot_supply_twist_evidence():
    with pytest.raises(ValueError, match="sampled motion"):
        refine_weapon_weights(b"", toy_warrior()["spec"], "hand_l", preserve_volume=True)


def test_optional_solver_keeps_the_harmonic_result_without_scipy(monkeypatch):
    import sys
    from test_weapon_weights import _leaked_skin

    source, rig = _leaked_skin(monkeypatch, "l", .25)
    clip = MotionClip.rest(rig, frames=7)
    monkeypatch.setattr("text2model_forge.asset_language.weapon_weights._screen", lambda *_: {"accepted": True})
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    expected, _ = refine_weapon_weights(source, rig, "hand_l", clip=clip)
    result, report = refine_weapon_weights(source, rig, "hand_l", clip=clip, preserve_volume=True)
    assert result == expected
    assert not report["volume_screen"]["accepted"]
    assert "SciPy unavailable" in report["volume_screen"]["reason"]
