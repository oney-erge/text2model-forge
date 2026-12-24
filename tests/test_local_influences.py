"""Air gaps in a measured A-pose must survive voxel skinning."""

from types import SimpleNamespace

import numpy as np
import pytest

from text2model_forge.asset_language import skin_import


@pytest.fixture
def nearby(monkeypatch):
    pytest.importorskip("scipy")
    joints = ["pelvis"] + [kind+"_"+side for side in "lr" for kind in
                           ("clavicle", "upper_arm", "lower_arm", "hand", "thigh", "calf")]
    rig = SimpleNamespace(joints=[SimpleNamespace(joint_id=j) for j in joints])
    bind = np.tile(np.eye(4), (len(joints), 1, 1))
    for i, name in enumerate(joints):
        kind = name.rsplit("_", 1)[0]
        bind[i, 2, 3] = {"pelvis": .7, "hand": .8, "lower_arm": 1.2}.get(kind, 1.)
    monkeypatch.setattr(skin_import, "rest_world", lambda _: bind)
    # Two UV islands share exactly one position. Both hands are very close
    # in space but have no shared surface with the two islands.
    v = np.array([[0., 0., .7], [.1, 0., .7], [.1, 0., .8], [.1, 0., .8],
                  [.1, .05, .7], [-.1, .05, .7], [.101, 0., .8], [.15, 0., .8],
                  [.14, .1, .8], [-.101, .05, .7], [-.15, 0., .8], [-.14, .1, .8]])
    faces = np.arange(len(v)).reshape(-1, 3)
    w = np.zeros((len(v), len(bind)))
    w[:6, joints.index("thigh_l")] = .6
    w[:6, joints.index("hand_l")] = .4
    w[4] = 0.
    w[4, joints.index("lower_arm_l")] = 1.
    w[6:9, joints.index("hand_l")] = 1.
    w[9:, joints.index("hand_r")] = 1.
    return v, faces, rig, w


def test_arm_weights_do_not_cross_a_real_gap(nearby):
    v, f, rig, weights = nearby
    result = skin_import.localize_influences(v, f, rig, weights)
    thigh = next(i for i, j in enumerate(rig.joints) if j.joint_id == "thigh_l")
    np.testing.assert_allclose(result[:6, thigh], 1.)
    np.testing.assert_allclose(result[6:], weights[6:])
    np.testing.assert_allclose(result.sum(axis=1), 1.)


def test_fused_arm_requires_new_pose(nearby):
    v, f, rig, weights = nearby
    v[6] = v[2]
    with pytest.raises(ValueError, match="fused"):
        skin_import.localize_influences(v, f, rig, weights)
