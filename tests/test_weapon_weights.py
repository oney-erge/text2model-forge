"""A hand swing must not pull a separate torso surface along with it."""

import hashlib

import numpy as np
import pytest
import trimesh

from text2model_forge.articulation.motion import (
    MotionClip,
    axis_angle_to_quat,
    clip_world,
    rest_world,
)
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language import skin_import
from text2model_forge.asset_language.cape_collision import _body_triangles
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.weapon_weights import refine_weapon_weights


def _leaked_skin(monkeypatch, side, leak):
    sign = 1 if side == "l" else -1
    vertices = np.array(
        [
            [(x + dx) * sign, y, z + dz]
            for x, z in ((0.12, 1.10), (0.39, 1.22), (0.50, 1.00))
            for dx, y, dz in ((0, -0.03, 0), (0, 0.03, 0), (0.02, 0, 0.01))
        ]
    )
    mesh = trimesh.Trimesh(vertices @ BASIS, np.arange(9).reshape(3, 3), process=False)
    source = mesh.export(file_type="glb")
    rig = toy_warrior()["spec"].model_copy(
        update={"source_sha256": hashlib.sha256(source).hexdigest(), "parts": []}
    )
    ids = [j.joint_id for j in rig.joints]
    weights = np.zeros((len(vertices), len(ids)))
    weights[:3, ids.index("spine_01")] = 1 - leak
    weights[:3, ids.index("lower_arm_" + side)] = leak
    weights[3:6, ids.index("lower_arm_" + side)] = 1
    weights[6:, ids.index("hand_" + side)] = 1
    monkeypatch.setattr(skin_import, "proximity_weights", lambda *_: weights)
    return skin_import.bind_skin(source, rig, method="proximity")[0], rig


@pytest.mark.parametrize("side", ["l", "r"])
def test_mixed_torso_weights_repaired_without_moving_arm_or_hand(monkeypatch, side):
    source, rig = _leaked_skin(monkeypatch, side, 0.25)
    original = hashlib.sha256(source).hexdigest()
    result, report = refine_weapon_weights(source, rig, "hand_" + side)
    p, j, w, f = _body_triangles(source, rig)
    x, k, v, g = _body_triangles(result, rig)
    clip = MotionClip.rest(rig)
    lower = clip.joint_ids.index("lower_arm_" + side)
    upper = clip.joint_ids.index("upper_arm_" + side)
    clip.rotations[0, upper] = axis_angle_to_quat([1, 0, 0], np.pi / 2)
    skin = clip_world(rig, clip)[0] @ np.linalg.inv(rest_world(rig))
    before = np.einsum("nkij,nk,nj->ni", skin[j], w, p)
    after = np.einsum("nkij,nk,nj->ni", skin[k], v, x)
    assert np.linalg.norm(before[:3] - p[:3], axis=1).min() > 0.1
    assert np.linalg.norm(after[:3] - p[:3], axis=1).max() < 0.025
    np.testing.assert_allclose(after[3:], before[3:])
    assert ((j[:3] == lower) * w[:3]).sum(axis=1).min() == 0.25
    assert ((k[:3] == lower) * v[:3]).sum(axis=1).max() < 0.06
    np.testing.assert_array_equal(p, x)
    np.testing.assert_array_equal(f, g)
    np.testing.assert_array_equal(j[3:], k[3:])
    np.testing.assert_array_equal(w[3:], v[3:])
    np.testing.assert_allclose(v.sum(axis=1), 1)
    assert report["changed_vertices"] == 3
    assert report["source_sha256"] == original == hashlib.sha256(source).hexdigest()
    assert report["sha256"] == hashlib.sha256(result).hexdigest()


def test_clean_skin_unchanged_and_waist_socket_rejected(monkeypatch):
    source, rig = _leaked_skin(monkeypatch, "r", 0.0)
    result, report = refine_weapon_weights(source, rig, "hand_r")
    assert result == source and not report["changed_vertices"]
    with pytest.raises(ValueError, match="hand"):
        refine_weapon_weights(source, rig, "pelvis")
