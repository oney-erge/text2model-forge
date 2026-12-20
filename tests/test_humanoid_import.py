"""Preserve existing skinning while changing the bind stance and joint vocabulary."""

import hashlib

import numpy as np
import pytest

from text2model_forge.articulation.motion import rest_world
from text2model_forge.asset_language.ground_skin import skin_primitives
from text2model_forge.asset_language.humanoid_import import canonicalize, digit_landmarks
from text2model_forge.asset_language.kit_mesh import Scene
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.syntax import parse
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb
from text2model_forge.learn.synth.rigs import make_rig


def _example():
    """Small valid T-pose skin with a palm triangle and two weighted digit joints."""
    rig = make_rig("humanoid", "L1")
    parts = {j.joint_id: j.parent_id for j in rig.joints}
    pivots = {j.joint_id: mat[:3, 3] for j, mat in zip(rig.joints, rest_world(rig))}
    for side, sign in (("l", 1), ("r", -1)):
        shoulder = pivots["upper_arm_" + side]
        pivots["lower_arm_" + side] = shoulder + [sign * .25, 0., 0.]
        pivots["hand_" + side] = shoulder + [sign * .48, 0., 0.]
    wrist = pivots["hand_l"]
    for finger, y in (("index", -.03), ("pinky", .03)):
        name = finger + "_01_l"
        parts[name] = "hand_l"
        pivots[name] = wrist + [.06, y, 0.]
    scene = Scene(parse("asset 1 test body\npart subject skin - - mannequin blue"), {})
    names = {"head": "Head", "neck": "neck_01", "chest": "spine_03", "upper_arm_l": "upperarm_l"}
    for name, parent in parts.items():
        local = pivots[name] - (pivots[parent] if parent else 0.)
        scene.node(names.get(name, name), "subject", names.get(parent, parent), at=local @ BASIS)
    matrices = np.tile(np.eye(4), (len(parts), 1, 1))
    matrices[:, :3, 3] = -np.array(list(pivots.values())) @ BASIS
    scene.doc["skins"] = [dict(joints=list(scene.ids.values()), skeleton=0,
                               inverseBindMatrices=scene.store(matrices.transpose(0, 2, 1), "MAT4"))]
    controls = [scene.ids[k] for k in ("hand_l", "index_01_l", "pinky_01_l", "lower_arm_l")]
    attrs = {
        "POSITION": scene.store(np.array([wrist, pivots["index_01_l"], pivots["pinky_01_l"]]) @ BASIS, "VEC3"),
        "NORMAL": scene.store([[0., -1., 0.]] * 3, "VEC3"),
        "JOINTS_0": scene.store([controls]*3, "VEC4", component=5123),
        "WEIGHTS_0": scene.store([[.15, .45, .25, .15], [0., 1., 0., 0.], [0., 0., 1., 0.]], "VEC4"),
    }
    scene.doc["meshes"].append({"primitives": [{"attributes": attrs}]})
    scene.doc["scenes"][0]["nodes"].append(len(parts))
    scene.doc["nodes"].append({"mesh": 0, "name": "palm", "skin": 0})
    return scene.pack()


def test_rebinding_reduces_fingers_and_preserves_neutral_wrist():
    source = _example()
    rig, skin, evidence = canonicalize(source)
    assert evidence["source_sha256"] == rig.source_sha256 == hashlib.sha256(source).hexdigest()
    assert evidence["source_bones"] == 22 and len(rig.joints) == 20
    assert evidence["roles"]["spine_03"] == "chest" and evidence["roles"]["pinky_01_l"] == "hand_l"
    assert evidence["roles"]["Head"] == "head"
    (xyz, joints, weights), = skin_primitives(skin, rig)
    assert [rig.joints[i].joint_id for i in joints[0, :2]] == ["hand_l", "lower_arm_l"]
    np.testing.assert_allclose(weights[0], [.85, .15, 0., 0.])
    pivots = {j.joint_id: mat[:3, 3] for j, mat in zip(rig.joints, rest_world(rig))}
    np.testing.assert_allclose(xyz[0, :3], pivots["hand_l"], atol=1e-6)
    for side, sign in (("l", 1), ("r", -1)):
        upper = (pivots["lower_arm_"+side] - pivots["upper_arm_"+side])/.25
        lower = (pivots["hand_"+side] - pivots["lower_arm_"+side])/.23
        assert sign * upper[0] > 0 and lower[1] < 0
        assert np.degrees(np.arccos(-upper[2])) == pytest.approx(25.)
        assert np.degrees(np.arccos(upper @ lower)) == pytest.approx(16.)
    doc, blob = _unpack_glb(skin)
    normals = doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
    assert np.all(_array(doc, blob, normals, 3)[:, 0] < -.85)
    guides = digit_landmarks(doc, "hand_l")
    assert set(guides) == {"index_01", "pinky_01"}
    assert not digit_landmarks(doc, "hand_r")
    for i, name in enumerate(("index_01", "pinky_01"), 1):
        np.testing.assert_allclose(pivots["hand_l"] + guides[name], xyz[i, :3], atol=1e-6)
    _, without, _ = canonicalize(source, include_digits=False)
    legacy, raw = _unpack_glb(without)
    assert raw == blob and not digit_landmarks(legacy, "hand_l")


@pytest.mark.parametrize("change,reason", [
    (lambda d: d.update(animations=[{}]), "unanimated"),
    (lambda d: d["nodes"][1].update(translation=[0, 0, 0]), "bind pose"),
    (lambda d: d["nodes"][1].update(name="jaw"), "missing humanoid"),
    (lambda d: d["nodes"][-1].update(skin=1), "same skin"),
    (lambda d: d["nodes"][-2].update(name="wrist_l"), "ambiguous humanoid"),
])
def test_rejects_unsupported_or_stale_skins(change, reason):
    doc, blob = _unpack_glb(_example())
    change(doc)
    with pytest.raises(ValueError, match=reason):
        canonicalize(_pack_glb(doc, blob))
