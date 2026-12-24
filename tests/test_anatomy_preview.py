"""Compare decoded browser and glTF poses to the shared articulation solver."""
import json

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_to_matrix
from text2model_forge.asset_language.anatomy_preview import preview_data, preview_glb
from text2model_forge.asset_language.handling import _world
from text2model_forge.asset_language.handling_audit import _matrices, _skin
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _read


@pytest.fixture
def mechanism():
    # Unordered spec, a non-identity bind rotation, two coincident pivots,
    # a slider, root motion and a fixed terminal joint missing from the clip.
    def joint(name, parent, rest, axis=None, kind="fixed", rotation=(0., 0., 0., 1.)):
        return Joint(joint_id=name, parent_id=parent, kind=kind, translation=rest,
                     rotation_xyzw=rotation, axis=axis, confidence=1.,
                     **(dict(lower=-1., upper=1.) if axis else {}))

    names = ["base", "hinge.a", "hinge.b", "slide"]
    spec = ArticulationSpec(family="test", coordinate_system="Z up", source_sha256="0"*64,
        joints=[joint("end", "slide", (0., .1, 0.)),
                joint("hinge.a", "base", (0., .12, 0.), (1., 0., 0.), "revolute"),
                joint("base", None, (0., 0., 0.), rotation=tuple(axis_angle_to_quat([0, 0, 1], .4))),
                joint("slide", "hinge.b", (0., .08, 0.), (0., 1., 0.), "prismatic"),
                joint("hinge.b", "hinge.a", (0., 0., 0.), (0., 0., 1.), "revolute")])
    q = np.tile([0., 0., 0., 1.], (3, 4, 1))
    q[:, 1] = axis_angle_to_quat([1., 0., 0.], np.array([0., .35, .9]))
    q[1, 1] *= -1.
    q[:, 2] = axis_angle_to_quat([0., 0., 1.], np.array([0., -.3, -.6]))
    t = np.zeros((3, 4, 3))
    t[:, 3, 1] = [0., .035, .08]
    return spec, MotionClip(fps=12., joint_ids=names, rotations=q, root_translation=np.eye(3)*.15, translations=t)


def test_animatable_glb_matches_effective_poses_and_raw_skin(mechanism):
    spec, clip = mechanism
    source = preview_glb(spec, clip)
    decoded = _read(source, clip.name)
    world = clip_world(spec, clip)
    joints = decoded.doc["skins"][0]["joints"]
    for j, node in enumerate(joints):
        assert decoded.doc["nodes"][node]["name"] == spec.joints[j].joint_id
        p, r = _world(decoded, node, decoded.grid)
        np.testing.assert_allclose(p @ BASIS.T, world[:, j, :3, 3], atol=1.e-6)
        np.testing.assert_allclose(BASIS @ r, world[:, j, :3, :3], atol=1.e-6)
    assert (3, "translation") in decoded.tracks
    assert (4, "rotation") in decoded.tracks
    idx = next(i for i, n in enumerate(decoded.doc["nodes"]) if "mesh" in n)
    skin = _matrices(decoded, idx, decoded.grid)
    (xyz, tri), = _skin(decoded, idx, decoded.grid, skin)
    attr = decoded.doc["meshes"][0]["primitives"][0]["attributes"]
    positions = _array(decoded.doc, decoded.blob, attr["POSITION"], 3)
    normals = _array(decoded.doc, decoded.blob, attr["NORMAL"], 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1.e-6)
    assert tri.max() < positions.shape[0]
    np.testing.assert_allclose(xyz[0], positions+clip.root_translation[0]@BASIS, atol=1.e-6)
    assert np.max(abs(xyz[1]-positions-clip.root_translation[1]@BASIS)) > .01


def test_interactive_pose_is_serializable_and_uses_units(mechanism):
    spec, clip = mechanism
    data = json.loads(json.dumps(preview_data(spec, clip), allow_nan=False))
    assert data["seconds"] == (clip.frames-1)/clip.fps
    assert data["parent"] == [3, 2, -1, 4, 1]
    np.testing.assert_allclose(np.array(data["value"])[:, 3], [0., 35., 80.])
    np.testing.assert_allclose(np.array(data["value"])[:, 1], np.degrees([0., .35, .9]))
    assert data["joints"][3]["unit"] == "mm"
    rotation = np.array(data["rotation"])
    assert np.all((rotation[1:]*rotation[:-1]).sum(axis=2) >= 0.)
    matrices = np.tile(np.eye(4), (clip.frames, len(spec.joints), 1, 1))
    matrices[:, :, :3, :3] = quat_to_matrix(rotation)
    matrices[:, :, :3, 3] = np.array(data["position"])
    for i in data["order"]:
        parent = data["parent"][i]
        if parent >= 0:
            matrices[:, i] = matrices[:, parent] @ matrices[:, i]
    np.testing.assert_allclose(matrices, clip_world(spec, clip), atol=1.e-10)


@pytest.mark.parametrize("export", [preview_glb, preview_data])
def test_no_silent_skeleton_mismatch(mechanism, export):
    spec, clip = mechanism
    clip.joint_ids[0] = "no_such_joint"
    with pytest.raises(ValueError, match="unknown joint"):
        export(spec, clip)
    with pytest.raises(ValueError, match="one motion sample"):
        export(spec, clip.subset(0, 0))
