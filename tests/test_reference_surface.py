import hashlib

import numpy as np
import trimesh
from PIL import Image

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.asset_language.ground_skin import ground_skin
from text2model_forge.asset_language.program import Phase, Piece, Program
from text2model_forge.asset_language.reference_projection import project_front
from text2model_forge.asset_language.skin_import import bind_skin, smooth_weights
from text2model_forge.asset_language.timing import _read
from text2model_forge.asset_language.transfer import append_motion


def test_skin_smoothing_welds_uv_seams_and_keeps_isolated_vertices():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 1, 2]])
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.3, 0.7]])
    smoothed = smooth_weights(vertices, faces, weights, iterations=4)
    np.testing.assert_allclose(smoothed.sum(axis=1), 1.0)
    np.testing.assert_array_equal(smoothed[0], smoothed[3])
    np.testing.assert_array_equal(smoothed[4], weights[4])
    assert 0.0 < smoothed[0, 0] < 1.0


def test_projection_preserves_geometry_and_ground_correction_uses_skin():
    mesh = trimesh.creation.box(extents=[0.4, 0.8, 1.6])
    mesh.visual.vertex_colors = np.tile([70, 90, 110, 255], (len(mesh.vertices), 1))
    source = mesh.export(file_type="glb")
    pixels = np.zeros((128, 128, 4), dtype=np.uint8)
    pixels[4:124, 34:94] = [190, 40, 30, 255]
    painted, report, _, _ = project_front(
        source,
        Image.fromarray(pixels),
        height_m=1.6,
        landmarks={"feature": (64.0, 64.0)},
    )
    assert report["source_triangles"] == len(mesh.faces)
    assert report["silhouette_iou"] > 0.9
    assert report["landmarks"]["feature"]["projected"]
    rig = ArticulationSpec(
        source_sha256=hashlib.sha256(painted).hexdigest(),
        family="humanoid",
        coordinate_system="right-handed z-up metres, front -y",
        joints=[
            Joint(
                joint_id="pelvis",
                kind="ball",
                translation=(0.0, 0.0, 0.8),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                confidence=1.0,
                semantic="pelvis",
            ),
            Joint(
                joint_id="foot_l",
                parent_id="pelvis",
                kind="ball",
                translation=(0.2, 0.0, -0.7),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                confidence=1.0,
                semantic="foot_l",
            ),
            Joint(
                joint_id="foot_r",
                parent_id="pelvis",
                kind="ball",
                translation=(-0.2, 0.0, -0.7),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                confidence=1.0,
                semantic="foot_r",
            ),
        ],
    )
    skinned, receipt = bind_skin(painted, rig, method="proximity")
    assert receipt["normalized_weights"] and receipt["triangles"] == len(mesh.faces)
    program = Program(
        version=1,
        asset="fixture",
        brief="A simple skinned object stands.",
        parts=[Piece(id="body", kind="skin", shape="block", paint="reference")],
        phases=[
            Phase(id="resting", action="wait", target="body", seconds=1.0, words="wait")
        ],
    )
    clip = MotionClip.rest(rig, frames=31, fps=30.0)
    clip.root_translation[:, 2] -= 0.12
    repaired, ground = ground_skin(skinned, rig, clip, program)
    assert (
        ground["max_penetration_before_m"] > 0.1
        and ground["max_penetration_after_m"] < 1e-6
    )
    data, report = append_motion(program, skinned, rig, repaired)
    assert _read(data, "fixture").grid[-1] == 1.0
    assert report["duration_seconds"] == 1.0
