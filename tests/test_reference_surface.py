import hashlib

import numpy as np
import trimesh
from PIL import Image

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.articulation.synthetic import toy_warrior, walk_clip
from text2model_forge.asset_language.cape_collision import rear_depth, spread_lift
from text2model_forge.asset_language.ground_skin import ground_skin, measure_floor
from text2model_forge.asset_language.program import Phase, Piece, Program
from text2model_forge.asset_language.reference_projection import project_front
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.skin_import import (
    anchor_distal_weights,
    bind_skin,
    smooth_weights,
    taper_weights,
)
from text2model_forge.asset_language.timing import _read
from text2model_forge.asset_language.transfer import append_motion, audit_body_tracks
from text2model_forge.asset_language.walk_contact import plant_walk


def test_midstance_flattens_the_sole_without_freezing_swing():
    from text2model_forge.articulation.motion import axis_angle_to_quat, clip_world, rest_world
    from text2model_forge.asset_language.walk_contact import _level_stance

    rig = toy_warrior()["spec"]
    clip = MotionClip.rest(rig, 31, 30)
    ankle = next(j for j in rig.joints if j.semantic == "foot_l")
    index = clip.joint_ids.index(ankle.joint_id)
    clip.rotations[:, index] = axis_angle_to_quat([1, 0, 0], np.radians(25))
    result = _level_stance(rig, clip, [ankle.joint_id], [(0, np.arange(5, 25))])
    skin = clip_world(rig, result) @ np.linalg.inv(rest_world(rig))
    np.testing.assert_allclose(skin[14, index, :3, 2], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(result.rotations[[0, 30]], clip.rotations[[0, 30]])
    np.testing.assert_array_equal(result.root_translation, clip.root_translation)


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


def test_influence_taper_avoids_discontinuous_fourth_bone_switch():
    weights = np.array(
        [[0.30, 0.25, 0.20, 0.126, 0.124], [0.30, 0.25, 0.20, 0.124, 0.126], [0.2] * 5]
    )
    result = taper_weights(weights)
    np.testing.assert_allclose(result.sum(axis=1), 1.0)
    assert (np.count_nonzero(result, axis=1) <= 4).all()
    assert np.linalg.norm(result[0] - result[1], ord=1) < 0.02


def test_cape_uses_actual_rear_triangle_depth_and_protects_pins():
    triangles = np.array(
        [
            [[0.0, 0.1, 0.0], [1.0, 0.1, 0.0], [0.0, 0.1, 1.0]],
            [[0.0, 0.3, 0.0], [1.0, 0.3, 0.0], [0.0, 0.3, 1.0]],
        ]
    )
    points = np.array([[0.2, 0.0, 0.2], [1.2, 0.0, 1.2]])
    depth = rear_depth(points, triangles)
    assert abs(depth[0] - 0.3) < 1e-9 and np.isneginf(depth[1])
    lift = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.04], [0.0, 0.0, 0.0]])
    spread = spread_lift(
        lift,
        np.array([[0, 1], [1, 2]]),
        np.array([0.1, 0.1]),
        np.array([True, False, False]),
        30.0,
    )
    assert spread[:, 0].max() == 0.0
    assert spread[1, 1] >= 0.03 - 1e-9
    assert spread[0, 2] > 0.03


def test_planting_repairs_observed_sole_slip_without_changing_root_travel():
    toy = toy_warrior()
    body = ~(toy["part_masks"]["sword"] | toy["part_masks"]["cape"])
    faces = toy["faces"][body[toy["faces"]].all(axis=1)]
    mesh = trimesh.Trimesh(vertices=toy["vertices"] @ BASIS, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    source = mesh.export(file_type="glb")
    rig = toy["spec"].model_copy(
        update={"source_sha256": hashlib.sha256(source).hexdigest(), "parts": []}
    )
    skin, _ = bind_skin(
        source, rig, method="volume-taper", resolution=32, smoothing_iterations=8
    )
    clip = walk_clip(rig, frames=61, fps=60.0, skate=0.1)
    program = Program(
        version=1,
        asset="walker",
        brief="A figure walking forward.",
        parts=[Piece(id="body", kind="skin", shape="figure", paint="gray")],
        phases=[
            Phase(id="cross", action="walk", target="body", seconds=1.0, words="Walk")
        ],
    )
    repaired, report = plant_walk(skin, rig, clip, program)
    assert report["after_ik"]["max_slip_m"] < report["before"]["max_slip_m"]
    np.testing.assert_array_equal(
        repaired.root_translation[:, :2], clip.root_translation[:, :2]
    )
    arm = clip.joint_ids.index("upper_arm_l")
    np.testing.assert_allclose(
        repaired.rotations[:, arm], clip.rotations[:, arm], atol=1e-12
    )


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
    vertices = np.array([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.0, 0.8]])
    weights = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [1.0, 0.0, 0.0]])
    anchored = anchor_distal_weights(vertices, rig, weights)
    np.testing.assert_allclose(
        anchored, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    )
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
    baked = _read(data, "fixture")
    audit = audit_body_tracks(baked, rig)
    assert audit["passed"] and audit["samples"] == 2*repaired.frames-1
    # A downstream edit must be caught even when the pre-export clip passed.
    foot = next(i for i, n in enumerate(baked.doc["nodes"]) if n.get("name") == "foot_l")
    rig.joints[1] = rig.joints[1].model_copy(update={"kind": "fixed"})
    baked.tracks[foot, "rotation"][1][-1] = [1., 0., 0., 0.]
    changed = audit_body_tracks(baked, rig)
    assert not changed["passed"] and changed["joints"][1]["first_bad_s"] < 1.

    turning = MotionClip.rest(rig, frames=2, fps=1.0)
    turning.rotations[-1, 0] = [0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)]
    lifted, report = ground_skin(skinned, rig, turning, program, subsamples=1)
    between, _ = measure_floor(skinned, rig, lifted.resampled(2.0))
    assert report["verification_samples"] == 3
    assert report["max_interpolated_penetration_before_lift_m"] > 0.01
    assert report["max_interpolated_penetration_after_m"] == 0.0
    assert between.min() >= 0.00099
