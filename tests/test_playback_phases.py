from types import SimpleNamespace

import numpy as np

from text2model_forge.asset_language import skin_strain
from text2model_forge.asset_language.program import Program


def _program():
    return Program.model_validate({
        "version": 1, "asset": "test", "brief": "A jump",
        "parts": [{"id": "body", "kind": "skin", "shape": "human", "paint": "steel"}],
        "phases": [{"id": "leap", "action": "jump", "target": "body", "seconds": 1.0, "words": "Jump"}],
    })


def test_intermediate_key_stretch_cannot_hide_between_quarter_seconds(monkeypatch):
    clip = SimpleNamespace(fps=60, frames=61)
    points = np.array([[0., 0., 0., 1.], [1., 0., 0., 1.], [0., 1., 0., 1.]])
    joints = np.array([[0, 0], [1, 1], [0, 0]])
    weights = np.tile([0.7, 0.3], (3, 1))
    matrices = np.tile(np.eye(4), (61, 2, 1, 1))
    matrices[7, 1, 0, 3] = 1.0
    monkeypatch.setattr(skin_strain, "_body_triangles", lambda *_: (points, joints, weights, np.array([[0, 1, 2]])))
    monkeypatch.setattr(skin_strain, "clip_world", lambda *_: matrices)
    monkeypatch.setattr(skin_strain, "rest_world", lambda *_: matrices[0])
    monkeypatch.setattr(skin_strain, "morph_body_positions", lambda *_: [])
    result = skin_strain.screen_strain(b"data", None, clip, _program())
    assert result["blocked"]
    assert result["samples"] == 61
    assert result["worst_sampled_strain_time_s"] == 7 / 60
    assert result["phases"][0]["phase"] == "leap"
    assert result["worst_body_edge_stretch_p99"] > .97


def test_dense_strain_matches_direct_skinning_across_edge_and_frame_blocks():
    rng = np.random.default_rng(53)
    points = np.column_stack((rng.normal(size=(1200, 3)), np.ones(1200)))
    joints = rng.integers(0, 3, (len(points), 4))
    weights = rng.dirichlet(np.ones(4), len(points))
    edges = rng.integers(0, len(points), (66000, 2))
    edges = edges[edges[:, 0] != edges[:, 1]]
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    transforms = np.tile(np.eye(4), (17, 3, 1, 1))
    transforms[:, :, :3, 3] = rng.normal(size=(17, 3, 3))
    expected = []
    for frame in transforms:
        posed = skin_strain._pose(skin_strain._affine(frame, joints, weights), points[:, :3])
        expected.append(np.percentile(skin_strain._strain(posed, edges, lengths), 99))
    values = skin_strain._key_strain(points, joints, weights, edges, lengths, transforms)
    np.testing.assert_allclose(values, expected, atol=1e-10)


def test_jump_filter_preserves_seams_sign_and_leg_channels():
    from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat
    from text2model_forge.asset_language.jump_pose import condition_jumps

    angles = np.zeros(61)
    angles[30] = .8
    q = axis_angle_to_quat([1., 0., 0.], angles)
    q[1::2] *= -1
    clip = MotionClip(fps=60, joint_ids=("lower_arm_l", "calf_l"),
                      rotations=np.stack([q, q], axis=1), root_translation=np.zeros((61, 3)))
    out = condition_jumps(clip, _program())
    np.testing.assert_array_equal(out.rotations[[0, -1]], clip.rotations[[0, -1]])
    np.testing.assert_array_equal(out.rotations[:, 1], q)
    assert abs(out.rotations[30, 0, 0]) < .1
    np.testing.assert_allclose(np.linalg.norm(out.rotations, axis=2), 1.)


def test_support_contract_requires_two_foot_return_and_stable_windows():
    from text2model_forge.asset_language.reference_run import _support_errors

    measured = {"delivery_subframes": {"max_slip_m": 0.0008, "max_clearance_error_m": .0004}}
    jump = {"phase": "leap", "landed": True, "airborne_s": .34}
    assert not _support_errors(_program(), {"jumps": [jump]}, measured)
    assert _support_errors(_program(), {"jumps": []}, measured)
    assert _support_errors(_program(), {"jumps": [dict(jump, landed=False)]}, measured)
    measured["delivery_subframes"]["max_slip_m"] = .018
    assert _support_errors(_program(), {"jumps": [jump]}, measured)


def test_independent_review_sees_frozen_arm_after_a_moving_join_and_bad_landing():
    from scripts.playback_events import playback_events

    times = np.linspace(0, 2, 41)
    schedule = [
        dict(id="first", action="swing", start=0, end=1, reach=.6),
        dict(id="second", action="jump", start=1, end=2),
    ]
    floor = np.where(times < 1.45, .001, .15)
    positions = np.zeros((len(times), 3))
    arms = np.tile([1., 0., 0., 0.], (len(times), 2, 1))
    arms[:3, 0] = [0., 1., 0., 0.]
    tips = np.column_stack((times, np.zeros((len(times), 2))))
    frames, reports, reasons = playback_events(times, schedule, floor, positions, times,
                                               list(tips), list(arms), "hand_l")
    assert len(reasons) == 2
    assert reports[0]["arm_excursion_deg"] == 0 and not reports[1]["landed"]
    assert {"Windup", "Peak blade speed", "Full reach", "Follow-through", "Takeoff",
            "Apex", "Landing", "Grip"} <= {f["event"] for f in frames}
    assert {"front", "side", "back"} <= {f["view"] for f in frames}
    assert next(f for f in frames if f["event"] == "Full reach")["view"] == "side"


def test_closed_shell_only_detects_interior_voids_and_never_fills_open_silhouette():
    from text2model_forge.asset_language.shell import openings

    mask = np.ones((24, 24), dtype=bool)
    mask[:6, 4:10] = False
    mask[10:14, 10:15] = False
    mask[17, 20] = False
    holes = list(openings(mask))
    assert len(holes) == 1 and len(holes[0]) == 20
    np.testing.assert_array_equal(holes[0].min(axis=0), [10, 10])


def test_flank_plate_faces_outward_on_both_sides():
    from text2model_forge.asset_language.shell import _flank

    depth = np.full((401, 401), .14)
    depth[175:215, 160:240] = -.14
    hole = np.argwhere(depth < 0)
    for side in (-1, 1):
        pos, normals, faces, _ = _flank(hole, depth, np.zeros(3), side, .001)
        p, q, r = pos[faces].transpose(1, 0, 2)
        assert (np.cross(q-p, r-p)[:, 0] * side > 0).all()
        assert (normals[:, 0] * side > 0).all()
        assert .1 < (side * pos[:, 0]).min() < (side * pos[:, 0]).max() < .15


def test_articulated_flank_backing_covers_a_shifted_seam_between_rigid_panels():
    from text2model_forge.asset_language.appearance_audit import _first_hit
    from text2model_forge.asset_language.shell import _backing, _flank

    depth = np.zeros((401, 401))
    depth[90:310, 80:320] = .14
    depth[175:215, 160:240] = -.14
    hole = np.argwhere(depth < 0)
    for side in (-1, 1):
        pos, normals, faces, _ = _backing(hole, depth, np.zeros(3), side, .001)
        p, q, r = pos[faces].transpose(1, 0, 2)
        assert (np.cross(q-p, r-p)[:, 0] * side > 0).all()
        assert (normals[:, 0] * side > 0).all()
        assert .04 < (side * pos[:, 0]).min() < .10
        assert -.12 < pos[:, 1].min() < -.08
        assert .08 < pos[:, 1].max() < .12
        outer, _, triangles, _ = _flank(hole, depth, np.zeros(3), side, .001)
        outer[:, 1] -= .05
        shifted, _, _ = _first_hit(
            outer[:, 1:3] * 1000 + 200, outer[:, 0] * side, triangles, depth.shape
        )
        backing, _, _ = _first_hit(
            pos[:, 1:3] * 1000 + 200, pos[:, 0] * side, faces, depth.shape
        )
        exposed = np.maximum(shifted, depth)
        assert (exposed[depth < 0] <= 0).any()
        assert (np.maximum(exposed, backing)[depth < 0] > 0).all()
        assert not np.any((depth == 0) & (backing > 0))
