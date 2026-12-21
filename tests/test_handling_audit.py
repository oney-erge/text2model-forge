"""Mesh-level collision, wrist connectivity and continuous ground clearance."""

import numpy as np
import pytest

from text2model_forge.articulation.motion import axis_angle_to_quat, quat_slerp, quat_to_matrix
from text2model_forge.asset_language.anatomical_hand import _reachable
from text2model_forge.asset_language.cape_contact import _overlap
from text2model_forge.asset_language.drop_motion import _floor_lift, _launches
from text2model_forge.asset_language.handling_audit import _Probe, _Tree, _collisions, _order, verify


def test_cut_excludes_weight_leakage_and_traverses_a_split_uv_seam():
    # Vertex 3 and vertex 2 coincide in world space. The last triangle
    # represents another part of the costume with low hand weights.
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    weld = np.array([0, 1, 2, 2, 3, 4, 5, 6, 7])
    strength = np.array([.8, .4, .16, .16, .12, .08, .12, .08, .11])
    keep = _reachable(faces, weld, strength)
    np.testing.assert_array_equal(keep, [True]*6 + [False]*3)


@pytest.mark.parametrize("n,m", [(29, 16), (1, 7), (35, 63)])
def test_bounding_hierarchy_matches_direct_triangle_tests(n, m):
    rng = np.random.default_rng(92)
    a = rng.normal(size=(n, 3, 3))
    b = rng.normal(size=(m, 3, 3))
    left = _Tree(a, _order(a))
    right = _Tree(b, _order(b))
    ids, depths = _collisions(left, right)
    hit = _overlap(np.repeat(left.triangles, m, axis=0), np.tile(right.triangles, (n, 1, 1)))
    np.testing.assert_array_equal(np.bincount(ids, minlength=n), hit.reshape(n, m).sum(axis=1))
    assert np.all(depths > 0.)


def test_release_probe_rejects_crossing_and_accepts_tangent_contact():
    surface = np.array([[[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]])
    weapon = np.array([[[0., 0., -1.], [0., 0., 1.], [.1, .1, .1]]])
    probe = _Probe(weapon, [_Tree(surface, _order(surface))])
    assert probe(np.zeros(3), np.eye(3))
    assert not probe(np.array([0., 0., 1.]), np.eye(3))
    assert not probe(np.array([2., 0., 0.]), np.eye(3))


@pytest.mark.parametrize("normal", [np.array([0., 1., 0.]), np.array([-.8, 0., .6])])
def test_release_search_never_points_inward_or_exceeds_natural_separation_speed(normal):
    candidates = np.array(list(_launches(normal, .019)))
    assert np.all(candidates @ normal > 0)
    assert np.linalg.norm(candidates, axis=1).max() <= 2*np.sqrt(9.81*.019) + 1.e-10
    np.testing.assert_allclose(candidates[0], 2*np.sqrt(9.81*.019)*normal)
    assert len(np.unique(candidates.round(7), axis=0)) == len(candidates)


def test_quaternion_midpoint_can_sweep_below_clear_ground_keys():
    # Endpoints lie exactly on the floor, with the lowest part of the arc
    # halfway between them. A key-only correction would miss the entire dip.
    points = np.array([[0., -1., 0.]])
    q = axis_angle_to_quat([0., 0., 1.], np.array([-.2, .2]))
    positions = np.array([[0., np.cos(.2), 0.]]*2)
    low, lift = _floor_lift(points, positions, q)
    np.testing.assert_allclose(low, 0., atol=1.e-12)
    assert np.all(lift > 0)
    u = np.linspace(0., 1., 101)
    r = quat_to_matrix(quat_slerp(q[0], q[1], u[:, None]))
    heights = positions[:, 1] + lift
    y = np.interp(u, [0., 1.], heights) + r[:, 1] @ points[0]
    assert y.min() >= -1.e-10
    assert y.min() < .001


def test_receipt_mismatch_is_detected_before_geometry_checks():
    with pytest.raises(ValueError, match="receipt"):
        verify(b"changed", {"asset_sha256": "0"*64})
