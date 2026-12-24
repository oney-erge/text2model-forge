import numpy as np

from text2model_forge.asset_language.cape_collision import contact_candidates
from text2model_forge.asset_language.cape_contact import _overlap
from text2model_forge.asset_language.cape_exact import (
    constraint_lift,
    relax_garment_edges,
    triangle_constraints,
)
from text2model_forge.asset_language.skin_strain import _basis, mesh_edges, relax_strain


def test_cape_candidate_strips_match_exhaustive_bounds_with_and_without_margin():
    rng = np.random.default_rng(422)
    cape = rng.uniform(-1., 1., (41, 3, 3))
    body = rng.uniform(-2., 2., (233, 3, 3))
    points = body.reshape(-1, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    for margin in (None, .004):
        lo, hi = body.min(axis=1), body.max(axis=1)
        if margin is not None:
            lo[:, 1] = -np.inf
            hi[:, 1] += margin
        rows, columns = np.nonzero(
            (cape.min(axis=1)[:, None] <= hi).all(axis=2)
            & (cape.max(axis=1)[:, None] >= lo).all(axis=2)
        )
        found = list(contact_candidates(cape, points, faces, margin))
        np.testing.assert_array_equal(np.concatenate([r for r, _ in found]), rows)
        np.testing.assert_array_equal(np.concatenate([b for _, b in found]), body[columns])


def test_cape_overlap_distinguishes_coplanar_bounds_from_touch_and_crossing():
    cape = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
    body = np.array([
        cape + [.6, 0., .6],  # Disjoint but bounding boxes overlap.
        cape + [.5, 0., .5],  # Touch.
        [[.25, -.1, 0.], [.25, .1, 0.], [.25, 0., 1.]],  # Transverse crossing.
        cape + [0., .004, 0.],
    ])
    np.testing.assert_array_equal(_overlap(np.broadcast_to(cape, body.shape), body), [0, 1, 1, 0])


def test_exact_cape_constraint_catches_an_edge_crossing_without_shared_corners():
    cape = np.array([[-1.0, 0.0, -0.2], [1.0, 0.0, -0.2], [0.0, 0.0, 1.0]])
    body = np.array([[[-1.0, 0.1, 0.2], [1.0, 0.1, 0.2], [0.0, 0.1, -1.0]]])
    faces = np.array([[0, 1, 2]])
    ids, bary, gap = triangle_constraints(cape, faces, body, margin=0.004)
    assert gap.size and np.allclose(gap, 0.104)
    lift = constraint_lift(3, ids, bary, gap, np.ones(3))
    corrected = cape.copy()
    corrected[:, 1] += lift
    assert not triangle_constraints(corrected, faces, body, margin=0.004)[2].size


def test_strain_projection_respects_locked_vertices_and_reduces_stretch():
    rest = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    edges, lengths = mesh_edges(np.array([[0, 1, 2]]), rest)
    posed = rest.copy()
    posed[1, 0] = 1.8
    corrected = relax_strain(
        posed, edges, lengths, np.array([0.0, 1.0, 1.0]), limit=0.3
    )
    np.testing.assert_array_equal(corrected[0], posed[0])
    assert np.linalg.norm(corrected[1] - corrected[0]) < np.linalg.norm(
        posed[1] - posed[0]
    )
    assert np.linalg.norm(corrected - posed, axis=1).max() <= 0.3000001


def test_signed_morph_pairs_use_nonnegative_weights():
    poses = np.array([[[0.01, 0.0, 0.0]], [[-0.02, 0.0, 0.0]], [[0.03, 0.0, 0.0]]])
    shapes, weights, rank = _basis(poses)
    assert rank == 1
    assert weights.min() >= 0 and weights.max() <= 1.000001
    np.testing.assert_allclose(
        np.einsum("tm,mvc->tvc", weights, shapes), poses, atol=1e-7
    )


def test_cape_edge_relaxation_leaves_seam_fixed():
    rest = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, -0.1]])
    poses = rest[None].copy()
    poses[0, 2, 2] = -0.13
    pinned = np.array([True, True, False])
    result = relax_garment_edges(poses, rest, np.array([[0, 1, 2]]), pinned)
    np.testing.assert_array_equal(result[:, pinned], poses[:, pinned])
    assert abs(result[0, 2, 2] + 0.1) < 0.02


def test_cape_edge_relaxation_checks_between_keys_with_stable_end_lengths():
    seam = np.array([[0., 0., 0.], [0., 0., .1]])
    poses = np.array([np.vstack((seam, [.025, y, 0.])) for y in (-.043, .043)])
    pinned = np.array([True, True, False])
    # The corner rotates by 120 degrees around the seam. All key lengths
    # are perfect but linear morph playback halves the edge at midpoint.
    result = relax_garment_edges(poses, poses[0], np.array([[0, 1, 2]]), pinned)
    np.testing.assert_array_equal(result[:, pinned], poses[:, pinned])
    shortest = np.linalg.norm(result.mean(axis=0)[2])
    assert shortest >= .8 * np.linalg.norm(poses[0, 2])
    assert np.max(np.linalg.norm(result[:, 2], axis=1)) <= 1.2 * np.linalg.norm(poses[0, 2])
    assert np.max(np.linalg.norm(result - poses, axis=2)) <= .04


def test_seam_budget_includes_previous_adjustments_and_interpolated_chest():
    from text2model_forge.asset_language.cape_exact import _pin_clearance

    # A previous solve already moved the seam 5 mm. Torso rotation adds
    # a 12 mm lateral offset halfway between two linear cloth keys.
    keys = np.array([[[0., .005, 0.]], [[0., .005, 0.]]])
    chest = np.array([[[0., 0., 0.]], [[.012, 0., 0.]], [[0., 0., 0.]]])
    budget = _pin_clearance(keys, chest, np.array([0., .5, 1.]), .020)
    assert np.all((budget > .010) & (budget <= .011))


def test_neckline_follows_the_back_instead_of_floating_at_pleat_height():
    from text2model_forge.asset_language.cloth_export import _cape_mesh, _fit_neckline

    wall = np.array([[-1., .1, 0.], [1., .1, 0.], [-1., .1, 2.], [1., .1, 2.]])
    shoulders = np.array([[.18, 0., 1.6], [-.18, 0., 1.6]])
    cape, _, seam = _cape_mesh(wall, shoulders, rows=12, columns=10)
    triangles = wall[[[0, 1, 2], [1, 2, 3]]]
    _fit_neckline(cape, seam, shoulders, triangles)
    gap = cape[seam, 1] - .1
    assert np.all((gap >= .004) & (gap <= .010))
    assert np.ptp(cape[seam, 0]) < np.ptp(cape[11:22, 0])
