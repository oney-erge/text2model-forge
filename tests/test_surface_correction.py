import numpy as np

from text2model_forge.asset_language.cape_exact import (
    constraint_lift,
    relax_garment_edges,
    triangle_constraints,
)
from text2model_forge.asset_language.skin_strain import _basis, mesh_edges, relax_strain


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
