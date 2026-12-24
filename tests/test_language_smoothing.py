"""Verify surface diffusion against direct neighbour averaging on tiny welded meshes."""

import sys

import numpy as np
import pytest

from text2model_forge.asset_language.skin_import import smooth_weights


def _reference(vertices, faces, weights, iterations):
    vertices, first, remap = np.unique(
        np.round(vertices, 6), axis=0, return_index=True, return_inverse=True
    )
    neighbours = [set() for _ in vertices]
    for face in remap[faces]:
        for vertex in face:
            neighbours[vertex].update(other for other in face if other != vertex)
    values = weights[first].copy()
    for _ in range(iterations):
        result = values.copy()
        for i, row in enumerate(neighbours):
            if row:
                ids = sorted(row)
                distances = np.linalg.norm(vertices[ids] - vertices[i], axis=1)
                mean = np.average(values[ids], axis=0, weights=1 / np.maximum(distances, 0.001))
                result[i] = 0.5 * (values[i] + mean)
        values = result
    return values[remap]


@pytest.mark.parametrize("engine", ["numpy", "scipy"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_surface_diffusion_welds_seams_and_preserves_isolates(monkeypatch, engine, dtype):
    if engine == "numpy":
        monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    else:
        pytest.importorskip("scipy.sparse")
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0, 0.25, 0], [0, 0, 0.00001],
        [0.0000002, 0, 0], [2, 1, 0], [7, 7, 7],
    ], dtype=dtype)
    faces = np.array([[0, 1, 2], [2, 1, 0], [4, 1, 3], [1, 5, 3], [6, 6, 6]])
    weights = np.random.default_rng(84).random((len(vertices), 8)).astype(dtype)
    weights /= weights.sum(axis=1, keepdims=True)
    original = weights.copy()
    tol = 1e-6 if dtype == np.float32 else 1e-14
    for n in (0, 1, 8, 32):
        observed = smooth_weights(vertices, faces, weights, n)
        assert observed.dtype == dtype
        np.testing.assert_allclose(observed, _reference(vertices, faces, original, n), atol=tol, rtol=0)
        np.testing.assert_allclose(observed.sum(axis=1), 1.0, atol=tol, rtol=0)
        np.testing.assert_array_equal(observed[0], observed[4])
        np.testing.assert_array_equal(observed[-1], original[-1])
        np.testing.assert_array_equal(weights, original)


@pytest.mark.parametrize("faces", [np.empty((0, 3), dtype=int), np.array([[1, 1, 1]])])
def test_surface_without_distinct_edges_keeps_weights(faces):
    weights = np.eye(3)
    np.testing.assert_array_equal(smooth_weights(np.eye(3), faces, weights), weights)
