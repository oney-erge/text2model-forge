"""Thin garment walls should move together without transferring a hand to a coat."""

import numpy as np
import pytest

from text2model_forge.asset_language.layer_weights import smooth_layers


def _fabric():
    x, y = np.meshgrid(np.linspace(-1., 1., 9), np.linspace(-1., 1., 9))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    ids = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack([ids[:, None]+offset for offset in ([0, 1, 10], [0, 10, 9])])
    outer = np.tile([.62, .38, 0.], (x.size, 1))
    inner = np.tile([.46, .54, 0.], (x.size, 1))
    return (np.vstack([points, points+[0., 0., .005]]),
            np.vstack([faces, faces[:, ::-1]+x.size]), np.vstack([outer, inner]))


def test_thin_sheets_share_motion_and_conserve_weight():
    points, faces, dense = _fabric()
    before = dense.copy()
    result = smooth_layers(points, faces, dense)
    np.testing.assert_array_equal(dense, before)
    np.testing.assert_allclose(result.sum(axis=1), 1.)
    assert np.all(result >= 0)
    # The layers can swap order under LBS if the inner wall follows a
    # neighboring joint much more strongly. Verify ordering after posing.
    a, b = np.split(points[:, 2]+dense[:, 0], 2)
    assert np.all(a > b)
    a, b = np.split(points[:, 2]+result[:, 0], 2)
    assert np.all(a < b)
    np.testing.assert_allclose(b-a, .005, atol=.0001)


def test_localization_is_preserved_across_adjacent_unrelated_surfaces():
    points, faces, dense = _fabric()
    dense[len(points)//2:] = [0., 0., 1.]
    result = smooth_layers(points, faces, dense)
    np.testing.assert_allclose(result, dense, atol=1.e-12)


def test_spline_ignores_uv_duplication_and_units():
    points, faces, dense = _fabric()
    result = smooth_layers(points, faces, dense)
    indices = faces.ravel()
    split = smooth_layers(100.*points[indices]+[15., 6., 10.],
                          np.arange(len(indices)).reshape(-1, 3), dense[indices])
    np.testing.assert_allclose(split, result[indices], atol=1.e-10)


def test_reject_collapsed_faces_and_invalid_joint_mass():
    points, faces, dense = _fabric()
    with pytest.raises(ValueError, match="collapsed"):
        smooth_layers(np.zeros_like(points), faces, dense)
    dense[0] = 0.
    with pytest.raises(ValueError, match="weights"):
        smooth_layers(points, faces, dense)
