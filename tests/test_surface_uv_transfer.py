import numpy as np
import pytest
import runpy
from pathlib import Path

match_uvs = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resources/adapters/uv_transfer_math.py"))["match_uvs"]


def test_uv_transfer_matches_reordered_faces_without_changing_geometry():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    target = np.array([[0, 1, 2], [1, 3, 2]])
    source = np.array([[2, 3, 1], [2, 1, 0]])
    uvs = xyz[source, :2].copy()
    result = match_uvs(xyz, target, xyz, source, uvs)
    np.testing.assert_allclose(result, xyz[target, :2])


def test_uv_transfer_refuses_changed_geometry():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    shifted = xyz + [0.01, 0., 0.]
    with pytest.raises(ValueError, match="unmatched"):
        match_uvs(xyz, np.array([[0, 1, 2]]), shifted, np.array([[0, 1, 2]]), np.zeros((1, 3, 2)))


def test_uv_transfer_refuses_reusing_one_source_triangle():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    target = np.array([[0, 1, 2], [0, 1, 2]])
    source = np.array([[0, 1, 2], [1, 3, 2]])
    with pytest.raises(ValueError, match="reused"):
        match_uvs(xyz, target, xyz, source, np.zeros((2, 3, 2)))
