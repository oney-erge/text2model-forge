"""Contact heights must agree with direct linear blend skinning on every frame."""

from types import SimpleNamespace

import numpy as np
import pytest

from text2model_forge.asset_language import ground_skin


def _fixture(monkeypatch, primitives, frames):
    rig = SimpleNamespace(joints=[
        SimpleNamespace(joint_id=name, semantic=role)
        for name, role in [("root", "pelvis"), ("a", "foot_l"), ("b", "foot_r"), ("k", "shin_l")]
    ])
    clip = SimpleNamespace(frames=frames)
    rest = np.tile(np.eye(4), (4, 1, 1))
    world = np.tile(rest, (frames, 1, 1, 1))
    t = np.linspace(0, 2 * np.pi, frames)
    for j in range(4):
        angle = t + j
        world[:, j, 0, 0] = world[:, j, 2, 2] = np.cos(angle)
        world[:, j, 0, 2] = -np.sin(angle)
        world[:, j, 2, 0] = np.sin(angle)
        world[:, j, 2, 3] = 0.3 * np.cos(t * (j + 1))
    monkeypatch.setattr(ground_skin, "skin_primitives", lambda *_: primitives)
    monkeypatch.setattr(ground_skin, "clip_world", lambda *_: world)
    monkeypatch.setattr(ground_skin, "rest_world", lambda *_: rest)
    return rig, clip, world


def test_grouped_skin_keeps_all_vertices_frames_primitives_and_overlapping_feet(monkeypatch):
    rng = np.random.default_rng(33)
    # Cross both block boundaries. Neither individual slot qualifies for the
    # left foot, but two influences together can contribute over 35 percent.
    n = 4101
    points = np.column_stack((rng.normal(size=(n, 3)), np.ones(n)))
    joints = np.tile([1, 2, 1, 3], (n, 1))
    weights = np.tile([0.2, 0.4, 0.2, 0.2], (n, 1)).astype(np.float32)
    points[-1, 2] = -12
    extra = (
        np.array([[1, 2, 0, 1], [5, 0, -2, 1], [0, 0, -20, 1]], dtype=float),
        np.array([[2, 1, 3, 0], [1, 0, 2, 3], [0, 2, 1, 3]]),
        np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0], [1, 0, 0, 0]], dtype=np.float32),
    )
    primitives = [(points, joints, weights), extra]
    rig, clip, world = _fixture(monkeypatch, primitives, frames=259)
    minimum, feet = ground_skin.measure_floor(b"", rig, clip)
    points, joints, weights = [np.concatenate(values) for values in zip(*primitives)]
    expected = np.empty((clip.frames, len(points)))
    for frame in range(clip.frames):
        expected[frame] = np.einsum("nkj,nk,nj->n", world[frame, joints, 2, :], weights, points)
    np.testing.assert_allclose(minimum, expected.min(axis=1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(feet["a"], expected[:, [*range(n), n + 1]].min(axis=1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(feet["b"], expected[:, :n + 1].min(axis=1), atol=1e-12, rtol=0)
    assert np.any(minimum < np.minimum(feet["a"], feet["b"]))


def test_missing_foot_region_remains_an_error(monkeypatch):
    primitive = (np.ones((1, 4)), np.array([[1, 0, 0, 0]]), np.array([[1, 0, 0, 0]]))
    rig, clip, _ = _fixture(monkeypatch, [primitive], frames=1)
    with pytest.raises(ValueError, match="unmeasured"):
        ground_skin.measure_floor(b"", rig, clip)
