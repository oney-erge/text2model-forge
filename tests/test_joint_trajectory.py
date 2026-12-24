"""Reference solves and invariants for the coupled arm path."""

import numpy as np
import pytest

from text2model_forge.articulation.motion import axis_angle_to_quat
from text2model_forge.asset_language.joint_trajectory import rotation_steps, trajectory_step
from text2model_forge.asset_language.weapon_path import _bridge


@pytest.mark.parametrize("frames", [1, 2, 3, 4, 11, 20, 35])
def test_coupled_step_matches_dense_normal_equations(frames):
    rng = np.random.default_rng(19)
    size = 7
    jacobian = rng.normal(size=(frames, size, 6))
    lhs = jacobian @ jacobian.transpose(0, 2, 1) + np.eye(size)*.02
    rhs = rng.normal(size=(frames, size))
    steps = rng.normal(size=(frames-1, size))
    width = 1.45
    update = trajectory_step(lhs, rhs, steps, width)
    dense = np.zeros((frames*size, frames*size))
    for i in range(frames):
        sl = slice(i*size, (i+1)*size)
        dense[sl, sl] = lhs[i]
    second = np.kron(np.diff(np.eye(frames), n=2, axis=0), np.eye(size))
    acceleration = np.diff(steps, axis=0).ravel()
    expected = np.linalg.solve(dense + width**4 * second.T @ second,
                               rhs.ravel() - width**4 * second.T @ acceleration)
    np.testing.assert_allclose(update.ravel(), expected, atol=1.e-10)


def test_rotation_steps_and_elbow_bridge_ignore_quaternion_sign_flips():
    axis = np.array([0., 0., 1.])
    path = axis_angle_to_quat(axis, np.linspace(2.9, 3.6, 36))
    changed = path.copy()
    changed[::2] *= -1
    changed[8:22] = axis_angle_to_quat([1., 0., 0.], 1.8)
    _bridge(changed, 7, 22)
    velocity = rotation_steps(changed)
    np.testing.assert_allclose(velocity, rotation_steps(path), atol=1.e-5)
    np.testing.assert_allclose(np.linalg.norm(changed, axis=1), 1.)


def test_timing_penalty_reduces_reversal_without_moving_constant_speed():
    n = 41
    lhs = np.ones((n, 1, 1))
    rhs = np.zeros((n, 1))
    v = np.full((n-1, 1), .02)
    np.testing.assert_array_equal(trajectory_step(lhs, rhs, v, 2.), rhs)
    v[n//2:] *= -1
    update = trajectory_step(lhs, rhs, v, 2.)
    assert abs(np.diff(v + np.diff(update, axis=0), axis=0)).max() < abs(np.diff(v, axis=0)).max()/2
