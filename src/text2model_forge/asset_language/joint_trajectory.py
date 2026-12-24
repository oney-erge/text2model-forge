"""Time-coupled increments for damped least squares on articulated paths."""

import numpy as np

from ..articulation.motion import quat_angle, quat_multiply


def rotation_steps(q):
    """Shortest relative rotation vectors, in each joint's parent frame."""
    delta = quat_multiply(q[1:], q[:-1] * [-1, -1, -1, 1])
    v = delta[:, :3] * np.where(delta[:, 3:] < 0, -1, 1)
    return v * quat_angle(delta)[:, None] / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.e-12)


def _block_solve(diag, right, rhs):
    """Solve a symmetric block tridiagonal system by eliminating alternate rows."""
    n, d, _ = diag.shape
    if n == 1:
        return np.linalg.solve(diag, rhs[..., None])[..., 0]
    # Each eliminated block has at most two neighbours. Solve all odd
    # rows at once for the left and right coefficients and the constant.
    before = right[::2]
    after = right[1::2].swapaxes(1, 2)
    m = len(after)
    neighbour = np.zeros_like(before)
    neighbour[:m] = right[1::2]
    columns = np.concatenate([before.swapaxes(1, 2), neighbour, rhs[1::2, :, None]], axis=-1)
    solved = np.linalg.solve(diag[1::2], columns)
    left, upper, constant = solved[:, :, :d], solved[:, :, d:2*d], solved[:, :, -1]

    # Schur complement on the even rows, then back substitution.
    reduced = diag[::2].copy()
    target = rhs[::2].copy()
    reduced[:len(before)] -= before @ left
    reduced[1:] -= after @ upper[:m]
    target[:len(before)] -= (before @ constant[..., None])[..., 0]
    target[1:] -= (after @ constant[:m, :, None])[..., 0]
    x = np.empty_like(rhs)
    x[::2] = _block_solve(reduced, -before[:m] @ upper[:m], target)
    x[1::2] = constant - (left @ x[:n-1:2, :, None])[..., 0]
    x[1:2*m:2] -= (upper[:m] @ x[2::2, :, None])[..., 0]
    return x


def trajectory_step(lhs, rhs, steps, width):
    """Couple local normal equations by penalizing changes in joint velocity.

    For increments x and current angular steps v, use the linearized
    acceleration diff(v) + D x, where each row of D is [1, -2, 1].
    The time scale in samples enters as width**4 because acceleration
    is a second derivative and the penalty is squared. Pairing successive
    frames converts the five block diagonals to three in linear space.
    """
    n, d = rhs.shape
    if n < 3 or not width:
        return np.linalg.solve(lhs, rhs[..., None])[..., 0]
    weight = width**4
    acceleration = np.diff(steps, axis=0)
    pairs = (n+1)//2
    target = np.zeros((pairs, 2*d))
    rows = target.reshape(-1, d)[:n]
    rows[:] = rhs
    rows[:-2] -= weight * acceleration
    rows[1:-1] += 2*weight * acceleration
    rows[2:] -= weight * acceleration

    # Add weight * D.T @ D with free boundary conditions. An odd frame
    # count leaves one uncoupled padding block, removed after solving.
    main = np.zeros(n)
    main[:-2] += weight
    main[1:-1] += 4*weight
    main[2:] += weight
    near = np.full(n-1, -4.*weight)
    near[[0, -1]] = -2*weight
    eye = np.eye(d)
    diag = np.zeros((pairs, 2*d, 2*d))
    right = np.zeros((pairs-1, 2*d, 2*d))
    if n % 2:
        diag[-1, d:, d:] = eye
    diag[:, :d, :d] = lhs[::2] + main[::2, None, None]*eye
    diag[:n//2, d:, d:] = lhs[1::2] + main[1::2, None, None]*eye
    diag[:n//2, :d, d:] = diag[:n//2, d:, :d] = near[::2, None, None]*eye
    right[:, d:, :d] = near[1::2, None, None]*eye
    right[:, :d, :d] = weight*eye
    right[:n//2-1, d:, d:] = weight*eye
    return _block_solve(diag, right, target).reshape(-1, d)[:n]
