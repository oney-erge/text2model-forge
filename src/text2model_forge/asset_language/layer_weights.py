"""Build one continuous skin-weight field for nearby layers of a reconstructed mesh."""

from __future__ import annotations

import numpy as np


def smooth_layers(vertices, faces, weights):
    """Couple thin overlapping sheets before sparse joint selection.

    A pair of points a fraction of an edge apart can belong to opposite
    sides of a reconstructed garment. A surface walk may put them hundreds
    of edges apart. Fit a normalized cubic B-spline field in bind space,
    so both sides query a common, continuous deformation. Preserve the
    support of the preceding localization step at each point.
    """
    from scipy.sparse import csr_matrix

    xyz = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces)
    dense = np.asarray(weights, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or tri.dtype.kind not in "ui"
            or tri.min() < 0 or tri.max() >= len(xyz) or dense.ndim != 2 or len(dense) != len(xyz)
            or not np.isfinite(dense).all() or (dense < 0.).any() or (dense.sum(axis=1) <= 0.).any()):
        raise ValueError("invalid surface or skin weights for layer coupling")

    # UV splits must not increase the local mass or create a new seam.
    points, inverse = np.unique(xyz, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    field = np.zeros((len(points), dense.shape[1]))
    np.add.at(field, inverse, dense)
    field /= field.sum(axis=1, keepdims=True)
    lengths = np.linalg.norm(xyz[tri] - xyz[np.roll(tri, -1, axis=1)], axis=2)
    if not lengths.any():
        raise ValueError("cannot measure layer spacing on collapsed triangles")
    # A cubic basis spans four cells, or eight median mesh edges.
    spacing = 2.*np.median(lengths[lengths > 0])
    x = (points-points.min(axis=0))/spacing
    lower = np.floor(x).astype(np.int64)
    u = x-lower
    basis = np.stack([(1-u)**3, 4-6*u*u+3*u**3, 1+3*u+3*u*u-3*u**3, u**3], axis=-1)/6.

    # Store only control points that contribute. Each row has 4^3 terms
    # regardless of the area of a fold or the number of coincident layers.
    strides = np.r_[1, np.cumprod(lower.max(axis=0)[:2]+4)]
    offsets = np.indices((4, 4, 4)).reshape(3, -1).T
    cells = (lower @ strides)[:, None] + (offsets @ strides)[None, :]
    _, columns = np.unique(cells.ravel(), return_inverse=True)
    support = np.ones_like(cells, dtype=float)
    for axis in range(3):
        support *= basis[:, axis, offsets[:, axis]]
    lattice = csr_matrix((support.ravel(), columns, len(offsets)*np.arange(len(points)+1)))
    mass = np.asarray(lattice.sum(axis=0)).ravel()
    control = (lattice.T @ field)/np.maximum(mass[:, None], np.finfo(float).eps)
    # Unrelated surfaces can approach one another in a bind pose. Do not
    # transfer an absent joint across the gap or promote a trace influence.
    fitted = np.minimum(lattice @ control, 2.*field)
    fitted /= fitted.sum(axis=1, keepdims=True)
    return fitted[inverse]
