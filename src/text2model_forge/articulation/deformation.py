"""Geometry-only deformation measurements, independent of the rigging backend."""
from __future__ import annotations

import numpy as np


def edge_strain(rest: np.ndarray, posed: np.ndarray, edges: np.ndarray) -> dict[str, float | int]:
    """Measure edge length changes, excluding degenerate and sub-resolution rest edges.

    A large value is evidence for review, not a calibrated release threshold.
    Coordinates must be in the same space and have identical topology.
    """
    rest = np.asarray(rest, dtype=np.float64)
    posed = np.asarray(posed, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    if rest.ndim != 2 or rest.shape[1] != 3 or posed.shape != rest.shape:
        raise ValueError("rest and posed positions must have the same N x 3 shape")
    if edges.ndim != 2 or edges.shape[1] != 2 or not len(edges):
        raise ValueError("edges must be a nonempty E x 2 array")
    if not np.isfinite(rest).all() or not np.isfinite(posed).all():
        raise ValueError("vertex positions must be finite")
    if edges.min() < 0 or edges.max() >= len(rest):
        raise ValueError("edge indices must refer to existing vertices")
    lengths = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    nonzero = lengths[lengths > 0]
    if not len(nonzero):
        raise ValueError("mesh has no nonzero rest edges")
    minimum = float(np.median(nonzero) * 0.1)
    keep = lengths >= minimum
    measured = edges[keep]
    lengths = lengths[keep]
    posed_lengths = np.linalg.norm(posed[measured[:, 1]] - posed[measured[:, 0]], axis=1)
    ratios = posed_lengths / lengths
    stretched = ratios > 2.0
    return {
        "edges_measured": int(len(measured)),
        "edges_excluded": int(len(edges) - len(measured)),
        "minimum_rest_edge_length": minimum,
        "p99_absolute_change_fraction": float(np.percentile(np.abs(ratios - 1.0), 99)),
        "edges_over_twice_rest_length": int(np.count_nonzero(stretched)),
        "edge_length_share_over_twice_rest_length": float(lengths[stretched].sum() / lengths.sum()),
        "maximum_ratio": float(ratios.max()),
    }
