"""Match an unwrapped texture to the unchanged original triangles and corners."""
from __future__ import annotations

import numpy as np


def match_uvs(target_positions: np.ndarray, target_faces: np.ndarray, source_positions: np.ndarray,
              source_faces: np.ndarray, source_uv: np.ndarray, *, return_indices: bool = False):
    """Return target loop UVs; fail closed on missing, ambiguous or moved triangles.

    UV unwrap duplicates and reorders vertices, so vertex indices alone are not
    comparable. Grid keys find candidate triangles quickly; original floating
    point coordinates are then checked before any UV is accepted.
    """
    tp, sp = np.asarray(target_positions, dtype=np.float64), np.asarray(source_positions, dtype=np.float64)
    tf, sf, suv = np.asarray(target_faces, dtype=np.int64), np.asarray(source_faces, dtype=np.int64), np.asarray(source_uv)
    if (tp.ndim != 2 or tp.shape[1] != 3 or sp.ndim != 2 or sp.shape[1] != 3
            or tf.ndim != 2 or tf.shape[1] != 3 or sf.ndim != 2 or sf.shape[1] != 3
            or suv.shape != (len(sf), 3, 2) or not np.isfinite(tp).all() or not np.isfinite(sp).all()
            or not np.isfinite(suv).all() or not len(tf) or not len(sf)):
        raise ValueError("Invalid triangle or UV data")
    if tf.min() < 0 or tf.max() >= len(tp) or sf.min() < 0 or sf.max() >= len(sp):
        raise ValueError("Triangle vertex index is out of range")
    extent = max(float(np.ptp(tp, axis=0).max()), 1e-6)
    grid = 10000.0 / extent
    tolerance = max(1e-7, extent * 2e-6)
    output = np.empty((len(tf), 3, 2), dtype=np.float32)
    correspondence = np.full(len(tf), -1, dtype=np.int64)
    unmatched = np.ones(len(tf), dtype=bool)
    for shift in (0.0, 0.25, 0.5, 0.75):
        t = np.floor(tp * grid + shift).astype(np.int64)
        s = np.floor(sp * grid + shift).astype(np.int64)
        _, ids = np.unique(np.concatenate((t, s)), axis=0, return_inverse=True)
        tv, sv = ids[:len(t)][tf], ids[len(t):][sf]
        to, so = np.argsort(tv, axis=1), np.argsort(sv, axis=1)
        tk = np.take_along_axis(tv, to, axis=1).copy()
        sk = np.take_along_axis(sv, so, axis=1).copy()
        dtype = np.dtype((np.void, tk.dtype.itemsize * 3))
        ta, sa = tk.view(dtype).ravel(), sk.view(dtype).ravel()
        order = np.argsort(sa)
        sorted_source = sa[order]
        remaining = np.flatnonzero(unmatched)
        left = np.searchsorted(sorted_source, ta[remaining], side="left")
        right = np.searchsorted(sorted_source, ta[remaining], side="right")
        valid = (left < len(order)) & (right - left == 1)
        chosen = remaining[valid]
        source_ids = order[left[valid]]
        if len(chosen):
            target_sorted = np.take_along_axis(tp[tf[chosen]], to[chosen, :, None], axis=1)
            source_sorted = np.take_along_axis(sp[sf[source_ids]], so[source_ids, :, None], axis=1)
            close = np.max(np.abs(target_sorted - source_sorted), axis=(1, 2)) <= tolerance
            chosen, source_ids = chosen[close], source_ids[close]
            output[chosen[:, None], to[chosen]] = suv[source_ids[:, None], so[source_ids]]
            correspondence[chosen] = source_ids
            unmatched[chosen] = False
        if not unmatched.any():
            if len(np.unique(correspondence)) != len(correspondence):
                raise ValueError("UV transfer refused: a source triangle was reused")
            return (output, correspondence) if return_indices else output
    raise ValueError(f"UV transfer refused: {int(unmatched.sum())} unmatched or ambiguous triangles")
