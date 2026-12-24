"""Bounded surface repairs on projected vertex colours (docs/plan.md N.4 item 5). Numpy only, so Blender can use it.

``project_painted_vertex_surface.py`` reads ``--surface-edits EDITS.json``, which D8 writes from the optimizer's
overrides and the hash-checked D1 anchors (``studio_pipeline``), never from model text:

    {"recolor": [{"requirement_id": ..., "box": [x0, y0, x1, y1], "rgb": [r, g, b], "strength": 0.8, "tolerance": 18}],
     "exclude": [{"requirement_id": ..., "box": [x0, y0, x1, y1]}],
     "fill_hidden": "mean" | "symmetry" | "growth"}

Boxes are concept-image coordinates normalised to 0..1000 (``anchors.PartAnchor.box``). ``map_box`` carries them into
the registered reference's pixels with the registration's crop, scale and offset.

* ``surface.exclude_region``: the concept may not colour vertices whose reference pixel lies in the box (a shadow, a
  background scrap or a prop drawn over the subject); the painted views colour them instead.
* ``surface.fill_hidden``: vertices no camera saw take colour from the mirror vertex (``symmetry``, across the
  body's X = 0 plane) or grow in from their seen neighbours (``growth``), instead of the surface's mean colour.
  Their count is taken before the fill, so the coverage gate is never relaxed.
* ``surface.recolor_part``: vertices the reference camera sees, whose reference pixel lies in the anchor's box and
  matches the anchor's colour (the part's own pixels in the concept), move to the anchor colour by ``strength``;
  their one-ring neighbours move half as far, so the edge blends.
"""
from __future__ import annotations

import numpy as np

FILL_MODES = ("mean", "symmetry", "growth")


def map_box(box, source_size, crop_box, scale: float, offset) -> np.ndarray:
    """A 0..1000 concept box in the registered reference's pixels (top-down rows), as [x0, y0, x1, y1]."""
    width, height = float(source_size[0]), float(source_size[1])
    x0, y0, x1, y1 = (float(v) for v in box)
    corners = np.array([x0 * width / 1000.0, y0 * height / 1000.0, x1 * width / 1000.0, y1 * height / 1000.0])
    corners -= np.array([crop_box[0], crop_box[1], crop_box[0], crop_box[1]], dtype=np.float64)
    corners *= float(scale)
    corners += np.array([offset[0], offset[1], offset[0], offset[1]], dtype=np.float64)
    return corners


def in_box(xy: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Which rows of ``xy`` (pixel x, top-down y; NaN for unseen) fall inside ``box``."""
    x, y = xy[:, 0], xy[:, 1]
    with np.errstate(invalid="ignore"):
        return (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])


def _lab(rgb01: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) of sRGB values in 0..1, rows of 3."""
    rgb = np.clip(np.asarray(rgb01, dtype=np.float64), 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339], [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e(rgb01: np.ndarray, target_rgb255) -> np.ndarray:
    """CIE76 colour difference between rows of sRGB 0..1 and one sRGB 0..255 colour."""
    target = _lab(np.asarray(target_rgb255, dtype=np.float64)[None, :] / 255.0)[0]
    return np.linalg.norm(_lab(rgb01) - target, axis=-1)


def adjacency(edges: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR neighbours (offsets, indices) from an (E, 2) edge array."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    both = np.concatenate([edges, edges[:, ::-1]])
    order = np.argsort(both[:, 0], kind="stable")
    both = both[order]
    offsets = np.zeros(count + 1, dtype=np.int64)
    np.add.at(offsets, both[:, 0] + 1, 1)
    return np.cumsum(offsets), both[:, 1]


def _neighbour_mean(values: np.ndarray, weight: np.ndarray, csr) -> tuple[np.ndarray, np.ndarray]:
    offsets, indices = csr
    owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    total = np.zeros_like(values)
    np.add.at(total, owner, values[indices] * weight[indices, None])
    mass = np.zeros(len(offsets) - 1)
    np.add.at(mass, owner, weight[indices])
    return total, mass


def exclusion_mask(reference_xy: np.ndarray, boxes: list[np.ndarray]) -> np.ndarray:
    """Vertices whose reference pixel lies in any excluded box."""
    mask = np.zeros(len(reference_xy), dtype=bool)
    for box in boxes:
        mask |= in_box(reference_xy, box)
    return mask


def fill_hidden(colors: np.ndarray, covered: np.ndarray, mode: str, *, positions: np.ndarray | None = None,
                edges: np.ndarray | None = None, iterations: int = 400) -> np.ndarray:
    """Colours for the vertices no camera saw. ``mean`` is the old behaviour (the covered mean)."""
    if mode not in FILL_MODES:
        raise ValueError(f"fill_hidden must be one of {FILL_MODES}")
    out = np.array(colors, dtype=np.float64, copy=True)
    hidden = ~np.asarray(covered, dtype=bool)
    if not hidden.any():
        return out
    mean = out[~hidden, :3].mean(axis=0) if (~hidden).any() else np.full(3, 0.5)
    out[hidden, :3] = mean
    if mode == "symmetry":
        if positions is None:
            raise ValueError("symmetry needs vertex positions")
        known = np.flatnonzero(~hidden)
        if known.size:
            mirrored = np.asarray(positions, dtype=np.float64)[hidden] * np.array([-1.0, 1.0, 1.0])
            source = np.asarray(positions, dtype=np.float64)[known]
            nearest = np.empty(len(mirrored), dtype=np.int64)
            for start in range(0, len(mirrored), 2048):                 # chunked, no SciPy in Blender
                block = mirrored[start:start + 2048]
                d = ((block[:, None, :] - source[None, :, :]) ** 2).sum(-1)
                nearest[start:start + 2048] = known[np.argmin(d, axis=1)]
            out[hidden, :3] = out[nearest, :3]
    elif mode == "growth":
        if edges is None:
            raise ValueError("growth needs mesh edges")
        csr = adjacency(edges, len(out))
        known = (~hidden).astype(np.float64)
        for _ in range(iterations):                                      # grow one ring per pass from seen colour
            total, mass = _neighbour_mean(out[:, :3], known, csr)
            reached = hidden & (mass > 0) & (known == 0)
            if not reached.any():
                break
            out[reached, :3] = total[reached] / mass[reached, None]
            known[reached] = 1.0
    return out


def recolor_region(colors: np.ndarray, reference_xy: np.ndarray, reference_visible: np.ndarray,
                   reference_rgb: np.ndarray, box: np.ndarray, rgb255, *, strength: float, tolerance: float,
                   edges: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Move the anchored part's vertices toward the anchor colour; returns the colours and the region size."""
    if not 0.3 <= strength <= 1.0 or not 5.0 <= tolerance <= 40.0:
        raise ValueError("recolor strength must be 0.3-1.0 and tolerance 5-40")
    out = np.array(colors, dtype=np.float64, copy=True)
    region = np.asarray(reference_visible, dtype=bool) & in_box(reference_xy, box)
    if region.any():
        region[region] = delta_e(reference_rgb[region], rgb255) <= tolerance
    target = np.asarray(rgb255, dtype=np.float64) / 255.0
    amount = np.where(region, strength, 0.0)
    if edges is not None and region.any():
        offsets, indices = adjacency(edges, len(out))
        owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        touched = np.zeros(len(out), dtype=bool)
        touched[owner[region[indices]]] = True
        amount = np.where(~region & touched, strength * 0.5, amount)
    out[:, :3] = out[:, :3] * (1.0 - amount[:, None]) + target[None, :] * amount[:, None]
    return out, int(region.sum())
