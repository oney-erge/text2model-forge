"""Facts a vision model should not have to guess, measured on the mesh in well under a second.

All measurements work on floor-parallel cross-sections of a y-up glTF mesh: how many separate supports reach the
ground, whether thin panels or strands persist across heights (a horizontal stretcher does not), floating pieces, and
how round the top is. Numpy only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

GRID = 256


@dataclass
class Measurements:
    triangles: int
    supports: int  # separate regions near the ground (legs, feet, a plinth)
    support_counts_by_height: list[int]
    floating_pieces: int  # connected pieces under 2% of faces, away from the main body
    pieces: int
    sheet_regions: int  # thin walls (long, narrower than ~3.5% of width) persisting over several heights
    strand_regions: int  # thin specks of cross-section persisting over several heights
    top_roundness: float | None  # hull area / smallest enclosing rectangle: circle 0.79, square 1.0
    top_surface_ratio: float  # upward-facing area near the top / top outline area: a seat ~1, a ring far less
    top_regions: int  # separate cross-sections just below the top
    open_edges: int  # edges used by one triangle only: holes in the surface
    height_to_width: float
    notes: list[str] = field(default_factory=list)
    ambiguous_strand_regions: int = 0
    # Leg-like sections between 45% and 75% of the height beyond those that reach the ground: parts hanging above the
    # floor. Meaningful only where the top is the seat or table top (on a chair the backrest is up there).
    hanging_parts: int = 0
    # The largest piece not joined to the main body, as a share of all faces (a lantern that floats below its hand).
    largest_floating_share: float = 0.0
    # Where that piece is sideways, from the main body's middle, as a share of its width (the front faces +Z).
    floating_offset: float = 0.0
    # Separate large pieces whose box does not touch the main body's: another object delivered with the asset.
    separate_objects: int = 0
    # Outline of the bottom: circle 0.79, square 1.0 (a "square plinth").
    base_roundness: float | None = None
    # Where thin walls or strands persist, as (x, z, height) fractions, so a reviewer can look there.
    thin_locations: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(Path(path), force="mesh")
    # Exported GLBs split vertices at normal and colour seams; weld by position or every face looks floating.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh


def _face_labels(mesh: trimesh.Trimesh) -> np.ndarray:
    """A label per face naming its connected piece."""
    count = len(mesh.faces)
    labels = np.arange(count)
    adjacency = np.asarray(mesh.face_adjacency)
    if len(adjacency):
        a, b = adjacency[:, 0], adjacency[:, 1]
        while True:
            low = np.minimum(labels[a], labels[b])
            before = labels.copy()
            np.minimum.at(labels, labels[a], low)
            np.minimum.at(labels, labels[b], low)
            while True:
                jumped = labels[labels]
                if np.array_equal(jumped, labels):
                    break
                labels = jumped
            if np.array_equal(before, labels):
                break
    return labels


def _section_points(triangles: np.ndarray, height: float, up: int) -> np.ndarray:
    """Segments (n, 2, 2) where the floor-parallel plane at ``height`` cuts the triangles, in the two other axes."""
    y = triangles[:, :, up]
    cut = triangles[(y.min(axis=1) < height) & (y.max(axis=1) > height)]
    if not len(cut):
        return np.empty((0, 2, 2))
    other = [axis for axis in range(3) if axis != up]
    crossings = np.full((len(cut), 3, 3), np.nan)
    for edge, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        a, b = cut[:, first, up], cut[:, second, up]
        mask = (a - height) * (b - height) < 0
        t = (height - a[mask]) / (b[mask] - a[mask])
        crossings[mask, edge] = cut[mask, first] + (cut[mask, second] - cut[mask, first]) * t[:, None]
    valid = ~np.isnan(crossings[:, :, 0])
    two = valid.sum(axis=1) == 2
    picked = crossings[two][valid[two]].reshape(-1, 2, 3)
    return picked[:, :, other]


def _label(mask: np.ndarray) -> np.ndarray:
    """4-connected components of a boolean grid; 0 is background.

    Pointer jumping, as in ``_face_labels``: growing labels one cell per round took a long thin region hundreds of
    rounds (176 ms for a 256-cell ring against 1.3 ms here), and measuring one mesh took 2.4 s."""
    index = np.arange(mask.size).reshape(mask.shape)
    across = mask[:, :-1] & mask[:, 1:]
    down = mask[:-1] & mask[1:]
    a = np.concatenate([index[:, :-1][across], index[:-1][down]])
    b = np.concatenate([index[:, 1:][across], index[1:][down]])
    labels = np.arange(mask.size)
    while len(a):
        low = np.minimum(labels[a], labels[b])
        before = labels.copy()
        np.minimum.at(labels, labels[a], low)
        np.minimum.at(labels, labels[b], low)
        while True:
            jumped = labels[labels]
            if np.array_equal(jumped, labels):
                break
            labels = jumped
        if np.array_equal(before, labels):
            break
    return np.where(mask, labels.reshape(mask.shape) + 1, 0)


def _outline(segments: np.ndarray, low: np.ndarray, span: float) -> np.ndarray:
    """The cross-section's outline cells on a GRID x GRID mask."""
    if not len(segments):
        return np.zeros((GRID, GRID), bool)
    scale = (GRID - 3) / span
    points = (segments - low) * scale + 1
    lengths = np.ceil(np.linalg.norm(points[:, 1] - points[:, 0], axis=1) * 1.5).astype(int) + 1
    wall = np.zeros((GRID, GRID), bool)
    for steps in np.unique(lengths):
        chosen = points[lengths == steps]
        t = np.linspace(0.0, 1.0, int(steps))[None, :, None]
        samples = chosen[:, 0:1] * (1 - t) + chosen[:, 1:2] * t
        cells = np.clip(np.round(samples.reshape(-1, 2)).astype(int), 0, GRID - 1)
        wall[cells[:, 0], cells[:, 1]] = True
    return wall


def _filled(segments: np.ndarray, low: np.ndarray, span: float) -> np.ndarray:
    """The cross-section as a filled GRID x GRID mask."""
    wall = _outline(segments, low, span)
    if not wall.any():
        return wall
    outside = np.zeros_like(wall)
    outside[0, :] = outside[-1, :] = outside[:, 0] = outside[:, -1] = True
    outside &= ~wall
    while True:
        grown = outside.copy()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= ~wall
        if np.array_equal(grown, outside):
            break
        outside = grown
    return ~outside


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for shift in range(1, radius + 1):
        for axis in (0, 1):
            out &= np.roll(mask, shift, axis=axis) & np.roll(mask, -shift, axis=axis)
    return out


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for shift in range(1, radius + 1):
        out |= np.roll(out, 1, axis=0) | np.roll(out, -1, axis=0) | np.roll(out, 1, axis=1) | np.roll(out, -1, axis=1)
    return out


def _near(mask: np.ndarray, reach: int) -> np.ndarray:
    """``mask`` grown by ``reach`` cells in all eight directions."""
    out = mask.copy()
    for _ in range(reach):
        rows = out.copy()
        rows[1:] |= out[:-1]
        rows[:-1] |= out[1:]
        out = rows.copy()
        out[:, 1:] |= rows[:, :-1]
        out[:, :-1] |= rows[:, 1:]
    return out


def _thin_parts(mask: np.ndarray) -> np.ndarray:
    """Cells of a section narrower than about 3.5% of the width: what disappears under a morphological opening.

    The opening also shaves every sharp corner of a solid part. Those leftovers lie within two cells of what survived,
    so a thin region counts only if some of it reaches further: kept whole when it does, dropped when it does not. A
    plain cube used to report four stray strands (one per corner), and box-shaped props came out "unknown"."""
    radius = 4
    opened = _dilate(_erode(mask, radius), radius + 1)
    residue = mask & ~opened
    beyond = residue & ~_near(opened, 2)
    if not beyond.any():
        return beyond
    labels = _label(residue)
    return residue & np.isin(labels, np.unique(labels[beyond]))


def _regions(mask: np.ndarray) -> list[dict[str, float]]:
    """Connected regions of a mask with their oriented length and width, as fractions of the model's width."""
    labels = _label(mask)
    regions = []
    for value in np.unique(labels[labels > 0]):
        cells = np.argwhere(labels == value).astype(float)
        center = cells.mean(axis=0)
        offsets = cells - center
        if len(cells) > 2:
            _, vectors = np.linalg.eigh(np.cov(offsets.T))
            projected = offsets @ vectors
            extents = np.ptp(projected, axis=0) + 1
        else:
            extents = np.array([1.0, 1.0])
        short, long = sorted(extents / (GRID - 3))
        regions.append({"area": len(cells) / (GRID - 3) ** 2, "long": float(long), "short": float(short),
                        "x": float(center[0] / (GRID - 3)), "z": float(center[1] / (GRID - 3))})
    return sorted(regions, key=lambda region: -region["area"])


def _hull(points: np.ndarray) -> np.ndarray:
    ordered = points[np.lexsort((points[:, 1], points[:, 0]))]

    def half(sequence):
        out: list[np.ndarray] = []
        for point in sequence:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) > 0:
                    break
                out.pop()
            out.append(point)
        return out[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def _roundness(segments: np.ndarray) -> float | None:
    if len(segments) < 8:
        return None
    hull = _hull(np.unique(segments.reshape(-1, 2).round(6), axis=0))
    if len(hull) < 3:
        return None
    x, z = hull[:, 0], hull[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))
    best = None
    for angle in np.linspace(0, np.pi / 2, 46):
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        extents = np.ptp(hull @ rotation, axis=0)
        rectangle = float(extents[0] * extents[1])
        best = rectangle if best is None or rectangle < best else best
    return round(area / best, 3) if best else None


def _persistent(per_height: list[list[dict[str, float]]], keep, *, run: int = 3,
                places: list[tuple[float, float, int]] | None = None) -> int:
    """Regions matching ``keep`` that show up at roughly the same place over ``run`` consecutive heights. ``places``
    receives (x, z, last height index) of each."""
    chains: list[tuple[float, float, int, int]] = []  # x, z, length, last index
    longest: list[int] = []
    for index, regions in enumerate(per_height):
        for region in filter(keep, regions):
            for position, (x, z, length, last) in enumerate(chains):
                if last == index - 1 and abs(region["x"] - x) < 0.06 and abs(region["z"] - z) < 0.06:
                    chains[position] = (region["x"], region["z"], length + 1, index)
                    break
            else:
                chains.append((region["x"], region["z"], 1, index))
    longest = [length for _, _, length, _ in chains if length >= run]
    if places is not None:
        places.extend((x, z, last) for x, z, length, last in chains if length >= run)
    return len(longest)


def measure(path: Path, *, up: int = 1) -> Measurements:
    mesh = load_mesh(path)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    labels = _face_labels(mesh)
    ids, counts = np.unique(labels, return_counts=True)
    main = labels == ids[np.argmax(counts)]
    others = np.delete(counts, np.argmax(counts))
    largest_floating_share = float(others.max() / counts.sum()) if len(others) else 0.0
    separate = 0
    floating_offset = 0.0
    if len(others):
        body = triangles[main].reshape(-1, 3)
        body_low, body_high = body.min(axis=0), body.max(axis=0)
        gap = 0.02 * float(max(body_high - body_low))
        rest = np.argsort(-np.where(ids == ids[np.argmax(counts)], 0, counts))[0]
        largest = triangles[labels == ids[rest]].reshape(-1, 3)
        floating_offset = float(((largest[:, 0].min() + largest[:, 0].max()) / 2 - (body_low[0] + body_high[0]) / 2)
                                / max(body_high[0] - body_low[0], 1e-9))
        for identifier, count in zip(ids, counts):
            if identifier == ids[np.argmax(counts)] or count < 0.10 * counts.sum():
                continue
            piece = triangles[labels == identifier].reshape(-1, 3)
            if np.any(piece.min(axis=0) > body_high + gap) or np.any(piece.max(axis=0) < body_low - gap):
                separate += 1
    # Floating pieces are counted separately and kept out of the shape measurements.
    triangles = triangles[main]
    low3, high3 = triangles.reshape(-1, 3).min(axis=0), triangles.reshape(-1, 3).max(axis=0)
    height = float(high3[up] - low3[up])
    other = [axis for axis in range(3) if axis != up]
    width = float(max(high3[other[0]] - low3[other[0]], high3[other[1]] - low3[other[1]]))
    low = np.array([low3[other[0]], low3[other[1]]])

    def section(fraction: float) -> np.ndarray:
        return _filled(_section_points(triangles, low3[up] + fraction * height, up), low, width)

    def at(fraction: float) -> list[dict[str, float]]:
        return _regions(section(fraction))

    # Supports are counted from outlines, with gaps up to ~2% of the width bridged: a raw reconstruction has small
    # holes, a leg's section then fills as slivers, and a three-legged stool read as two.
    ground = []
    for fraction in (0.03, 0.08, 0.14, 0.2):
        outline = _outline(_section_points(triangles, low3[up] + fraction * height, up), low, width)
        regions = _regions(_dilate(outline, 3)) if outline.any() else []
        longest = max((region["long"] for region in regions), default=0.0)
        ground.append(sum(1 for region in regions if region["long"] >= 0.5 * longest))
    supports = int(np.median([count for count in ground if count] or [0]))

    def leg_like(fraction: float) -> int:
        outline = _outline(_section_points(triangles, low3[up] + fraction * height, up), low, width)
        regions = _regions(_dilate(outline, 3)) if outline.any() else []
        longest = max((region["long"] for region in regions), default=0.0)
        # A stretcher or ring joins legs into one long region, so only leg-sized ones are counted.
        return sum(1 for region in regions if region["long"] >= 0.5 * longest and region["long"] < 0.3)

    middle = int(np.median([leg_like(fraction) for fraction in (0.45, 0.6, 0.75)]))
    hanging = max(0, middle - supports) if supports else 0

    sampled = [_regions(_thin_parts(section(float(fraction)))) for fraction in np.linspace(0.22, 0.82, 16)]
    places: list[tuple[float, float, int]] = []
    sheets = _persistent(sampled, lambda r: r["long"] > 0.12, places=places)
    strand_candidate = lambda r: 0.004 < r["long"] < 0.04 and r["area"] > 3 / GRID**2
    strands = _persistent(sampled, lambda r: strand_candidate(r) and r["area"] > 8 / (GRID - 3)**2, places=places)
    heights = np.linspace(0.22, 0.82, 16)
    thin_locations = [[round(float(x), 3), round(float(z), 3), round(float(heights[last]), 3)] for x, z, last in places][:8]
    ambiguous_strands = _persistent(sampled, lambda r: strand_candidate(r) and r["area"] <= 8 / (GRID - 3)**2)

    floating = int(len(ids) - 1)

    top = _section_points(triangles, low3[up] + 0.97 * height, up)
    # Just under the very top, so a thin seat counts as one region (at 93% a tall stool's legs under its seat did).
    below_top = [region for region in at(0.985) if region["area"] > 0.002]
    top_area_ratio = 0.0
    outline = _hull(np.unique(top.reshape(-1, 2).round(6), axis=0)) if len(top) else np.empty((0, 2))
    if len(outline) >= 3:
        x, z = outline[:, 0], outline[:, 1]
        hull_area = 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        areas = np.linalg.norm(normals, axis=1) / 2
        upward = normals[:, up] > 0.7 * np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        high = triangles[:, :, up].mean(axis=1) > low3[up] + 0.85 * height
        top_area_ratio = float(areas[upward & high].sum() / hull_area) if hull_area else 0.0
    edges = np.sort(np.asarray(mesh.faces)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys = edges[:, 0].astype(np.int64) * len(mesh.vertices) + edges[:, 1]  # one integer per edge: sorting rows is slow
    open_edges = int(np.sum(np.unique(keys, return_counts=True)[1] == 1))
    return Measurements(
        triangles=int(len(mesh.faces)),
        supports=supports,
        support_counts_by_height=ground,
        floating_pieces=floating,
        pieces=int(len(ids)),
        sheet_regions=sheets,
        strand_regions=strands,
        top_roundness=_roundness(top),
        top_surface_ratio=round(top_area_ratio, 3),
        top_regions=len(below_top),
        open_edges=open_edges,
        height_to_width=round(height / width, 3) if width else 0.0,
        notes=["Very small thin regions may be rasterized corners or fine strands."] if ambiguous_strands else [],
        ambiguous_strand_regions=ambiguous_strands,
        hanging_parts=hanging,
        largest_floating_share=round(largest_floating_share, 4),
        floating_offset=round(floating_offset, 3),
        separate_objects=separate,
        base_roundness=_roundness(_section_points(triangles, low3[up] + 0.02 * height, up)),
        thin_locations=thin_locations,
    )
