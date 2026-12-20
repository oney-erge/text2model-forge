"""Propose a grip on an upright shaft. Geometry only, no rig or shape labels.

The caller specifies the hand and the axes of the rest mesh. The result is
advisory. A long straight cylinder can be scenery or a garment accessory.
"""

import numpy as np


def _sections(points, triangles, hand, rows):
    """Horizontal contour components. Weld XYZ on a copy to cross UV seams."""
    v, remap = np.unique(points, axis=0, return_inverse=True)
    tri = remap.reshape(-1)[triangles]
    lo = v[tri, 1].min(1)
    hi = v[tri, 1].max(1)
    for idx, y in enumerate(rows):
        cut = tri[(lo <= y) & (hi > y)]
        corners = v[cut]
        mask = corners[:, :, 1] > y
        edges = np.stack([cut, np.roll(cut, -1, axis=1)], axis=2)[
            mask != np.roll(mask, -1, axis=1)
        ]
        if not len(edges):
            continue
        crossing, ids = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
        p, q = v[crossing[:, 0]], v[crossing[:, 1]]
        section = p + (q - p) * ((y - p[:, 1]) / (q[:, 1] - p[:, 1]))[:, None]
        pair = ids.reshape(-1, 2)
        parent = np.arange(len(crossing))
        while True:
            groups = parent[pair]
            if (groups[:, 0] == groups[:, 1]).all():
                break
            np.minimum.at(parent, groups, groups.min(axis=1)[:, None])
            parent = parent[parent]
        for group in np.unique(parent):
            ring = section[parent == group][:, [0, 2]]
            if len(ring) < 5:
                continue
            centre = (ring.min(0) + ring.max(0)) * 0.5
            if centre[0] * hand < 0.095 or centre[1] < -0.03:
                continue
            radii = np.linalg.norm(ring - centre, axis=1)
            yield (
                idx,
                centre,
                np.median(radii),
                np.std(radii) / max(np.mean(radii), 1e-8),
                ring,
            )


def _estimate_axis(sections):
    candidates = [
        (idx, *centre, r)
        for idx, centre, r, variation, _ in sections
        if 0.004 < r < 0.04 and variation < 0.19
    ]
    if not candidates:
        raise ValueError("no circular contours on requested side")
    data = np.asarray(candidates)

    def support(x, z):
        return data[np.hypot(data[:, 1] - x, data[:, 2] - z) < 0.009]

    best = max(
        (support(*row[1:3]) for row in data), key=lambda x: len(np.unique(x[:, 0]))
    )
    centre = np.median(best[:, 1:3], axis=0)
    best = support(*centre)
    observations = np.unique(best[:, 0])
    if len(observations) < 20 or np.ptp(observations) < 48:
        raise ValueError("insufficient support for a vertical shaft")
    return centre, np.median(best[:, 3]), len(observations)


def profile(mesh, side="right"):
    if side not in {"left", "right"}:
        raise ValueError("grip side must be left or right")
    size = float(np.ptp(mesh.positions[:, 1]))
    if not np.isfinite(size) or size < 1e-6:
        raise ValueError("invalid height")
    mid = (mesh.positions.min(0) + mesh.positions.max(0)) / 2
    pts = (mesh.positions.astype(float) - mid) / size
    rows = np.arange(-0.4975, 0.5, 0.005)
    sections = list(_sections(pts, mesh.triangles, -1 if side == "right" else 1, rows))
    centre, radius, count = _estimate_axis(sections)
    inner = np.full(len(rows), np.inf)
    outer = np.zeros(len(rows))
    for i, _, _, _, ring in sections:
        d = np.linalg.norm(ring - centre, axis=1)
        if d.min() < inner[i]:
            inner[i], outer[i] = d.min(), d.max()
    return rows, mid, size, centre, float(radius), count, inner, outer


def suggest(mesh, side="right"):
    """Find a widened segment surrounded by exposed narrow shaft on both sides."""
    rows, mid, size, centre, radius, count, inner, outer = profile(mesh, side)
    broad = (inner < 2.2 * radius) & (outer > 1.85 * radius)
    narrow = (inner > 0.42 * radius) & (outer < 1.75 * radius)
    hand = np.flatnonzero(broad)
    if len(hand) < 5:
        raise ValueError("no grip evidence")
    regions = []
    for group in np.split(hand, np.where(np.diff(hand) > 3)[0] + 1):
        a, b = group[0], group[-1]
        if not -0.19 < rows[a : b + 1].mean() < 0.27 or not 5 <= len(group) <= 38:
            continue
        if narrow[max(0, a - 13) : a].sum() < 5 or narrow[b + 1 : b + 14].sum() < 5:
            continue
        if np.max(outer[group]) < 3.2 * radius:
            continue
        regions.append((a, b))
    if len(regions) != 1:
        raise ValueError(f"expected one contact region, found {len(regions)}")
    low, high = rows[list(regions[0])]
    centre3 = mid + size * np.array([centre[0], (low + high) / 2, centre[1]])
    # Keep a radius of the shaft around the hand to account for the web between fingers.
    cut = mid[1] + size * np.array([low - radius, high + radius])
    return {
        "grip": centre3.tolist(),
        "cut_y": cut.tolist(),
        "shaft_radius": radius * 0.90 * size,
        "seed_radius": radius * 1.70 * size,
        "circular_sections": count,
    }


def inspect_file(path, side, reference=None):
    import hashlib

    from .geometry import partition, read_mesh

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"input_sha256": sha, "requested_hand": side}
    mesh, _ = read_mesh(path, sha)
    try:
        binding = suggest(mesh, side)
        selected, split = partition(mesh, binding)
    except ValueError as e:
        return {**result, "status": "abstain", "reason": str(e)}
    result.update(status="proposal", binding=binding, split=split)
    if reference:
        manual, _ = partition(mesh, reference)
        result.update(
            triangle_iou=float((manual & selected).sum() / (manual | selected).sum()),
            centre_error_in_heights=float(
                np.linalg.norm(np.subtract(reference["grip"], binding["grip"]))
                / np.ptp(mesh.positions[:, 1])
            ),
        )
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    args = parser.parse_args()
    print(json.dumps(inspect_file(args.path, args.side), indent=2))
