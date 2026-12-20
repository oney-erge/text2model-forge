"""Exact projected triangle clearance constraints for a rear garment."""

from __future__ import annotations

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .cape_collision import _body_triangles, spread_lift


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _barycentric(p, triangles):
    a = triangles[:, 0]
    ab, ac = triangles[:, 1] - a, triangles[:, 2] - a
    d = _cross(ab, ac)
    valid = abs(d) > 1e-12
    safe = np.where(valid, d, 1.0)
    u, v = _cross(p - a, ac) / safe, _cross(ab, p - a) / safe
    weights = np.column_stack((1.0 - u - v, u, v))
    return weights, valid & (weights >= -1e-7).all(axis=1)


def triangle_constraints(cape, cape_faces, body, margin=0.004):
    """Return violated posterior-plane constraints at projected polygon vertices.

    The overlap of two projected triangles is a convex polygon. Their height
    difference is affine over it, so checking its vertices covers the whole
    polygon, including edge intersections missed by particle/centroid probes.
    """
    ct = cape[cape_faces]
    cp, bp = ct[:, :, [0, 2]], body[:, :, [0, 2]]
    cmin, cmax = cp.min(axis=1), cp.max(axis=1)
    bmin, bmax = bp.min(axis=1), bp.max(axis=1)
    cape_front = ct[:, :, 1].min(axis=1)
    body_rear = body[:, :, 1].max(axis=1)
    rows, columns, strengths = [], [], []

    for first in range(0, len(cp), 24):
        section = slice(first, first + 24)
        low, high = cmin[section], cmax[section]
        ci, bi = np.nonzero(
            (low[:, 0, None] <= bmax[:, 0])
            & (high[:, 0, None] >= bmin[:, 0])
            & (low[:, 1, None] <= bmax[:, 1])
            & (high[:, 1, None] >= bmin[:, 1])
            & (cape_front[section, None] <= body_rear + margin)
        )
        ci += first
        a, b = cp[ci], bp[bi]
        cy, by = ct[ci, :, 1], body[bi, :, 1]

        def record(weights, gap, valid, indices=ci):
            keep = valid & (gap > 1e-9)
            if keep.any():
                rows.append(indices[keep])
                w = np.maximum(weights[keep], 0.0)
                columns.append(w / w.sum(axis=1, keepdims=True))
                strengths.append(gap[keep])

        for corner in range(3):
            wb, valid = _barycentric(a[:, corner], b)
            wc = np.broadcast_to(np.eye(3)[corner], wb.shape)
            record(wc, (wb * by).sum(axis=1) + margin - cy[:, corner], valid)
            wc, valid = _barycentric(b[:, corner], a)
            record(wc, by[:, corner] + margin - (wc * cy).sum(axis=1), valid)

        for ca in range(3):
            cb = (ca + 1) % 3
            av = a[:, cb] - a[:, ca]
            for ba in range(3):
                bb = (ba + 1) % 3
                bv = b[:, bb] - b[:, ba]
                den = _cross(av, bv)
                valid = abs(den) > 1e-12
                safe = np.where(valid, den, 1.0)
                delta = b[:, ba] - a[:, ca]
                s, t = _cross(delta, bv) / safe, _cross(delta, av) / safe
                valid &= (
                    (s >= -1e-7) & (s <= 1.0000001) & (t >= -1e-7) & (t <= 1.0000001)
                )
                wc = np.zeros((len(ci), 3))
                wc[:, ca], wc[:, cb] = 1.0 - s, s
                yc = cy[:, ca] + s * (cy[:, cb] - cy[:, ca])
                yb = by[:, ba] + t * (by[:, bb] - by[:, ba])
                record(wc, yb + margin - yc, valid)

    if not rows:
        return np.empty((0, 3), dtype=np.int64), np.empty((0, 3)), np.empty(0)
    return (
        cape_faces[np.concatenate(rows)],
        np.concatenate(columns),
        np.concatenate(strengths),
    )


def constraint_lift(count, vertices, barycentric, required, mobility):
    """A nonnegative projection satisfies every overlapping-face inequality."""
    lift = np.zeros(count)
    if not len(required):
        return lift
    influence = barycentric * mobility[vertices]
    denominator = (barycentric * influence).sum(axis=1)
    increments = required[:, None] * influence / np.maximum(denominator[:, None], 1e-12)
    for k in range(3):
        np.maximum.at(lift, vertices[:, k], increments[:, k])
    return lift


def relax_garment_edges(poses, rest, faces, pinned, limit=0.04):
    """Resolve isolated compression or stretch while preserving a measured seam."""
    from .skin_strain import mesh_edges

    edges, lengths = mesh_edges(faces, rest)
    a, b = edges.T
    mobility = (~pinned).astype(float)
    ma, mb = mobility[a], mobility[b]
    total = np.maximum(ma + mb, 1e-8)
    result = poses.copy()
    for frame, original in enumerate(poses):
        points = result[frame]
        for _ in range(35):
            delta = points[b] - points[a]
            actual = np.linalg.norm(delta, axis=1)
            change = actual - np.clip(actual, lengths * 0.86, lengths * 1.14)
            correction = delta * (change / np.maximum(actual, 1e-10))[:, None]
            active = (abs(change) > 1e-7) & ((ma + mb) > 0)
            degree = np.maximum(
                1, np.bincount(np.r_[a[active], b[active]], minlength=len(points))
            )
            move = np.column_stack(
                [
                    np.bincount(
                        a,
                        weights=correction[:, axis] * ma / total,
                        minlength=len(points),
                    )
                    - np.bincount(
                        b,
                        weights=correction[:, axis] * mb / total,
                        minlength=len(points),
                    )
                    for axis in range(3)
                ]
            )
            points += 0.8 * move / degree[:, None]
            shift = points - original
            distance = np.linalg.norm(shift, axis=1)
            points[:] = (
                original
                + shift * np.minimum(1, limit / np.maximum(distance, 1e-12))[:, None]
            )
        result[frame] = points
    return result


def repair_exact_cape(
    source,
    rig,
    clip,
    local,
    rest,
    faces,
    pinned,
    cloth_fps,
    margin=0.004,
    clip_name=None,
    seam_translation=False,
):
    from .skin_strain import apply_body_morphs, morph_body_positions

    points, joints, weights, body_faces = _body_triangles(source, rig)
    root = next(i for i, joint in enumerate(rig.joints) if joint.parent_id is None)
    dense = clip.resampled(max(120.0, clip.fps) * 2)
    tracks = morph_body_positions(
        source, clip_name or clip.name, np.arange(dense.frames) / dense.fps
    )
    world = clip_world(rig, dense)
    skin = (
        np.linalg.inv(world[:, root])[:, None]
        @ world
        @ np.linalg.inv(rest_world(rig))[None]
    )
    edges = np.unique(
        np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    height = np.ptp(points[:, 2])
    mobility = np.where(pinned, 0.35, 1.0)
    pin_limit = 0.02 * height
    lift = np.zeros(local.shape[:2])
    clocks = np.linspace(0, len(local) - 1, dense.frames)
    constraints = []
    maximum = 0.0
    for t, clock in enumerate(clocks):
        lo = min(int(clock), len(local) - 1)
        hi = min(lo + 1, len(local) - 1)
        fraction = clock - lo
        cape = local[lo] * (1 - fraction) + local[hi] * fraction
        frame_points = apply_body_morphs(points, tracks, t)
        body = np.einsum(
            "nkij,nk,nj->ni", skin[t, joints, :3, :], weights, frame_points
        )[body_faces]
        ids, bary, need = triangle_constraints(cape, faces, body, margin)
        constraints.append((ids, bary, need))
        if not len(need):
            continue
        maximum = max(maximum, float(need.max()))
        shift = constraint_lift(len(cape), ids, bary, need, mobility)
        lift[lo] = np.maximum(lift[lo], shift)
        if fraction > 1e-6:
            lift[hi] = np.maximum(lift[hi], shift)

    alternatives = []
    # Keep the neckline congruent when the clearance constraint moves it.
    if seam_translation:
        lift[:, pinned] = lift[:, pinned].max(axis=1)[:, None]
    for slope in (0.025, 0.05, 0.075, 0.10):
        spread = spread_lift(
            lift, edges, lengths, np.zeros_like(pinned), cloth_fps, slope
        )
        spread[:, pinned] = np.minimum(spread[:, pinned], pin_limit)
        corrected = local.copy()
        corrected[:, :, 1] += spread
        stretch = abs(
            np.linalg.norm(
                corrected[:, edges[:, 0]] - corrected[:, edges[:, 1]], axis=2
            )
            / lengths
            - 1
        )
        residual = 0.0
        for clock, (ids, bary, need) in zip(clocks, constraints):
            if not len(need):
                continue
            lo = int(clock)
            hi = min(lo + 1, len(spread) - 1)
            offset = (1 - (clock - lo)) * spread[lo] + (clock - lo) * spread[hi]
            residual = max(
                residual,
                float(np.maximum(0, need - (offset[ids] * bary).sum(axis=1)).max()),
            )
        pin_shift = float(spread[:, pinned].max())
        alternatives.append(
            (
                residual,
                float(stretch.max()),
                float(np.percentile(stretch, 99)),
                pin_shift,
                slope,
                corrected,
                spread,
            )
        )
    # Clearance and maximum stretch are hard preview limits. Keep the most
    # conservative supported garment rather than concealing a failed seam.
    chosen = min(
        alternatives,
        key=lambda a: (a[0] > 1e-5, a[0] if a[0] > 1e-5 else 0.0, a[1], a[2], a[3]),
    )
    residual, stretch, p99, pin_shift, slope, corrected, spread = chosen
    return corrected, {
        "status": "unreviewed exact projected triangle repair",
        "samples": dense.frames,
        "fps": dense.fps,
        "margin_m": margin,
        "selected_spatial_slope": slope,
        "max_required_clearance_before_m": maximum,
        "max_required_clearance_after_m": residual,
        "max_posterior_displacement_m": float(spread.max()),
        "max_seam_adjustment_m": pin_shift,
        "seam_adjustment_limit_m": pin_limit,
        "max_edge_stretch_fraction": stretch,
        "stretch_p99": p99,
        "accepted_for_preview": residual < 1e-5 and stretch <= 0.20,
        "alternatives": [
            {
                "residual_m": a[0],
                "max_stretch": a[1],
                "stretch_p99": a[2],
                "pin_shift_m": a[3],
                "slope": a[4],
            }
            for a in alternatives
        ],
        "must_check_triangle_overlap_after_export": True,
    }
