"""Exact projected triangle clearance constraints for a rear garment."""

from __future__ import annotations

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .cape_collision import _body_triangles, contact_candidates, spread_lift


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


def triangle_constraints(cape, cape_faces, body, margin=0.004, *, body_faces=None):
    """Return violated posterior-plane constraints at projected polygon vertices.

    The overlap of two projected triangles is a convex polygon. Their height
    difference is affine over it, so checking its vertices covers the whole
    polygon, including edge intersections missed by particle/centroid probes.
    """
    ct = cape[cape_faces]
    cp = ct[:, :, [0, 2]]
    rows, columns, strengths = [], [], []

    for ci, pairs in contact_candidates(ct, body, body_faces, margin):
        a, b = cp[ci], pairs[:, :, [0, 2]]
        cy, by = ct[ci, :, 1], pairs[:, :, 1]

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


def _minimum_between(vectors):
    """Closest approach to zero along each linearly interpolated edge vector."""
    start = vectors[:-1]
    delta = vectors[1:] - start
    numerator = -np.einsum("ijk,ijk->ij", start, delta)
    denominator = np.einsum("ijk,ijk->ij", delta, delta)
    t = np.clip(numerator / np.maximum(denominator, 1e-20), 0., 1.)
    return start + delta * t[..., None], t


def edge_strain(poses, edges, lengths):
    """Bound strain over complete LINEAR morph segments, not just key poses."""
    vectors = poses[:, edges[:, 1]] - poses[:, edges[:, 0]]
    strain = abs(np.linalg.norm(vectors, axis=2) / lengths - 1)
    # Length is convex. Maxima occur at keys, minima can be between them.
    closest, _ = _minimum_between(vectors)
    strain[:-1] = np.maximum(strain[:-1], 1 - np.linalg.norm(closest, axis=2) / lengths)
    return strain


def _pin_clearance(seam, expected, clocks, limit):
    """Remaining posterior travel at each key, allowing for chest motion between keys."""
    low, high = np.floor(clocks).astype(int), np.ceil(clocks).astype(int)
    f = (clocks - low)[:, None, None]
    dx, dy, dz = ((1. - f) * seam[low] + f * seam[high] - expected).transpose(2, 0, 1)
    # A skin pin follows a rotation; a morph key follows a chord. Both
    # surrounding keys must fit the remaining radius at every sample.
    radius = max(0., limit - 1e-5)  # reserve 10 micrometres for float GLB playback
    room = np.sqrt(np.maximum(0., radius**2 - dx**2 - dz**2)) - dy
    budget = np.full(seam.shape[:2], radius)
    np.minimum.at(budget, low, room)
    np.minimum.at(budget, high, room)
    return np.maximum(0., budget)


def relax_garment_edges(poses, rest, faces, pinned, limit=0.04):
    """Repair both the morph keys and their interpolated minima, keeping the seam fixed."""
    from .skin_strain import mesh_edges

    edges, lengths = mesh_edges(faces, rest)
    a, b = edges.T
    mobility = (~pinned).astype(float)
    ma, mb = mobility[a], mobility[b]
    total = np.maximum(ma + mb, 1e-8)
    result = poses.copy()
    for _ in range(35):
        move = np.zeros_like(result)
        degree = np.zeros(result.shape[:2])
        vectors = result[:, b] - result[:, a]
        closest, t = _minimum_between(vectors)
        for delta, fraction in ((vectors, None), (closest, t)):
            actual = np.linalg.norm(delta, axis=2)
            change = actual - np.clip(actual, lengths * 0.86, lengths * 1.14)
            active = (abs(change) > 1e-7) & (ma + mb > 0)
            if fraction is not None:
                active &= (fraction > 0.) & (fraction < 1.) & (change < 0.)
            frame, edge = np.nonzero(active)
            if not len(edge):
                continue
            correction = delta[frame, edge] * (
                change[frame, edge] / (np.maximum(actual[frame, edge], 1e-10) * total[edge])
            )[:, None]
            # Split the shortest-vector correction between both contributing
            # keys in proportion to each key's interpolation coefficient.
            contributions = [(frame, 1.)]
            if fraction is not None:
                f = fraction[frame, edge, None]
                scale = 1. / ((1. - f)**2 + f**2)
                contributions = [(frame, (1. - f) * scale), (frame + 1, f * scale)]
            for key, factor in contributions:
                for vertex, mass in ((a, ma), (b, -mb)):
                    indices = (key, vertex[edge])
                    np.add.at(move, indices, correction * factor * mass[edge, None])
                    np.add.at(degree, indices, 1.)
        if not degree.any():
            break
        result += .8 * move / np.maximum(1, degree)[..., None]
        shift = result - poses
        distance = np.linalg.norm(shift, axis=2)
        result = poses + shift * np.minimum(1, limit / np.maximum(distance, 1e-12))[..., None]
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
    from .hand_fit import _local_surfaces
    from .skin_strain import morph_body_positions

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
    original_strain = float(edge_strain(local, edges, lengths).max())
    if original_strain > .20:
        local = relax_garment_edges(local, rest, faces, pinned)
    mobility = np.where(pinned, 0.35, 1.0)
    pin_limit = 0.02 * height
    lift = np.zeros(local.shape[:2])
    clocks = np.linspace(0, len(local) - 1, dense.frames)
    chest = next(i for i, j in enumerate(rig.joints) if j.joint_id == "chest")
    pins = rest[pinned] + np.asarray(rig.joints[root].translation)
    expected = pins @ skin[:, chest, :3, :3].transpose(0, 2, 1) + skin[:, chest, None, :3, 3]
    pin_budget = _pin_clearance(local[:, pinned], expected, clocks, pin_limit)
    constraints = []
    maximum = 0.0
    for clock, body in zip(clocks, _local_surfaces(points, joints, weights, skin, tracks), strict=True):
        lo = min(int(clock), len(local) - 1)
        hi = min(lo + 1, len(local) - 1)
        fraction = clock - lo
        cape = local[lo] * (1 - fraction) + local[hi] * fraction
        ids, bary, need = triangle_constraints(
            cape, faces, body, margin, body_faces=body_faces
        )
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
        spread[:, pinned] = np.minimum(spread[:, pinned], pin_budget)
        corrected = local.copy()
        corrected[:, :, 1] += spread
        stretch = edge_strain(corrected, edges, lengths)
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
        "max_edge_strain_before_morph_repair": original_strain,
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
