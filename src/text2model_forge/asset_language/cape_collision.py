"""Keep a rear cape clear of the reconstructed body using sampled triangle depth."""

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .ground_skin import skin_primitives
from .texture_regions import _array
from .timing import _unpack_glb


def contact_candidates(cape, body, body_faces=None, margin=None):
    """Conservative face pairs in 3D, or with unbounded rear depth for projection.

    Reject whole body faces before allocating their XYZ triples. Each strip of
    adjacent cape faces then discards distant body bounds before pairwise tests.
    Strip order affects speed only. No resolution or sample count is reduced.
    """
    projected = margin is not None
    margin = margin if projected else 0.0
    if body_faces is not None:
        a, b, c = body_faces.T
        behind = body[:, 1] + margin >= cape[:, :, 1].min()
        keep = behind[a] | behind[b] | behind[c]
        if not projected:
            front = body[:, 1] <= cape[:, :, 1].max()
            keep &= front[a] | front[b] | front[c]
        body = body[body_faces[keep]]
    if not len(body):
        return
    low, high = cape.min(axis=1), cape.max(axis=1)
    a, b, c = body.transpose(1, 0, 2)
    bmin, bmax = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    bmax[:, 1] += margin
    if projected:
        bmin[:, 1] = -np.inf
    # Explicit axis comparisons avoid a large three-dimensional boolean array.
    x0, y0, z0 = np.ascontiguousarray(bmin.T)
    x1, y1, z1 = np.ascontiguousarray(bmax.T)
    rows, columns = [], []
    for start in range(0, len(cape), 20):
        lo, hi = low[start:start + 20], high[start:start + 20]
        left, front, bottom = lo.min(axis=0)
        right, back, top = hi.max(axis=0)
        ids = np.flatnonzero(
            (bottom <= z1) & (top >= z0) & (front <= y1) & (back >= y0)
            & (left <= x1) & (right >= x0)
        )
        if len(ids):
            ri, ci = np.nonzero(
                (lo[:, 0, None] <= x1[ids]) & (hi[:, 0, None] >= x0[ids])
                & (lo[:, 2, None] <= z1[ids]) & (hi[:, 2, None] >= z0[ids])
                & (lo[:, 1, None] <= y1[ids]) & (hi[:, 1, None] >= y0[ids])
            )
            rows.append(ri + start)
            columns.append(ids[ci])
    if rows:
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        for start in range(0, len(rows), 4096):
            yield rows[start:start + 4096], body[columns[start:start + 4096]]


def rear_depth(points, triangles):
    """Largest body Y at each X/Z coordinate, from actual triangle intersections."""
    projected = triangles[:, :, [0, 2]]
    start = projected[:, 0]
    ab = projected[:, 1] - start
    ac = projected[:, 2] - start
    denominator = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    low, high = projected.min(axis=1), projected.max(axis=1)
    valid = abs(denominator) > 1e-12
    depth = np.full(len(points), -np.inf)
    for first in range(0, len(points), 48):
        xz = points[first : first + 48, [0, 2]]
        x, z = xz[:, 0, None], xz[:, 1, None]
        rows, ids = np.nonzero(
            valid
            & (x >= low[:, 0])
            & (x <= high[:, 0])
            & (z >= low[:, 1])
            & (z <= high[:, 1])
        )
        delta = xz[rows] - start[ids]
        u = (delta[:, 0] * ac[ids, 1] - delta[:, 1] * ac[ids, 0]) / denominator[ids]
        v = (ab[ids, 0] * delta[:, 1] - ab[ids, 1] * delta[:, 0]) / denominator[ids]
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        ids, u, v = ids[inside], u[inside], v[inside]
        y = (
            triangles[ids, 0, 1]
            + u * (triangles[ids, 1, 1] - triangles[ids, 0, 1])
            + v * (triangles[ids, 2, 1] - triangles[ids, 0, 1])
        )
        np.maximum.at(depth, rows[inside] + first, y)
    return depth


def _body_triangles(source, rig):
    doc, blob = _unpack_glb(source)
    faces = []
    count = 0
    for node in doc["nodes"]:
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            size = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
            if primitive.get("mode", 4) != 4:
                raise ValueError("surface collision needs a triangle skin")
            indices = (
                _array(doc, blob, primitive["indices"], 1).ravel()
                if "indices" in primitive
                else np.arange(size)
            )
            faces.append(indices.reshape(-1, 3) + count)
            count += size
    points, joints, weights = [
        np.concatenate(value) for value in zip(*skin_primitives(source, rig))
    ]
    if len(points) != count or not faces:
        raise ValueError(
            "surface collision needs corresponding body triangles and skin"
        )
    return points, joints, weights, np.concatenate(faces)


def _required_lift(cape, body, edges, faces, pinned, margin):
    samples = np.concatenate([cape, cape[edges].mean(axis=1), cape[faces].mean(axis=1)])
    required = np.maximum(0, rear_depth(samples, body) + margin - samples[:, 1])
    lift = required[: len(cape)].copy()
    start = len(cape)
    for elements in (edges, faces):
        free = (~pinned[elements]).sum(axis=1)
        possible = free > 0
        delta = (
            required[start : start + len(elements)]
            * elements.shape[1]
            / np.maximum(free, 1)
        )
        for column in range(elements.shape[1]):
            np.maximum.at(lift, elements[possible, column], delta[possible])
        start += len(elements)
    lift[pinned] = 0
    return lift, required


def spread_lift(lift, edges, lengths, pinned, fps, slope=0.1):
    """Distribute a posterior displacement over time and neighbouring cloth edges."""
    spread = lift.copy()
    for offset in range(1, min(round(fps * 0.2), len(lift))):
        loss = 0.18 * offset / fps
        spread[offset:] = np.maximum(spread[offset:], lift[:-offset] - loss)
        spread[:-offset] = np.maximum(spread[:-offset], lift[offset:] - loss)
    for _ in range(20):
        previous = spread.copy()
        for frame in range(len(spread)):
            np.maximum.at(
                spread[frame],
                edges[:, 0],
                previous[frame, edges[:, 1]] - slope * lengths,
            )
            np.maximum.at(
                spread[frame],
                edges[:, 1],
                previous[frame, edges[:, 0]] - slope * lengths,
            )
        spread[:, pinned] = 0
    return spread


def repair_cape_surface(
    source, rig, clip, local, rest, faces, pinned, cloth_fps, margin=0.008
):
    """Project a rear cape against the actual skinned body, including intermediate poses.

    This is a one-sided garment constraint. It preserves the shoulder pins and
    never moves the skeleton, and records outstanding clearance at pinned seams.
    """
    points, joints, weights, body_faces = _body_triangles(source, rig)
    root = next(i for i, joint in enumerate(rig.joints) if joint.parent_id is None)
    dense = clip.resampled(max(120.0, clip.fps))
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
    lift = np.zeros(local.shape[:2])
    requirements = []
    clocks = np.linspace(0, len(local) - 1, dense.frames)
    for t, clock in enumerate(clocks):
        lo = min(int(clock), len(local) - 1)
        hi = min(lo + 1, len(local) - 1)
        fraction = clock - lo
        cape = local[lo] * (1 - fraction) + local[hi] * fraction
        body = np.einsum("nkij,nk,nj->ni", skin[t, joints, :3, :], weights, points)[
            body_faces
        ]
        needed, required = _required_lift(cape, body, edges, faces, pinned, margin)
        requirements.append(required)
        lift[lo] = np.maximum(lift[lo], needed)
        if fraction > 1e-6:
            lift[hi] = np.maximum(lift[hi], needed)

    alternatives = []
    for slope in (0.025, 0.05, 0.075, 0.1):
        spread = spread_lift(lift, edges, lengths, pinned, cloth_fps, slope=slope)
        corrected = local.copy()
        corrected[:, :, 1] += spread
        stretch = abs(
            np.linalg.norm(
                corrected[:, edges[:, 0]] - corrected[:, edges[:, 1]], axis=2
            )
            / lengths
            - 1
        )
        alternatives.append(
            (
                float(stretch.max()),
                float(np.percentile(stretch, 99)),
                slope,
                spread,
                corrected,
                stretch,
            )
        )
    _, _, slope, lift, corrected, stretch = min(alternatives, key=lambda item: item[:3])
    if not np.isfinite(stretch).all():
        raise ValueError("surface collision produced invalid cloth")
    residuals = []
    for clock, required in zip(clocks, requirements):
        lo = min(int(clock), len(local) - 1)
        hi = min(lo + 1, len(local) - 1)
        fraction = clock - lo
        delta = lift[lo] * (1 - fraction) + lift[hi] * fraction
        sampled = np.concatenate(
            [delta, delta[edges].mean(axis=1), delta[faces].mean(axis=1)]
        )
        residuals.append(float(np.maximum(0, required - sampled).max()))
    return corrected, {
        "status": "unreviewed rear surface projection",
        "samples": dense.frames,
        "fps": dense.fps,
        "margin_m": margin,
        "selected_spatial_slope": slope,
        "alternatives": [
            {"slope": item[2], "max_stretch": item[0], "stretch_p99": item[1]}
            for item in alternatives
        ],
        "max_required_clearance_before_m": float(np.max(requirements)),
        "max_required_clearance_after_m": max(residuals),
        "max_posterior_displacement_m": float(lift.max()),
        "max_edge_stretch_fraction": float(stretch.max()),
        "stretch_p99": float(np.percentile(stretch, 99)),
        "must_check_triangle_overlap_after_export": True,
    }
