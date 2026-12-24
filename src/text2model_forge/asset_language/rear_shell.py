"""Diagnose enclosed torso apertures in an aligned bind pose.

A reconstructed garment may have a front, a back and a connected inner
sheet. Such a shell can have a tunnel with no boundary edges. Look for
rear rays reaching the far wall through an otherwise intact surface.
"""

from dataclasses import dataclass

import numpy as np

from ..articulation.motion import rest_world
from .appearance_audit import _first_hit, _sample


def _placements(centres, margin, offsets):
    """Accept only footprints whose whole bilinear filter stays inside one chart."""
    offsets = np.rint(offsets).astype(int)
    centres = centres[((centres+offsets.min(0) >= 0) &
                       (centres+offsets.max(0) < margin.shape[::-1])).all(axis=1)]
    kept = []
    block = max(1, 200_000//len(offsets))
    for start in range(0, len(centres), block):
        sample = centres[start:start+block]
        x, y = (sample[:, None]+offsets).transpose(2, 0, 1)
        kept.append(sample[(margin[y, x] > 1.75).all(axis=1)])
    return np.vstack(kept) if kept else centres


def fabric_uv(texture, uv, points, faces, patch, fill, anchors, flat, step):
    """Sample a connected piece of the surrounding garment in native atlas space."""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    report = dict(method="flat", reason="insufficient rim evidence")
    pos = points[:len(uv), :3]
    faces = faces[(faces < len(uv)).all(axis=1)]
    near = cKDTree(patch[:anchors]).query(pos)[0] < 18*step
    xz = patch[:, [0, 2]].mean(axis=0)
    pixels = (pos[:, [0, 2]]-xz)*(4/step)+400
    rim = (patch[:anchors, [0, 2]]-xz)*(4/step)+400
    outward = rim-rim.mean(axis=0)
    probe = np.rint(rim + 7*outward/np.maximum(np.linalg.norm(outward, axis=1)[:, None], 1.e-8)).astype(int)
    if not near.any() or probe.min() < 0 or probe.max() >= 800:
        return flat, report
    _, hit, bary = _first_hit(pixels, pos[:, 1], faces, (800, 800))
    yx = tuple(probe.T[::-1])
    if (hit[yx] < 0).any():
        return flat, report
    target = _sample(texture, np.einsum("ij,ijk->ik", bary[yx], uv[faces[hit[yx]]]))
    baseline = np.linalg.norm(target-_sample(texture, flat[:anchors]), axis=1)
    report.update(flat_mean=float(baseline.mean()), flat_p90=float(np.quantile(baseline, .9)))
    typical = np.median(target, axis=0)
    variation = np.median(abs(target-typical), axis=0)
    if np.linalg.norm(variation) < 1.e-4:
        return flat, report

    # Estimate local texel density from mesh edges, excluding UV discontinuities.
    height, width = texture[0].shape[:2]
    xy = uv*[width, height]-.5
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(pos),)*2)
    islands = connected_components(graph, directed=False)[1]
    selected = near[a] & near[b]
    if not selected.any():
        return flat, report
    a, b = a[selected], b[selected]
    scale = np.median(np.linalg.norm(xy[a]-xy[b], axis=1)/np.maximum(1.e-8, np.linalg.norm(pos[a]-pos[b], axis=1)))
    local = patch-patch.mean(axis=0)
    plane = local @ np.linalg.svd(local, full_matrices=False)[2][:2].T * scale
    if not 8 < np.linalg.norm(np.ptp(plane, axis=0)) < 256:
        return flat, report
    color = _sample(texture, uv)
    error = np.linalg.norm(color-np.median(color[near], axis=0), axis=1)
    spread = np.quantile(error[near], .9)
    report.update(reason="no continuous swatch improved both rim errors")
    best = np.inf
    for island in np.unique(islands[near]):
        member = islands == island
        if np.sum(member & (error < spread)) < 32:
            continue
        lo = np.floor(xy[member].min(0)).astype(int)
        hi = np.ceil(xy[member].max(0)).astype(int)+1
        if lo.min() < 0 or (hi > [width, height]).any() or np.prod(hi-lo) > 512**2:
            continue
        mesh = faces[member[faces[:, 0]]]
        _, hit, _ = _first_hit(xy-lo, np.ones(len(pos)), mesh, tuple((hi-lo)[::-1]))
        grid = np.argwhere(hit >= 0)
        sample = _sample(texture, (grid[:, ::-1]+lo+.5)/[width, height])
        valid = np.zeros_like(hit, dtype=bool)
        valid[tuple(grid.T)] = np.linalg.norm(sample-typical, axis=1) < max(spread, np.quantile(baseline, .95))
        margin = distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
        centres = np.argwhere(margin[::3, ::3] > 8)[:, ::-1]*3
        if not len(centres):
            continue
        centres = centres[::max(1, len(centres)//1000)]
        for size in (.98, .88, .78, .68):
            for angle in np.arange(24)*np.pi/12:
                c, s = np.cos(angle), np.sin(angle)
                coords = plane @ [[c, -s], [s, c]] * size
                good = _placements(centres, margin, coords)
                if not len(good):
                    continue
                shape = tuple((np.ceil(np.ptp(coords, axis=0)).astype(int)+1)[::-1])
                _, inside, _ = _first_hit(coords-coords.min(0), np.ones(len(coords)), fill, shape)
                footprint = np.argwhere(inside >= 0)[:, ::-1]+np.rint(coords.min(0))
                if not len(footprint):
                    continue
                places = _placements(good, margin, footprint)
                batch = max(1, 32_768//len(coords))
                for start in range(0, len(places), batch):
                    at = places[start:start+batch, None]
                    candidate = (at+lo+.5+coords)/[width, height]
                    rgb = _sample(texture, candidate.reshape(-1, 2)).reshape(len(at), -1, 3)
                    errors = np.linalg.norm(rgb[:, :anchors]-target, axis=2)
                    mean, p90 = errors.mean(axis=1), np.quantile(errors, .9, axis=1)
                    accept = (mean < report["flat_mean"]) & (p90 < report["flat_p90"])
                    if not accept.any():
                        continue
                    median = np.median(rgb, axis=1)
                    dev = np.median(abs(rgb-median[:, None]), axis=1)
                    ratio = np.linalg.norm(dev, axis=1)/np.linalg.norm(variation)
                    score = (mean + .3*p90 + .4*np.linalg.norm(typical-median, axis=1)
                             + .25*np.linalg.norm(variation-dev, axis=1) + .008*(1-size))
                    score[~accept | (ratio < .5) | (ratio > 1.5)] = np.inf
                    i = score.argmin()
                    if score[i] < best:
                        best, flat = score[i], candidate[i].copy()
                        report.update(method="native chart", density_fraction=size, variation_ratio=float(ratio[i]),
                                      mean=float(mean[i]), p90=float(p90[i]), texels=len(footprint), reason=None)
    return flat, report


@dataclass
class Rim:
    samples: tuple
    anchors: np.ndarray
    coordinates: np.ndarray

    def weights(self, influence, rig):
        """Keep exact boundary influences and interpolate within the garment."""
        result = self.coordinates @ influence[self.anchors]
        return self._reduce(result, rig)

    @staticmethod
    def _reduce(result, rig):
        # Interpolation can introduce a fifth bone. Before truncating, collapse
        # redundant axial weights toward the intervening vertebra. Dropping a
        # low-weight arm influence abruptly can tear the fabric during a swing.
        names = [j.joint_id for j in rig.joints]
        parent, middle, child = [names.index(k) for k in ("spine_01", "spine_02", "chest")]
        extra = (result > 0).sum(axis=1) > 4
        part = np.minimum(result[:, parent], result[:, child]) * extra
        result[:, parent] -= part
        result[:, child] -= part
        result[:, middle] += 2 * part
        return result

    def tuck(self, positions, normals, joints, weights, surface, field, rig, step):
        """Keep the rolled inner lip behind its moving cover without cutting faces."""
        from scipy.spatial import Delaunay, cKDTree

        pos, normal, faces, _ = surface
        uv = positions[:, [0, 2]]
        loop = uv[self.anchors]
        distance, closest = cKDTree(loop).query(uv)
        local = ((uv > loop.min(axis=0)) & (uv < loop.max(axis=0))).all(axis=1)
        local &= (distance > 1.e-7) & (positions[:, 1] > pos[:, 1].min()-10*step)
        local &= positions[:, 1] < pos[:, 1].max()+10*step
        local[local] = _inside(loop, uv[local])
        rows = np.flatnonzero(local)
        if not len(rows):
            return None
        # Pull weights and depth from the same enclosing triangle. No other
        # sheet, distant wall or vertex outside the supported region moves.
        triangulation = Delaunay(pos[:, [0, 2]])
        triangle = triangulation.find_simplex(uv[rows])
        if np.any(triangle < 0):
            return None
        transform = triangulation.transform[triangle]
        ab = np.einsum("nij,nj->ni", transform[:, :2], uv[rows]-transform[:, 2])
        bary = np.column_stack((ab, 1-ab.sum(axis=1))).clip(0., 1.)
        corners = triangulation.simplices[triangle]
        predicted = np.einsum("ni,ni->n", pos[corners, 1], bary)
        gap = predicted-positions[rows, 1]
        keep = (gap >= -4*step) & (gap <= 10*step)
        if not keep.any():
            return None
        rows = rows[keep]
        field = np.einsum("ni,nij->nj", bary[keep], field[corners[keep]])
        values = self._reduce(field, rig)
        joints[rows] = np.argsort(-values, axis=1)[:, :4]
        weights[rows] = np.take_along_axis(values, joints[rows], axis=1)
        weights[rows] /= weights[rows].sum(axis=1, keepdims=True)
        displacement = np.maximum(0., 4*step-gap[keep])
        positions[rows, 1] -= displacement
        # Match normals on both sides of the shared edge, including UV splits.
        if normals is not None:
            shared = (distance < 1.e-7) & (abs(positions[:, 1]-pos[closest, 1]) < 1.e-7)
            normals[shared] = normal[closest[shared]]
        return dict(vertices=len(rows), indices=rows.tolist(),
                    relocated_indices=rows[displacement > 0].tolist(),
                    max_recess_m=float(displacement.max()))


def _loops(triangles):
    """Yield only simple closed boundaries after welding UV duplicates."""
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    unique, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    graph = {}
    for a, b in unique[count == 1]:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    visited = set()
    for start in graph:
        if start in visited:
            continue
        path, todo, valid = [], [start], True
        while todo:
            k = todo.pop()
            if k in visited:
                continue
            path.append(k)
            visited.add(k)
            valid &= len(graph[k]) == 2
            todo.extend(graph[k])
        if valid and len(path) >= 3:
            yield np.asarray(path)


def _inside(loop, xy):
    a, b = loop, np.roll(loop, 1, axis=0)
    x, y = xy.T[:, :, None]
    slope = np.divide(b[:, 0]-a[:, 0], b[:, 1]-a[:, 1],
                      out=np.zeros(len(a)), where=b[:, 1] != a[:, 1])
    hits = ((y > a[:, 1]) != (y > b[:, 1])) & (x < a[:, 0]+(y-a[:, 1])*slope)
    return hits.sum(axis=1) % 2 == 1


def _triangulate(loop, spacing):
    """Sample the interior, preserving the exact set of outside edges."""
    from scipy.spatial import Delaunay, QhullError, cKDTree

    low, high = loop.min(axis=0), loop.max(axis=0)
    uv = np.mgrid[low[0]:high[0]:spacing, low[1]:high[1]:spacing].reshape(2, -1).T
    uv = uv[_inside(loop, uv)]
    next_point = np.roll(loop, -1, axis=0)
    length = np.linalg.norm(next_point-loop, axis=1)
    # Empty edge diameters keep boundary edges in the Delaunay triangulation.
    distances = np.linalg.norm(uv[:, None]-(loop+next_point)*.5, axis=2)
    retain = (distances > length*.55+.5).all(axis=1) & (cKDTree(loop).query(uv)[0] > spacing*.55)
    sites = np.vstack((loop, uv[retain]))
    if len(sites) <= len(loop)+1:
        return None
    try:
        faces = Delaunay(sites).simplices
    except QhullError:
        return None
    faces = faces[_inside(loop, sites[faces].mean(axis=1)), ::-1]
    boundary = list(_loops(faces))
    if len(boundary) != 1:
        return None
    ring = boundary[0]
    if (len(ring) != len(loop) or ring.max() >= len(loop)
            or not np.all(np.isin(abs(ring-np.roll(ring, 1)), [1, len(loop)-1]))):
        return None
    # The harmonic extension on this planar disk has the identity on the rim.
    # Use the same linear map for depth residuals and all bone influences.
    a, b, c = np.vstack([np.roll(faces, i, axis=1) for i in range(3)]).T
    u, v = sites[a]-sites[c], sites[b]-sites[c]
    area = abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])
    if area.min() < 1.e-8:
        return None
    weights = np.zeros((len(sites), len(sites)))
    weights[a, b] = np.sum(u*v, axis=1)/area
    weights = np.maximum(0., weights+weights.T)
    laplace = np.diag(weights.sum(axis=1))-weights
    n = len(loop)
    try:
        inner = np.linalg.solve(laplace[n:, n:], -laplace[n:, :n])
    except np.linalg.LinAlgError:
        return None
    if inner.min() < -1.e-8 or not np.allclose(inner.sum(axis=1), 1.):
        return None
    return sites, faces, np.vstack((np.eye(n), inner.clip(0., 1.)))


def _distance(mask, radius):
    """Distance bands on the local pixel grid, capped outside the working area."""
    distance = np.where(mask, 0, radius+1)
    for _ in range(radius):
        padded = np.pad(distance, 1, constant_values=radius+1)
        neighbours = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        distance = np.minimum(distance, neighbours.min(axis=(-1, -2))+1)
    return distance


def _sew(hole, points, faces, center, step, middle, terms, coeff, rim):
    """Anchor to the first continuous outer band beyond the rolled lip."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    xy = (points[:, [0, 2]]-center[[0, 2]])/step + middle
    samples = hole[:, ::-1].astype(float)
    low, high = samples.min(axis=0)-40, samples.max(axis=0)+40
    near = ((xy > low) & (xy < high)).all(axis=1)
    source = faces[near[faces].all(axis=1)]
    if not len(source):
        return None
    # Use original positions as keys. UV duplicates must share the same
    # three-dimensional position to be eligible for an actual stitch.
    _, first, welded = np.unique(points[source.ravel(), :3], axis=0, return_index=True,
                                 return_inverse=True)
    slots = source.ravel()[first]
    triangles = welded.reshape(-1, 3)
    projected = xy[slots]
    residual = (points[slots, 1]-center[1]-terms(*projected.T[::-1]) @ coeff)/step
    a, b, c = points[source, :3].transpose(1, 0, 2)
    outward = np.cross(b-a, c-a)[:, 1] > 0
    visible = outward & (abs(residual[triangles]) < 12).all(axis=1)
    distance = cKDTree(samples).query(projected)[0]
    band = triangles[visible & (distance[triangles].mean(axis=1) > 8)]
    contours = []
    for indices in _loops(band):
        loop = projected[indices]
        if len(loop) > 256 or distance[indices].max() > 24:
            continue
        if _inside(loop, samples).all():
            contours.append(indices)
    if len(contours) != 1:
        return None
    indices = contours[0]
    result = _triangulate(projected[indices], spacing=6)
    if result is None:
        return None
    sites, fill, blend = result
    anchors = slots[indices]
    x, y = sites.T
    correction = blend @ residual[indices]
    depth = terms(y, x) @ coeff + step*correction
    pos = np.column_stack((center[0]+(x-middle)*step, center[1]+depth, center[2]+(y-middle)*step))
    pos[:len(anchors)] = points[anchors, :3]
    u, v = (sites-samples.mean(axis=0)).T
    normals = np.column_stack((-(coeff[1]+2*coeff[3]*u+coeff[4]*v),
                               np.full(len(sites), step), -(coeff[2]+2*coeff[5]*v+coeff[4]*u)))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return pos, normals, fill, Rim(rim, anchors, blend)


def _continuation(hole, depth, step, center, middle, points=None, faces=None):
    """Fit the local outer contour and recess its margin beneath the intact rim."""
    low = hole.min(axis=0)-16
    high = hole.max(axis=0)+17
    if (low < 0).any() or (high > depth.shape).any():
        raise ValueError("posterior opening too close to the inspection boundary")
    mask = np.zeros(high-low, dtype=bool)
    mask[tuple((hole-low).T)] = True
    distance = _distance(mask, 16)
    y, x = np.where((distance >= 3) & (distance <= 12))
    y, x = y+low[0], x+low[1]
    intact = depth[y, x] > 0
    if intact.mean() < .90:
        raise ValueError("posterior opening has no continuous supporting rim")
    y, x = y[intact], x[intact]
    cy, cx = hole.mean(axis=0)

    def terms(y, x):
        u, v = x-cx, y-cy
        return np.column_stack((np.ones(len(x)), u, v, u*u, u*v, v*v))

    mat = terms(y, x)
    target = depth[y, x]
    keep = np.ones(len(y), bool)
    for _ in range(5):
        if keep.mean() < .7 or keep.sum() < 200:
            raise ValueError("insufficient posterior rim inliers")
        coeff, _, rank, _ = np.linalg.lstsq(mat[keep], target[keep], rcond=None)
        error = abs(mat @ coeff-target)
        keep = error <= max(2*step, 2.5*np.median(error))
    if rank != 6 or np.median(error) > 4*step:
        raise ValueError("irregular posterior contour, inspect the reconstruction")
    grid = np.mgrid[low[0]:high[0]:2, low[1]:high[1]:2]
    rows, cols = grid.shape[1:]
    v, u = grid.reshape(2, -1)
    band = distance[v-low[0], u-low[1]]
    fitted = terms(v, u) @ coeff
    if fitted[band == 0].min() <= 0 or fitted[band == 0].max() > target.max()+5*step:
        raise ValueError("posterior depth estimate exceeds the supporting surface")
    if points is not None:
        surface = _sew(hole, points, faces, center, step, middle, terms, coeff, (y[keep], x[keep]))
        if surface is not None:
            return surface, float(np.median(error))
    inset = step * (2 + 10*np.clip((band-3)/10, 0, 1)**2)
    pos = np.column_stack((center[0]+(u-middle)*step, center[1]+fitted-inset,
                           center[2]+(v-middle)*step))
    up, across = np.gradient(pos.reshape(rows, cols, 3), axis=(0, 1))
    normals = np.cross(up, across).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    cells = np.arange(len(pos)).reshape(rows, cols)[:-1, :-1].ravel()
    cells = cells[band[cells] < 14]
    faces = (cells[:, None]+[0, cols, 1, 1, cols, cols+1]).reshape(-1, 3)
    used, remap = np.unique(faces, return_inverse=True)
    return ((pos[used], normals[used], remap.reshape(-1, 3), (y[keep], x[keep])),
            float(np.median(error)))


def inspect_posterior(points, faces, rig, *, closed=False):
    """Measure only enclosed far-wall exposure. Reconstruction requires explicit closure."""
    from .shell import openings

    joints = {j.joint_id: m[:3, 3] for j, m in zip(rig.joints, rest_world(rig))}
    center = joints["spine_02"]
    span = np.linalg.norm(joints["upper_arm_l"]-joints["upper_arm_r"])
    if not np.isfinite(span) or span < 1.e-6:
        raise ValueError("missing shoulder span for posterior inspection")
    step, middle = span/300, 240
    pixels = (points[:, [0, 2]]-center[[0, 2]])/step + middle
    depth, ids, bary = _first_hit(pixels, points[:, 1]-center[1], faces, (2*middle+1,)*2)
    result = dict(declared_closed=closed, candidates=[], pixel_m=float(step), visual_approval=False)
    repairs = []
    for hole in openings(depth > 0.):
        y, x = hole.T
        low, high = hole.min(axis=0), hole.max(axis=0)
        z0, z1 = center[2] + (np.array([low[0], high[0]])-middle)*step
        if (len(hole) < 160 or abs(x-middle).max()*step > .5*span
                or z0 < joints["pelvis"][2] or z1 > joints["neck"][2]):
            continue
        far = depth[y, x]
        fraction = float(np.mean(np.isfinite(far) & (far < -.08*span)))
        if fraction < .95:
            continue
        height, width = (high-low+1)*step
        item = dict(center_xz_m=(center[[0, 2]]+(hole.mean(axis=0)[::-1]-middle)*step).tolist(),
                    width_m=float(width), height_m=float(height), opposite_wall_fraction=fraction,
                    pixels=len(hole), reconstructed=False)
        result["candidates"].append(item)
        if closed:
            if height > .40*span or width > .25*span:
                raise ValueError("posterior opening too large for local closure")
            surface, residual = _continuation(hole, depth, step, center, middle, points, faces)
            binding = surface[-1]
            item["anchored_edges"] = len(binding.anchors) if isinstance(binding, Rim) else 0
            item.update(reconstructed=True, rim_median_error_m=residual)
            repairs.append((surface, ids, bary, "rear_torso"))
    return result, repairs
