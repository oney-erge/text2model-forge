"""Reduce bind-weight leakage from a hanging weapon arm onto the torso."""

import hashlib

import numpy as np

from ..articulation.motion import dense_to_sparse, rest_world
from .cape_collision import _body_triangles
from .skin_import import smooth_weights, taper_weights
from .timing import _pack_glb, _unpack_glb


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _arm_field(vertices, edges, lengths, shoulder, depth, side, span):
    """A screened harmonic arm share on the welded surface.

    For each edge a-b the displacement introduced by blending scales
    with (share_a-share_b) times the lever arm about the shoulder.
    Penalize this gradient in units of the edge length. Evidence for a
    particular owner is strong on the midline and distal limb, weak
    where the sleeve, chest and shoulder occupy the same volume.
    """
    a, b = edges.T
    spacing = np.median(lengths)
    lever = (vertices[a]+vertices[b])*.5 - shoulder
    conductance = (np.sum(lever*lever, axis=1) + (.35*span)**2) / (lengths**2 + (.15*spacing)**2)
    conductance /= np.median(conductance)
    target = _ease((side-.55)/.4) * _ease((depth+.3)/.4)
    certainty = _ease((abs(side-.75)-.12)/.22) * (_ease((depth-.4)/.4) + .1)
    certainty += 5 * (_ease((depth-.65)/.55)*_ease((side-.80)/.2) + _ease((.5-side)/.45))
    mass = (spacing/(.2*span))**2 * (certainty + .001)
    n = len(vertices)
    diagonal = mass + np.bincount(a, conductance, n) + np.bincount(b, conductance, n)
    rhs = mass * target
    try:
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import spsolve
    except ImportError:
        # The standalone reference path also runs with NumPy alone.
        # Jacobi-preconditioned conjugate gradients on the same graph.
        def apply(v):
            return (diagonal*v - np.bincount(a, conductance*v[b], n)
                    - np.bincount(b, conductance*v[a], n))

        value = target.copy()
        residual = rhs - apply(value)
        step = residual / diagonal
        norm = residual @ step
        stop = max(1.e-24, norm*1.e-16)
        for _ in range(min(n, 1024)):
            if norm <= stop:
                break
            gradient = apply(step)
            ratio = norm / (step @ gradient)
            value += ratio*step
            residual -= ratio*gradient
            update = residual / diagonal
            next_norm = residual @ update
            step = update + (next_norm/norm)*step
            norm = next_norm
        if norm > stop:
            raise ValueError("arm weight solve did not converge")
        return value
    graph = coo_matrix((conductance, (a, b)), shape=(n, n)).tocsr()
    return spsolve(diags(diagonal)-graph-graph.T, rhs)


def _repair(rig, socket, points, joints, weights, faces):
    """Reconcile arm and torso across connected surfaces without changing the grasp."""
    from .skin_strain import mesh_edges

    ids = [j.joint_id for j in rig.joints]
    upper, lower, hand = [ids.index(name + socket[-1]) for name in ("upper_arm_", "lower_arm_", "hand_")]
    bind = rest_world(rig)[:, :3, 3]
    shoulder, elbow, wrist = bind[[upper, lower, hand]]
    center = bind[ids.index("chest"), 0]
    drop = shoulder[2] - elbow[2]
    if drop < 1.e-6 or elbow[2] <= wrist[2] or abs(shoulder[0]-center) < 1.e-6:
        return None
    x, first, inverse = np.unique(points[:, :3].round(6), axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    axis = np.interp(x[:, 2], [wrist[2], elbow[2], shoulder[2]], bind[[hand, lower, upper], 0])
    if np.any((axis-center)*(shoulder[0]-center) <= 0):
        return None
    side = (x[:, 0]-center)/(axis-center)
    down = (shoulder[2]-x[:, 2])/drop
    selected = (side > -.5) & (down > -.65) & (down < 2.1)
    region = np.flatnonzero(selected)
    slots = first[region]
    original = np.zeros((len(region), len(ids)))
    np.add.at(original, (np.arange(len(region))[:, None], joints[slots]), weights[slots])
    strength = original[:, [upper, lower, hand]].sum(axis=1)
    mixed = (strength > 1.e-5) & (strength < 1.-1.e-5)
    if not mixed.any():
        return None
    vertices = x[region]
    triangles = inverse[faces]
    local = np.searchsorted(region, triangles[selected[triangles].all(axis=1)])
    edges, lengths = mesh_edges(local, vertices)
    if not len(edges):
        return None
    depth, lateral = down[region], side[region]
    share = _arm_field(vertices, edges, lengths, shoulder, depth, lateral, drop).clip(0., 1.)
    # Keep the donor's split between upper arm and forearm and the
    # relative distribution among torso bones. The solved coordinate
    # changes how strongly these two groups compete at the surface.
    target = original.copy()
    target[:, [upper, lower, hand]] = 0.
    target[target.sum(axis=1) < 1.e-8, ids.index("chest")] = 1.
    target *= ((1-share)/target.sum(axis=1))[:, None]
    flex = original[:, lower]/np.maximum(strength, 1.e-8)
    flex = np.where(strength > 1.e-4, flex, _ease((depth-.8)/.4))
    target[:, upper], target[:, lower] = share*(1-flex), share*flex

    # Carry support evidence through exactly the same surface diffusion
    # so a disconnected component with no ambiguous binding stays fixed.
    field = smooth_weights(vertices, local, np.column_stack((target, mixed)))
    blend = (_ease(field[:, -1]/.1)*_ease((lateral+.5)/.5)*_ease((depth+.65)/.45)
             * _ease((2.-depth)/.55)*(1-_ease(original[:, hand]/.05)))
    refined = taper_weights(original + blend[:, None]*(field[:, :-1]-original))
    modified = np.max(abs(refined-original), axis=1) > 1.e-6
    if not modified.any():
        return None
    lookup = np.full(len(x), -1, dtype=int)
    lookup[region[modified]] = np.flatnonzero(modified)
    rows = lookup[inverse]
    changed = np.flatnonzero(rows >= 0)
    new_joints, new_weights = dense_to_sparse(refined[rows[changed]], 4)
    return changed, new_joints, new_weights


def _diameters(xyz, shoulder, axis, depth, factor):
    """Locate opposing samples on the arm without joining their topology.

    Reflect about the measured bone axis and match near the same axial station.
    The match must be closer to the reflected sample than the axis itself.
    A one-sided surface alone cannot establish a diameter.
    """
    from scipy.spatial import cKDTree

    active = np.flatnonzero((factor > .1) & (depth > .1) & (depth < .9))
    radial = xyz - (shoulder + depth[:, None]*axis)
    span = np.linalg.norm(axis)
    axial = 3*depth[active]*span
    tree = cKDTree(np.column_stack([radial[active], axial]))
    distance, match = tree.query(np.column_stack([-radial[active], axial]))
    radius = np.linalg.norm(radial[active], axis=1)
    paired = (distance < .92*radius) & (radius > .04*span)
    a, b = active[paired], active[match[paired]]
    return a, b, np.linalg.norm(radial[a]-radial[b], axis=1)


def _surface_orientation(xyz, triangles, alpha, rotations, spacing):
    """Oriented rest area in the moving bone frame. Exclude degenerate faces."""
    faces = triangles[(triangles >= 0).all(axis=1)]
    support = alpha[faces].mean(axis=1)
    a, b, c = faces.T
    normal = np.cross(xyz[b]-xyz[a], xyz[c]-xyz[a])
    area2 = (normal**2).sum(axis=1)
    keep = (support > .25) & (area2 > (.12*spacing**2)**2)
    # Signed projected area divided by bind area is one at rigid transport.
    target = (normal[keep]/area2[keep, None]) @ rotations.transpose(0, 2, 1)
    return faces[keep].T, target, support[keep]**2


def _fold_penalty(surface, position, delta, importance):
    """Gauss–Newton terms for compressed or flipped triangles under the sleeve."""
    from scipy.sparse import coo_matrix

    (a, b, c), target, support = surface
    n = position.shape[1]

    def project(vector):
        return np.einsum("tij,tij->ti", vector, target)

    signed = project(np.cross(position[:, b]-position[:, a], position[:, c]-position[:, a]))
    error = np.minimum(signed-.8, 0.)
    weight = (error < 0)*support[None, :]*importance
    partials = []
    diagonal, gradient = np.zeros((2, n))
    for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
        jac = project(np.cross(delta[:, i], position[:, j]-position[:, k]))
        partials.append(jac)
        diagonal += np.bincount(i, (weight*jac*jac).sum(axis=0), n)
        gradient += np.bincount(i, (weight*jac*error).sum(axis=0), n)
    off = coo_matrix((n, n)).tocsr()
    for i, j, p, q in ((a,b,0,1), (b,c,1,2), (c,a,2,0)):
        value = (weight*partials[p]*partials[q]).sum(axis=0)
        off += coo_matrix((value, (i, j)), shape=(n, n)).tocsr()
    return diagonal, gradient, off


def _preserve_volume(rig, clip, socket, points, joints, weights, faces, repair):
    """Fit bounded arm shares to the sampled harmonic skin.

    Each position is p+x*d, where d points toward rigid arm transport.
    Fit surface edges, transverse widths and oriented areas across poses.
    The lower bound on x lets overloaded vertices return weight to the
    chest without making an influence negative or adding a new joint.
    No joint, topology or support outside the harmonic repair is changed.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    from ..articulation.motion import clip_world
    from .skin_strain import _affine, _pose, mesh_edges

    changed, slots, values = repair
    names = [j.joint_id for j in rig.joints]
    upper, lower, hand = [names.index(k+socket[-1]) for k in ("upper_arm_", "lower_arm_", "hand_")]
    bind = rest_world(rig)
    shoulder, elbow = bind[[upper, lower], :3, 3]
    axis = elbow-shoulder
    span = np.linalg.norm(axis)
    if span <= 1.e-8:
        return repair
    vertices, first, remap = np.unique(points[:, :3].round(6), axis=0, return_index=True, return_inverse=True)
    remap = remap.ravel()
    j, w = joints.copy(), weights.copy()
    j[changed], w[changed] = slots, values
    j, w = j[first], w[first]
    depth = (vertices-shoulder) @ axis / span**2
    strength = (w*(j == upper)).sum(axis=1)*_ease((depth+.22)/.45)*_ease((1.05-depth)/.48)
    movable = (strength > .015) & np.isin(first, changed) & ~np.any((j == hand) & (w > 0), axis=1)
    edges, lengths = mesh_edges(remap[faces], vertices)
    mask = movable[edges].any(axis=1)
    if not mask.any():
        return repair
    lengths = lengths[mask]
    region, indices = np.unique(edges[mask], return_inverse=True)
    a, b = indices.reshape(-1, 2).T
    transform = clip_world(rig, clip) @ np.linalg.inv(bind)

    def severity(joint, parent):
        # ||R1-R2||_F^2 = 8 sin^2(theta/2).
        diff = transform[:, joint, :3, :3]-transform[:, parent, :3, :3]
        return np.sum(diff*diff, axis=(1, 2))/8

    swing = severity(upper, names.index("chest"))
    if swing.max() < 1.e-8:
        return repair
    peak = swing.argmax() + np.arange(-2, 3)*max(1, clip.frames//100)
    frames = np.unique(np.r_[np.linspace(0, clip.frames-1, 6, dtype=int),
                             peak.clip(0, clip.frames-1), severity(lower, upper).argmax()])
    importance = (.15+(swing[frames, None]/swing.max())**2)/len(frames)
    poses = transform[frames]
    xyz = vertices[region]
    base = np.array([_pose(_affine(m, j[region], w[region]), xyz) for m in poses])
    alpha = (w[region]*(j[region] == upper)).sum(axis=1)
    focus = _ease((depth[region]+.08)/.36)*_ease((1.11-depth[region])/.48)
    confidence = _ease((alpha-.15)/.35)
    factor = np.maximum(strength[region], confidence*focus)*movable[region]
    # alpha + x*factor*(1-alpha) >= 0
    loosen = np.minimum(1., alpha/np.maximum((1.-alpha)*factor, 1.e-10))
    mesh_count = len(a)
    left, right, widths = _diameters(xyz, shoulder, axis, depth[region], factor)
    a, b, lengths = np.r_[a, left], np.r_[b, right], np.r_[lengths, widths]
    lookup = np.full(len(vertices), -1, dtype=int)
    lookup[region] = np.arange(len(region))
    surface = _surface_orientation(xyz, lookup[remap[faces]], alpha, poses[:, upper, :3, :3],
                                   np.median(lengths[:mesh_count]))
    delta = xyz @ poses[:, upper, :3, :3].transpose(0, 2, 1) + poses[:, None, upper, :3, 3] - base
    delta *= factor[None, :, None]
    edge, da, db = base[:, b]-base[:, a], -delta[:, a], delta[:, b]
    # A length along the limb cannot compensate for lost width.
    axis_world = poses[:, upper, :3, :3] @ (axis/span)
    for vector in (edge, da, db):
        v = vector[:, mesh_count:]
        v -= np.sum(v*axis_world[:, None], axis=-1, keepdims=True)*axis_world[:, None]
    n = len(region)
    x = np.zeros(n)
    prior = .25*np.sqrt(swing.max())*focus*confidence

    def scatter(left, right):
        return np.bincount(a, left.sum(axis=0), n)+np.bincount(b, right.sum(axis=0), n)

    for _ in range(8):
        chord = edge + x[a][None, :, None]*da + x[b][None, :, None]*db
        size = np.linalg.norm(chord, axis=-1)
        direction = chord/np.maximum(size[:, :, None]*lengths[None, :, None], 1.e-15)
        ja = np.einsum("tij,tij->ti", da, direction)
        jb = np.einsum("tij,tij->ti", db, direction)
        error = size/lengths-1
        # Penalize both localized stretch and long visible tears.
        weight = np.empty_like(error)
        change = (size[:, :mesh_count]-lengths[:mesh_count])/span
        strain = error[:, :mesh_count]
        weight[:, :mesh_count] = ((1.+(strain/.35)**2+(change/.01)**2+(change/.03)**6)
                                  * (1.+(strain/.4)**2))
        weight[:, mesh_count:] = 20.
        weight *= importance
        diagonal = scatter(weight*ja*ja, weight*jb*jb)+1.
        cross = coo_matrix(((weight*ja*jb).sum(axis=0), (a, b)), shape=(n, n)).tocsr()
        rhs = prior-x-scatter(weight*ja*error, weight*jb*error)
        diag, grad, off = _fold_penalty(surface, base+delta*x[None, :, None], delta, 10*importance)
        cross += off
        step = spsolve(diags(diagonal+diag)+cross+cross.T, rhs-grad)
        x = np.clip(x+.3*step, -loosen, 1.)
    share = np.zeros(len(vertices))
    share[region] = x*factor
    blend = share[remap[changed], None]
    fitted = np.maximum(0., (1.-blend)*values+blend*(slots == upper))
    return changed, slots, fitted/fitted.sum(axis=1, keepdims=True)


def _screen(rig, clip, points, joints, weights, faces, repair):
    """Compare identical edges at representative source poses before committing weights."""
    from ..articulation.motion import clip_world
    from .skin_strain import mesh_edges

    changed, slots, values = repair
    touched = np.zeros(len(points), dtype=bool)
    touched[changed] = True
    nearby = faces[touched[faces].any(axis=1)]
    edges, lengths = mesh_edges(nearby, points[:, :3])
    active, remap = np.unique(edges, return_inverse=True)
    a, b = remap.reshape(-1, 2).T
    world = clip_world(rig, clip) @ np.linalg.inv(rest_world(rig))
    samples = np.unique(np.rint(np.linspace(0, clip.frames-1, int(np.ceil(np.sqrt(clip.frames)))+1)).astype(int))

    def measure(j, w):
        metrics = []
        for i in samples:
            placed = np.einsum("nkij,nk,nj->ni", world[i, j, :3], w, points[active])
            error = abs(np.linalg.norm(placed[b]-placed[a], axis=1)-lengths)
            metrics.append((np.quantile(error/lengths, .99), error.max()))
        worst = np.max(metrics, axis=0)
        return dict(p99=float(worst[0]), max_edge_change_m=float(worst[1]))

    j, w = joints[active].copy(), weights[active].copy()
    before = measure(j, w)
    indices = np.searchsorted(active, changed)
    j[indices], w[indices] = slots, values
    after = measure(j, w)
    return dict(samples=samples.tolist(), edges=len(lengths), before=before, after=after,
                accepted=all(after[k] <= before[k]+1.e-9 for k in before))


def refine_weapon_weights(source, rig, socket, *, clip=None, preserve_volume=False):
    """Return a separate skin and evidence. The original skin stays reusable."""
    if socket not in {"hand_l", "hand_r"} or rig.family != "humanoid":
        raise ValueError("weapon weights require a humanoid hand socket")
    if preserve_volume and clip is None:
        raise ValueError("volume preservation needs a sampled motion")
    points, joints, weights, faces = _body_triangles(source, rig)
    repair = _repair(rig, socket, points, joints, weights, faces)
    digest = hashlib.sha256(source).hexdigest()
    report = {
        "method": "screened harmonic arm weights",
        "socket": socket,
        "source_sha256": digest,
        "sha256": digest,
        "changed_vertices": 0,
        "visual_approval": False,
    }
    if repair is None:
        return source, report
    if clip is not None:
        report["pose_screen"] = _screen(rig, clip, points, joints, weights, faces, repair)
        if not report["pose_screen"]["accepted"]:
            return source, report
        if preserve_volume:
            try:
                candidate = _preserve_volume(rig, clip, socket, points, joints, weights, faces, repair)
            except ImportError as exc:
                if not (exc.name or "").startswith("scipy"):
                    raise
                report["volume_screen"] = dict(accepted=False, reason="SciPy unavailable, retained harmonic weights")
            else:
                if candidate is repair:
                    report["volume_screen"] = dict(accepted=False, reason="No eligible upper arm motion")
                else:
                    base_j, base_w = joints.copy(), weights.copy()
                    base_j[repair[0]], base_w[repair[0]] = repair[1:]
                    check = _screen(rig, clip, points, base_j, base_w, faces, candidate)
                    report["volume_screen"] = check
                    if check["accepted"]:
                        from .arm_sections import measure

                        # Use the exact same vertices and sample times as the
                        # accepted solve. Keep these metrics separate from its verdict.
                        new_j, new_w = base_j.copy(), base_w.copy()
                        new_j[candidate[0]], new_w[candidate[0]] = candidate[1:]
                        report["arm_sections"] = measure(
                            rig, clip, socket, points, faces, (base_j, base_w), (new_j, new_w),
                            samples=check["samples"],
                        )
                        report["arm_sections"]["baseline"] = "harmonic"
                        repair = candidate
                        report["method"] = "pose-conditioned harmonic arm weights"
    changed, slots, values = repair
    doc, blob = _unpack_glb(source)
    binary = bytearray(blob)
    # _body_triangles remaps glTF joint slots into rig order. Undo that
    # mapping when writing to the skin, including custom joint orderings.
    names = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    remap = np.array([names.index(j.joint_id) for j in rig.joints])
    attributes = (("JOINTS_0", remap[slots]), ("WEIGHTS_0", values))
    start = 0
    for node in doc["nodes"]:
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attrs = primitive["attributes"]
            count = doc["accessors"][attrs["POSITION"]]["count"]
            selected = (changed >= start) & (changed < start + count)
            for key, data in attributes:
                a = doc["accessors"][attrs[key]]
                dtype = {5121: "u1", 5123: "<u2", 5126: "<f4"}.get(a["componentType"])
                if (
                    not dtype
                    or (key == "WEIGHTS_0") != (dtype == "<f4")
                    or a["type"] != "VEC4"
                    or a["count"] != count
                    or a.get("sparse")
                ):
                    raise ValueError("expected dense skin joints and float weights")
                view = doc["bufferViews"][a["bufferView"]]
                size = np.dtype(dtype).itemsize
                target = np.ndarray(
                    (count, 4),
                    dtype=dtype,
                    buffer=binary,
                    offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
                    strides=(view.get("byteStride", size * 4), size),
                )
                target[changed[selected] - start] = data[selected]
                if "min" in a:
                    a["min"] = target.min(axis=0).tolist()
                if "max" in a:
                    a["max"] = target.max(axis=0).tolist()
            start += count
    result = _pack_glb(doc, binary)
    report.update(
        sha256=hashlib.sha256(result).hexdigest(),
        changed_vertices=len(changed),
    )
    return result, report
