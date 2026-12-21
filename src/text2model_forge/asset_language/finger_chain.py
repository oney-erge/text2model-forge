"""Fit three-link chains to measured finger rays, with skin-space residuals."""

import numpy as np

from ..articulation.motion import matrix_to_quat, quat_slerp, quat_to_matrix
from ..articulation.retarget import _rotation_between
from .texture_regions import _array

DIGITS = ("index", "middle", "ring", "little", "thumb")


def solve(points, meta, links):
    """Extract hinges by arc length. Fit directions with fixed bone lengths.

    points[k,v] is the desired surface at aperture k in glTF bind space.
    Global rotations are relative to bind. A target cannot change the length
    of a bone. Solve the small remaining deformation in inverse skin space.
    """
    positions = points.astype(float)
    n, size, _ = positions.shape
    indices = np.zeros((size, 4), int)
    weights = np.zeros((size, 4))
    residual = np.zeros_like(positions)
    pivots, rotations = [], []
    knots = np.r_[0., np.cumsum(links)]
    midpoints = np.r_[0., .5*(knots[1:] + knots[:-1])]
    for d in range(5):
        ids = np.flatnonzero(meta[:, 0] == d+1)
        width = np.count_nonzero(meta[ids, 1] == meta[ids[0], 1])
        rings = positions[:, ids[:-1]].reshape(n, -1, width, 3)
        centers = np.concatenate([rings.mean(axis=2), positions[:, ids[-1:]]], axis=1)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers[0], axis=0), axis=1))]
        if np.any(np.diff(arc) <= 0.):
            raise ValueError("collapsed digit centerline")
        arc /= arc[-1]
        targets = np.array([[np.interp(knots, arc, c) for c in frame.T] for frame in centers])
        segments = np.diff(targets.transpose(0, 2, 1), axis=1)
        # Fit one shortest rotation per link, then propagate the rest offsets.
        rot = np.array([[_rotation_between(a, b) for a, b in zip(segments[0], row)]
                        for row in segments])
        base = targets[0, :, :3].T
        root = np.broadcast_to(base[0], (n, 1, 3))
        links_world = (rot[:, :2] @ segments[0, :2, :, None])[..., 0]
        posed = np.concatenate([root, root+np.cumsum(links_world, axis=1)], axis=1)
        pivots.extend(base)
        rotations.append(rot)
        # The first column belongs to the wrist. Interpolate between the
        # adjacent bone centres rather than welding a ring to a single link.
        s = np.r_[np.repeat(arc[:-1], width), 1.]
        u = np.interp(s, midpoints, np.arange(4))
        w = np.maximum(1.-abs(u[:, None]-np.arange(4)), 0.)
        indices[ids] = [0, 1+3*d, 2+3*d, 3+3*d]
        weights[ids] = w
        skin = np.einsum("vj,tjab->tvab", w[:, 1:], rot) + w[:, 0, None, None]*np.eye(3)
        if np.linalg.det(skin).min() < 1.e-4:
            raise ValueError("finger skin would collapse")
        shift = np.einsum("vj,tja->tva", w[:, 1:], posed-(rot @ base[..., None])[..., 0])
        wanted = positions[:, ids]-shift
        pre = np.linalg.solve(skin, wanted[..., None])[..., 0]
        residual[:, ids] = pre-positions[0, ids]
    return np.asarray(pivots), np.concatenate(rotations, axis=1), indices, weights, residual


def bind_chain(doc, blob, primitive, sampled, grasp, socket, hand, store, drive, keys, opening, *, curves=None):
    from .handling import _continuous

    attrs = primitive["attributes"]
    nodes = doc["nodes"]
    skin = doc["skins"][0]
    bind = _array(doc, blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4)
    wrist = skin["joints"].index(socket)
    inverse = bind[wrist].T
    xyz = _array(doc, blob, attrs["POSITION"], 3).astype(float)
    normal = _array(doc, blob, attrs["NORMAL"], 3).astype(float)
    meta = sampled["meta"]
    active = meta[:, 0] > 0
    pivots, rot, indices, weights, residual = solve(xyz+sampled["deltas"], meta, grasp.links)
    old_slots = _array(doc, blob, attrs["JOINTS_0"], 4).astype(int)
    old_weights = _array(doc, blob, attrs["WEIGHTS_0"], 4).astype(float)
    if np.any((old_slots[active] != wrist) & (old_weights[active] > 1.e-6)):
        raise ValueError("digits not fully bound to their measured wrist")
    old_slots[active] = np.where(indices[active] == 0, wrist, indices[active]+len(bind)-1)
    old_weights[active] = weights[active]
    attrs["JOINTS_0"] = store(old_slots, "VEC4", integer=True)
    attrs["WEIGHTS_0"] = store(old_weights, "VEC4")
    # glTF applies morphs before skinning. Transform target normals through
    # the inverse of the blended rotation used by the runtime.
    w = weights[active]
    r = np.concatenate([np.broadcast_to(np.eye(3), (len(rot), 1, 3, 3)), rot], axis=1)
    linear = np.einsum("tvjab,vj->tvab", r[:, indices[active]], w)
    target = (normal + sampled["normals"])[:, active]
    local = np.linalg.solve(linear, target[..., None])[..., 0]
    local /= np.maximum(np.linalg.norm(local, axis=2, keepdims=True), 1.e-12)
    sampled["normals"][:, active] = local-normal[active]
    magnitude = np.linalg.norm(residual[:, active], axis=2)
    errors = np.linalg.norm((linear @ residual[:, active, :, None])[..., 0], axis=2)
    sampled["deltas"][:, active] = residual[:, active]
    joints = list(skin["joints"])
    inverses = np.tile(np.eye(4), (15, 1, 1))
    inverses[:, :3, 3] = -pivots
    angles = {}
    for i, p in enumerate(pivots):
        root = i % 3 == 0
        parent = socket if root else joints[-1]
        digit = DIGITS[i//3]
        name = f"finger_{digit}_{i%3+1}"
        if root:
            values = (curves or {}).get(digit, opening)
            fraction = np.interp(values, sampled["levels"], np.arange(len(rot)))
            low = np.minimum(fraction.astype(int), len(rot)-2)
        rest = inverse[:3, :3] @ p + inverse[:3, 3] if root else p-pivots[i-1]
        orientation = inverse[:3, :3] if root else rot[:, i-1].transpose(0, 2, 1)
        q = _continuous(matrix_to_quat(orientation @ rot[:, i]))
        keys_q = quat_slerp(q[low], q[low+1], fraction-low)
        angles[name] = float(np.degrees(2*np.arccos(np.abs(q @ q[0]).clip(0., 1.))).max())
        node = len(nodes)
        nodes[parent].setdefault("children", []).append(node)
        nodes.append(dict(name=name, translation=rest.tolist(), rotation=keys_q[0].tolist()))
        drive(node, "rotation", keys, keys_q)
        joints.append(node)
    ibm = np.concatenate([bind, inverses.transpose(0, 2, 1)]).reshape(-1, 16)
    nodes[hand]["skin"] = len(doc["skins"])
    doc["skins"].append({**skin, "name":"articulated_hand", "joints":joints,
                         "inverseBindMatrices":store(ibm, "MAT4")})
    return dict(joints=15, driver="Independent digits" if curves else "Coupled joints", angle_range_deg=angles,
                bone_only_rms_m=float(np.sqrt(np.mean(errors**2))),
                bone_only_max_m=float(errors.max()), corrective_max_m=float(magnitude.max()),
                positive_weights=[int(np.sum((indices == j) & (weights > 0))) for j in range(1, 16)])
