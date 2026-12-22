"""Attach an aligned articulation to an existing static GLB, preserving its surface."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.compose import proximity_weights
from ..articulation.motion import dense_to_sparse, rest_world
from ..articulation.volume_weights import segment_weights
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _pack_glb, _unpack_glb


def _diffuse_numpy(values, starts, columns, coefficients, totals, iterations):
    """Batch equal-degree rows so the dense gather only spans actual neighbours."""
    degree = np.diff(starts)
    groups = []
    for count in np.unique(degree):
        if count:
            ids = np.flatnonzero(degree == count)
            edges = starts[ids, None] + np.arange(count)
            groups.append((ids, columns[edges], coefficients[edges], totals[ids, None]))
    # Both buffers start with the original weights for rows without neighbours.
    target = values.copy()
    for _ in range(iterations):
        for ids, neighbours, scales, sums in groups:
            averages = np.einsum("ij,ijk->ik", scales, values[neighbours])
            target[ids] = 0.5 * (values[ids] + averages / sums)
        values, target = target, values
    return values


def smooth_weights(vertices, faces, weights, iterations=32):
    """Diffuse voxel-cell discontinuities on the welded surface, including UV seams."""
    welded, first, remap = np.unique(
        np.round(vertices, 6), axis=0, return_index=True, return_inverse=True
    )
    n = len(welded)
    values = weights[first].astype(np.float64, copy=False)
    if not iterations or not len(faces):
        return values[remap].astype(weights.dtype, copy=False)
    triangles = remap[faces]
    # Sort packed vertex pairs once, with the same ordering as unique (low, high).
    a, b = triangles.ravel(), triangles[:, [1, 2, 0]].ravel()
    low, high = np.divmod(np.unique(np.minimum(a, b) * n + np.maximum(a, b)), n)
    distinct = low != high
    low, high = low[distinct], high[distinct]
    edge_weights = 1.0 / np.maximum(
        np.linalg.norm(welded[low] - welded[high], axis=1), 0.001
    )
    rows = np.concatenate((low, high))
    # Reuse a compressed row graph for every step. Stable row ordering retains
    # the previous scatter's summation order even at near-ties in the top bones.
    order = np.argsort(rows, kind="stable")
    columns = np.concatenate((high, low))[order]
    coefficients = np.tile(edge_weights, 2)[order]
    starts = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    totals = np.bincount(rows[order], weights=coefficients, minlength=n)
    try:
        from scipy.sparse import csr_matrix
    except ImportError:
        values = _diffuse_numpy(values, starts, columns, coefficients, totals, iterations)
    else:
        graph = csr_matrix((coefficients, columns, starts), shape=(n, n))
        isolated = np.flatnonzero(totals == 0)
        totals[isolated] = 1.0
        for _ in range(iterations):
            averages = graph @ values
            averages[isolated] = values[isolated]
            averages /= totals[:, None]
            values += averages
            values *= 0.5
    return values[remap].astype(weights.dtype, copy=False)


def taper_weights(weights, limit=4):
    """Make influence changes continuous when the next bone enters the export budget."""
    if weights.shape[1] <= limit:
        return weights.copy()
    indices = np.argsort(-weights, axis=1, kind="stable")[:, : limit + 1]
    values = np.take_along_axis(weights, indices, axis=1)
    tapered = values[:, :limit] - values[:, limit : limit + 1]
    # An exact tie across the threshold has no preferred influence. Retain the
    # stable top-k fallback so each vertex still has a nonzero binding.
    total = tapered.sum(axis=1, keepdims=True)
    selected = np.where(total > 1e-8, tapered, values[:, :limit])
    result = np.zeros_like(weights)
    np.put_along_axis(
        result,
        indices[:, :limit],
        selected / selected.sum(axis=1, keepdims=True),
        axis=1,
    )
    return result


def anchor_distal_weights(vertices, rig, weights):
    """Keep observed foot and hand ends rigid, with a smooth joint transition."""
    if rig.family != "humanoid":
        raise ValueError(
            "distal anchors require a humanoid with observed foot and hand joints"
        )
    rest = rest_world(rig)[:, :3, 3]
    index = {j.joint_id: i for i, j in enumerate(rig.joints)}
    anchors = np.zeros_like(weights)

    def smoothstep(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    for i, joint in enumerate(rig.joints):
        if joint.semantic not in {"foot_l", "foot_r", "hand_l", "hand_r"}:
            continue
        if joint.parent_id is None:
            raise ValueError("distal joint requires a parent")
        parent = index[joint.parent_id]
        segment = rest[i] - rest[parent]
        length = np.linalg.norm(segment)
        if length <= 1e-6:
            raise ValueError("distal joint has a degenerate parent segment")
        distal = (vertices - rest[i]) @ (segment / length)
        strength = weights[:, i] + weights[:, parent]
        mix = smoothstep((distal + length * 0.12) / (length * 0.20))
        mix *= smoothstep((strength - 0.35) / 0.35)
        mix *= smoothstep((weights[:, i] - 0.05) / 0.20)
        anchors[:, i] = mix
    anchors /= np.maximum(1.0, anchors.sum(axis=1, keepdims=True))
    return weights * (1.0 - anchors.sum(axis=1, keepdims=True)) + anchors


def localize_influences(vertices, faces, rig, dense):
    """Disambiguate the torso from the arms before the sparse weight cutoff.

    A coarse volume can connect fingers to clothing across an air gap.
    Below the elbows of an A-pose the two arms and lower body should occupy
    separate surface components. Require evidence for that separation, then
    keep the lower body's influences on its own branch of the skeleton.
    """
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ValueError("volume-local requires SciPy") from exc
    ids = {j.joint_id: i for i, j in enumerate(rig.joints)}
    rest = rest_world(rig)[:, :3, 3]
    wrists = [ids["hand_"+s] for s in "lr"]
    elbows = [ids["lower_arm_"+s] for s in "lr"]
    pelvis = ids["pelvis"]
    top = min(rest[elbows, 2])
    waist = rest[pelvis, 2]
    if not waist < top or max(rest[wrists, 2]) >= top:
        raise ValueError("surface separation needs a descending A-pose")
    v, first, inv = np.unique(vertices.round(6), axis=0, return_index=True, return_inverse=True)
    tri = inv.ravel()[faces]
    cut = tri[(v[tri, 2] <= top).all(axis=1)]
    if not len(cut):
        raise ValueError("no surface below elbow plane")
    graph = coo_matrix((np.ones(cut.size), (cut.ravel(), np.roll(cut, 1, axis=1).ravel())),
                       shape=(len(v), len(v)))
    _, label = connected_components(graph, directed=False)
    arm = [ids[k+s] for k in ("hand_", "lower_arm_", "upper_arm_", "clavicle_") for s in "lr"]
    leg = [ids[k+s] for k in ("thigh_", "calf_") for s in "lr"]
    below = v[:, 2] <= top
    def branch(keys):
        mass = dense[first][:, keys].sum(axis=1)*below
        if mass.sum() == 0:
            raise ValueError("missing weight anchors below elbow plane")
        return np.bincount(label, weights=mass).argmax()
    torso = branch(leg)
    hands = {branch([joint]) for joint in wrists}
    if torso in hands or len(hands) != 2:
        raise ValueError("a hand is fused to the lower body, change the source pose")
    # Small disconnected surfaces (buckles, pockets, embroidery) have no
    # diffusion path to their supporting surface. Assign the whole component
    # to the closest major branch by a vote, never split it across the gap.
    core = np.isin(label, [torso, *hands])
    other = np.flatnonzero(below & ~core)
    owned = label == torso
    if len(other):
        anchors = np.flatnonzero(core)
        nearest = anchors[cKDTree(v[anchors]).query(v[other])[1]]
        vote = np.where(label[nearest] == torso, 1., -1.)
        total = np.bincount(label[other], weights=vote)
        owned[other] = total[label[other]] > 0
    region = np.flatnonzero(owned[inv.ravel()])
    baseline = dense[region]
    cleaned = baseline.copy()
    cleaned[:, arm] = 0.
    remaining = cleaned.sum(axis=1)
    # Fully leaked texels need valid neighbours on the same body component.
    missing = remaining <= 1.e-8
    if missing.any():
        donors = ~missing & core[inv.ravel()[region]]
        tree = cKDTree(vertices[region[donors]])
        cleaned[missing] = cleaned[donors][tree.query(vertices[region[missing]])[1]]
    cleaned /= cleaned.sum(axis=1, keepdims=True)
    clear = max(waist, max(rest[wrists, 2]))
    u = np.clip((top - vertices[region, 2]) / (top - clear), 0., 1.)
    mix = (u*u*(3.-2.*u))[:, None]
    result = dense.copy()
    result[region] = baseline + (cleaned-baseline)*mix
    return result


def solve_weights(vertices, faces, rig, *, method="volume", resolution=64, smoothing_iterations=None):
    """Dense joint weights for one Z-up surface, in the rig's joint order, with the solver's report."""
    bind = rest_world(rig)
    positions = bind[:, :3, 3]
    if method in {"volume", "volume-smooth", "volume-taper", "volume-local", "volume-layers"}:
        children = rig.children()
        index = {j.joint_id: i for i, j in enumerate(rig.joints)}
        segments = []
        for j, position in zip(rig.joints, positions):
            kids = children[j.joint_id]
            end = positions[[index[k] for k in kids]].mean(axis=0) if kids else position
            segments.append([position, end])
        dense, report = segment_weights(
            vertices, faces, np.asarray(segments), resolution=resolution
        )
        if method in {"volume-smooth", "volume-taper", "volume-local", "volume-layers"}:
            iterations = smoothing_iterations or (
                32 if method == "volume-smooth" else 256
            )
            dense = smooth_weights(vertices, faces, dense, iterations=iterations)
            report["surface_smoothing_iterations"] = iterations
        if method in {"volume-taper", "volume-local", "volume-layers"}:
            if method in {"volume-local", "volume-layers"}:
                local = localize_influences(vertices, faces, rig, dense)
                report["localized_vertices"] = int(np.count_nonzero(np.max(abs(local-dense), axis=1) > 1.e-5))
                dense = local
            if method == "volume-layers":
                from .layer_weights import smooth_layers

                dense = smooth_layers(vertices, faces, local)
                report["layer_smoothed_vertices"] = int(np.count_nonzero(np.max(abs(dense-local), axis=1) > 1.e-5))
            dense = anchor_distal_weights(vertices, rig, taper_weights(dense))
            report["continuous_influence_taper"] = True
            report["distal_anchors"] = True
    elif method == "proximity":
        dense = proximity_weights(rig, bind, vertices)
        report = {}
    else:
        raise ValueError("unknown weight method")
    return dense, report


def bind_skin(
    source, rig, *, method="volume", resolution=64, smoothing_iterations=None
):
    if smoothing_iterations is not None and (
        method not in {"volume-smooth", "volume-taper", "volume-local", "volume-layers"}
        or not 1 <= smoothing_iterations <= 512
    ):
        raise ValueError(
            "smoothing iterations require a smoothed method and a count from 1 to 512"
        )
    if hashlib.sha256(source).hexdigest() != rig.source_sha256:
        raise ValueError("rig must identify the exact static surface")
    doc, original = _unpack_glb(source)
    if (
        doc.get("skins")
        or doc.get("animations")
        or any(not np.allclose(j.rotation_xyzw, [0, 0, 0, 1]) for j in rig.joints)
    ):
        raise ValueError("binding requires an unskinned static GLB and an aligned rig")
    nodes = doc["nodes"]
    meshes = [(i, n) for i, n in enumerate(nodes) if "mesh" in n]
    if not meshes or len({n["mesh"] for _, n in meshes}) != len(meshes):
        raise ValueError("expected unshared mesh nodes")
    if any(
        any(k in n for k in ("matrix", "translation", "rotation", "scale"))
        for _, n in meshes
    ):
        raise ValueError("normalize mesh node transforms first")
    scene = doc["scenes"][doc.get("scene", 0)]
    if any(i not in scene["nodes"] for i, _ in meshes):
        raise ValueError("mesh nodes must be at scene root")
    surfaces, vertices, faces = [], [], []
    first = 0
    for _, node in meshes:
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            if (
                primitive.get("mode", 4) != 4
                or primitive.get("extensions")
                or "targets" in primitive
            ):
                raise ValueError("expected ordinary triangle primitives")
            xyz = (
                _array(doc, original, primitive["attributes"]["POSITION"], 3) @ BASIS.T
            )
            f = (
                _array(doc, original, primitive["indices"], 1).ravel()
                if "indices" in primitive
                else np.arange(len(xyz))
            )
            if len(f) % 3 or np.max(f) >= len(xyz) or not np.isfinite(xyz).all():
                raise ValueError("invalid surface data")
            vertices.append(xyz)
            faces.append(f.astype(np.int64).reshape(-1, 3) + first)
            surfaces.append((primitive, slice(first, first + len(xyz))))
            first += len(xyz)
    vertices, faces = np.concatenate(vertices), np.concatenate(faces)
    dense, report = solve_weights(vertices, faces, rig, method=method, resolution=resolution,
                                  smoothing_iterations=smoothing_iterations)
    joints, weights = dense_to_sparse(dense, 4)
    if joints.shape[1] < 4:
        padding = 4 - joints.shape[1]
        joints, weights = (
            np.pad(joints, ((0, 0), (0, padding))),
            np.pad(weights, ((0, 0), (0, padding))),
        )
    result = _write_skin(doc, original, rig, surfaces, joints, weights)
    return result, {
        "status": "unreviewed skinned reconstruction",
        "source_sha256": rig.source_sha256,
        "sha256": hashlib.sha256(result).hexdigest(),
        "bones": len(rig.joints),
        "vertices": len(vertices),
        "triangles": len(faces),
        "weight_method": method,
        "normalized_weights": True,
        **report,
    }


def _write_skin(doc, original, rig, surfaces, joints, weights, geometry=None, joint_extras=None):
    """Write one aligned skin and check the actual serialized inverse binds."""
    from .transfer import _binding

    nodes = doc["nodes"]
    scene = doc["scenes"][doc.get("scene", 0)]
    binary = bytearray(original)

    def store(array, kind, component, dtype):
        values = np.asarray(array, dtype=dtype)
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes}
        )
        binary.extend(values.tobytes())
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["accessors"].append(
            {
                "bufferView": view,
                "componentType": component,
                "count": len(values),
                "type": kind,
            }
        )
        return len(doc["accessors"]) - 1

    for index, (primitive, section) in enumerate(surfaces):
        if geometry is not None:
            for name, vectors in geometry[index].items():
                accessor = store(vectors, f"VEC{vectors.shape[1]}", 5126, "<f4")
                primitive["attributes"][name] = accessor
                if name == "POSITION":
                    xyz = vectors.astype("<f4")
                    doc["accessors"][accessor].update(min=xyz.min(axis=0).tolist(), max=xyz.max(axis=0).tolist())
        primitive["attributes"]["JOINTS_0"] = store(
            joints[section], "VEC4", 5123, "<u2"
        )
        primitive["attributes"]["WEIGHTS_0"] = store(
            weights[section], "VEC4", 5126, "<f4"
        )
    first_joint = len(nodes)
    slots = {j.joint_id: first_joint + i for i, j in enumerate(rig.joints)}
    if set(slots) & {n.get("name") for n in nodes}:
        raise ValueError("mesh and joint node names must be distinct")
    for j in rig.joints:
        entry = {"name": j.joint_id, "translation": j.translation}
        if joint_extras and j.joint_id in joint_extras:
            entry["extras"] = joint_extras[j.joint_id]
        if children := rig.children()[j.joint_id]:
            entry["children"] = [slots[c] for c in children]
        nodes.append(entry)
    root = next(j for j in rig.joints if j.parent_id is None)
    scene["nodes"].append(len(nodes))
    nodes.append(
        {
            "name": "Forge basis",
            "rotation": [-(2**-0.5), 0.0, 0.0, 2**-0.5],
            "children": [slots[root.joint_id]],
        }
    )
    conversion = np.eye(4)
    conversion[:3, :3] = BASIS.T
    inverse = np.linalg.inv(conversion @ rest_world(rig)).transpose(0, 2, 1).reshape(-1, 16)
    doc["skins"] = [
        {
            "joints": list(slots.values()),
            "skeleton": slots[root.joint_id],
            "inverseBindMatrices": store(inverse, "MAT4", 5126, "<f4"),
        }
    ]
    for node in nodes:
        if "mesh" in node:
            node["skin"] = 0
    doc["buffers"][0]["byteLength"] = len(binary)
    result = _pack_glb(doc, binary)
    loaded, blob = _unpack_glb(result)
    _binding(loaded, blob, rig)
    if not blob.startswith(original):
        raise ValueError("original surface was altered")
    return result
