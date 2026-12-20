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


def smooth_weights(vertices, faces, weights, iterations=32):
    """Diffuse voxel-cell discontinuities on the welded surface, including UV seams."""
    welded, first, remap = np.unique(
        np.round(vertices, 6), axis=0, return_index=True, return_inverse=True
    )
    triangles = remap[faces]
    edges = np.unique(
        np.sort(
            np.concatenate(
                [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
            ),
            axis=1,
        ),
        axis=0,
    )
    edges = edges[edges[:, 0] != edges[:, 1]]
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    edge_weights = 1.0 / np.maximum(
        np.linalg.norm(welded[rows] - welded[cols], axis=1), 0.001
    )
    totals = np.bincount(rows, weights=edge_weights, minlength=len(welded))
    values = weights[first].copy()
    connected = totals > 0
    for _ in range(iterations):
        averages = np.zeros_like(values)
        np.add.at(averages, rows, values[cols] * edge_weights[:, None])
        values[connected] = 0.5 * (
            values[connected] + averages[connected] / totals[connected, None]
        )
    return values[remap]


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


def bind_skin(
    source, rig, *, method="volume", resolution=64, smoothing_iterations=None
):
    from .transfer import _binding

    if smoothing_iterations is not None and (
        method not in {"volume-smooth", "volume-taper"}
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
    bind = rest_world(rig)
    positions = bind[:, :3, 3]
    if method in {"volume", "volume-smooth", "volume-taper"}:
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
        if method in {"volume-smooth", "volume-taper"}:
            iterations = smoothing_iterations or (
                256 if method == "volume-taper" else 32
            )
            dense = smooth_weights(vertices, faces, dense, iterations=iterations)
            report["surface_smoothing_iterations"] = iterations
        if method == "volume-taper":
            dense = anchor_distal_weights(vertices, rig, taper_weights(dense))
            report["continuous_influence_taper"] = True
            report["distal_anchors"] = True
    elif method == "proximity":
        dense = proximity_weights(rig, bind, vertices)
        report = {}
    else:
        raise ValueError("unknown weight method")
    joints, weights = dense_to_sparse(dense, 4)
    if joints.shape[1] < 4:
        padding = 4 - joints.shape[1]
        joints, weights = (
            np.pad(joints, ((0, 0), (0, padding))),
            np.pad(weights, ((0, 0), (0, padding))),
        )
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

    for primitive, section in surfaces:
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
    inverse = np.linalg.inv(conversion @ bind).transpose(0, 2, 1).reshape(-1, 16)
    doc["skins"] = [
        {
            "joints": list(slots.values()),
            "skeleton": slots[root.joint_id],
            "inverseBindMatrices": store(inverse, "MAT4", 5126, "<f4"),
        }
    ]
    for _, node in meshes:
        node["skin"] = 0
    doc["buffers"][0]["byteLength"] = len(binary)
    result = _pack_glb(doc, binary)
    loaded, blob = _unpack_glb(result)
    _binding(loaded, blob, rig)
    if not blob.startswith(original):
        raise ValueError("original surface was altered")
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
