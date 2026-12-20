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


def bind_skin(source, rig, *, method="volume", resolution=64):
    from .transfer import _binding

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
    if method in {"volume", "volume-smooth"}:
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
        if method == "volume-smooth":
            dense = smooth_weights(vertices, faces, dense)
            report["surface_smoothing_iterations"] = 32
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
