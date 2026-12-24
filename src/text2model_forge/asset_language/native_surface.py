"""Orient a static textured D2 result for binding without a texture round trip."""

from __future__ import annotations

import hashlib

import numpy as np

from .rig_import import _world_matrices
from .texture_regions import _array
from .timing import _item, _pack_glb, _unpack_glb


def surface_axes(source, front_axis=None, up_axis=None):
    """Defaults for the Forge D2 glTF and historical TripoSR adapter respectively."""
    doc, _ = _unpack_glb(source)
    textured = any(
        "baseColorTexture" in _item(doc["materials"], p["material"]).get("pbrMetallicRoughness", {})
        for mesh in doc["meshes"] for p in mesh["primitives"] if "material" in p
    )
    return (
        textured,
        front_axis or ("+z" if textured else "+x"),
        up_axis or ("+y" if textured else "+z"),
    )


def normalize_native(source, front_axis, up_axis, height_m):
    """Bake positive uniform transforms and keep the source BIN as an exact prefix."""
    from .reference_projection import _axis

    up, front = _axis(up_axis), _axis(front_axis)
    if up @ front or not 0 < height_m <= 20:
        raise ValueError("invalid view axes or height")
    basis = np.column_stack((np.cross(up, front), up, front))
    doc, blob = _unpack_glb(source)
    if doc.get("skins") or doc.get("animations") or len(doc["scenes"]) != 1:
        raise ValueError("need one static unskinned scene")
    if any("uri" in image for image in doc.get("images", [])):
        raise ValueError("embed all native textures")
    nodes = doc["nodes"]
    parents, world = _world_matrices(nodes)
    scene = doc["scenes"][0]
    roots = set(range(len(nodes))) - set(parents)
    if set(scene["nodes"]) != roots:
        raise ValueError("scene contains hidden or shared mesh nodes")
    indices = [i for i, node in enumerate(nodes) if "mesh" in node]
    if not indices or len({nodes[i]["mesh"] for i in indices}) != len(indices):
        raise ValueError("expected unshared native meshes")
    surfaces = []
    triangles = 0
    for i in indices:
        matrix = world[i]
        transform = matrix[:3, :3].T @ basis
        scale = np.linalg.norm(transform[0])
        if np.linalg.det(transform) <= 0 or not np.allclose(
            transform @ transform.T / (scale * scale), np.eye(3), atol=1e-6
        ):
            raise ValueError("native mesh has mirrored, sheared or nonuniform transform")
        for part in _item(doc["meshes"], nodes[i]["mesh"])["primitives"]:
            attrs = part["attributes"]
            if (part.get("mode", 4) != 4 or part.get("extensions") or "targets" in part
                    or "TEXCOORD_0" not in attrs or "material" not in part
                    or "baseColorTexture" not in _item(doc["materials"], part["material"]).get("pbrMetallicRoughness", {})):
                raise ValueError("expected static textured triangle primitives")
            xyz = _array(doc, blob, attrs["POSITION"], 3) @ transform + matrix[:3, 3] @ basis
            count = _item(doc["accessors"], part["indices"])["count"] if "indices" in part else len(xyz)
            if count % 3 or not np.isfinite(xyz).all():
                raise ValueError("invalid triangle data")
            triangles += count // 3
            surfaces.append((attrs, xyz, transform / scale))

    low = np.min([xyz.min(0) for _, xyz, _ in surfaces], 0)
    high = np.max([xyz.max(0) for _, xyz, _ in surfaces], 0)
    pivot = (low + high) * 0.5
    pivot[1] = low[1]
    if high[1] - low[1] <= 1e-9:
        raise ValueError("zero height native mesh")
    binary = bytearray(blob)

    def store(values):
        data = np.asarray(values, dtype="<f4")
        doc["bufferViews"].append({
            "buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes, "target": 34962,
        })
        binary.extend(data.tobytes())
        doc["accessors"].append({
            "bufferView": len(doc["bufferViews"]) - 1, "type": f"VEC{data.shape[1]}",
            "componentType": 5126, "count": len(data),
            "min": data.min(0).tolist(), "max": data.max(0).tolist(),
        })
        return len(doc["accessors"]) - 1

    for attrs, xyz, rotation in surfaces:
        attrs["POSITION"] = store((xyz - pivot) * (height_m / (high[1] - low[1])))
        for name, width in (("NORMAL", 3), ("TANGENT", 4)):
            if name in attrs:
                data = _array(doc, blob, attrs[name], width)
                if data.dtype.kind != "f" or not np.isfinite(data).all():
                    raise ValueError("expected finite float normals and tangents")
                data[:, :3] = data[:, :3] @ rotation
                attrs[name] = store(data)

    # Remove the baked parents so a second traversal cannot apply them again.
    doc["nodes"] = [
        {key: value for key, value in nodes[i].items() if key in {"mesh", "name", "extras"}}
        for i in indices
    ]
    scene["nodes"] = list(range(len(indices)))
    doc["buffers"][0]["byteLength"] = len(binary)
    glb = _pack_glb(doc, binary)
    return glb, {
        "status": "unreviewed native surface", "surface_method": "native_pbr",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "sha256": hashlib.sha256(glb).hexdigest(),
        "preserved_bin_sha256": hashlib.sha256(blob).hexdigest(),
        "source_triangles": triangles, "projected_triangles": 0, "height_m": height_m,
        "front_axis": front_axis, "up_axis": up_axis,
    }
