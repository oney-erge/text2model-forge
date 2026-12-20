"""Split textured triangles at a grip. The fixtures specify fitted axes in GLB space."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from text2model_forge.asset_language.timing import _unpack_glb


@dataclass
class Mesh:
    positions: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    triangles: np.ndarray

    def take(self, selected, origin=0):
        indices, inverse = np.unique(self.triangles[selected], return_inverse=True)
        return Mesh(
            self.positions[indices] - origin,
            self.normals[indices],
            self.uv[indices],
            inverse.reshape(-1, 3).astype("<u4"),
        )


def read_mesh(path: Path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Fixture source hash mismatch for {path.name}")
    doc, blob = _unpack_glb(raw)
    if len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1:
        raise ValueError("Expected a single mesh primitive")
    primitive = doc["meshes"][0]["primitives"][0]

    def block(index):
        view = doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        if "byteStride" in view:
            raise ValueError("The fixture must have contiguous attributes")
        return blob[start : start + view["byteLength"]]

    def attribute(name, width):
        indices = name == "indices"
        a = doc["accessors"][
            primitive[name] if indices else primitive["attributes"][name]
        ]
        if a["componentType"] != (5125 if indices else 5126):
            raise ValueError("Unexpected fixture data type")
        return np.frombuffer(
            block(a["bufferView"]),
            "<u4" if indices else "<f4",
            offset=a.get("byteOffset", 0),
        ).reshape(-1, width)

    mesh = Mesh(
        attribute("POSITION", 3),
        attribute("NORMAL", 3),
        attribute("TEXCOORD_0", 2),
        attribute("indices", 3),
    )
    pbr = doc["materials"][primitive["material"]]["pbrMetallicRoughness"]
    textures = {}
    for key in ("baseColorTexture", "metallicRoughnessTexture"):
        image = doc["images"][doc["textures"][pbr[key]["index"]]["source"]]
        textures[key] = image["mimeType"], block(image["bufferView"])
    return mesh, textures


def reached(points, triangles, seed, allowed):
    """Flood from a shaft on exact XYZ adjacency across duplicate UV vertices."""
    ids = np.unique(points, axis=0, return_inverse=True)[1].reshape(-1)
    faces = ids[triangles[allowed[triangles].all(axis=1)]]
    parent = np.arange(len(points))
    while True:
        groups = parent[faces]
        low = groups.min(axis=1)
        if (groups == low[:, None]).all():
            break
        np.minimum.at(parent, groups, low[:, None])
        parent = parent[parent]
    return allowed & np.isin(parent[ids], parent[ids[seed & allowed]])


def partition(mesh: Mesh, binding):
    """Assign faces exactly once, keeping the original UVs on both pieces."""
    x, y, z = mesh.positions.T
    gx, _, gz = binding["grip"]
    bottom, top = binding["cut_y"]
    distance = np.hypot(x - gx, z - gz)
    seed = distance < binding["seed_radius"]
    outside = (y < bottom) | (y > top)
    region = reached(mesh.positions, mesh.triangles, seed, outside)
    region |= ~outside & (distance < binding["shaft_radius"] * 1.17)
    weapon = region[mesh.triangles].sum(axis=1) >= 2
    if not 0.002 < weapon.mean() < 0.2:
        raise ValueError("Unexpected size of equipment region. Check grip and cuts.")
    boundary = np.unique(
        mesh.triangles[
            region[mesh.triangles].any(axis=1) & ~region[mesh.triangles].all(axis=1)
        ]
    )
    radius = np.linalg.norm(mesh.positions[boundary] - binding["grip"], axis=1)
    return weapon, {
        "equipment_triangles": int(weapon.sum()),
        "body_triangles": int((~weapon).sum()),
        "boundary_max_distance_from_hand": float(radius.max()),
    }


def handle(binding, segments=24):
    """A short opaque handle core behind the fingers, where the input omits the shaft."""
    angle = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    normals = np.column_stack((np.cos(angle), np.zeros_like(angle), np.sin(angle)))
    core = normals * binding["shaft_radius"] * 0.92
    low, high = np.array(binding["cut_y"]) - binding["grip"][1]
    v = np.vstack([core + [0, low - 0.012, 0], core + [0, high + 0.012, 0]])
    i = np.arange(segments)
    j = (i + 1) % segments
    faces = np.vstack(
        [
            np.column_stack([i, i + segments, j]),
            np.column_stack([j, i + segments, j + segments]),
        ]
    )
    return Mesh(v, np.vstack([normals, normals]), np.zeros((len(v), 2)), faces)
