"""Reusable skinned geometry writer. Procedural surface relief lives in the GLB."""

import io
from collections import defaultdict

import numpy as np
from PIL import Image

from .flight_rig import rest


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v, dtype=float), where=length > 1e-12)


def _tangents(normal):
    u, v = np.array([[0.77, 0.19, 0.78], [0.04, 1.17, -0.35]])
    t = np.cross(v, normal)
    d = t @ u < 0
    t[d] *= -1
    bad = np.linalg.norm(t, axis=-1) < 1e-6
    t[bad] = np.cross(normal[bad], u)
    return np.c_[_unit(t), np.where(d, -1.0, 1.0)], np.array([u, v]).T


def _tiles():
    """Two periodic patterns in one-metre patches, in linear height and sRGB value."""
    size = 384
    rng = np.random.default_rng(514)
    v, u = np.indices((size, size)) / size

    def noise(n):
        a = rng.normal(size=(n, n))
        y, x = (v * n).astype(int), (u * n).astype(int)
        h, w = v * n - y, u * n - x
        return (1 - h) * ((1 - w) * a[y, x] + w * a[y, (x + 1) % n]) + h * (
            (1 - w) * a[(y + 1) % n, x] + w * a[(y + 1) % n, (x + 1) % n]
        )

    grain = noise(size) * 0.35 + noise(126) * 0.48 + noise(64) * 0.24
    weather = noise(6) * 0.55 + noise(21) * 0.36 + noise(12) * 0.32
    x, y = u * 17 + weather * 0.21, v * 19 + noise(12) * 0.22
    seeds = rng.uniform(0.14, 0.86, (19, 17, 2))
    cells = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a, b = np.floor(x).astype(int) + i, np.floor(y).astype(int) + j
            offs = seeds[b % 19, a % 17]
            cells.append(np.hypot(a + offs[:, :, 0] - x, b + offs[:, :, 1] - y))
    near, far = np.partition(cells, 1, axis=0)[:2]
    scale = (1 - np.exp(-10 * (far - near))) * 0.62 + 0.38 * np.exp(-(near**2) * 4)
    fibres = np.sin(2 * np.pi * (u * 25 + v * 6) + weather * 2) + 0.4 * np.sin(
        2 * np.pi * (u * 59 + v * 11) + weather
    )
    yield (
        "hide",
        141 + 91 * scale + weather * 24 + grain * 19,
        3.4 * scale + 0.3 * grain + 0.26 * weather,
    )
    yield (
        "sail",
        205 + weather * 25 + grain * 18 + 8 * fibres,
        0.45 * weather + 0.20 * grain + 0.26 * fibres,
    )


def _image(scene, pixels, name):
    stream = io.BytesIO()
    Image.fromarray(np.clip(pixels, 0, 255).astype("uint8")).save(stream, format="PNG")
    buf = stream.getvalue()
    views = scene.doc["bufferViews"]
    offset = len(scene.binary)
    views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(buf)})
    scene.binary.extend(buf)
    scene.binary.extend(bytes(-len(scene.binary) % 4))
    images = scene.doc.setdefault("images", [])
    images.append({"name": name, "bufferView": len(views) - 1, "mimeType": "image/png"})
    textures = scene.doc.setdefault("textures", [])
    textures.append({"source": len(images) - 1})
    return len(textures) - 1


def _textures(scene):
    result = {}
    for name, values, heights in _tiles():
        x, y = (
            np.roll(heights, 1, axis=ax) - np.roll(heights, -1, axis=ax)
            for ax in (1, 0)
        )
        normal = _unit(np.stack([x, y, np.full_like(x, 2.2)], axis=-1))
        result[name] = (
            _image(scene, np.repeat(values[:, :, None], 3, axis=2), name),
            _image(scene, (normal + 1) * 127.5, name + "_normal"),
        )
    return result


def _smooth(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normal = np.zeros_like(vertices)
    area = np.cross(b - a, c - a)
    for column in faces.T:
        np.add.at(normal, column, area)
    bad = np.linalg.norm(normal, axis=1) < 1e-12
    normal[bad] = (0, 1, 0)
    return _unit(normal)


class Surface:
    """Bind named influences directly to vertices before material batching."""

    def __init__(self):
        self.joints = {k: i for i, k in enumerate(rest())}
        self.batches = defaultdict(list)
        self.part = "body"

    def add(self, material, vertices, faces, weights):
        points = np.asarray(vertices, dtype=float).reshape(-1, 3)
        tri = np.asarray(faces, dtype=int).reshape(-1, 3)
        if not len(tri) or tri.min() < 0 or tri.max() >= len(points):
            raise ValueError("invalid triangle")
        n = len(points)
        indices = np.zeros((n, max(4, len(weights))), dtype=np.uint16)
        influence = np.zeros_like(indices, dtype=float)
        for i, (name, w) in enumerate(weights.items()):
            indices[:, i] = self.joints[name]
            influence[:, i] = np.asarray(w).ravel()
        if (
            not np.isfinite(influence).all()
            or influence.min() < -1e-8
            or np.any(influence.sum(axis=1) <= 0)
        ):
            raise ValueError("invalid skin weights")
        top = np.argsort(-influence, axis=1, kind="stable")[:, :4]
        ids, w = (np.take_along_axis(m, top, axis=1) for m in (indices, influence))
        w[w < 1e-7] = 0
        ids[w == 0] = 0
        self.batches[self.part, material].append(
            (points, tri, ids, w / w.sum(axis=1, keepdims=True))
        )

    def write(self, scene):
        textures = _textures(scene)
        primitives = []
        counts = defaultdict(int)
        for (part, material), chunks in self.batches.items():
            vs, fs, ids, ws = zip(*chunks)
            offsets = np.cumsum([0] + [len(v) for v in vs[:-1]])
            vertices = np.vstack(vs)
            faces = np.vstack([a + n for a, n in zip(fs, offsets)])
            counts[part] += len(faces)
            normal = _smooth(vertices, faces)
            index = scene.material(material)
            mat = scene.doc["materials"][index]
            if material in ("eye", "glint"):
                mat["emissiveFactor"] = (
                    [1.0, 0.30, 0.015] if material == "eye" else [1.0, 1.0, 1.0]
                )
            attrs = {
                "POSITION": scene.store(vertices, "VEC3", 34962),
                "NORMAL": scene.store(normal, "VEC3", 34962),
                "JOINTS_0": scene.store(np.vstack(ids), "VEC4", 34962, 5123),
                "WEIGHTS_0": scene.store(np.vstack(ws), "VEC4", 34962),
            }
            if material in ("membrane", "scales", "plate", "belly", "ridge", "horn"):
                sail = material == "membrane"
                color, relief = textures["sail" if sail else "hide"]
                mat["doubleSided"] = sail
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": color}
                mat["normalTexture"] = {"index": relief, "scale": 0.8 if sail else 0.66}
                tangent, proj = _tangents(normal)
                attrs["TANGENT"] = scene.store(tangent, "VEC4", 34962)
                attrs["TEXCOORD_0"] = scene.store(
                    vertices @ proj * (0.61 if sail else 1.1), "VEC2", 34962
                )
            primitives.append(
                {
                    "attributes": attrs,
                    "indices": scene.store(faces.ravel(), "SCALAR", 34963, 5125),
                    "material": index,
                    "extras": {"part_id": part},
                }
            )
        scene.doc["meshes"].append({"name": "surface", "primitives": primitives})
        scene.doc["scenes"][0]["nodes"].append(len(scene.doc["nodes"]))
        scene.doc["nodes"].append({"name": "surface", "mesh": 0, "skin": 0})
        return dict(counts)
