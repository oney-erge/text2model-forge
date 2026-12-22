"""Small indexed glTF writer for articulated kits. Lengths in metres, Y up, +Z forward."""

from __future__ import annotations

from collections import defaultdict
from math import cos, pi, sin

import numpy as np

from .material import linear_rgb
from .timing import _pack_glb


def axis(direction):
    y = np.asarray(direction, dtype=float)
    y /= np.linalg.norm(y)
    x = np.cross(y, [0, 0, 1] if abs(y[2]) < 0.95 else [1, 0, 0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, y, np.cross(x, y)])


def rx(angle):
    c, s = cos(angle), sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rz(angle):
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Geometry:
    """Batch by rigid frame and finish. Duplicate vertices only across hard normals."""

    def __init__(self):
        self.groups = defaultdict(list)

    def surface(self, material, points, faces, smooth=False):
        tri = np.array(faces, dtype=int)
        p = np.array(points, dtype=float)
        a, b, c = p[tri].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        lengths = np.linalg.norm(n, axis=1)
        if min(lengths) < 1e-11:
            raise ValueError("degenerate geometry")
        n /= lengths[:, None]
        if smooth:
            normals = np.zeros_like(p)
            for ids in tri.T:
                np.add.at(normals, ids, n)
            normals /= np.linalg.norm(normals, axis=1)[:, None]
        else:
            p = p[tri].reshape(-1, 3)
            normals = np.repeat(n, 3, axis=0)
            tri = np.arange(len(p)).reshape(-1, 3)
        self.groups[material].append((p, normals, tri))

    def rings(self, mat, center, profile, sides=16, rot=None, smooth=False, twist=0.0):
        """Sweep elliptical sections (height, radius x, radius z, optional x and z offsets)."""
        points, faces, lower = [], [], []
        for y, x, z, *offset in profile:
            dx, dz = offset or (0, 0)
            ring = []
            for i in range(1 if x == z == 0 else sides):
                t = 2 * pi * i / sides + twist
                ring.append(len(points))
                points.append([dx + x * sin(t), y, dz + z * cos(t)])
            if lower:
                for i in range(sides):
                    a, b = lower[i % len(lower)], lower[(i + 1) % len(lower)]
                    c, d = ring[i % len(ring)], ring[(i + 1) % len(ring)]
                    if a != b:
                        faces.append((a, b, c))
                    if c != d:
                        faces.append((b, d, c))
            elif len(ring) > 1:
                faces.extend(
                    (ring[0], ring[i + 1], ring[i]) for i in range(1, sides - 1)
                )
            lower = ring
        if len(lower) > 1:
            faces.extend(
                (lower[0], lower[i], lower[i + 1]) for i in range(1, sides - 1)
            )
        p = np.array(points)
        if rot is not None:
            p = p @ rot.T
        self.surface(mat, p + np.asarray(center), faces, smooth)

    def orb(self, mat, center, size, rot=None, sides=16, smooth=True):
        x, y, z = size
        lat = np.linspace(-pi / 2, pi / 2, max(7, sides // 2 + 1))[1:-1]
        self.rings(
            mat,
            center,
            [(-y, 0, 0)]
            + [(y * sin(t), x * cos(t), z * cos(t)) for t in lat]
            + [(y, 0, 0)],
            sides,
            rot,
            smooth,
        )

    def bar(self, mat, a, b, r, end=None, sides=10):
        v = np.subtract(b, a)
        h = np.linalg.norm(v)
        e = r if end is None else end
        self.rings(mat, a, [(0, r, r), (h, e, e)], sides, axis(v))

    def rim(self, mat, center, radius, depth, rot=None, sides=16):
        x, z = radius
        h = depth / 2
        self.rings(
            mat,
            center,
            [
                (-h, 0.94 * x, 0.94 * z),
                (-h * 0.56, x, z),
                (h * 0.56, x, z),
                (h, 0.94 * x, 0.94 * z),
            ],
            sides,
            rot,
        )


class Scene:
    def __init__(self, program, palette):
        self.program = program
        self.palette = palette
        self.doc = {
            "asset": {
                "version": "2.0",
                "extras": {
                    "status": "unreviewed preview",
                    "revision": program.revision,
                    "kit": "armour-v1",
                },
            },
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [],
            "materials": [],
            "meshes": [],
            "bufferViews": [],
            "accessors": [],
        }
        self.binary = bytearray()
        self.ids = {}
        self.frames = {}
        self.mats = {}
        self.bindings = defaultdict(list)

    def store(self, values, kind, target=0, component=5126):
        data = np.ascontiguousarray(
            values, dtype={5125: "<u4", 5126: "<f4", 5123: "<u2"}[component]
        )
        if not np.isfinite(data).all():
            raise ValueError("non-finite glTF attribute")
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": data.nbytes}
        if target:
            view["target"] = target
        acc = {
            "bufferView": len(self.doc["bufferViews"]),
            "componentType": component,
            "count": len(data),
            "type": kind,
        }
        if kind in ("SCALAR", "VEC3") and component == 5126:
            acc.update(
                min=np.atleast_1d(data.min(0)).tolist(),
                max=np.atleast_1d(data.max(0)).tolist(),
            )
        self.binary.extend(data.tobytes())
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        self.doc["bufferViews"].append(view)
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def image(self, data, media_type):
        """Store an encoded picture inside the file and return its texture index."""
        for key in ("images", "samplers", "textures"):
            self.doc.setdefault(key, [])
        self.doc["images"].append({"bufferView": len(self.doc["bufferViews"]), "mimeType": media_type})
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary.extend(data)
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        # Clamped edges and mipmaps
        self.doc["samplers"].append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
        self.doc["textures"].append({"source": len(self.doc["images"]) - 1, "sampler": len(self.doc["samplers"]) - 1})
        return len(self.doc["textures"]) - 1

    def node(self, name, owner, parent=None, at=(0, 0, 0)):
        if name in self.ids or bool(self.ids) != bool(parent):
            raise ValueError("expected unique name and one root")
        self.ids[name] = len(self.doc["nodes"])
        node = {"name": name, "translation": list(at), "extras": {"part_id": owner}}
        if parent:
            self.doc["nodes"][self.ids[parent]].setdefault("children", []).append(
                self.ids[name]
            )
        self.doc["nodes"].append(node)
        geo = Geometry()
        self.frames[name] = geo
        return geo

    def material(self, name):
        if name not in self.mats:
            self.mats[name] = len(self.mats)
            color, metal, rough, *glow = self.palette[name]
            pbr = {
                "baseColorFactor": [*linear_rgb(color), 1],
                "metallicFactor": metal,
                "roughnessFactor": rough,
            }
            material = {
                "name": name,
                "pbrMetallicRoughness": pbr,
                "doubleSided": name.startswith("cloth"),
            }
            if glow:
                # Core glTF caps emission at one, so a stronger glow only saturates it.
                material["emissiveFactor"] = [min(1.0, glow[0] * c) for c in linear_rgb(color)]
            self.doc["materials"].append(material)
        return self.mats[name]

    def meshes(self, skin=None):
        for name, frame in self.frames.items():
            if not frame.groups:
                continue
            node = self.doc["nodes"][self.ids[name]]
            node["mesh"] = len(self.doc["meshes"])
            owner = node["extras"]["part_id"]
            prims = []
            for mat, entries in frame.groups.items():
                points, normals, triangles = zip(*entries)
                offsets = np.cumsum([0] + [len(p) for p in points[:-1]])
                positions = np.vstack(points)
                indices = np.vstack([t + i for t, i in zip(triangles, offsets)]).ravel()
                attrs = {
                    "POSITION": self.store(positions, "VEC3", 34962),
                    "NORMAL": self.store(np.vstack(normals), "VEC3", 34962),
                }
                if skin and name == skin["mesh"]:
                    node["skin"] = 0
                    joints, weights = skin["bind"](positions)
                    attrs.update(
                        JOINTS_0=self.store(joints, "VEC4", 34962, 5123),
                        WEIGHTS_0=self.store(weights, "VEC4", 34962),
                    )
                self.bindings[owner].append(
                    {
                        "node": name,
                        "mesh": node["mesh"],
                        "primitive": len(prims),
                        "finish": mat,
                    }
                )
                prims.append(
                    {
                        "attributes": attrs,
                        "indices": self.store(indices, "SCALAR", 34963, 5125),
                        "material": self.material(mat),
                        "extras": {"part_id": owner},
                    }
                )
            self.doc["meshes"].append({"name": name, "primitives": prims})

    def animate(self, times, tracks):
        channels, samplers = [], []
        clock = self.store(times, "SCALAR")
        for (joint, prop), values in tracks.items():
            if len(values) != len(times):
                raise ValueError("incomplete track")
            if prop == "rotation":
                # q and -q are one rotation, but whoever blends the four numbers runs through a wild pose between them.
                values = np.asarray(values, float)
                turned = np.cumsum((values[1:] * values[:-1]).sum(axis=1) < 0) % 2
                values = np.concatenate([values[:1], np.where(turned[:, None], -values[1:], values[1:])])
            channels.append(
                {
                    "sampler": len(samplers),
                    "target": {"node": self.ids[joint], "path": prop},
                }
            )
            samplers.append(
                {
                    "input": clock,
                    "output": self.store(
                        values, "VEC4" if prop == "rotation" else "VEC3"
                    ),
                    "interpolation": "LINEAR",
                }
            )
        self.doc["animations"] = [
            {"name": self.program.asset, "samplers": samplers, "channels": channels}
        ]

    def pack(self):
        self.doc["buffers"] = [{"byteLength": len(self.binary)}]
        return _pack_glb(self.doc, self.binary)
