"""Put things into a glTF document: arrays, pictures, and meshes from another document with everything they use.

A mesh points at accessors and materials, a material at textures, and those at pictures. `Carrier` follows these and
takes each thing once, however many meshes share it. Nothing is decoded on the way, so what arrives is what was there.
"""

from __future__ import annotations

import copy

import numpy as np

KEPT = ("meshes", "materials", "textures", "images", "samplers", "accessors", "bufferViews")


def store(doc: dict, blob: bytearray, values, kind: str, target: int = 0, component: int = 5126) -> int:
    """Append an array and return its accessor."""
    data = np.ascontiguousarray(values, dtype={5125: "<u4", 5126: "<f4", 5123: "<u2"}[component])
    if not np.isfinite(data).all():
        raise ValueError("non-finite glTF attribute")
    view = {"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes}
    if target:
        view["target"] = target
    accessor = {"bufferView": len(doc["bufferViews"]), "componentType": component, "count": len(data), "type": kind}
    if kind in ("SCALAR", "VEC3") and component == 5126:
        accessor.update(min=np.atleast_1d(data.min(0)).tolist(), max=np.atleast_1d(data.max(0)).tolist())
    blob.extend(data.tobytes())
    blob.extend(b"\0" * (-len(blob) % 4))
    doc["bufferViews"].append(view)
    doc["accessors"].append(accessor)
    return len(doc["accessors"]) - 1


def picture(doc: dict, blob: bytearray, data: bytes, media_type: str) -> int:
    """Append an encoded picture that ends at its edges and return its texture."""
    for key in ("images", "samplers", "textures"):
        doc.setdefault(key, [])
    doc["images"].append({"bufferView": len(doc["bufferViews"]), "mimeType": media_type})
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
    blob.extend(data)
    blob.extend(b"\0" * (-len(blob) % 4))
    # Clamped edges and mipmaps
    doc["samplers"].append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
    doc["textures"].append({"source": len(doc["images"]) - 1, "sampler": len(doc["samplers"]) - 1})
    return len(doc["textures"]) - 1


class Carrier:
    """Takes things out of `source`, whose binary is `source_blob`, and appends them to `target` and `blob`.

    `plain` refuses what a rigid donor must not have: a skin, shapes to blend between, compression and extensions."""

    def __init__(self, source: dict, source_blob, target: dict, blob: bytearray, *, plain: bool = False):
        self.source, self.source_blob, self.target, self.blob, self.plain = source, source_blob, target, blob, plain
        self.mapped: dict[tuple[str, int], int] = {}
        if not plain and (needed := sorted(set(source.get("extensionsRequired", ())) - {"KHR_texture_transform"})):
            raise ValueError(f"this model cannot be read without {', '.join(needed)}")

    def take(self, section: str, index: int) -> int:
        """Where a thing is in the target, after it was put there if it was not yet."""
        if (section, index) in self.mapped:
            return self.mapped[section, index]
        item = copy.deepcopy(self.source[section][index])
        if self.plain and item.get("extensions"):
            raise ValueError("extended donor resources require a dedicated importer")
        getattr(self, f"_{section}", lambda item: None)(item)
        self._used(item)
        values = self.target.setdefault(section, [])
        self.mapped[section, index] = len(values)
        values.append(item)
        return len(values) - 1

    def _used(self, item: dict) -> None:
        """An extension that something uses has to be named at the top of the document."""
        for name in item.get("extensions", ()):
            used = self.target.setdefault("extensionsUsed", [])
            if name not in used:
                used.append(name)
        for value in item.values():
            if isinstance(value, dict):
                self._used(value)

    def _bufferViews(self, item):
        start = item.get("byteOffset", 0)
        end = start + item["byteLength"]
        if item.get("buffer", 0) != 0 or not 0 <= start < end <= len(self.source_blob):
            raise ValueError("invalid donor buffer view")
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        item["byteOffset"] = len(self.blob)
        self.blob.extend(self.source_blob[start:end])

    def _accessors(self, item):
        if "sparse" in item or "bufferView" not in item:
            raise ValueError("expected a dense donor mesh accessor")
        item["bufferView"] = self.take("bufferViews", item["bufferView"])

    def _images(self, item):
        if "uri" in item or "bufferView" not in item:
            raise ValueError("donor textures must be embedded")
        item["bufferView"] = self.take("bufferViews", item["bufferView"])

    def _textures(self, item):
        item["source"] = self.take("images", item["source"])
        if "sampler" in item:
            item["sampler"] = self.take("samplers", item["sampler"])

    def _materials(self, item):
        for name, value in item.items():
            if name.endswith("Texture") and isinstance(value, dict):
                if self.plain and value.get("extensions"):
                    raise ValueError("extended texture coordinates are unsupported")
                value["index"] = self.take("textures", value["index"])
        for name, value in item.items():
            if isinstance(value, dict) and not name.endswith("Texture"):
                self._materials(value)

    def _meshes(self, item):
        for primitive in item["primitives"]:
            if self.plain and (primitive.get("extensions") or primitive.get("targets") or any(
                    key.startswith(("JOINTS_", "WEIGHTS_")) for key in primitive["attributes"])):
                raise ValueError("donor must be rigid, uncompressed geometry")
            primitive["attributes"] = {k: self.take("accessors", v) for k, v in primitive["attributes"].items()}
            if "targets" in primitive:
                primitive["targets"] = [{k: self.take("accessors", v) for k, v in shape.items()} for shape in primitive["targets"]]
            if "indices" in primitive:
                primitive["indices"] = self.take("accessors", primitive["indices"])
            if "material" in primitive:
                primitive["material"] = self.take("materials", primitive["material"])
