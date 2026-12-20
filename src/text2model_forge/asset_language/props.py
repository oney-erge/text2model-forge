"""Replace a separately bound rigid prop without rebuilding the character or its clips."""

from __future__ import annotations

import copy
import hashlib

import numpy as np

from .program import Patch, Program, apply
from .timing import _pack_glb, _unpack_glb


def replace_prop(program: Program, patch: Patch, source: bytes, donor: bytes, donor_program: Program, part_id: str):
    child = apply(program, patch)
    old_parts = {part.id: part for part in program.parts}
    new_parts = {part.id: part for part in child.parts}
    offered = {part.id: part for part in donor_program.parts}
    if part_id not in old_parts or part_id not in new_parts or part_id not in offered:
        raise ValueError("prop must have a stable part ID")
    old, new = old_parts[part_id], new_parts[part_id]
    if old.kind not in ("rigid_held", "rigid_mounted") or new.shape == old.shape:
        raise ValueError("expected a rigid prop replacement")
    if new.model_copy(update={"shape": old.shape, "paint": old.paint}) != old or offered[part_id] != new:
        raise ValueError("donor must match the requested part, behavior and socket")
    if (child.phases != program.phases or old_parts.keys() != new_parts.keys()
            or any(old_parts[name] != p for name, p in new_parts.items() if name != part_id)):
        raise ValueError("a rigid replacement cannot change the body or motion")

    doc, original = _unpack_glb(source)
    replacement, donor_blob = _unpack_glb(donor)
    if replacement["asset"].get("extras", {}).get("revision") != donor_program.revision:
        raise ValueError("donor does not carry the offered program revision")

    def selected(document):
        nodes = document["nodes"]
        matches = [i for i, node in enumerate(nodes) if node.get("name") == part_id]
        if len(matches) != 1:
            raise ValueError("expected a unique separately mounted prop node")
        i = matches[0]
        node = nodes[i]
        parents = [n for n in nodes if i in n.get("children", [])]
        if (len(parents) != 1 or parents[0].get("name") != old.socket or "mesh" not in node
                or "skin" in node or node.get("children") or "matrix" in node or node.get("extensions")):
            raise ValueError("prop is not a separately mounted rigid mesh")
        if any(c["target"].get("node") == i for animation in document.get("animations", []) for c in animation["channels"]):
            raise ValueError("prop has its own animated transform")
        scale = node.get("scale", [1, 1, 1])
        if not np.allclose(scale, scale[0]) or not np.isfinite(scale).all() or scale[0] <= 0:
            raise ValueError("prop scale must be positive and uniform")
        return i, node

    index, original_node = selected(doc)
    _, donor_node = selected(replacement)
    for name, default in (("translation", [0, 0, 0]), ("rotation", [0, 0, 0, 1])):
        if not np.allclose(original_node.get(name, default), donor_node.get(name, default), atol=1e-6):
            raise ValueError("donor and target grip frames differ")
    if donor_node.get("extras", {}).get("shape") not in (None, new.shape):
        raise ValueError("donor node has a different shape")
    updated = copy.deepcopy(doc)
    blob = bytearray(original)
    mapped = {}

    def append(section, old_index):
        token = (section, old_index)
        if token in mapped:
            return mapped[token]
        item = copy.deepcopy(replacement[section][old_index])
        if item.get("extensions"):
            raise ValueError("extended donor resources require a dedicated importer")
        if section == "bufferViews":
            start = item.get("byteOffset", 0)
            end = start + item["byteLength"]
            if item.get("buffer", 0) != 0 or not 0 <= start < end <= len(donor_blob):
                raise ValueError("invalid donor buffer view")
            blob.extend(b"\0" * (-len(blob) % 4))
            item["byteOffset"] = len(blob)
            blob.extend(donor_blob[start:end])
        elif section == "accessors":
            if "sparse" in item or "bufferView" not in item:
                raise ValueError("expected a dense donor mesh accessor")
            item["bufferView"] = append("bufferViews", item["bufferView"])
        elif section == "images":
            if "uri" in item or "bufferView" not in item:
                raise ValueError("donor textures must be embedded")
            item["bufferView"] = append("bufferViews", item["bufferView"])
        elif section == "textures":
            item["source"] = append("images", item["source"])
            if "sampler" in item:
                item["sampler"] = append("samplers", item["sampler"])
        elif section == "materials":
            for group in (item, item.get("pbrMetallicRoughness", {})):
                for name, value in group.items():
                    if name.endswith("Texture") and isinstance(value, dict):
                        if value.get("extensions"):
                            raise ValueError("extended texture coordinates are unsupported")
                        value["index"] = append("textures", value["index"])
        elif section == "meshes":
            for primitive in item["primitives"]:
                if (primitive.get("extensions") or primitive.get("targets") or any(
                        key.startswith(("JOINTS_", "WEIGHTS_")) for key in primitive["attributes"])):
                    raise ValueError("donor must be rigid, uncompressed geometry")
                primitive["attributes"] = {k: append("accessors", v) for k, v in primitive["attributes"].items()}
                if "indices" in primitive:
                    primitive["indices"] = append("accessors", primitive["indices"])
                if "material" in primitive:
                    primitive["material"] = append("materials", primitive["material"])
        values = updated.setdefault(section, [])
        mapped[token] = len(values)
        values.append(item)
        return mapped[token]

    node = updated["nodes"][index]
    node["mesh"] = append("meshes", donor_node["mesh"])
    node["scale"] = donor_node.get("scale", [1, 1, 1])
    node.setdefault("extras", {}).update(donor_node.get("extras", {}))
    node["extras"]["part_id"] = part_id
    updated["asset"].setdefault("extras", {})["revision"] = child.revision
    blob.extend(b"\0" * (-len(blob) % 4))
    updated["buffers"][0]["byteLength"] = len(blob)
    result = _pack_glb(updated, blob)
    reread, binary = _unpack_glb(result)
    if not binary.startswith(original):
        raise ValueError("replacement changed original surface or animation data")
    restored = copy.deepcopy(reread)
    restored["asset"] = doc["asset"]
    restored["nodes"][index] = original_node
    restored["buffers"] = doc["buffers"]
    for section in ("meshes", "materials", "textures", "images", "samplers", "accessors", "bufferViews"):
        if section in doc:
            restored[section] = restored[section][:len(doc[section])]
        else:
            restored.pop(section, None)
    if restored != doc:
        raise ValueError("replacement changed unrelated data")
    digest = lambda data: hashlib.sha256(data).hexdigest()
    return result, {"revision": child.revision, "part": part_id, "socket": old.socket,
                    "source_sha256": digest(source), "donor_sha256": digest(donor), "sha256": digest(result),
                    "original_binary_preserved": True, "original_animation_preserved": True,
                    "new_mesh": node["mesh"], "status": "unreviewed rigid replacement"}
