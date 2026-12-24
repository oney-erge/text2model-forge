"""Local base-colour previews for individually addressable GLB primitives."""

from __future__ import annotations

import copy
import hashlib
import re

from .timing import _item, _pack_glb, _require, _unpack_glb


def linear_rgb(color: str) -> list[float]:
    """Decode an sRGB #rrggbb colour for glTF's linear baseColorFactor."""
    _require(isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color), "expected #rrggbb")
    values = (c / 255 for c in bytes.fromhex(color[1:]))
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in values]


def _part_id(record: dict) -> str | None:
    extras = record.get("extras")
    value = extras.get("part_id") if isinstance(extras, dict) else None
    _require(value is None or (isinstance(value, str) and value.strip()), "invalid part_id")
    return value


def paint(data: bytes, *, source_sha256: str, mesh: int, primitive: int, color: str) -> tuple[bytes, dict]:
    """Clone the material for one primitive and set its RGB factor, keeping its alpha.

    Texture and vertex colours multiply the factor. Those cases need a separate edit of the
    underlying pixels or attributes. Editing one instance of a shared mesh needs a mesh split.
    """
    _require(isinstance(data, bytes) and hashlib.sha256(data).hexdigest() == source_sha256, "stale GLB")
    rgb = linear_rgb(color)
    doc, blob = _unpack_glb(data)
    try:
        geometry = _item(doc["meshes"], mesh)
        selected = _item(geometry["primitives"], primitive)
        instances = [n for n in doc["nodes"] if n.get("mesh") == mesh]
        _require(
            len(instances) == 1 and "EXT_mesh_gpu_instancing" not in instances[0].get("extensions", {}),
            "expected a single mesh instance",
        )
        _require(
            not any(key.startswith("COLOR_") for key in selected["attributes"]), "vertex colours need an attribute edit"
        )
        _require(
            not selected.get("extensions") and "KHR_animation_pointer" not in doc.get("extensionsUsed", []),
            "extended primitives or animated materials are unsupported",
        )
        part_id = _part_id(selected) or _part_id(geometry) or _part_id(instances[0])
        old = _item(doc["materials"], selected["material"]) if "material" in selected else {}
        new = copy.deepcopy(old)
        pbr = new.setdefault("pbrMetallicRoughness", {})
        _require(
            not (set(new.get("extensions", {})) - {"KHR_materials_unlit"})
            and not any(key.endswith("Texture") for group in (new, pbr) for key in group),
            "textured or extended materials need a separate surface edit",
        )
        factor = pbr.get("baseColorFactor", [1, 1, 1, 1])
        _require(
            len(factor) == 4 and all(type(v) in (int, float) and 0 <= v <= 1 for v in factor), "invalid baseColorFactor"
        )
    except (TypeError, AttributeError, KeyError, IndexError) as exc:
        raise ValueError("invalid GLB material binding") from exc

    pbr["baseColorFactor"] = [*rgb, factor[3]]
    updated = copy.deepcopy(doc)
    materials = updated.setdefault("materials", [])
    new_index = len(materials)
    updated["meshes"][mesh]["primitives"][primitive]["material"] = new_index
    materials.append(new)
    result = _pack_glb(updated, blob)

    # Reopen the preview and reverse just the new binding and material. Everything else must match.
    check, binary = _unpack_glb(result)
    edited = check["meshes"][mesh]["primitives"][primitive]
    _require(edited.pop("material") == new_index and check["materials"].pop() == new, "material edit failed")
    if "material" in selected:
        edited["material"] = selected["material"]
    if "materials" not in doc:
        del check["materials"]
    _require(binary == blob and check == doc, "unrelated GLB data changed")
    return result, {
        "source_sha256": source_sha256,
        "result_sha256": hashlib.sha256(result).hexdigest(),
        "part_id": part_id,
        "mesh": mesh,
        "primitive": primitive,
        "color": color.lower(),
        "material": new_index,
        "base_color_factor": pbr["baseColorFactor"],
        "original_binary_preserved": True,
        "other_primitives_preserved": True,
        "skins_preserved": True,
        "animations_preserved": True,
        "release": "unreviewed preview",
    }
