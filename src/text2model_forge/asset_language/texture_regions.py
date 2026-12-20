"""Recolor one UV-mapped surface region while preserving all other texture pixels."""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageDraw

from .material import linear_rgb
from .timing import _item, _pack_glb, _require, _unpack_glb


def _array(doc, blob, index, width):
    accessor = _item(doc["accessors"], index)
    view = _item(doc["bufferViews"], accessor["bufferView"])
    component = accessor["componentType"]
    dtype = np.dtype({5126: "<f4", 5121: "u1", 5123: "<u2", 5125: "<u4"}[component])
    step = width * dtype.itemsize
    stride = view.get("byteStride", step)
    offset = accessor.get("byteOffset", 0)
    count = accessor["count"]
    start = view.get("byteOffset", 0) + offset
    _require(
        not accessor.get("sparse")
        and view.get("buffer", 0) == 0
        and stride >= step
        and count > 0
        and offset >= 0
        and offset + (count - 1) * stride + step <= view["byteLength"]
        and start + (count - 1) * stride + step <= len(blob),
        "invalid UV or index accessor",
    )
    return np.ndarray(
        (count, width),
        dtype=dtype,
        buffer=blob,
        offset=start,
        strides=(stride, dtype.itemsize),
    ).copy()


def _source(data, mesh_id, primitive_id):
    doc, blob = _unpack_glb(data)
    mesh = _item(doc["meshes"], mesh_id)
    primitive = _item(mesh["primitives"], primitive_id)
    _require(
        sum(n.get("mesh") == mesh_id for n in doc["nodes"]) == 1,
        "expected a single mesh instance",
    )
    _require(
        primitive.get("mode", 4) == 4
        and "TEXCOORD_0" in primitive["attributes"]
        and not primitive.get("extensions")
        and not any(k.startswith("COLOR_") for k in primitive["attributes"])
        and "KHR_animation_pointer" not in doc.get("extensionsUsed", []),
        "expected a plain textured triangle surface",
    )
    material = _item(doc["materials"], primitive["material"])
    pbr = material["pbrMetallicRoughness"]
    texture_info = pbr["baseColorTexture"]
    _require(
        texture_info.get("texCoord", 0) == 0
        and not texture_info.get("extensions")
        and np.allclose(pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])[:3], 1.0),
        "unsupported base color transform",
    )
    texture = _item(doc["textures"], texture_info["index"])
    image = _item(doc["images"], texture["source"])
    _require(
        "uri" not in image
        and not texture.get("extensions")
        and image.get("mimeType") in {"image/png", "image/jpeg"},
        "expected an embedded base color image",
    )
    view = _item(doc["bufferViews"], image["bufferView"])
    start = view.get("byteOffset", 0)
    pixels = blob[start : start + view["byteLength"]]
    _require(
        view.get("buffer", 0) == 0 and len(pixels) == view["byteLength"],
        "invalid embedded image",
    )
    uv = _array(doc, blob, primitive["attributes"]["TEXCOORD_0"], 2)
    _require(
        uv.dtype.kind == "f"
        and np.isfinite(uv).all()
        and np.min(uv) >= -1e-6
        and np.max(uv) <= 1 + 1e-6,
        "UV coordinates outside one texture tile",
    )
    indices = (
        _array(doc, blob, primitive["indices"], 1).ravel()
        if "indices" in primitive
        else np.arange(len(uv))
    )
    _require(
        indices.dtype.kind in {"u", "i"}
        and len(indices) % 3 == 0
        and np.max(indices) < len(uv),
        "invalid triangle indices",
    )
    return (
        doc,
        blob,
        mesh,
        primitive,
        material,
        texture,
        pixels,
        uv,
        indices.reshape(-1, 3),
    )


def inspect(data, mesh, primitive):
    *_, pixels, _uv, triangles = _source(data, mesh, primitive)
    return hashlib.sha256(pixels).hexdigest(), len(triangles)


def _mask(uv, triangles, dimensions):
    canvas = Image.new("1", dimensions)
    draw = ImageDraw.Draw(canvas)
    points = np.clip(uv, 0, 1) * (np.asarray(dimensions) - 1)
    for triangle in triangles:
        draw.polygon([tuple(p) for p in points[triangle]], fill=1)
    return np.asarray(canvas, dtype=bool)


def paint_region(
    data, *, source_sha256, mesh, primitive, image_sha256, triangles, color
):
    _require(hashlib.sha256(data).hexdigest() == source_sha256, "stale GLB")
    linear_rgb(color)  # Validate the color with the same contract as material painting.
    doc, blob, _geometry, selected, material, texture, pixels, uv, faces = _source(
        data, mesh, primitive
    )
    _require(
        hashlib.sha256(pixels).hexdigest() == image_sha256, "stale texture binding"
    )
    with Image.open(io.BytesIO(pixels)) as original:
        _require(
            original.width * original.height <= 16_777_216,
            "texture exceeds local editing budget",
        )
        image = np.asarray(original.convert("RGBA")).copy()
    dimensions = image.shape[1], image.shape[0]
    if triangles is None:
        editable = _mask(uv, faces, dimensions)
        overlap = 0
    else:
        _require(
            len(triangles) > 0
            and len(set(triangles)) == len(triangles)
            and min(triangles) >= 0
            and max(triangles) < len(faces),
            "invalid texture region triangles",
        )
        chosen = np.zeros(len(faces), dtype=bool)
        chosen[triangles] = True
        selected_mask = _mask(uv, faces[chosen], dimensions)
        other_mask = _mask(uv, faces[~chosen], dimensions)
        editable = selected_mask & ~other_mask
        overlap = int((selected_mask & other_mask).sum())
        _require(
            editable.any() and editable.sum() >= 0.95 * selected_mask.sum(),
            "shared UVs prevent an isolated region edit",
        )
    _require(editable.any(), "texture region has no editable pixels")
    unchanged = image.copy()
    rgb = np.array(list(bytes.fromhex(color[1:])), dtype=float)
    source = image[editable, :3].astype(float)
    brightness = source @ np.array([0.2126, 0.7152, 0.0722])
    median = max(float(np.median(brightness)), 1.0)
    image[editable, :3] = np.clip(
        np.rint(rgb * (brightness / median)[:, None]), 0, 255
    ).astype(np.uint8)
    changed = np.any(image != unchanged, axis=-1)
    _require(
        changed.any()
        and not changed[~editable].any()
        and np.array_equal(image[:, :, 3], unchanged[:, :, 3]),
        "no isolated texture change",
    )
    result, encoded = _replace_image(doc, blob, mesh, primitive, selected, material, texture, image)
    return result, {
        "source_sha256": source_sha256,
        "result_sha256": hashlib.sha256(result).hexdigest(),
        "image_sha256": hashlib.sha256(encoded).hexdigest(),
        "changed_pixels": int(changed.sum()),
        "selected_pixels": int(editable.sum()),
        "shared_pixels_preserved": overlap,
        "protected_pixels_preserved": True,
        "color": color.lower(),
        "status": "unreviewed region preview",
    }


def _replace_image(doc, blob, mesh, primitive, selected, material, texture, image):
    """Append a base-color variant without overwriting any existing material."""
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    encoded = stream.getvalue()
    # Keep all original binary buffers, including shared textures. Clone the
    # selected image, texture and material and rebind only its primitive.
    import copy

    updated = copy.deepcopy(doc)
    binary = bytearray(blob)
    binary.extend(encoded)
    binary.extend(b"\0" * (-len(binary) % 4))
    view = len(updated["bufferViews"])
    updated["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(blob), "byteLength": len(encoded)}
    )
    image_index = len(updated["images"])
    updated["images"].append({"bufferView": view, "mimeType": "image/png"})
    texture_index = len(updated["textures"])
    updated["textures"].append({**texture, "source": image_index})
    material_index = len(updated["materials"])
    replacement = copy.deepcopy(material)
    replacement["pbrMetallicRoughness"]["baseColorTexture"]["index"] = texture_index
    updated["materials"].append(replacement)
    updated["meshes"][mesh]["primitives"][primitive]["material"] = material_index
    updated["buffers"][0]["byteLength"] = len(binary)
    result = _pack_glb(updated, binary)
    # Decode the written image and verify all protected pixels and alpha values.
    reread, reread_blob, *_ = _unpack_glb(result)
    _require(reread_blob.startswith(blob), "original binary changed")
    reread["meshes"][mesh]["primitives"][primitive]["material"] = selected["material"]
    for section in ("bufferViews", "images", "textures", "materials"):
        reread[section].pop()
    reread["buffers"] = doc["buffers"]
    _require(reread == doc, "unrelated material or geometry changed")
    with Image.open(
        io.BytesIO(reread_blob[len(blob) : len(blob) + len(encoded)])
    ) as verified:
        _require(
            np.array_equal(np.asarray(verified), image), "texture round trip failed"
        )
    return result, encoded
