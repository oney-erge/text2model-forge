import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from text2model_forge.asset_language.texture_regions import inspect, paint_region
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def textured_surface(overlap=False):
    uv = np.array(
        [
            [0.05, 0.05],
            [0.45, 0.05],
            [0.05, 0.45],
            [0.55, 0.55],
            [0.95, 0.55],
            [0.55, 0.95],
        ],
        dtype="<f4",
    )
    if overlap:
        uv[3:] = uv[:3]
    source = np.zeros((64, 64, 4), dtype=np.uint8)
    source[:, :, :3] = [55, 90, 140]
    source[:, :, 3] = 255
    buffer = io.BytesIO()
    Image.fromarray(source).save(buffer, format="PNG")
    tex = buffer.getvalue()
    binary = uv.tobytes() + tex
    binary += b"\0" * (-len(binary) % 4)
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": uv.nbytes},
            {"buffer": 0, "byteOffset": uv.nbytes, "byteLength": len(tex)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC2"}
        ],
        "images": [{"bufferView": 1, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "material": 0}]}],
        "nodes": [{"mesh": 0}],
    }
    return _pack_glb(doc, binary), source


def test_local_texture_change_preserves_unselected_surface():
    data, source = textured_surface()
    digest = hashlib.sha256(data).hexdigest()
    image_hash, count = inspect(data, 0, 0)
    assert count == 2
    result, receipt = paint_region(
        data,
        source_sha256=digest,
        mesh=0,
        primitive=0,
        image_sha256=image_hash,
        triangles=[0],
        color="#de2030",
    )
    doc, blob = _unpack_glb(result)
    view = doc["bufferViews"][-1]
    with Image.open(
        io.BytesIO(blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]])
    ) as image:
        actual = np.array(image)
    assert (actual[8, 8, :3] == [222, 32, 48]).all()
    assert np.array_equal(actual[32:, :, :], source[32:, :, :])
    assert receipt["protected_pixels_preserved"]


def test_shared_uvs_refuse_local_edit():
    data, _ = textured_surface(overlap=True)
    image_hash, _ = inspect(data, 0, 0)
    with pytest.raises(ValueError, match="shared UVs"):
        paint_region(
            data,
            source_sha256=hashlib.sha256(data).hexdigest(),
            mesh=0,
            primitive=0,
            image_sha256=image_hash,
            triangles=[0],
            color="#de2030",
        )
