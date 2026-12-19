"""Factor painting must leave every neighbouring primitive and the motion streams untouched."""
import hashlib
import struct

import pytest

from text2model_forge.asset_language.material import paint
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def _asset():
    return {
        "asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"extras": {"part_id": "shell"}, "primitives": [
            {"attributes": {"POSITION": 0}, "material": 0},
            {"attributes": {"POSITION": 0}, "material": 0, "extras": {"part_id": "lid"}},
        ]}],
        "materials": [{"doubleSided": True, "alphaMode": "BLEND",
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 0.4], "metallicFactor": 0.1}}],
        "animations": [{"name": "lift", "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                        "samplers": [{"input": 1, "output": 0}]}],
        "accessors": [
            {"bufferView": 0, "count": 3, "componentType": 5126, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "count": 3, "componentType": 5126, "type": "SCALAR", "min": [0], "max": [2]},
        ],
        "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 12}],
        "buffers": [{"byteLength": 48}],
    }


def _preview(doc, **changes):
    data = _pack_glb(doc, struct.pack("<12f", 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2))
    args = {"source_sha256": hashlib.sha256(data).hexdigest(), "mesh": 0, "primitive": 1, "color": "#800aff"}
    result, receipt = paint(data, **{**args, **changes})
    assert hashlib.sha256(result).hexdigest() == receipt["result_sha256"]
    after, binary = _unpack_glb(result)
    assert binary == data[-48:] and after["animations"] == doc["animations"]
    return after, receipt


def test_isolates_shared_material_and_decodes_srgb():
    doc = _asset()
    after, receipt = _preview(doc)
    assert receipt["part_id"] == "lid"
    assert [p["material"] for p in after["meshes"][0]["primitives"]] == [0, 1]
    assert after["materials"][0] == doc["materials"][0]
    new = after["materials"][1]
    assert new["doubleSided"] and new["alphaMode"] == "BLEND"
    assert new["pbrMetallicRoughness"]["metallicFactor"] == 0.1
    assert new["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([0.21586050, 0.00303527, 1, 0.4])


def test_uses_mesh_id_and_default_material_when_absent():
    doc = _asset()
    del doc["materials"]
    for item in doc["meshes"][0]["primitives"]:
        del item["material"]
    after, receipt = _preview(doc, primitive=0)
    assert receipt["part_id"] == "shell" and receipt["base_color_factor"][3] == 1
    assert "material" not in after["meshes"][0]["primitives"][1]


@pytest.mark.parametrize("changes", [
    {"source_sha256": "0" * 64}, {"color": "red"}, {"color": "#bad"}, {"mesh": False}, {"primitive": -1},
])
def test_invalid_or_stale_selection(changes):
    with pytest.raises(ValueError):
        _preview(_asset(), **changes)


@pytest.mark.parametrize("change", [
    lambda doc: doc["nodes"].append({"mesh": 0}),
    lambda doc: doc["meshes"][0]["primitives"][1]["attributes"].update(COLOR_0=0),
    lambda doc: doc["materials"][0]["pbrMetallicRoughness"].update(baseColorTexture={"index": 0}),
    lambda doc: doc["nodes"][0].update(extensions={"EXT_mesh_gpu_instancing": {}}),
])
def test_ambiguous_or_modulated_surfaces_rejected(change):
    doc = _asset()
    change(doc)
    with pytest.raises(ValueError):
        _preview(doc)
