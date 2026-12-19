"""The timing preview edits only the selected clip, even when two clips share all their data."""
import hashlib
import json
import math
import struct

import pytest

from text2model_forge.asset_language.timing import optimize, retime


def _fixture(*, interpolation="LINEAR", keys=(0, 1, 2, 3), mutate=None):
    # The parent turns local +X into world +Z. The last interval changes height only.
    half = math.sqrt(0.5)
    binary = struct.pack("<16f", *keys, 0, 0, 0, 1, 0, 0, 2, 0, 0, 2, 1, 0)
    doc = {
        "asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "scene": 0,
        "nodes": [{"children": [1], "rotation": [0, -half, 0, half]}, {"name": "hub"}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteLength": 16}, {"buffer": 0, "byteOffset": 16, "byteLength": 48}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "SCALAR", "min": [0], "max": [3]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
        ],
        "animations": [
            {"name": name, "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
             "samplers": [{"input": 0, "output": 1, "interpolation": interpolation}]}
            for name in ("move", "other")
        ],
    }
    if mutate:
        mutate(doc)
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    data = (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
            + header + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return data, {"source_sha256": hashlib.sha256(data).hexdigest(), "clip": "move", "start_s": 1, "end_s": 2}


@pytest.mark.parametrize("mode", ["LINEAR", "STEP"])
def test_retime_preserves_shared_clock_and_the_intervals_outside_the_edit(mode):
    data, args = _fixture(interpolation=mode)
    result, receipt = retime(data, **args, rate=0.5)
    size = struct.unpack_from("<I", result, 12)[0]
    doc = json.loads(result[20:20 + size])
    assert [a["samplers"][0]["input"] for a in doc["animations"]] == [2, 0]
    assert result[28 + size:-16] == data[-64:]
    assert struct.unpack("<4f", result[-16:]) == (0, 1, 3, 4)
    assert receipt["result_sha256"] == hashlib.sha256(result).hexdigest()
    assert receipt["pose_keys_preserved"] and receipt["clock_checked"]
    assert receipt["other_clips_preserved"] == 1


def test_search_measures_parent_transform_and_rolls_back_without_a_win():
    data, args = _fixture()
    result, proof = optimize(data, **args, joint="hub", target_m_s=0.76)
    assert proof["baseline_m_s"] == pytest.approx(1)
    assert proof["achieved_m_s"] == pytest.approx(0.75)
    assert proof["selected_rate"] == 0.75 and not proof["rolled_back"]
    assert result == retime(data, **args, rate=0.75)[0]
    original, proof = optimize(data, **args, joint="hub", target_m_s=1)
    assert proof["rolled_back"] and proof["selected_rate"] == 1
    assert len(proof["trials"]) == 3 and original == data


@pytest.mark.parametrize("change", [
    {"source_sha256": "0" * 64}, {"start_s": 1.1}, {"end_s": 4}, {"clip": "absent"},
    {"rate": float("nan")}, {"rate": True}, {"rate": 0}, {"rate": 1}, {"rate": 1.51},
])
def test_rejects_invalid_edits(change):
    data, args = _fixture()
    with pytest.raises(ValueError):
        retime(data, **{**args, "rate": 0.9, **change})


@pytest.mark.parametrize("bad", [
    {"interpolation": "CUBICSPLINE"}, {"keys": (0, 1, 1, 3)},
    {"mutate": lambda doc: doc["accessors"][0].update(sparse={})},
    {"mutate": lambda doc: doc["bufferViews"][0].update(byteLength=8)},
    {"mutate": lambda doc: doc["animations"][1].update(name="move")},
    {"mutate": lambda doc: doc["nodes"][1].update(children=[0])},
])
def test_rejects_unsupported_inputs(bad):
    data, args = _fixture(**bad)
    with pytest.raises(ValueError):
        optimize(data, **args, joint="hub", target_m_s=0.9)
