"""Paired blade saddles, rigid glTF playback and ground-plane withdrawal."""
import json
import numpy as np
import pytest

from text2model_forge.asset_language.rigid_shapes import make_prop
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


@pytest.mark.parametrize("kind", ["sword", "flamberge"])
def test_support_derived_from_rotated_blade(kind):
    from text2model_forge.asset_language.presentation import support

    doc, blob = _unpack_glb(make_prop(kind, 1.0))
    binary = bytearray(blob)
    origin = np.array([-.2, .94, .18])
    a = np.deg2rad(108)
    r = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
    mesh, report = support(doc, binary, doc["nodes"][0], origin, r)
    assert len(report["supports"]) == 2
    for contact in report["supports"]:
        assert contact["minimum_gap_m"] == pytest.approx(0., abs=1e-6)
        assert contact["minimum_gap_m"] >= -1e-7
    json.dumps(report, allow_nan=False)
    doc["meshes"].append(mesh)
    doc["buffers"][0]["byteLength"] = len(binary)
    result, data = _unpack_glb(_pack_glb(doc, binary))
    heights = []
    for p in result["meshes"][-1]["primitives"]:
        v = _array(result, data, p["attributes"]["POSITION"], 3)
        t = _array(result, data, p["indices"], 1).reshape(-1, 3)
        assert np.isfinite(v).all() and t.max() < len(v)
        n = _array(result, data, p["attributes"]["NORMAL"], 3)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1.e-6)
        heights.extend(v[:, 1])
    assert min(heights) == 0.
    assert max(heights) == pytest.approx(report["height_m"], abs=1e-6)


def test_vertical_blade_has_no_two_distinct_saddles():
    from text2model_forge.asset_language.presentation import support

    doc, blob = _unpack_glb(make_prop("sword", 1.))
    with pytest.raises(ValueError, match="horizontal"):
        support(doc, bytearray(blob), doc["nodes"][0], [0., 1., 0.], np.eye(3))
