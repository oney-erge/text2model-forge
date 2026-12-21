"""Offline body/prop replay exercises exact triangles, including interpolated poses."""

import hashlib
import json

import numpy as np
import pytest

from scripts.check_carried_body import _candidates, _timeline, check, main
from text2model_forge.asset_language.timing import _pack_glb


def _take(directory, height=1.):
    """A thin prop moves from left to right across a skinned horizontal triangle."""
    binary = bytearray()
    views, accessors = [], []

    def store(values, kind, dtype="<f4"):
        data = np.asarray(values, dtype=dtype)
        i = len(views)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=data.nbytes))
        binary.extend(data.tobytes())
        accessors.append(dict(bufferView=i, type=kind, count=len(data),
                              componentType={"<f4": 5126, "<u4": 5125, "u1": 5121}[dtype]))
        return i

    elements = store([0, 1, 2], "SCALAR", "<u4")
    floor = store([[-1, 1, -1], [1, 1, -1], [0, 1, 1]], "VEC3")
    prop = store([[0, -.2, -.1], [0, .2, -.1], [.1, .1, .1]], "VEC3")
    body = dict(POSITION=floor, JOINTS_0=store([[0, 0, 0, 0]]*3, "VEC4", "u1"),
                WEIGHTS_0=store([[1, 0, 0, 0]]*3, "VEC4"))
    inverse = store([np.eye(4)], "MAT4")
    track = dict(input=store([0, 1], "SCALAR"),
                 output=store([[-2, height, 0], [2, height, 0]], "VEC3"))
    channel = dict(sampler=0, target=dict(node=2, path="translation"))
    doc = dict(asset=dict(version="2.0"), buffers=[dict(byteLength=len(binary))],
               bufferViews=views, accessors=accessors, skins=[dict(joints=[0], inverseBindMatrices=inverse)],
               nodes=[dict(name="root"), dict(name="shell", mesh=0, skin=0), dict(name="rod", mesh=1)],
               meshes=[dict(primitives=[dict(indices=elements, attributes=a)]) for a in [body, dict(POSITION=prop)]],
               animations=[dict(name="take", channels=[channel], samplers=[track])])
    data = _pack_glb(doc, binary)
    report = dict(asset_sha256=hashlib.sha256(data).hexdigest(), seconds=1, part="rod", asset="take",
                  events=[dict(phase="perform", start=0., end=1.)])
    (directory/"handling.json").write_text(json.dumps(report), encoding="utf-8")
    (directory/"asset.glb").write_bytes(data)


def test_interpolated_crossing_writes_failure_report(tmp_path):
    _take(tmp_path)
    assert check(tmp_path, 1)["passed"]  # Both endpoint poses are clear.
    output = tmp_path/"contact.json"
    assert main([str(tmp_path), "--fps", "2", "--output", str(output)]) == 1
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["samples"] == 3 and result["hit_frames"] == 1
    assert result["findings"][0]["time_s"] == .5
    assert result["findings"][0]["surface"] == "1/shell"
    assert not result["visual_approval"]


def test_ground_and_asset_checks_are_independent(tmp_path):
    _take(tmp_path, .1)
    result = check(tmp_path, 3)
    assert not result["passed"] and not result["findings"]
    assert result["minimum_prop_y_m"] == pytest.approx(-.1)
    (tmp_path/"asset.glb").write_bytes(b"modified")
    with pytest.raises(ValueError, match="receipt"):
        check(tmp_path)


def test_broad_phase_does_not_require_a_vertex_in_the_box():
    points = np.array([[-4, -2, 0], [4, -2, 0], [0, 3, 0], [4, -3, 0]])
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    result = _candidates(points, faces, -np.ones(3), np.ones(3))
    np.testing.assert_array_equal(result, points[faces[:1]])


def test_interval_includes_end_and_handles_clock_roundoff():
    report = dict(seconds=5., events=[dict(phase="perform", start=0., end=4.166666666666667)])
    assert len(_timeline(report, 60)) == 251
    with pytest.raises(ValueError, match="rate"):
        _timeline(report, 0)
