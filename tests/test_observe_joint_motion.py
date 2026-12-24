import json

import numpy as np
import pytest

from scripts.observe_joint_motion import main, observe
from text2model_forge.asset_language.timing import _pack_glb
from text2model_forge.hashing import sha256_bytes


def _chassis():
    # In glTF the assembly moves in +X and the hinge turns 90° about Y.
    # A rigidly weighted tip and an offset probe occupy the same location.
    doc = dict(asset=dict(version="2.0"), buffers=[], accessors=[], bufferViews=[])
    blob = bytearray()

    def store(rows, kind):
        data = np.asarray(rows, dtype="<f4")
        i = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=i, componentType=5126, type=kind, count=len(data)))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=data.nbytes))
        blob.extend(data.tobytes())
        return i

    doc["nodes"] = [dict(name="frame", children=[1]), dict(name="hinge", translation=[.1, 0., 0.]),
                    dict(name="bracket", mesh=0, skin=0)]
    inv = np.eye(4)
    inv[3, 0] = -.1
    doc["skins"] = [dict(joints=[1], inverseBindMatrices=store(inv.reshape(1, -1), "MAT4"))]
    attr = dict(POSITION=store([[.16, 0., 0.]], "VEC3"), JOINTS_0=store([[0., 0., 0., 0.]], "VEC4"),
                WEIGHTS_0=store([[1., 0., 0., 0.]], "VEC4"))
    doc["accessors"][attr["JOINTS_0"]]["componentType"] = 5121
    doc["meshes"] = [dict(primitives=[dict(attributes=attr, mode=0)])]
    clock = store([0., 1.], "SCALAR")
    offset = store([[.3, 0., 0.], [.8, 0., 0.]], "VEC3")
    q = np.sqrt(.5)
    rotation = store([[0., 0., 0., 1.], [0., q, 0., q]], "VEC4")
    doc["animations"] = [dict(name="lift",
        samplers=[dict(input=clock, output=offset), dict(input=clock, output=rotation)],
        channels=[dict(target=dict(node=0, path="translation"), sampler=0),
                  dict(target=dict(node=1, path="rotation"), sampler=1)])]
    doc["buffers"].append(dict(byteLength=len(blob)))
    return _pack_glb(doc, blob)


def test_named_event_extracts_observed_and_virtual_points_in_forge_frame(tmp_path):
    src = tmp_path/"body.glb"
    raw = _chassis()
    src.write_bytes(raw)
    event = dict(phase="opening", start=0., end=1.)
    receipt = dict(asset_sha256=sha256_bytes(raw), asset="lift", events=[event])
    proof = tmp_path/"handling.json"
    proof.write_text(json.dumps(receipt))
    output = tmp_path/"measurements.json"
    args = [str(src), "--clip", "lift", "--event", "opening", "--receipt", str(proof),
            "--marker", "base", "frame", "--marker", "pivot", "hinge",
            "--offset", "side", "frame", "0", "0", ".1",
            "--offset", "top", "frame", "0", ".1", "0",
            "--offset", "probe", "hinge", ".06", "0", "0",
            "--vertex", "pad", "bracket", "0", "0",
            "--bind", "rigid_pad", "hinge", "pad",
            "--fit", "pivot", "pad", "base", "side", "top",
            "--origin", "base", "--samples", "13", "--out", str(output)]
    assert main(args) == 0
    data = json.loads(output.read_bytes())
    assert len(data["times_s"]) == 13
    assert data["frames"][0]["base"] == [0., 0., 0.]
    np.testing.assert_allclose(data["frames"][-1]["pad"], [.6, .06, 0.], atol=1.e-7)
    for frame in data["frames"]:
        np.testing.assert_allclose(frame["pad"], frame["probe"], atol=1.e-7)
        np.testing.assert_allclose(frame["pad"], frame["rigid_pad"], atol=1.e-7)
    result = data["fits"]["pivot"]
    np.testing.assert_allclose(result["axis"], [0., 0., 1.], atol=1.e-6)
    np.testing.assert_allclose(result["angles_deg"], np.arange(13)*7.5, atol=1.e-5)
    assert result["evidence"]["held_out_max_error_m"] < 1.e-7
    assert data["provenance"]["source_sha256"] == receipt["asset_sha256"]
    assert data["provenance"]["markers"]["pad"]["mode"] == "vertex"
    assert data["provenance"]["markers"]["rigid_pad"]["max_separation_m"] < 1.e-7
    original = output.read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert output.read_bytes() == original


def test_partial_interval_and_rejected_stale_or_ambiguous_binding():
    source = _chassis()
    markers = [("tip", "hinge")]
    segment = observe(source, "lift", markers=markers, interval=(.4, .7))
    assert segment["times_s"][0] == .4 and segment["times_s"][-1] == .7
    with pytest.raises(ValueError, match="outside"):
        observe(source, "lift", markers=markers, interval=(.1, 2.))
    with pytest.raises(ValueError, match="receipt"):
        observe(source, "lift", markers=markers, event="turn", receipt=dict(asset_sha256="0"*64))
    with pytest.raises(ValueError, match="duplicate"):
        observe(source, "lift", markers=[*markers, ("tip", "frame")])
    with pytest.raises(ValueError, match="one node"):
        observe(source, "lift", markers=[("tip", "missing")])
    with pytest.raises(ValueError, match="vertex"):
        observe(source, "lift", vertices=[("tip", "bracket", 0, 1)])
    with pytest.raises(ValueError, match="previously defined"):
        observe(source, "lift", bindings=[("pad", "bracket", "missing")])
