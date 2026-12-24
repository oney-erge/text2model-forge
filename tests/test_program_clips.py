from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.clips import split
from text2model_forge.asset_language.flight import preview
from text2model_forge.asset_language.syntax import read
from text2model_forge.asset_language.timing import _read, _unpack_glb


@pytest.mark.parametrize("in_place", [False, True])
def test_extract_flight_phases(in_place):
    program = read(Path(__file__).resolve().parents[1] / "examples/asset-language/flight/dragon.forge")
    data, _ = preview(program)
    output, report = split(program, data, clip=program.asset, root="body", in_place=in_place)
    source, blob = _unpack_glb(data)
    target, binary = _unpack_glb(output)
    assert binary.startswith(blob)
    assert target["animations"][0] == source["animations"][0]
    assert target["meshes"] == source["meshes"] and target["skins"] == source["skins"]
    assert len(report["clips"]) == 5
    full = _read(data, program.asset)
    for receipt in report["clips"]:
        clip = _read(output, receipt["clip"])
        times = np.linspace(0, receipt["duration_seconds"], 33)
        for key in full.tracks:
            old = full.sample(*key, times + receipt["start"], ())
            new = clip.sample(*key, times, ())
            if key == (0, "translation"):
                np.testing.assert_allclose(new[:, 1], old[:, 1], atol=3e-5)
                expected = 0 if in_place else old[:, [0, 2]] - old[0, [0, 2]]
                np.testing.assert_allclose(new[:, [0, 2]], expected, atol=3e-5)
            elif key[1] == "rotation":
                np.testing.assert_allclose(abs((new * old).sum(axis=1)), 1, atol=1e-5)
            else:
                np.testing.assert_allclose(new, old, atol=3e-5)


def test_split_and_retime_morph_weights():
    import hashlib
    from text2model_forge.asset_language.blockout import preview as blockout
    from text2model_forge.asset_language.timing import _pack_glb,retime

    program=read(Path(__file__).resolve().parents[1]/"examples/asset-language/chest.forge")
    original,_=blockout(program)
    doc,raw=_unpack_glb(original);blob=bytearray(raw)
    node=next(i for i,n in enumerate(doc["nodes"]) if n["name"]=="lid")
    mesh=doc["meshes"][doc["nodes"][node]["mesh"]]
    def store(data,kind):
        data=np.asarray(data,dtype="<f4")
        view=len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer":0,"byteOffset":len(blob),"byteLength":data.nbytes})
        blob.extend(data.tobytes())
        doc["accessors"].append({"bufferView":view,"componentType":5126,"count":len(data),"type":kind})
        return len(doc["accessors"])-1
    for primitive in mesh["primitives"]:
        count=doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
        primitive["targets"]=[{"POSITION":store(np.zeros((count,3)),"VEC3")},{"POSITION":store(np.ones((count,3))*.01,"VEC3")}]
    mesh["weights"]=[0.,0.]
    animation=doc["animations"][0];clock=animation["samplers"][0]["input"]
    n=doc["accessors"][clock]["count"]
    values=np.column_stack((np.linspace(0,1,n),np.linspace(1,0,n)))
    animation["channels"].append({"sampler":len(animation["samplers"]),"target":{"node":node,"path":"weights"}})
    animation["samplers"].append({"input":clock,"output":store(values.ravel(),"SCALAR"),"interpolation":"LINEAR"})
    doc["buffers"][0]["byteLength"]=len(blob)
    data=_pack_glb(doc,blob)
    full=_read(data,"chest")
    result,manifest=split(program,data,clip="chest")
    for case in manifest["clips"]:
        segment=_read(result,case["clip"])
        at=np.linspace(0,case["duration_seconds"],7)
        np.testing.assert_allclose(segment.sample(node,"weights",at,()),full.sample(node,"weights",at+case["start"],()),atol=1e-6)
    modified,_=retime(data,source_sha256=hashlib.sha256(data).hexdigest(),clip="chest",start_s=0.,end_s=1.,rate=.5)
    np.testing.assert_array_equal(_read(modified,"chest").tracks[node,"weights"][1],full.tracks[node,"weights"][1])
