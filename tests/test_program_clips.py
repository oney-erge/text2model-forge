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
