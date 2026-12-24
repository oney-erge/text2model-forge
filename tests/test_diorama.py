"""Still sets compile to one valid static GLB that depends only on the program."""

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.diorama import preview
from text2model_forge.asset_language.syntax import parse, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb
from text2model_forge.cli import main

EXAMPLES = Path(__file__).parents[1] / "examples" / "asset-language" / "diorama"
GATE = 'asset 1 gate "A gatehouse"\npart gate static - - {} #A3ACBE\n'


def bounds(data, name):
    doc, buf = _unpack_glb(data)
    (node,) = [n for n in doc["nodes"] if n["name"] == name]
    points = np.concatenate(
        [_accessor(doc, buf, p["attributes"]["POSITION"], "VEC3") for p in doc["meshes"][node["mesh"]]["primitives"]]
    )
    return points.min(0), points.max(0)


@pytest.mark.parametrize("name", ["war-road", "gatehouse"])
def test_examples_build_the_same_still_set_every_time(name):
    program = read(EXAMPLES / f"{name}.forge")
    data, report = preview(program)
    assert preview(program)[0] == data
    doc, _ = _unpack_glb(data)
    assert not doc.get("animations") and not doc.get("skins")
    assert set(report["parts"]) == {p.id for p in program.parts}
    assert report["clip"] is None and report["intervals"] == [] and report["triangles"] > 5000


def test_the_three_gate_states_share_one_footprint():
    whole, hurt, ruin = (preview(parse(GATE.format(s)))[0] for s in ("intact", "damaged", "destroyed"))
    assert len({whole, hurt, ruin}) == 3
    # The walls keep their footprint, so the three states can replace one another in place.
    for other in (hurt, ruin):
        assert np.allclose(bounds(other, "gate")[0][:2], bounds(whole, "gate")[0][:2], atol=0.1)
    assert np.allclose(bounds(hurt, "gate")[1], bounds(whole, "gate")[1], atol=0.1)


def test_adding_a_camp_leaves_the_forest_where_it_was():
    text = (EXAMPLES / "war-road.forge").read_text(encoding="utf-8")
    without = "\n".join(line for line in text.splitlines() if not line.startswith("part camp"))
    full, part = preview(parse(text))[0], preview(parse(without + "\n"))[0]
    for name in ("ground", "road", "border"):
        assert np.array_equal(bounds(full, name), bounds(part, name))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (GATE.format("intact") + 'phase wait wait gate 1 1 "wait"\n', "takes no phases"),
        (GATE.format("glass"), "unsupported diorama part"),
        ('asset 1 road "A road"\npart road static - - dirt #D2AA72\n', "starts from its ground"),
    ],
)
def test_reject_what_the_kit_cannot_build(text, message):
    with pytest.raises(ValueError, match=message):
        preview(parse(text))


def test_command_line_writes_the_set(tmp_path):
    out = tmp_path / "gate.glb"
    assert main(["program", "preview", "--diorama", str(EXAMPLES / "gatehouse.forge"), "--out", str(out)]) == 0
    assert out.read_bytes()[:4] == b"glTF"
