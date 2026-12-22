"""Emblems compile to one centred static object that a single camera can frame."""

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language import sculpting
from text2model_forge.asset_language.emblem import SHAPES, preview
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.asset_language.timing import _accessor, _unpack_glb
from text2model_forge.cli import main

EXAMPLE = Path(__file__).parents[1] / "examples" / "asset-language" / "emblem" / "bolt.forge"
SOURCE = 'asset 1 thing "One object"\npart emblem static - - {} #3FA9FF\n'


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_is_centred_and_about_a_metre_across(shape):
    program = parse(SOURCE.format(shape))
    data, report = preview(program)
    assert preview(program)[0] == data
    doc, buf = _unpack_glb(data)
    points = np.concatenate([_accessor(doc, buf, p["attributes"]["POSITION"], "VEC3") for m in doc["meshes"] for p in m["primitives"]])
    low, high = points.min(0), points.max(0)
    assert np.abs(points).max() <= 0.6
    assert np.abs((low + high) / 2)[:2].max() <= 0.06
    assert max(high - low) >= 0.7
    assert set(report["parts"]) == {"emblem"} and report["triangles"] > 50
    assert not doc.get("animations")


def test_paint_changes_only_the_painted_shapes():
    def built(shape, paint):
        return preview(parse(SOURCE.format(shape).replace("#3FA9FF", paint)))[0]

    assert built("bolt", "#FF0000") != built("bolt", "#00FF00")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (SOURCE.format("teapot"), "unsupported emblem"),
        (SOURCE.format("bolt") + 'phase wait wait emblem 1 1 "wait"\n', "takes no phases"),
        (SOURCE.format("bolt") + "part other static emblem side gear #3FA9FF\n", "one static part"),
    ],
)
def test_reject_what_the_kit_cannot_build(text, message):
    with pytest.raises(ValueError, match=message):
        preview(parse(text))


def test_command_line_writes_the_example(tmp_path):
    out = tmp_path / "bolt.glb"
    assert main(["program", "preview", "--emblem", str(EXAMPLE), "--out", str(out)]) == 0
    assert out.read_bytes() == preview(read(EXAMPLE))[0]


def test_a_scene_is_a_tall_page_that_nothing_is_cut_out_of(tmp_path):
    source = parse('asset 1 title "The gate at dusk"\npart emblem static - - ember #C8793A\npicture emblem scene 1 "A dark gate at the end of a road" seed 4\n')
    assert parse(expanded_source(source)) == source
    words, backdrop = sculpting.prompt(source, source.parts[0])
    assert backdrop == "none" and "tall upright" in words and "dark gate" in words
    report = sculpting.sculpt(source, tmp_path, dry_run=True)["parts"]["emblem"]
    assert report["drawing"]["status"] == "dry_run" and "geometry" not in report
