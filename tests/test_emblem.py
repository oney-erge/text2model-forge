"""Emblems compile to one centred static object that a single camera can frame."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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


@pytest.mark.parametrize("use", ["scene", "icon", "surface", "effect"])
def test_a_picture_that_fills_its_frame_can_start_from_another_one(tmp_path, use):
    """One face at three ages is three pictures with one base. The forge looked up the backdrop of the base, and a full picture has none."""
    source = parse(f'asset 1 old "The old king"\npart emblem static - - ember #C8793A\npicture emblem {use} 1 "An old king" seed 4\n'
                   'base emblem "A king of forty" seed 4 keep 0.4\n')
    assert sculpting.prompt(source, source.parts[0], "none")[1] == "none"
    report = sculpting.sculpt(source, tmp_path, dry_run=True)["parts"]["emblem"]
    assert report["drawing"]["status"] == "dry_run" and "An old king" in report["drawing"]["prompt"]


def test_an_effect_shows_what_is_behind_it():
    """On a green screen the glow around a flame came out as a green ring."""
    source = parse('asset 1 magic "Spell effects"\nsetting "Muted oil paint"\nstyle "Worn steel"\npart emblem static - - ember #C8793A\npicture emblem effect 1 "A ball of fire" seed 4\n')
    words, backdrop = sculpting.prompt(source, source.parts[0])
    assert backdrop == "none" and "pure black" in words and "Muted oil paint" in words and "Worn steel" not in words
    y, x = np.mgrid[:200, :200] - 99.5
    glow = np.clip(1.25 - np.hypot(x, y) / 60, 0, 1)
    drawn = Image.fromarray(np.uint8(np.rint(4 + 251 * glow[:, :, None] * (1.0, 0.5, 0.1))))
    effect, fault = sculpting.by_its_light(drawn)
    seen = np.asarray(effect).astype(int)
    assert fault is None and seen[100, 100, 3] > 250 and seen[0, 0, 3] == 0 and 0 < seen[100, 160, 3] < 90
    # Laid over black it is the drawing again, and its thin parts keep the color of fire.
    again = np.asarray(Image.alpha_composite(Image.new("RGBA", effect.size, (0, 0, 0, 255)), effect).convert("RGB")).astype(int)
    assert np.abs(again - np.asarray(drawn).astype(int)).max() <= 5
    assert seen[100, 150, 0] > 200 and seen[100, 150, 2] < 80
    assert "cut off" in sculpting.by_its_light(drawn.crop((60, 0, 200, 200)))[1]
