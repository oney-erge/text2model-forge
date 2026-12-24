"""Interface frames cut from drawn materials: exact shape, one light, and corners that survive stretching."""

import json

import numpy as np
import pytest
from PIL import Image

from text2model_forge.asset_language.framing import frames
from text2model_forge.asset_language.syntax import expanded_source, parse
from text2model_forge.cli import main

SOURCE = """asset 1 skin "Iron and leather"
part iron static - - plate #5A6068
picture iron surface 0.5 "Dark iron"
part leather static iron ground plate #3A2A20
picture leather surface 1 "Dark leather"
frame panel 120 96 24 rim iron 8 face leather cut 10 rivet 6
frame up 120 60 20 rim iron 6 face iron paint #33456A round 12 bulge 0.5
frame down 120 60 20 rim iron 6 face iron paint #33456A round 12 bulge -0.5 alpha 0.5
"""


@pytest.fixture
def art(tmp_path):
    noise = np.random.default_rng(3).integers(-6, 7, (64, 64, 1))
    for name, colour in (("iron", (90, 96, 104)), ("leather", (58, 42, 32))):
        (tmp_path / name).mkdir()
        Image.fromarray(np.uint8(np.array(colour) + noise)).save(tmp_path / name / "front.png")
    return tmp_path


def test_frames_have_a_rim_a_face_and_exact_corners(art):
    program = parse(SOURCE)
    assert parse(expanded_source(program)) == program and "frames" not in parse(SOURCE.split("frame ")[0]).model_dump()
    report = frames(program, art, art / "out")
    assert report["frames"][0] == {"name": "panel", "file": "panel.png", "size": [120, 96], "border": 24}
    assert json.loads((art / "out" / "frames.json").read_text(encoding="utf-8")) == report
    panel, up, down = (np.asarray(Image.open(art / "out" / f"{name}.png"), float) for name in ("panel", "up", "down"))
    assert panel.shape == (96, 120, 4)
    # Cut corners are empty and the sides are full.
    assert panel[1, 1, 3] == 0 and panel[48, 1, 3] == 255 and panel[1, 60, 3] == 255
    # The rim is iron and the face is leather.
    assert panel[48, 6, 2] > panel[48, 6, 0] and panel[48, 60, 0] > panel[48, 60, 2]
    # Light comes from above: the upper rim is brighter at its outer edge than the lower one.
    assert panel[3, 60, :3].mean() > 1.3 * panel[-4, 60, :3].mean()
    # A raised face is brighter above, a pressed one below, and both have the asked color and strength.
    assert up[18, 60, :3].mean() > up[42, 60, :3].mean() and down[18, 60, :3].mean() < down[42, 60, :3].mean()
    assert up[30, 60, 2] > 1.5 * up[30, 60, 0] and abs(down[30, 60, 3] - 128) < 2
    # Between the borders nothing but the material's own grain changes along a side, so it can be stretched.
    assert np.ptp(panel[4, 24:96, :3].mean(axis=1)) < 30


def test_ornament_in_the_corner_of_a_drawn_material_stays_out_of_the_frame(art):
    program = parse(SOURCE)
    frames(program, art, art / "plain")
    iron = Image.open(art / "iron" / "front.png").convert("RGB")
    for box in ((0, 0, 14, 14), (50, 0, 64, 14)):
        iron.paste((250, 250, 250), box)
    iron.save(art / "iron" / "front.png")
    frames(program, art, art / "out")
    plain, dressed = (np.asarray(Image.open(art / place / "up.png"), float)[20:40, 20:100, :3] for place in ("plain", "out"))
    # Left in, the white corner would make its part of the face more than twice as bright.
    assert np.abs(dressed - plain).max() < 25


@pytest.mark.parametrize(("old", "new", "reason"), [
    ("frame panel 120 96 24", "frame panel 120 96 60", "wider than the frame"),
    ("face leather cut", "face cloth cut", "picture surface line, not cloth"),
    ("cut 10", "cut 10 cut 12", "expected frame"),
    ("frame up", "frame panel", "its own name"),
])
def test_a_frame_that_cannot_be_cut_is_explained(old, new, reason):
    with pytest.raises(ValueError, match=reason):
        parse(SOURCE.replace(old, new))


def test_the_command_asks_for_drawings_first(art, tmp_path, capsys):
    path = tmp_path / "skin.forge"
    path.write_text(SOURCE, encoding="utf-8")
    assert main(["program", "frames", str(path), "--art", str(art), "--out", str(tmp_path / "cut")]) == 0
    (art / "leather" / "front.png").unlink()
    with pytest.raises(ValueError, match="leather is not drawn yet"):
        frames(parse(SOURCE), art, tmp_path / "cut")
