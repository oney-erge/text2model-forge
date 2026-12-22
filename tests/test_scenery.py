"""Sets whose ground, trees and buildings come from pictures."""

from __future__ import annotations

import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_language.diorama import HALF_LENGTH, HALF_WIDTH, _road_half, preview
from text2model_forge.asset_language.spriting import _placed
from text2model_forge.asset_language.syntax import expanded_source, parse
from text2model_forge.asset_language.timing import _unpack_glb

GRASS, DIRT, BARK = (60, 140, 50), (150, 110, 70), (90, 60, 40)
WORDS = """asset 1 lane "A road between firs"
part ground static - - meadow #5E7A3C
picture ground surface 6 "Grass" seed 4
part road static ground surface dirt #7C6448
picture road surface 4 "Dirt" seed 4
part fir static ground scenery tree #2F4A33
sculpt fir 3 "A fir"
part hut static ground scenery building #8E949E
sculpt hut 2 "A hut"
place hut -4 -9 30 1.5
scatter fir 9 1 2.5 0.9
"""


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    root = tmp_path_factory.mktemp("scenery")
    for name, colour in (("ground", GRASS), ("road", DIRT)):
        (root / name).mkdir()
        Image.new("RGB", (240, 240), colour).save(root / name / "front.png")
    for name in ("fir", "hut"):
        (root / name).mkdir()
        box = trimesh.creation.box((0.5, 1, 0.5))
        for _ in range(4):
            box = box.subdivide()
        box.export(root / name / "mesh.glb")
        Image.new("RGBA", (100, 200), (*BARK, 255)).save(root / name / "front.png")
    return root


def ground(data):
    doc, blob = _unpack_glb(data)
    mesh = next(n["mesh"] for n in doc["nodes"] if n["name"] == "ground")
    material = doc["materials"][doc["meshes"][mesh]["primitives"][0]["material"]]
    image = doc["images"][doc["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    return doc, np.asarray(Image.open(io.BytesIO(bytes(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]))), float)


def test_the_road_is_painted_into_the_ground(art):
    doc, picture = ground(preview(parse(WORDS), art)[0])
    h, w = picture.shape[:2]
    assert w / h == pytest.approx(HALF_WIDTH / HALF_LENGTH, rel=0.01)
    z = np.linspace(-HALF_LENGTH, HALF_LENGTH, h)
    x = np.linspace(-HALF_WIDTH, HALF_WIDTH, w)
    middle, verge = picture[:, np.abs(x) < 1.5].mean(axis=(0, 1)), picture[:, np.abs(x) > 3.4].mean(axis=(0, 1))
    assert np.abs(middle - DIRT).max() < 12 and np.abs(verge - GRASS).max() < 12
    # The border wanders with the road and is ragged, but stays near it.
    brown = picture[..., 0] > picture[..., 1]
    for row in range(0, h, h // 12):
        edge = np.abs(x[brown[row]]).max()
        assert edge == pytest.approx(_road_half(z[row]), abs=0.55)
    assert "road" not in {n["name"] for n in doc["nodes"] if "mesh" in n}


def test_copies_share_one_mesh_and_keep_clear_of_the_road(art):
    source = parse(WORDS)
    data, report = preview(source, art)
    doc, _ = _unpack_glb(data)
    firs = [n for n in doc["nodes"] if n["extras"]["part_id"] == "fir"]
    assert len(firs) == 9 and len({n["mesh"] for n in firs}) == 1
    assert {round(np.sign(n["translation"][0])) for n in firs} == {-1, 1}
    for n in firs:
        x, _, z = n["translation"]
        assert _road_half(z) + 1 <= abs(x) <= _road_half(z) + 2.5
    hut = next(n for n in doc["nodes"] if n["name"] == "hut")
    assert hut["translation"] == [-4, 0, -9] and hut["scale"] == [1.5] * 3
    assert hut["rotation"][1] == pytest.approx(np.sin(np.radians(15)))
    assert [g["copies"] for g in report["generated"]] == [9, 1]
    assert preview(source, art)[0] == data
    assert parse(expanded_source(source)).revision == source.revision


def test_a_scene_tells_where_its_pieces_are_in_the_picture(art):
    source = parse(WORDS + "camera 30 100 8 20\n")
    report = preview(source, art)[1]
    hut = lambda yaw: next(s for s in _placed(report, source.camera, (400, 1000), yaw)["placed"] if s["part"] == "hut")  # noqa: E731
    # Four metres left and nine metres away. Seen from 30 degrees, half of the way back remains, and 0.87 of the height.
    assert hut(0) == {"part": "hut", "foot": [0.0, 550.0], "top": [0.0, pytest.approx(550 - 300 * np.cos(np.radians(30)), abs=0.1)]}
    # A scene that turns its left side to the camera brings the hut near.
    assert hut(90)["foot"] == [-500.0, 1200.0]
    assert len(_placed(report, source.camera, (400, 1000), 0)["placed"]) == 10


@pytest.mark.parametrize(("change", "message"), [
    (("picture road surface 4 \"Dirt\" seed 4\n", ""), "both the ground and the road"),
    (("place hut", "place road"), "fixed place in the kit"),
    (("scatter fir 9 1", "scatter pine 9 1"), "only a static part can be placed"),
    (("picture ground surface 6", "picture ground icon 6"), "as a surface"),
])
def test_unsupported_scenery_is_explained(art, change, message):
    with pytest.raises(ValueError, match=message):
        preview(parse(WORDS.replace(*change)), art)


def test_generated_parts_need_their_art():
    with pytest.raises(ValueError, match="run program sculpt"):
        preview(parse(WORDS))
