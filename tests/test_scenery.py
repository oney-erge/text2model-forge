"""Sets whose ground, trees and buildings come from pictures."""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
import pytest
import trimesh
from PIL import Image

from text2model_forge.asset_language import embody, projected_paint, scenery, sculpting
from text2model_forge.asset_language.diorama import HALF_LENGTH, HALF_WIDTH, _road_half, preview
from text2model_forge.asset_language.program import Layer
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


def test_the_ground_has_a_size_and_the_road_a_way_of_its_own(art):
    """Every set was the same strip with the same straight road."""
    source = parse(WORDS + "size 16 30\npath 3 -5 -15 -5 -4 4 4 4 15\n")
    assert parse(expanded_source(source)) == source and not {"size", "path"} & set(parse(WORDS).model_dump())
    data, _ = preview(source, art)
    doc, picture = ground(data)
    h, w = picture.shape[:2]
    assert w / h == pytest.approx(16 / 30, rel=0.01)
    x, z, brown = np.linspace(-8, 8, w), np.linspace(-15, 15, h), picture[..., 0] > picture[..., 1]

    def road(depth):
        across = x[brown[np.abs(z - depth).argmin()]]
        return pytest.approx(across.mean(), abs=0.5), across.max() - across.min()

    # Far away it runs on the left, near on the right, three metres wide, and in between it crosses over.
    assert road(-10)[0] == -5 and road(10)[0] == 4 and road(0)[0] == -0.5 and road(-10)[1] == pytest.approx(3, abs=0.9)
    # Trees stand on both sides of it wherever it goes, also inside a bend, and none of them on it or off the ground.
    way = scenery.Road((8, 15), _road_half, source.path)
    firs = [n["translation"] for n in doc["nodes"] if n["extras"]["part_id"] == "fir"]
    assert len(firs) >= 7 and all(1 - 1e-3 <= float(way._away(fx, fz)) - 1.5 <= 2.5 + 1e-3 and abs(fx) <= 8 for fx, _, fz in firs)
    assert {np.sign(fx - (-5 if fz < -4 else 4 if fz > 4 else -5 + 9 * (fz + 4) / 8)) for fx, _, fz in firs} == {-1, 1}
    assert way.beside(1, 2, 1, 0.5) == pytest.approx((-0.5 + 2 * 8 / np.hypot(9, 8), -2 * 9 / np.hypot(9, 8)), abs=0.02)


def test_laid_stone_ends_in_a_line(art):
    """The avenue of a palace frayed into its lawn like a track in a wood."""
    way = "path 4 0 -19 0 19"
    grown, laid = (parse(f"{WORDS}{way}{edge}\n") for edge in ("", " straight"))
    assert parse(expanded_source(laid)) == laid and "edge" not in grown.model_dump()["path"]
    wander = []
    for source in (grown, laid):
        picture = ground(preview(source, art)[0])[1]
        brown, x = picture[..., 0] > picture[..., 1], np.linspace(-HALF_WIDTH, HALF_WIDTH, picture.shape[1])
        wander.append(np.std([x[row].max() for row in brown if row.any()]))
    assert wander[1] < 0.03 < 0.08 < wander[0]


def test_another_surface_is_laid_over_ground_and_road(art, tmp_path):
    """A pool beside the road and a floor across it. Nothing else on the ground moves for them."""
    shutil.copytree(art, tmp_path / "art")
    for name, colour in (("ice", (170, 200, 230)), ("planks", (40, 30, 90))):
        (tmp_path / "art" / name).mkdir()
        Image.new("RGB", (240, 240), colour).save(tmp_path / "art" / name / "front.png")
    laid = """part ice static ground surface ice #AACCEE
picture ice surface 3 "Ice"
part planks static ground surface wood #302010
picture planks surface 2 "Planks"
lay ice 4.4 6 2.4 5
lay planks 0 -8 6 2 90 straight
"""
    source = parse(WORDS + laid)
    assert parse(expanded_source(source)) == source and "layers" not in parse(WORDS).model_dump()
    plain, picture = ground(preview(parse(WORDS), art)[0])[1], ground(preview(source, tmp_path / "art")[0])[1]
    h, w = picture.shape[:2]
    x, z = np.linspace(-HALF_WIDTH, HALF_WIDTH, w), np.linspace(-HALF_LENGTH, HALF_LENGTH, h)
    at = lambda px, pz: picture[np.abs(z - pz).argmin(), np.abs(x - px).argmin()]  # noqa: E731
    assert np.abs(at(4.4, 6) - (170, 200, 230)).max() < 35 and np.abs(at(4.4, 9.5) - GRASS).max() < 25
    # Turned by a quarter its six metres run along the road, and it ends where it was told to.
    blue = picture[..., 2] > picture[..., 0] + 20
    floor = blue[:, np.abs(x) < 0.4].all(axis=1)
    assert np.ptp(z[floor]) == pytest.approx(6, abs=0.1) and z[floor].mean() == pytest.approx(-8, abs=0.05)
    across = x[blue[np.abs(z + 8).argmin()]]
    assert np.ptp(across) == pytest.approx(2, abs=0.1)
    far = np.abs(z - 15).argmin()
    assert np.abs(picture[far] - plain[far]).max() <= 25
    with pytest.raises(ValueError, match="part with a surface"):
        parse(WORDS + "lay hut 0 0 1 1\n")


def test_built_work_is_laid_whole_along_its_own_sides(tmp_path):
    """Boards drawn from top to bottom stay whole over the length of a floor, and turn with it."""
    boards = np.zeros((90, 90, 3), np.uint8)
    boards[:, 20:40], boards[:, 60:75] = 200, 120
    Image.fromarray(boards).save(tmp_path / "boards.png")
    drawn, half = (tmp_path / "boards.png", 3.0), (5, 5)
    floor = lambda turn: Layer(part="planks", x=0, z=0, width=4, length=8, turn=turn, edge="straight")  # noqa: E731
    laid = []
    for turn in (0, 90):
        picture = np.full((300, 300, 3), 60, np.float32)
        scenery._lay(picture, floor(turn), drawn, 30, half, np.random.default_rng(1))
        laid.append(picture)
    middle = laid[0][41:260, 96:205]
    assert np.ptp(middle, axis=0).max() < 1 and np.ptp(middle, axis=1).max() > 100
    assert np.abs(laid[1][96:205, 41:260] - np.rot90(middle)).max() < 1


@pytest.mark.parametrize("turn", [0, 35])
def test_a_shore_ends_softly_on_every_side(tmp_path, turn):
    Image.new("RGB", (64, 64), (20, 40, 60)).save(tmp_path / "water.png")
    half = (6.0, 6.0)
    for seed in range(12):
        picture = np.full((360, 360, 3), 200, np.float32)
        scenery._lay(picture, Layer(part="pond", x=0, z=0, width=2.8, length=5, turn=turn), (tmp_path / "water.png", 2), 30, half, np.random.default_rng(seed))
        change = np.abs(picture - 200).max(axis=2)
        rows, columns = np.flatnonzero(change.max(axis=1)), np.flatnonzero(change.max(axis=0))
        # Where it begins and where it ends the ground is hardly darker. A cut would show as a line of water beside untouched ground.
        assert max(change[rows[0]].max(), change[rows[-1]].max(), change[:, columns[0]].max(), change[:, columns[-1]].max()) < 25


def test_a_piece_that_nobody_places_does_not_end_up_on_the_road(art):
    """A dead tree of a shared file stood in the middle of a battlefield whose program never placed it."""
    def standing(source):
        document, _ = _unpack_glb(preview(parse(source), art)[0])
        return [node["name"] for node in document["nodes"] if node["name"].startswith(("fir", "hut"))]

    assert standing(WORDS.replace("scatter fir 9 1 2.5 0.9\n", "")) == ["hut"]
    alone = "\n".join(line for line in WORDS.splitlines() if not line.startswith(("part fir", "sculpt fir", "scatter", "place")))
    assert standing(alone) == ["hut"], "On its own a piece needs no place."


def test_a_scene_tells_where_its_pieces_are_in_the_picture(art):
    source = parse(WORDS + "camera 30 100 8 20\n")
    report = preview(source, art)[1]
    hut = lambda yaw: next(s for s in _placed(report, source.camera, (400, 1000), yaw)["placed"] if s["part"] == "hut")  # noqa: E731
    # Four metres left and nine metres away. Seen from 30 degrees, half of the way back remains, and 0.87 of the height.
    assert hut(0) == {"part": "hut", "shape": "building", "paint": "#8E949E", "foot": [0.0, 550.0], "top": [0.0, pytest.approx(550 - 300 * np.cos(np.radians(30)), abs=0.1)]}
    # A scene that turns its left side to the camera brings the hut near.
    assert hut(90)["foot"] == [-500.0, 1200.0]
    assert len(_placed(report, source.camera, (400, 1000), 0)["placed"]) == 10


def test_a_set_piece_is_painted_from_where_the_camera_looks(art, tmp_path, monkeypatch):
    """A drawing from the front leaves out roofs and wall tops, which a camera that looks down sees first."""
    source = parse(WORDS + "place hut 4 -9 -30\nplace hut 5 -9 -40\ncamera 30 100 8 20\n")
    hut = next(p for p in source.parts if p.id == "hut")
    folder = tmp_path / "hut"
    shutil.copytree(art / "hut", folder)
    (folder / "drawing.json").write_text(json.dumps({"backdrop": "green", "raw_sha256": "a" * 64}), encoding="utf-8")
    snow, starts = (200, 205, 215), []

    class Painter:
        def __init__(self, *_, **__):
            pass

        def upload_image(self, name, data, subfolder):
            starts.append(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy())

        def generate(self, *, workflow, destination, timeout_seconds):
            assert "from high above" in workflow["4"]["inputs"]["text"]
            painted = starts[-1].copy()
            painted[(painted != (0, 255, 0)).any(axis=2)] = snow
            Image.fromarray(painted).save(destination / "painted.png")
            return [destination / "painted.png"]

    monkeypatch.setattr(sculpting, "StudioComfyClient", Painter)
    settings = sculpting.resolve_settings()
    # The huts are turned by 30, -30 and -40 degrees. The last two share a view.
    assert sculpting.views(source, hut, 20) == {"above_40": (40, 30.0), "above_320": (320, 30.0)}
    # A set that turned to the east shows what lies a quarter around to the other side.
    turned = parse(WORDS + "place hut 4 -9 0\ncamera 30 100 directions east,south\n")
    assert sculpting.views(turned, hut, 30) == {f"above_{turn}": (turn, 30.0) for turn in (0, 240, 270, 330)}  # one hut stands straight, the other is turned by 30 degrees
    made = sculpting.finish(source, hut, folder, settings, comfy_url=None, dry_run=False)
    assert set(made["views"]) == {"above_0", "above_60"} and len(starts) == 2
    assert sculpting.finish(source, hut, folder, settings, comfy_url=None, dry_run=False)["reused"]
    vertices, faces, coat = embody.painted(folder)
    texture = np.asarray(coat.image, float)
    middle = coat.uv[coat.faces].mean(axis=1) * (texture.shape[1], texture.shape[0])
    paint = texture[middle[:, 1].astype(int), middle[:, 0].astype(int)]
    corner = vertices[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    centre = np.abs(corner.mean(axis=1))
    top, front = (normal[:, 1] > 0.9) & (centre[:, [0, 2]] < 0.15).all(axis=1), (normal[:, 2] > 0.9) & (centre[:, 0] < 0.15) & (centre[:, 1] < 0.4)
    assert np.abs(paint[top] - snow).max() < 12
    # The camera sees the front as well, and what it sees comes from the picture of its own view. The back stays as it was drawn.
    back = (normal[:, 2] < -0.9) & (centre[:, 0] < 0.15) & (centre[:, 1] < 0.4)
    assert np.abs(paint[front] - snow).max() < 12 and np.abs(paint[back] - BARK).max() < 12
    # Told where the building ends, the painter sees it without the rest. A model that is cut later needs a new picture.
    cut = hut.model_copy(update={"sculpt": hut.sculpt.model_copy(update={"deep": 0.4})})
    with pytest.raises(ValueError, match="before its depth changed"):
        embody.painted(folder, embody.depth(cut.sculpt))
    whole = starts[0]
    assert sculpting.finish(source, cut, folder, settings, comfy_url=None, dry_run=False)["deep"] == 0.2
    painted = [(s != (0, 255, 0)).any(axis=2).any(axis=0).sum() / (s != (0, 255, 0)).any(axis=2).any(axis=1).sum() for s in (whole, starts[2])]
    assert painted[1] > 1.1 * painted[0] and len(embody.painted(folder, 0.2)[1]) < len(faces)
    # Without a camera nobody knows what is seen, and the old model is left as it was.
    assert sculpting.finish(parse(WORDS), hut, folder, settings, comfy_url=None, dry_run=False) == {"status": "off"}
    assert not list(folder.glob("above_*")) and not (folder / "sides.json").exists()


def test_a_drawn_surface_covers_the_ground_without_a_pattern(tmp_path):
    """Mirrored copies showed every pebble next to its own reflection."""
    from text2model_forge.asset_language import scenery

    rng = np.random.default_rng(1)
    tile = np.full((240, 240, 3), 90, np.uint8)
    for x, y in rng.integers(10, 230, (14, 2)):
        # Lit from the left: a bright and a dark half.
        tile[y - 4:y + 4, x - 4:x], tile[y - 4:y + 4, x:x + 4] = 200, 30
    Image.fromarray(tile).save(tmp_path / "road.png")
    made = scenery._spread(tmp_path / "road.png", 2, 120, (900, 600), np.random.default_rng(2))
    assert made.shape == (900, 600, 3)
    bright, dark = made[..., 0] > 160, made[..., 0] < 50
    assert 0.5 < bright.mean() / (tile[..., 0] == 200).mean() < 1.5
    # The light stays on the left, so to the right of a bright half there is a dark one, never the other way round.
    follows = lambda a, b: (a[:, :-4] & b[:, 4:]).sum() / a.sum()  # noqa: E731
    assert follows(bright, dark) > 0.3 > 10 * follows(dark, bright)
    grey = made[..., 0] - made[..., 0].mean()
    for turned in (grey[:, ::-1], grey[::-1]):
        # No reflection anywhere: the best match with the mirrored picture is weak.
        match = np.fft.irfft2(np.fft.rfft2(grey) * np.conj(np.fft.rfft2(turned)), grey.shape)
        assert match.max() < 0.35 * (grey**2).sum()


def test_scattered_trees_leave_what_was_placed_in_sight(art):
    """Firs grew in front of a statue and through a cart that the program had put there."""
    from text2model_forge.asset_language import scenery

    words = WORDS.replace("scatter fir 9 1 2.5 0.9", "scatter fir 24 0.2 2.5 0.9") + "place hut 3 0 0\nplace hut -3 6 0\n"
    for camera in ("", "camera 30 100 8 20\n"):
        program = parse(words + camera)
        sizes = scenery.extents(program, art)
        assert sizes["hut"] == (0.5, 2.0) and sizes["fir"] == (0.75, 3.0)
        fir = next(p for p in program.parts if p.id == "fir")
        firs = scenery.copies(program, fir, scenery.Road((HALF_WIDTH, HALF_LENGTH), _road_half), np.random.default_rng(4), sizes)
        assert len(firs) == 24
        for hut in program.places:
            for x, z, _, _ in firs:
                assert np.hypot(x - hut.x, z - hut.z) > 0.6 * (0.9 * 0.75 + hut.scale * 0.5)
                if camera and hut.z < z < hut.z + 3 and abs(x - hut.x) < 0.3:
                    pytest.fail("a fir hides a hut")


def _wagon():
    """A box with a pole at one end and a post on one corner, so no two sides of it look alike."""
    pieces = [trimesh.creation.box(size, trimesh.transformations.translation_matrix(at)) for size, at in (
        ((1.6, 0.5, 0.8), (0, 0.25, 0)), ((0.1, 0.1, 0.9), (0.6, 0.35, 0.8)), ((0.15, 0.6, 0.15), (-0.7, 0.8, 0.3)))]
    mesh = trimesh.util.concatenate(pieces)
    for _ in range(4):
        mesh = mesh.subdivide()
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces)


def test_a_drawing_from_a_corner_is_put_back_where_it_was_made(tmp_path):
    """A cart was drawn from its corner, and its paint landed beside it: the model stands straight, whatever its drawing shows."""
    def bare(v, f):
        return projected_paint.Coat(np.arange(len(v)), f, np.full((len(v), 2), 0.5), Image.new("RGB", (8, 8), BARK), {})

    v, f = _wagon()
    plain = bare(v, f)
    drawing = projected_paint.look(v, f, plain, -35, 400, 15)
    place, fit = projected_paint.viewpoint(v, f, drawing)
    assert np.abs(np.subtract(place, (-35, 15))).max() <= 4 and fit > 0.9
    assert projected_paint.viewpoint(v, f, projected_paint.look(v, f, plain, 0, 400))[0] == (0, 0)
    # A round thing looks the same from every side, so nothing speaks for another one.
    pillar = trimesh.creation.cylinder(radius=0.4, height=1.6, sections=64, transform=trimesh.geometry.align_vectors([0, 0, 1], [0, 1, 0])).subdivide()
    pv, pf = np.asarray(pillar.vertices, float), np.asarray(pillar.faces)
    straight = projected_paint.look(pv, pf, bare(pv, pf), 0, 400)
    assert projected_paint.viewpoint(pv, pf, straight)[0] == (0, 0)

    # The receipt of the model keeps the place, and everything that paints the part reads it there.
    trimesh.Trimesh(v, f, process=False).export(tmp_path / "mesh.glb")
    drawing.save(tmp_path / "front.png")
    drawing.save(tmp_path / "geometry.png")
    made = {"worker": "w", "parameters": {}, "mesh_sha256": "a"}
    made["recipe"] = sculpting.sha256_json(["w", sculpting.sha256_file(tmp_path / "geometry.png"), {}])
    (tmp_path / "geometry.json").write_text(json.dumps(made), encoding="utf-8")
    with pytest.raises(ValueError, match="less than half of the outline"):
        embody.painted(tmp_path)
    assert sculpting._aim(tmp_path)["drawn_from"] == list(place)
    report = embody.painted(tmp_path)[2].report
    assert report["front_from"] == list(place) and report["front_overlap"] > 0.95
    # A drawing of something else is refused, whatever share of the model it would cover.
    with pytest.raises(ValueError, match="less than half of the outline"):
        ring = np.zeros((400, 400, 4), np.uint8)
        ring[:12], ring[-12:], ring[:, :12], ring[:, -12:] = [(*BARK, 255)] * 4
        projected_paint.paint(v, f, {0: Image.fromarray(ring)})


def test_a_building_is_cut_off_behind_its_front(art):
    whole = parse(WORDS)
    cut = parse(WORDS.replace('sculpt hut 2 "A hut"', 'sculpt hut 2 "A hut" deep 0.4'))
    assert "deep" not in whole.model_dump_json() and parse(expanded_source(cut)).revision == cut.revision != whole.revision

    def depth(program):
        doc, _ = _unpack_glb(preview(program, art)[0])
        mesh = doc["meshes"][next(n["mesh"] for n in doc["nodes"] if n["name"] == "hut")]
        spot = doc["accessors"][mesh["primitives"][0]["attributes"]["POSITION"]]
        return np.subtract(spot["max"], spot["min"])

    # The cut is straight, also through the middle of a triangle.
    assert depth(whole) == pytest.approx([1, 2, 1], abs=0.01)
    assert depth(cut) == pytest.approx([1, 2, 0.4], abs=0.01)


def test_a_cut_keeps_what_the_front_shows(tmp_path):
    """A gate: two towers, the wall between them half a metre back, and a keep behind everything."""
    boxes = {"tower": ((0.5, 2, 0.6), (-0.75, 1, 0)), "other": ((0.5, 2, 0.6), (0.75, 1, 0)), "wall": ((1, 1.5, 0.2), (0, 0.75, -0.3)), "keep": ((1, 1.5, 1), (0, 0.75, -1.5))}
    gate = trimesh.util.concatenate([trimesh.creation.box(size, trimesh.transformations.translation_matrix(at)) for size, at in boxes.values()])
    cut = lambda deep: embody._behind(gate.vertices, gate.faces, deep / 2)  # noqa: E731
    assert cut(0.1) == pytest.approx(-0.2) and cut(0.6) == pytest.approx(-0.3) and cut(5) == pytest.approx(-4.7)


@pytest.mark.parametrize(("change", "message"), [
    (("picture road surface 4 \"Dirt\" seed 4\n", ""), "both the ground and the road"),
    (("place hut", "place road"), "fixed place in the kit"),
    (("scatter fir 9 1", "scatter pine 9 1"), "only a static part can be placed"),
    (("picture ground surface 6", "picture ground icon 6"), "as a surface"),
    (("place hut", "path 3 0 -30 0 10\nplace hut"), "the path leaves the ground, which reaches 6 m to the sides and 19 m to the ends"),
    (("place hut", "size 16\nplace hut"), "expected size WIDTH LENGTH"),
    (("place hut", "path 3 0 0\nplace hut"), "expected path WIDTH X Z X Z"),
    (("place hut", "path 3 0 0 0 0\nplace hut"), "are the same"),
])
def test_unsupported_scenery_is_explained(art, change, message):
    with pytest.raises(ValueError, match=message):
        preview(parse(WORDS.replace(*change)), art)


def test_generated_parts_need_their_art():
    with pytest.raises(ValueError, match="run program sculpt"):
        preview(parse(WORDS))
    with pytest.raises(ValueError, match="only a drawn ground has a size"):
        preview(parse('asset 1 lane "A meadow"\npart ground static - - meadow #5E7A3C\nsize 10 10\n'))
