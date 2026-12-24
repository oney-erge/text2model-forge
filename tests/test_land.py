"""Land from a survey. The survey is a small one with the same answers, so nothing here goes online."""

import hashlib
import io
import json
from functools import partial

import httpx
import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from text2model_forge.asset_language import land, library, packing
from text2model_forge.asset_language.program import Scan
from text2model_forge.asset_language.syntax import expanded_source, parse
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _unpack_glb
from text2model_forge.settings import resolve_settings

PLACE = "46.4449,7.7264"
EAST, NORTH = library.SwissTopo.metres(46.4449, 7.7264)
LAKE = EAST - 300, NORTH + 300, 60  # its middle and its radius


def ground(east, north):
    """A valley that falls to the south, with a wall on its east side and a round lake."""
    away = east - EAST
    height = 1000 + 0.05 * (north - NORTH) + np.where(away < 0, -0.1 * away, np.where(away < 200, 0.1 * away, 20 + 2.5 * (away - 200)))
    return np.where(np.hypot(east - LAKE[0], north - LAKE[1]) < LAKE[2], 1040.0, height).astype(np.float32)


def square(x, y, more=0.0):
    """One kilometre of it as the survey has it: heights in the middle of squares of two metres, north up."""
    row = np.arange(500) * 2 + 1
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, values in ((33550, (2.0, 2.0, 0.0)), (33922, (0.0, 0.0, 0.0, x * 1000.0, (y + 1) * 1000.0, 0.0))):
        tags.tagtype[tag], tags[tag] = 12, values
    data = io.BytesIO()
    Image.fromarray(ground(x * 1000 + row[None], (y + 1) * 1000 - row[:, None]) + np.float32(more)).save(data, "TIFF", compression="tiff_lzw", tiffinfo=tags)
    return data.getvalue()


@pytest.fixture
def survey(monkeypatch, tmp_path):
    """Nine squares of a kilometre, one of them measured twice. The catalogue comes in two pages."""
    x0, y0 = int(EAST // 1000), int(NORTH // 1000)
    files, items = {}, []
    for year, x, y, more in [(2019, x0, y0, 500.0), *((2024, x0 + i, y0 + j, 0.0) for i in (-1, 0, 1) for j in (-1, 0, 1))]:
        name = f"swissalti3d_{year}_{x}-{y}"
        files[f"/{name}_2_2056_5728.tif"] = data = square(x, y, more)
        items.append({"id": name, "assets": {f"{name}_2_2056_5728.tif": {"href": f"https://data.geo.admin.ch/{name}_2_2056_5728.tif", "file:checksum": "1220" + hashlib.sha256(data).hexdigest().upper()},
                                             f"{name}_2_2056_5728.xyz.zip": {"href": "https://data.geo.admin.ch/never"}}})
    asked = []

    def serve(request):
        path = request.url.path
        asked.append((request.method, path))
        if path.endswith("/items"):
            second = "page" in request.url.params
            return httpx.Response(200, json={"features": items[5:] if second else items[:5], "links": [] if second else [{"rel": "next", "href": f"{request.url}&page=2"}]})
        if path.endswith("SearchServer"):
            return httpx.Response(200, json={"results": [{"attrs": {"label": "<i>Tal</i> <b>Gasterntal</b> (BE)", "lat": 46.44491, "lon": 7.72638}, "weight": 6}, {"attrs": {"label": "a map sheet"}}]})
        return httpx.Response(200, content=files[path]) if path in files else httpx.Response(404)

    monkeypatch.setattr(library.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(serve)))
    monkeypatch.setattr("text2model_forge.model_installer.time.sleep", lambda _: None)
    return type("Survey", (), {"asked": asked, "files": files, "items": items, "folder": tmp_path / "kept", "settings": resolve_settings(run_overrides={"library": {"folder": str(tmp_path / "kept")}})})


def program(size=1008, place=PLACE):
    return parse(f'asset 1 place "A place"\npart valley static - - rock #777777\nscan valley land "swisstopo:{place}" size {size}\n')


def test_the_height_map_is_the_measured_ground(survey, tmp_path):
    made = library.bring(program().parts[0], tmp_path / "valley", survey.settings)
    assert (made["points"], made["metres"], made["version"], made["authors"]) == (505, 1008.0, "2024", ["Federal Office of Topography swisstopo"]) and "©swisstopo" in made["licence"]
    with Image.open(tmp_path / "valley/height.png") as image:
        raw = np.asarray(image)
    assert raw.dtype == np.uint16 and raw.shape == (505, 505) and (raw.min(), raw.max()) == (0, 65535)
    heights = made["lowest"] + raw / 65535 * (made["highest"] - made["lowest"])
    # The first and the last point lie the whole side apart, north is up, and the older measurement of the middle square is not used.
    across = np.linspace(-504, 504, 505)
    wrong = np.abs(heights - ground(EAST + across[None], NORTH - across[:, None]))
    # Where the ground breaks, a height every two metres cannot follow it. A shift of one metre would be 2.5 metres wrong all over the wall.
    breaks = (np.abs(np.hypot(EAST + across[None] - LAKE[0], NORTH - across[:, None] - LAKE[1]) - LAKE[2]) < 6) | (np.abs(across - 200) < 6)[None] | (np.abs(across) < 12)[None]
    breaks |= np.hypot(EAST + across[None] - LAKE[0], NORTH - across[:, None] - LAKE[1]) < LAKE[2]
    assert wrong[~breaks].max() < 0.03


def test_the_maps_say_what_lies_where(survey, tmp_path):
    settings = resolve_settings(run_overrides={"library": {"folder": str(survey.folder), "land": {"stream": 0.2}}})
    made = library.bring(program().parts[0], tmp_path / "valley", settings)
    assert set(made["files"]) == {"height", "waters", *land.SIGNS}
    maps = {name: np.asarray(Image.open(tmp_path / "valley" / made["files"][name])) for name in land.SIGNS}
    assert {picture.shape for picture in maps.values()} == {(505, 505)} and {picture.dtype for picture in maps.values()} == {np.dtype(np.uint8)}
    middle, wall, meadow, lake = (slice(400, 480), slice(248, 257)), (slice(100, 400), slice(400, 480)), (slice(300, 400), slice(150, 200)), (slice(90, 115), slice(90, 115))
    assert maps["rock"][wall].min() == 255 and maps["rock"][meadow].max() == 0
    # The bed of the valley carries the water of the upper land, the meadow beside it does not, and the lake is water because it is level.
    assert (maps["water"][middle].max(axis=1) == 255).all() and maps["water"][meadow].max() == 0 and maps["water"][lake].min() == 255
    assert maps["wet"][middle].max() == 255 and maps["wet"][wall].max() < 60
    assert maps["hollow"][middle].mean() > maps["hollow"][meadow].mean()
    # The same water as lines, in metres from the middle of the land, to the east and to the north.
    lines = json.loads((tmp_path / "valley/waters.json").read_text(encoding="utf-8"))
    lake = lines["lakes"][0]
    shore = np.array(lake["shore"])
    # This lake has upright shores. The last heights before them are not level, so up to two points are missing.
    assert (made["lakes"], lake["height"]) == (1, 1040.0) and lake["area"] > np.pi * 56**2 and np.abs(np.hypot(*(shore - (-300, 300)).T) - 58).max() < 5
    main = np.array(max(lines["rivers"], key=len))
    assert np.abs(main[:, 0]).max() < 6 and main[0, 1] > main[-1, 1] and main[-1, 1] < -490 and (np.diff(main[:, 2]) <= 0).all() and (np.diff(main[:, 3]) >= 0).all()
    # Under the water is a bed, deepest far from the shore.
    raw = np.asarray(Image.open(tmp_path / "valley/height.png")) / 65535 * (made["highest"] - made["lowest"]) + made["lowest"]
    assert raw[102, 102] == pytest.approx(1040 - 0.25 * 60, abs=1.0) and raw[102, 78] > 1037


def test_water_runs_down_and_a_hollow_drains_over_its_lowest_rim():
    slope = np.arange(30.0)[:, None] + np.abs(np.arange(21.0) - 10)
    slope[15:18, 9:12] -= 6
    to, through, full = land.flow(slope)
    # Every point is counted once where the land ends, also those behind the hollow.
    ends = to == np.arange(slope.size).reshape(slope.shape)
    assert through[ends].sum() == slope.size and set(zip(*np.nonzero(ends))) == {(r, c) for r in range(30) for c in range(21) if r in (0, 29) or c in (0, 20)}
    i, seen = 25 * 21 + 10, set()
    while to.ravel()[i] != i:
        assert i not in seen
        seen.add(i)
        i = to.ravel()[i]
    assert i == 10 and through[0, 10] > 200
    # Where the hollow holds a lake, the water around it ends there.
    lake = np.zeros(slope.shape, bool)
    lake[16, 10] = True
    assert (land.flow(slope[12:21, 5:16], lake[12:21, 5:16])[0][3:6, 4:7] != -1).all() and land.flow(slope, lake)[1][16, 10] == slope.size
    # The hollow fills up to the height of its rim, and everything else is dry.
    assert np.allclose(full[15:18, 10], 14) and (full - slope > 0).sum() == 9


def test_lands_share_their_squares_and_each_is_checked(survey, tmp_path):
    library.bring(program().parts[0], tmp_path / "a", survey.settings)
    loaded = [path for method, path in survey.asked if method == "GET" and path.endswith(".tif")]
    assert len(loaded) == len(set(loaded)) == 4
    survey.asked.clear()
    assert library.bring(program().parts[0], tmp_path / "a", survey.settings)["reused"] and not survey.asked
    library.bring(program(900).parts[0], tmp_path / "b", survey.settings)
    assert not [path for method, path in survey.asked if method == "GET" and path.endswith(".tif")]
    # A square that somebody changed is loaded again, and only that one.
    kept = next(survey.folder.rglob("*.tif"))
    kept.write_bytes(b"changed")
    survey.asked.clear()
    library.bring(program().parts[0], tmp_path / "c", survey.settings)
    assert [path for method, path in survey.asked if method == "GET" and path.endswith(".tif")] == [f"/{kept.name}"]


def test_what_cannot_be_had_is_refused_with_a_reason(survey, tmp_path):
    def reason(settings=survey.settings, **asked):
        with pytest.raises(ValueError) as refused:
            library.bring(program(**asked).parts[0], tmp_path / "x", settings)
        assert not (tmp_path / "x/scan.json").exists() and not [path for method, path in survey.asked if method == "GET" and path.endswith(".tif")]
        return str(refused.value)

    assert "has not measured all of this land" in reason(size=4000)
    assert "Gastern is no place" in reason(place="Gastern")
    assert "library.land.spacing can be 0.5 or 2" in reason(resolve_settings(run_overrides={"library": {"folder": str(tmp_path / "other"), "land": {"spacing": 1.0}}}))
    assert "more than library.largest_mb" in reason(resolve_settings(run_overrides={"library": {"folder": str(tmp_path / "other"), "largest_mb": 1}}))
    for wrong, why in ((dict(use="land", source="swisstopo:1,2"), "say how much of the land"), (dict(use="surface", source="polyhaven:mud", size=300.0), "only a land is larger")):
        with pytest.raises(ValueError, match=why):
            Scan(**wrong)


def test_the_land_comes_as_models_that_fit_together(survey, tmp_path):
    cut = parse('asset 1 place "A place"\npart valley static - - rock #777777\nscan valley land "swisstopo:46.4449,7.7264" size 1008 squares 3\n')
    assert parse(expanded_source(cut)).revision == cut.revision != program().revision
    made = library.bring(cut.parts[0], tmp_path / "valley", survey.settings)
    assert set(made["boxes"]) == {"river.glb", "lake.glb", *(f"square_{i}_{k}.glb" for i in range(3) for k in range(3))} <= set(made["files"].values())
    raw = np.asarray(Image.open(tmp_path / "valley/height.png")) / 65535 * (made["highest"] - made["lowest"]) + made["lowest"]
    seen = np.zeros(raw.shape, int)
    for i in range(3):
        for k in range(3):
            doc, blob = _unpack_glb((tmp_path / f"valley/square_{i}_{k}.glb").read_bytes())
            primitive = doc["meshes"][0]["primitives"][0]
            points, normals, spots = (_array(doc, blob, primitive["attributes"][name], n) for name, n in (("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2)))
            corners = points[_array(doc, blob, primitive["indices"], 1).reshape(-1, 3)].astype(float)
            faces, flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), 169 * 169
            assert (faces[: 2 * 168 * 168, 1] > 0).all() and (normals[:, 1] > 0).all() and len(points) == flat + 4 * 168
            # The skirt faces away from the middle and hangs down.
            middle = points[:flat].mean(axis=0)
            assert (np.einsum("ij,ij->i", faces[2 * 168 * 168:], corners[2 * 168 * 168:].mean(axis=1) - middle)[faces[2 * 168 * 168:, 1] == 0] > 0).all() and points[flat:, 1].min() < points[:flat, 1].min()
            # Every point is one of the height map, by its place and by its spot on the pictures.
            column, row = np.rint((points[:flat, 0] + 504) / 2).astype(int), np.rint((points[:flat, 2] + 504) / 2).astype(int)
            assert np.abs(points[:flat, 1] - raw[row, column]).max() < 0.02 and np.allclose(spots[:flat] * 504, np.column_stack([column, row]), atol=1e-2)
            np.add.at(seen, (row, column), 1)
    # The edges belong to both neighbours and nothing is missing.
    assert seen.min() == 1 and (seen[168] >= 2).all() and (seen[:, 336] >= 2).all() and seen[168, 168] == 4
    doc, blob = _unpack_glb((tmp_path / "valley/lake.glb").read_bytes())
    lake = _array(doc, blob, doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"], 3)
    assert np.ptp(lake[:, 1]) == 0 and lake[0, 1] == pytest.approx(1039.95, abs=0.01) and np.hypot(lake[:, 0] + 300, lake[:, 2] + 300).max() < 85
    # The river is a band around its line. It is laid out in metres, and its normals say how steeply it falls.
    lines = json.loads((tmp_path / "valley/waters.json").read_text(encoding="utf-8"))["rivers"]
    doc, blob = _unpack_glb((tmp_path / "valley/river.glb").read_bytes())
    primitive = doc["meshes"][0]["primitives"][0]
    points, normals, spots = (_array(doc, blob, primitive["attributes"][name], n).astype(float) for name, n in (("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2)))
    line = np.array(lines[0])
    left, right = (slice(i * len(line), (i + 1) * len(line)) for i in (0, 1))
    width = np.hypot(*(points[left] - points[right])[:, [0, 2]].T)
    assert np.allclose(width, 1.3 * line[:, 3], atol=0.01) and np.allclose(spots[right, 0] - spots[left, 0], width, atol=0.01) and np.allclose((points[left] + points[right])[:, [0, 2]] / 2, line[:, :2] * (1, -1), atol=0.01)
    assert spots[left, 1][-1] == pytest.approx(np.hypot(*np.diff(line[:, :2], axis=0).T).sum(), abs=0.1)
    # The normal stands upright on the way down.
    middle, step = len(line) // 2, points[left][len(line) // 2 + 1] - points[left][len(line) // 2 - 1]
    assert abs(normals[left][middle] @ step) < 0.02 * np.linalg.norm(step) and 0.02 < np.hypot(*normals[left][middle][[0, 2]]) < 0.1
    corners = points[_array(doc, blob, primitive["indices"], 1).reshape(-1, 3)[: 2 * (len(line) - 1)]]
    assert (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] > 0).all()
    for wrong, why in (("size 1008 squares 40", "32"), ("size 1008 piece 2", "pieces")):
        with pytest.raises(ValueError, match=why):
            parse(f'asset 1 place "A place"\npart valley static - - rock #777777\nscan valley land "swisstopo:1,2" {wrong}\n')


def test_a_place_is_found_and_written_down(survey):
    found = library.find("land", "Gasterntal", survey.settings)
    assert [(item["scan"], item["title"]) for item in found] == [("swisstopo:46.4449,7.7264", "Tal Gasterntal (BE)")] and found[0]["page"].startswith("https://www.swisstopo.admin.ch/")
    assert parse(expanded_source(program())).revision == program().revision


def test_a_land_is_delivered_with_its_source(survey, tmp_path):
    library.bring(program().parts[0], tmp_path / "valley", survey.settings)
    files = packing._scans(program(), tmp_path)
    about = files["scans.json"]["scans"][0]
    assert set(about["files"].values()) == set(files) - {"scans.json"} and about["files"]["height"] == "valley_height.png"
    assert (about["use"], about["points"], about["metres"]) == ("land", 505, 1008.0) and about["highest"] > about["lowest"] and "©swisstopo" in about["licence"]
