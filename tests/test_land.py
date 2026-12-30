"""Land from a survey. The survey is a small one with the same answers, so nothing here goes online."""

import hashlib
import io
import json
from functools import partial

import httpx
import numpy as np
import pytest
from PIL import Image, TiffImagePlugin
from scipy import ndimage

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


STREWN = '''asset 1 place "A place"
part valley static - - rock #777777
scan valley land "swisstopo:46.4449,7.7264" size 1008
strew valley boulder on rock each 100 smallest 0.5 largest 2.0 sunk 0.2 leans 1.0
strew valley fir on ground each 50 smallest 0.8 below 1040.0
strew valley fir on wet each 400
'''


def test_things_stand_where_the_maps_say(survey, tmp_path):
    asked = parse(STREWN)
    assert parse(expanded_source(asked)).revision == asked.revision != program().revision
    made = library.bring(asked.parts[0], tmp_path / "valley", survey.settings)
    boulders, firs, wet = json.loads((tmp_path / "valley" / made["files"]["strewn"]).read_text(encoding="utf-8"))
    assert [(kind["thing"], kind["on"], kind["sunk"]) for kind in (boulders, firs, wet)] == [("boulder", "rock", 0.2), ("fir", "ground", 0.0), ("fir", "wet", 0.0)]
    assert made["strewn"] == [{"thing": kind["thing"], "on": kind["on"], "count": len(kind["at"])} for kind in (boulders, firs, wet)]
    maps = {name: np.asarray(Image.open(tmp_path / "valley" / made["files"][name])) for name in land.SIGNS}
    raw = np.asarray(Image.open(tmp_path / "valley/height.png")) / 65535 * (made["highest"] - made["lowest"]) + made["lowest"]
    stones, trees = np.array(boulders["at"]), np.array(firs["at"])

    def under(picture, spots):
        return picture[np.rint((504 - spots[:, 1]) / 2).astype(int), np.rint((spots[:, 0] + 504) / 2).astype(int)]

    # The wall is 304 metres wide and has a boulder on every hundred square metres. It leans to the west by 2.5 metres for each metre up.
    assert len(stones) == pytest.approx(304 * 1008 / 100, rel=0.03) and under(ndimage.maximum_filter(maps["rock"], 3), stones).min() > 0
    on_the_wall = stones[(stones[:, 0] > 206) & (np.abs(stones[:, 1]) < 498)]
    assert np.allclose(on_the_wall[:, 5:], (-2.5, -0.05), atol=0.02) and np.abs(on_the_wall[:, 2] - under(raw, on_the_wall)).max() < 2.6
    # Trees stand on neither rock nor water, all over the rest, and get fewer up to their line.
    assert trees.shape[1] == 5 and all(under(ndimage.minimum_filter(maps[name], 3), trees).max() < 255 for name in ("rock", "water")) and trees[:, 2].max() < 1040
    assert len(wet["at"]) > 20 and under(ndimage.minimum_filter(maps["water"], 3), np.array(wet["at"])).max() < 255
    free = np.prod([1 - maps[name] / 255 for name in ("rock", "loose", "wet")], axis=0)
    for low, high in ((980, 990), (1000, 1010), (1025, 1035)):
        # One on fifty square metres at the most, and a height has four of them.
        assert ((trees[:, 2] > low) & (trees[:, 2] < high)).sum() == pytest.approx(free[(raw > low) & (raw < high)].sum() * 4 / 50 * (1040 - (low + high) / 2) / 80, rel=0.2)
    assert 0.8 <= trees[:, 4].min() < 0.82 and 0.98 < trees[:, 4].max() <= 1 and 0.5 <= stones[:, 4].min() < 0.52 and 1.9 < stones[:, 4].max() <= 2
    # Nothing stands in anything, and all of it is inside.
    everything = np.vstack([np.array(kind["at"])[:, :2] for kind in (boulders, firs, wet)])
    near = np.sort(np.hypot(*(everything[:, None] - everything[None, ::7]).transpose(2, 0, 1)), axis=0)
    assert near[0].max() == 0 and near[1].min() > 1.95 and np.abs(everything).max() < 504
    # Another line does not move what is there, and groups leave open places.
    more = parse(STREWN + "strew valley bush on ground each 50 groups 200\n")
    library.bring(more.parts[0], tmp_path / "more", survey.settings)
    again = json.loads((tmp_path / "more/strewn.json").read_text(encoding="utf-8"))
    assert again[:3] == [boulders, firs, wet]
    counts = [np.histogram2d(*np.array(spots)[:, :2].T, bins=12, range=[[-480, 160], [-480, 480]])[0] for spots in (again[3]["at"], firs["at"])]
    assert (counts[0] == 0).mean() > 0.15 > (counts[1][:, :6] == 0).mean()


def test_the_ground_under_trees_is_a_map_and_small_things_stay_a_rule(survey, tmp_path):
    asked = parse(STREWN.replace("smallest 0.8 below 1040.0", "smallest 0.8 shades 4.0") + "strew valley fern on shade each 0.6 largest 1.5 groups 4 near 40\nstrew valley stump on shade each 900\nstrew valley bush on open each 40\n")
    assert parse(expanded_source(asked)).revision == asked.revision
    made = library.bring(asked.parts[0], tmp_path / "valley", survey.settings)
    boulders, firs, _, fern, stumps, bushes = json.loads((tmp_path / "valley" / made["files"]["strewn"]).read_text(encoding="utf-8"))
    # The rule goes on as it was asked, and nothing of it is counted or set.
    assert fern == {"thing": "fern", "on": "shade", "each": 0.6, "smallest": 1.0, "largest": 1.5, "sunk": 0.0, "leans": 0.0, "groups": 4.0, "near": 40.0}
    assert made["strewn"][3] == {"thing": "fern", "on": "shade", "near": 40.0}
    shade = np.asarray(Image.open(tmp_path / "valley" / made["files"]["shade"])) / 255
    assert set(made["files"]) == {"height", "waters", "strewn", "shade", *land.SIGNS} and made["share"]["shade"] == pytest.approx(shade.mean(), abs=2e-3)

    def at(spots):
        return shade[np.rint((504 - spots[:, 1]) / 2).astype(int), np.rint((spots[:, 0] + 504) / 2).astype(int)]

    # A fir covers 50 square metres, less when it is small. Under it is shade, and on the wall, where none stands, there is none.
    trees, stones = np.array(firs["at"]), np.array(boulders["at"])
    assert at(trees).min() > 0.5 and at(stones[stones[:, 0] > 230]).max() < 0.02
    covered = [ndimage.maximum_filter(np.asarray(Image.open(tmp_path / "valley" / made["files"][name])), 9) > 0 for name in ("rock", "loose", "wet", "water")]
    assert -np.log(1 - np.minimum(shade, 0.99)[~np.any(covered, axis=0)]).mean() == pytest.approx(np.pi * 16 * 0.807 / 50, rel=0.1)
    assert len(stumps["at"]) > 50 and at(np.array(stumps["at"])).min() > 0
    assert at(np.array(bushes["at"])).mean() < 0.6 * shade[~np.any(covered, axis=0)].mean()
    # A land without the word has no such map, and its firs stand where they stand with it.
    plain = library.bring(parse(STREWN.replace(" below 1040.0", "")).parts[0], tmp_path / "plain", survey.settings)
    assert "shade" not in plain["files"] and json.loads((tmp_path / "plain/strewn.json").read_text(encoding="utf-8"))[:2] == [boulders, firs]


def test_a_line_that_strews_nonsense_is_refused():
    for wrong, why in (("fir on ground", "expected strew"), ("fir on moss each 50", "ground"), ("fir on ground each 0.001", "greater than"), ("fir on ground each 0.5", "needs near"), ("fir on ground each 50 groups 5", "needs near"), ("fir on shade each 50", "no line before"), ("fir on ground each 1 shades 2 near 30", "shades nothing"), ("fir on ground each 50 smallest 2", "larger than the largest"),
                       ("fir on ground each 50 above 900 below 800", "nothing is above"), ("fir on rock each 100", "once on each map"), ("fir on ground each 50 tall 3", "unknown option")):
        with pytest.raises(ValueError, match=why):
            parse(STREWN.replace("strew valley boulder on rock", "strew valley fir on rock") + f"strew valley {wrong}\n")
    with pytest.raises(ValueError, match="Give at least 13"):
        parse(STREWN.replace("size 1008", "size 8064").replace("each 50 ", "each 10 "))
    with pytest.raises(ValueError, match="first the scan line"):
        parse('asset 1 place "A place"\npart valley static - - rock #777777\nstrew valley fir on ground each 50\n')
    with pytest.raises(ValueError, match="strewn on a land"):
        parse('asset 1 place "A place"\npart moss static - - rock #777777\nscan moss surface "polyhaven:moss"\nstrew moss fir on ground each 50\n')
