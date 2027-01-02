"""Models for a real-time engine: light meshes, clips, scanned things in a set, and what a pack delivers of them."""

import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_library import part, shelf  # noqa: F401
from test_program_build import blender, drawn  # noqa: F401
from test_program_sprites import BASE

from text2model_forge.asset_language import biped, diorama, library, models, packing, sculpting
from text2model_forge.asset_language.syntax import expanded_source, parse
from text2model_forge.asset_language.texture_regions import _array
from text2model_forge.asset_language.timing import _read, _unpack_glb

LINES = """asset 1 glade "A clearing"
look real
kit diorama
part ground static - - meadow #48504C
part stone static ground scenery rock #6E7274
scan ground surface "polyhaven:mud"
scan stone object "polyhaven:stones" size 1.5 piece 1
"""
PLACES = "place stone -2 1 20\nplace stone 3 -4 90 2\n"


def test_new_lines_survive_expansion_and_leave_old_revisions_alone():
    program = parse(LINES + 'part sky static ground scenery sky #7FC0FF\nscan sky sky "polyhaven:dusk"\n' + PLACES + "model 8000 levels 3 texture 1024\n")
    assert parse(expanded_source(program)) == program and (program.model.faces, program.model.levels, program.model.texture) == (8000, 3, 1024)
    old = parse(BASE).model_dump()
    assert not {"look", "model"} & set(old) and "scan" not in old["parts"][0]


@pytest.mark.parametrize(("line", "reason"), [
    ('scan stone object "stones"', "source"),
    ('scan stone thing "polyhaven:stones"', "'surface', 'object', 'sky' or 'land'"),
    ('scan stone surface "polyhaven:mud" piece 2', "piece"),
    ("model", "expected model"),
    ("model 20", "faces"),
    ("model 8000 levels 9", "levels"),
    ("look nice", "'painted' or 'real'"),
])
def test_wrong_lines_say_why(line, reason):
    text = LINES.replace('scan stone object "polyhaven:stones" size 1.5 piece 1\n', "") if line.startswith("scan stone") else LINES.replace("look real\n", "")
    with pytest.raises(ValueError, match=reason):
        parse(text + line + "\n")


def test_a_real_look_asks_for_photographs_and_the_painted_one_as_before():
    lines = 'asset 1 view "A valley"\npart valley static - - meadow #48504C\npicture valley scene 1 "A valley" {}\n'
    painted, real = parse(lines.format("")), parse("look real\n".join(lines.format("view wide").split("\n", 1)).replace('"A valley"', '"A valley"\n', 1))
    before, after = (sculpting.prompt(p, p.parts[0])[0] for p in (painted, real))
    assert before.startswith("Full-page fantasy painting in a tall upright format") and sculpting.STYLE.rstrip(".") in before
    assert after.startswith("Full-page photograph of a real place in a wide landscape format") and "paint" not in after.lower()
    from text2model_forge.settings import resolve_settings

    sizes = []
    for program in (painted, real):
        wanted = sculpting.draw(program, program.parts[0], Path("nowhere"), resolve_settings(), comfy_url=None, dry_run=True)
        sizes.append(wanted["workflow_sha256"])
    assert sizes[0] != sizes[1]


def test_clips_start_at_zero_and_walk_on_the_spot(tmp_path):
    """The shapes of a kit are light already, so no Blender is needed for them."""
    program = parse(BASE + "model 5000 levels 2\n")
    data, report = biped.preview(program)
    made = models.models(program, data, report, tmp_path / "out")
    assert [level["file"] for level in made["models"][0]["levels"]] == ["squire.glb"]
    clips = {clip["name"]: clip for clip in made["clips"]}
    assert set(clips) == {"idle", "go", "cut", "end"} and clips["idle"]["loops"] and clips["go"]["loops"] and not clips["cut"]["loops"] and not clips["end"]["loops"]
    full, light = _read(data, report["clip"]), {name: _read((tmp_path / "out/squire.glb").read_bytes(), name) for name in clips}
    phases = {phase["phase"]: phase for phase in report["intervals"]}
    assert clips["cut"]["contact_s"] == pytest.approx(phases["cut"]["contact_s"] - phases["cut"]["start_s"], abs=1e-3)
    root = light["go"].doc["scenes"][0]["nodes"][0]
    assert light["go"].doc["scenes"] == full.doc["scenes"]  # the skin hangs beside the bones, not under them
    for name, clip in light.items():
        keys = next(iter(clip.times.values()))
        assert keys[0] == 0 and keys[-1] == pytest.approx(clips[name]["seconds"], abs=1e-3)
        assert np.abs(clip.tracks[root, "translation"][1][:, 2]).max() < (0.2 if name != "end" else 2)
    # The game moves who walks at the speed that the feet have, which is that of the middle of the walk and not of its first stride.
    middle = (phases["go"]["start_s"] + phases["go"]["end_s"]) / 2 + np.array([-0.5, 0.5]) * clips["go"]["seconds"]
    there = full.sample(root, "translation", middle, (0, 0, 0))[:, 2]
    assert clips["go"]["speed_m_s"] == pytest.approx((there[1] - there[0]) / clips["go"]["seconds"], rel=0.05)
    # Every joint is in the pose it had in the full clip at that time.
    half = np.array([clips["cut"]["seconds"] / 2])
    for (node, path) in light["cut"].tracks:
        if path == "rotation":
            assert np.allclose(light["cut"].sample(node, path, half, (0, 0, 0, 1)), full.sample(node, path, half + phases["cut"]["start_s"], (0, 0, 0, 1)), atol=0.02)
    assert models.models(program, data, report, tmp_path / "out", reuse=True)["reused"]


def test_weights_come_from_the_side_that_faces_the_same_way():
    """A sleeve lies on the ribs. Its own weights are a little further away than those of the ribs."""
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 20), np.linspace(0, 1, 20)), -1).reshape(-1, 2)
    ribs, sleeve = np.insert(grid, 0, 0.0, axis=1), np.insert(grid, 0, 0.02, axis=1)
    points, normals = np.concatenate([ribs, sleeve]), np.repeat([(1.0, 0, 0), (-1.0, 0, 0)], len(grid), axis=0)
    skin = np.repeat([(0, 0, 0, 0), (3, 0, 0, 0)], len(grid), axis=0), np.tile((1.0, 0, 0, 0), (2 * len(grid), 1))
    joints, weights = models.followed(points, normals, *skin, np.array([(0.005, 0.5, 0.5), (0.015, 0.5, 0.5)]), np.array([(-1.0, 0, 0), (1.0, 0, 0)]))
    assert joints[:, 0].tolist() == [3, 0] and np.allclose(weights.sum(axis=1), 1) and np.allclose(weights[:, 0], 1)


def test_an_arm_that_turned_black_is_far_from_its_source():
    """On average it is not: one arm is a small part of a figure. Grain that moved by one pixel is still the same paint."""
    rng = np.random.default_rng(3)
    there, paint = np.zeros((240, 240), bool), rng.uniform(0.3, 0.7, (240, 240, 3)).astype(np.float32)
    there[20:220, 90:150] = there[60:130, 60:90] = True
    burnt = paint.copy()
    burnt[60:130, 60:90] = 0
    same, moved, black = (models._alike((there, paint, None), (there, other, None)) for other in (paint, np.roll(paint, 1, axis=0), burnt))
    assert same == (1.0, 0.0) and moved[1] < 0.05 and black[1] > 0.3 and np.abs(paint - burnt)[there].mean() < 0.1
    wider = np.roll(there, 1, axis=1)
    assert models._alike((there, paint, None), (wider, paint, None))[0] == 1.0 and models._alike((there, paint, None), (np.roll(there, 9, axis=1), paint, None))[0] < 0.95


def glade(shelf, folder, more=""):  # noqa: F811
    program = parse(LINES + PLACES + more)
    for piece in program.parts:
        if piece.scan:
            library.bring(piece, folder / piece.id, shelf.settings)
    return program


def test_a_scanned_thing_stands_in_a_set_with_its_own_relief(shelf, tmp_path):  # noqa: F811
    program = glade(shelf, tmp_path)
    data, report = diorama.preview(program, tmp_path)
    doc, _ = _unpack_glb(data)
    stones = [node for node in doc["nodes"] if node["extras"]["part_id"] == "stone"]
    assert len(stones) == 2 and stones[0]["mesh"] == stones[1]["mesh"]
    material = doc["materials"][doc["meshes"][stones[0]["mesh"]]["primitives"][0]["material"]]
    assert {"normalTexture", "occlusionTexture"} <= set(material)
    assert next(g for g in report["generated"] if g["part"] == "stone")["stands"] == [[-2.0, 1.0, 1.5], [3.0, -4.0, 3.0]]


@pytest.mark.parametrize(("change", "reason"), [
    ((PLACES, PLACES + "place ground 1 1 0\n"), "fixed place"),
    (('scan ground surface "polyhaven:mud"', 'scan ground object "polyhaven:stones" piece 1'), None),
    (('scan stone object "polyhaven:stones" size 1.5 piece 1', 'scan stone surface "polyhaven:mud"'), "no place for the surface stone"),
])
def test_what_a_set_does_with_scans(change, reason):
    program = parse((LINES + PLACES).replace(*change))
    if reason:
        with pytest.raises(ValueError, match=reason):
            diorama.checked(program)
    else:
        assert diorama.checked(program)


def test_a_pack_delivers_models_and_scans_with_their_credits(shelf, tmp_path, monkeypatch):  # noqa: F811
    """A sky and a second surface have no place in a set. With a model line they leave for the game that lays its own ground."""
    calls = []

    def light(program, data, report, out, **_):
        calls.append(program.asset)
        out.mkdir(parents=True, exist_ok=True)
        (out / "stone.glb").write_bytes(b"glb")
        manifest = {"made_from": "x", "models": [{"name": "stone", "levels": [{"file": "stone.glb"}]}]}
        (out / "model.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    monkeypatch.setattr(models, "models", light)
    monkeypatch.setattr(sculpting, "resolve_settings", lambda: shelf.settings)
    (tmp_path / "glade.forge").write_text(LINES + 'part moss static ground scenery moss #4A4C44\nscan moss surface "ambientcg:Moss001" size 2\n' + PLACES + "model 500 levels 1\n", encoding="utf-8")
    made = [packing.build(tmp_path / "glade.forge", tmp_path / "work", tmp_path / "game") for _ in range(2)]
    assert made[0]["members"][0]["delivers"] == ["models", "scans"] and made[1]["written"] == 0 and calls == ["glade"]
    credits = json.loads((tmp_path / "game/scans.json").read_text())["scans"]
    assert {c["part"]: sorted(c["files"]) for c in credits} == {"ground": ["color", "height", "normal", "orm"], "stone": [], "moss": ["color", "normal", "orm"]}
    assert all(c["authors"] and c["licence"] == "CC0-1.0" and c["page"].startswith("https://") for c in credits)
    tones = {c["part"]: (c["meant"], c["average"]) for c in credits if "meant" in c}
    assert set(tones) == {"ground", "stone", "moss"} and tones["moss"][0] == [0.0685, 0.0723, 0.0578] and all(0 < share < 1 for _, average in tones.values() for share in average)
    # A height map fills only a part of its range, and which one stands beside it.
    with Image.open(tmp_path / "game/ground_height.png") as opened:
        values = np.asarray(opened, float) / (255 if opened.mode == "L" else 65535)
    heights = {c["part"]: c["heights"] for c in credits if "heights" in c}
    assert set(heights) == {"ground"} and heights["ground"] == pytest.approx([values.min(), values.mean(), values.max()], abs=0.02)
    names = {path.name for path in (tmp_path / "game").iterdir()}
    assert {"stone.glb", "model.json", "scans.json", "ground_color.jpg", "moss_orm.jpg"} <= names
    index = json.loads((tmp_path / "work/pack.json").read_text())["members"][0]
    assert index["licences"] == ["CC0-1.0"] and len(index["scans"]) == 3


def test_scans_without_a_kit_are_a_library_of_their_own(shelf, tmp_path):  # noqa: F811
    lines = 'asset 1 ground "Ground"\npart mud static - - dirt #777777\nscan mud surface "polyhaven:mud"\n'
    assert packing.kinds(parse(lines)) == ["scans"]
    with pytest.raises(ValueError, match="stone: a scanned object leaves the forge as a model"):
        packing.check(parse(lines + 'part stone static mud scenery rock #777777\nscan stone object "polyhaven:stones" piece 1\n'))
    # A set that is only rendered uses its scans up.
    assert packing.kinds(parse(LINES + PLACES + "camera 30 40\n")) == ["still"]


def test_a_still_needs_no_finish_line(tmp_path, blender):  # noqa: F811
    (tmp_path / "arrow.forge").write_text('asset 1 arrow "An arrow"\nkit emblem\npart emblem static - - arrow #F08A2C\ncamera 0 100 1.2 1.2 outline 1\n', encoding="utf-8")
    packing.build(tmp_path / "arrow.forge", tmp_path / "work", tmp_path / "game", blender=Path("blender"))
    with Image.open(tmp_path / "game/still.png") as image:
        assert list(image.size) == json.loads((tmp_path / "game/still.json").read_text())["size"]


@pytest.fixture
def real_blender():
    found = os.environ.get("TEXT2MODEL_TEST_BLENDER")
    if not found or not shutil.which(found):
        pytest.skip("set TEXT2MODEL_TEST_BLENDER to run real Blender tests")
    return Path(found)


def test_blender_bakes_a_light_mesh_that_looks_like_the_heavy_one(real_blender, tmp_path):
    """A ring on a ball with four colours: it has a hole, a fold and a relief finer than the triangles that are left."""
    art = tmp_path / "art/thing"
    art.mkdir(parents=True)
    ball, ring = trimesh.creation.icosphere(5, 0.5), trimesh.creation.torus(0.55, 0.12, 128, 48)
    for solid in (ball, ring):
        solid.vertices += 0.006 * np.sin(60 * solid.vertices[:, [1, 2, 0]]) * solid.vertex_normals
    trimesh.util.concatenate([ball, ring]).export(art / "mesh.glb")
    paint = np.zeros((256, 256, 4), np.uint8)
    paint[..., 3], paint[:128, :, 0], paint[128:, :, 1], paint[:, 128:, 2] = 255, 220, 200, 230
    for name in ("front", "back"):
        Image.fromarray(paint).save(art / f"{name}.png")
    program = parse('asset 1 thing "A thing"\nkit diorama\npart ground static - - meadow #48504C\npart thing static ground scenery rock #777777\nsculpt thing 1 "A thing"\nmodel 3000 levels 2 texture 512\n')
    data, report = diorama.preview(program, tmp_path / "art")
    made = models.models(program, data, report, tmp_path / "out", blender=real_blender)
    levels = made["models"][0]["levels"]
    assert made["left_out"] == ["ground"] and [level["texture"] for level in levels] == [512, 256] and 2500 < levels[0]["triangles"] <= 3000 and 800 < levels[1]["triangles"] <= 1050
    assert min(level["outline"] for level in levels) > 0.99 and max(level["paint"] for level in levels) < 0.08
    doc, blob = _unpack_glb((tmp_path / "out/thing.glb").read_bytes())
    primitive = doc["meshes"][0]["primitives"][0]
    spots = _array(doc, blob, primitive["attributes"]["TEXCOORD_0"], 2)[_array(doc, blob, primitive["indices"], 1).reshape(-1, 3)]
    points = _array(doc, blob, primitive["attributes"]["POSITION"], 3)[_array(doc, blob, primitive["indices"], 1).reshape(-1, 3)]
    one, two = spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]
    flat, solid = np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]) / 2, np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) / 2
    # Each piece has its own place, all at about one scale, and together they use the picture well.
    from text2model_forge.asset_language.appearance_audit import _first_hit

    corners = spots.reshape(-1, 2) * 512
    ids = [_first_hit(corners, np.zeros(len(corners)), np.arange(len(corners)).reshape(-1, 3), (512, 512), unique_only=alone)[1] >= 0 for alone in (False, True)]
    assert ids[1].sum() > 0.98 * ids[0].sum() and 0.35 < flat.sum() < 0.9
    detail = np.sqrt(flat / solid)
    order = np.argsort(detail)
    low, high = detail[order][np.searchsorted(np.cumsum(solid[order]) / solid.sum(), (0.05, 0.95))]
    assert high < 2 * low
    material = doc["materials"][primitive["material"]]
    view = doc["bufferViews"][doc["images"][doc["textures"][material["normalTexture"]["index"]]["source"]]["bufferView"]]
    relief = np.asarray(Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]])).convert("RGB"), float)
    assert relief[..., 2].mean() > 235 and relief[..., :2].std() > 4  # it looks outward and is not flat
    assert models.models(program, data, report, tmp_path / "out", blender=Path("nowhere"), reuse=True)["reused"]


def test_blender_keeps_the_triangles_of_cloth_whose_two_sides_lie_on_each_other(real_blender, tmp_path):
    """Every eighth triangle of a ball lies there twice, as it does where a scanned skirt is thinner than a cell of its grid."""
    ball = trimesh.creation.icosphere(6, 0.5)
    faces = np.concatenate([ball.faces, ball.faces[::8, ::-1]])
    folder = tmp_path / "thing"
    folder.mkdir()
    np.savez(folder / "mesh.npz", points=ball.vertices, faces=faces, uv=np.zeros((len(faces), 3, 2)), materials=np.zeros(len(faces), int))
    job = {"settings": {"crumb": 1e-4}, "name": "thing", "levels": [{"name": "level_0", "faces": 6000}, {"name": "level_1", "faces": 2000}]}
    (folder / "job.json").write_text(json.dumps(job))
    script = Path(models.resource_root()) / "blender" / models.SCRIPT
    subprocess.run([str(real_blender), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--", str(folder)], check=True, capture_output=True)
    made = [level["triangles"] for level in json.loads((folder / "made.json").read_text())["levels"]]
    assert 5700 < made[0] <= 6000 and 1900 < made[1] <= 2000


def test_a_closed_lump_does_not_shrink_the_picture_of_everything_else(real_blender, tmp_path):
    """Six of these triangles are closed around a lump that hangs on the others by one edge. Without a rim nothing can be laid flat:
    it grew twenty million times, the rest shrank to a dot beside it, and a cloak showed its lining."""
    from text2model_forge.settings import resolve_settings

    points = np.array([
        [-4912, -1402, -1102], [-2353, 3142, 564], [-1577, -179, -63], [481, -2328, -2180], [1534, -3916, -581], [-211, 1266, 615],
        [-659, 1112, 528], [805, -46, 784], [434, 2068, 407], [436, 1062, 549], [3152, 384, 9], [770, 680, 134],
        [2100, -1843, 335]]) / 1e5
    faces = np.array([
        [0, 3, 2], [5, 6, 1], [0, 2, 4], [8, 1, 6], [3, 10, 2], [6, 7, 2], [2, 7, 4], [9, 8, 6], [1, 8, 5], [11, 2, 10],
        [11, 6, 2], [9, 6, 11], [6, 5, 9], [5, 8, 9], [9, 11, 7], [9, 7, 6], [7, 12, 4], [7, 11, 10], [10, 12, 7]])
    folder = tmp_path / "thing"
    folder.mkdir()
    np.savez(folder / "mesh.npz", points=points, faces=faces, uv=np.zeros((len(faces), 3, 2)), materials=np.zeros(len(faces), int))
    Image.new("RGB", (8, 8), (200, 90, 40)).save(folder / "color.png")
    settings = {"crumb": 0.0, **{name: resolve_settings().get(f"models.{name}") for name in ("charts_smooth", "small_chart", "unwrap_steps", "margin_pixels", "samples")}}
    (folder / "job.json").write_text(json.dumps({"settings": settings, "name": "thing", "color": "color.png", "levels": [{"name": "level_0", "faces": len(faces), "texture": 64}]}))
    script = Path(models.resource_root()) / "blender" / models.SCRIPT
    subprocess.run([str(real_blender), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--", str(folder)], check=True, capture_output=True)
    made = json.loads((folder / "made.json").read_text())["levels"][0]
    assert made["pieces"] == 3 and made["seen_from_in_front"] == 0
