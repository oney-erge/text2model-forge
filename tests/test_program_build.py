"""A program says its kit and how its pictures leave the forge, and one command builds a pack of programs.

Drawing and Blender are replaced, since these rules do not depend on them."""

import json
import re
import subprocess
import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_program_sprites import BASE, FAKE, RENDER, VIEWS

from text2model_forge.asset_language import biped, finishing, packing, sculpting, spriting, timing
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.cli import main

THINGS = """asset 1 things "Things of a camp"
part sword static - - sword #E4EEF7
picture sword object 1 "A sword"
part flame static sword scenery ember #F08A2C
picture flame effect 1 "A flame" turn 90
part wall static sword ground plate #777777
picture wall surface 1 "A wall"
finish all 64 64 outline 2
finish flame 32 32 tint 0.75
"""
ARROW = 'asset 1 arrow "An arrow"\nkit emblem\npart emblem static - - arrow #F08A2C\ncamera 0 100 1.2 1.2 outline 1\nfinish still 60 60\n'
PAGE = 'asset 1 title "The title page"\npart emblem static - - ember #F08A2C\npicture emblem scene 1 "A castle at night"\nfinish emblem 90 160\n'


@pytest.fixture
def blender(monkeypatch):
    calls, run = [], subprocess.run

    def fake(command, **options):
        calls.append(command)
        return run([sys.executable, "-c", FAKE, command[-1]], **options)

    monkeypatch.setattr(spriting.subprocess, "run", fake)
    return calls


@pytest.fixture
def drawn(monkeypatch):
    """Drawings without a GPU: an object cut out on its square, an effect by its light, a painting that fills its picture."""

    def sculpt(program, out, **_):
        for part in (p for p in program.parts if p.picture):
            folder, use = out / part.id, part.picture.use
            folder.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGBA", (128, 128), (0, 0, 0, 0) if use in ("object", "effect") else (120, 110, 100, 255))
            if use == "object":
                ImageDraw.Draw(image).rectangle((54, 20, 73, 107), fill=(200, 210, 220, 255))
            if use == "effect":
                ImageDraw.Draw(image).ellipse((44, 44, 84, 84), fill=(255, 160, 40, 255))
            image.save(folder / ("geometry.png" if use == "object" else "front.png"))
        return {"parts": {p.id: {"drawing": {"model": "z-image-turbo"}} for p in program.parts if p.picture}}

    monkeypatch.setattr(sculpting, "sculpt", sculpt)


def _pack(folder, lines, **programs):
    for name, text in programs.items():
        (folder / f"{name}.forge").write_text(text, encoding="utf-8")
    (folder / "game.pack").write_text("pack 1 camp\n" + lines, encoding="utf-8")
    return folder / "game.pack"


def test_new_lines_survive_expansion_and_leave_old_revisions_alone(tmp_path):
    program = parse(THINGS + "kit diorama\n")
    assert parse(expanded_source(program)) == program and program.finish_of("sword").outline == 2 and program.finish_of("flame").tint == 0.75
    assert not {"kit", "finishes", "portrait"} & set(parse(THINGS.split("finish")[0]).model_dump())
    assert [p.id for p in packing.delivered(program)] == ["sword", "flame"] and packing.kinds(program) == ["pictures"]
    # A camera that a set shares makes no still of a program that names no kit.
    assert packing.kinds(parse(THINGS + "camera 30 64\n")) == ["pictures"] and packing.kinds(parse(THINGS + "kit diorama\ncamera 30 64\n")) == ["still", "pictures"]
    examples = packing.build(Path(__file__).resolve().parents[1] / "examples/asset-language/pack/skirmish.pack", tmp_path / "work", tmp_path / "game", dry_run=True)
    assert [m["delivers"] for m in examples["members"]] == [["sprites"], ["still"], ["effects", "pictures"]]
    # What a set shares is said once, and a program's own line wins.
    (tmp_path / "shared.forge").write_text("kit emblem\nfinish all 32 32\nfinish sword 16 16 outline 1\n", encoding="utf-8")
    (tmp_path / "own.forge").write_text(THINGS.replace("finish all 64 64 outline 2\n", 'include "shared.forge"\n') + "kit diorama\n", encoding="utf-8")
    own = read(tmp_path / "own.forge")
    assert own.kit == "diorama" and own.finish_of("flame").width == 32 and own.finish_of("sword").width == 16 and own.finish_of("wall").width == 32


@pytest.mark.parametrize(("line", "reason"), [
    ("finish hat 64 64", "a part with a picture line, still or all"),
    ("finish sword 64", "expected finish"),
    ("finish sword 64 64 glow 2", "unknown option glow"),
    ("finish sword 16 16", "finished once"),
    ("finish wall 64 64 outline 40", "outline"),
    ("kit wagon", "kit"),
    ("portrait 96", "the drawing of a sculpted body"),
    ("picture wall icon 1 \"A wall\" turn 20", "only an object or an effect can be turned"),
])
def test_wrong_lines_say_why(line, reason):
    with pytest.raises(ValueError, match=reason):
        parse(THINGS.replace("finish all 64 64 outline 2", "finish sword 8 8") + line + "\n")
    with pytest.raises(ValueError, match="without sheets"):
        parse(BASE + VIEWS + "finish still 64 64\n")


def test_edges_of_a_finished_picture():
    thing = Image.new("RGBA", (64, 64))
    ImageDraw.Draw(thing).rectangle((24, 16, 39, 47), fill=(200, 60, 40, 255))
    rim = np.asarray(finishing.outlined(thing, 3))
    assert tuple(rim[32, 22, :3]) == finishing.OUTLINE and rim[32, 22, 3] > 250 and rim[32, 17, 3] == 0 and tuple(rim[32, 30]) == (200, 60, 40, 255)
    # The shadow lies on the ground at the foot, and nowhere else.
    shade = np.asarray(finishing.shadowed(thing, 0.5))
    beside = np.where(np.asarray(thing)[:, :, 3] == 0, shade[:, :, 3], 0)
    assert 60 < beside[44:52].max() <= 128 and beside[:38].max() == 0 and beside[56:].max() == 0 and tuple(shade[32, 30]) == (200, 60, 40, 255)
    # A thing on the ground is moved down to the bottom edge, or a share above it, and keeps its shape and its place across.
    stood = finishing.finished(thing, parse(THINGS.replace("finish all 64 64 outline 2", "finish sword foot 0.25")).finish_of("sword"))
    assert stood.getchannel("A").getbbox() == (24, 16, 40, 48)
    low = finishing.finished(thing, parse(THINGS.replace("finish all 64 64 outline 2", "finish sword foot 0")).finish_of("sword"))
    assert low.getchannel("A").getbbox() == (24, 32, 40, 64)
    corners = np.asarray(finishing.rounded(Image.new("RGBA", (64, 64), (9, 9, 9, 255)), 0.25))[:, :, 3]
    assert corners[0, 0] == 0 and corners[0, 32] == corners[32, 0] == corners[32, 32] == 255
    # A picture with nothing see-through in it has no alpha channel to carry around.
    full = finishing.finished(Image.new("RGBA", (64, 64), (9, 9, 9, 255)), parse(THINGS).finish_of("sword"))
    assert full.mode == "RGB" and finishing.finished(thing, parse(THINGS).finish_of("sword")).mode == "RGBA"
    assert finishing.finished(thing, None) is thing
    flat = Image.open(__import__("io").BytesIO(finishing.encoded(thing, ".jpg", 90)))
    assert flat.format == "JPEG" and max(flat.getpixel((2, 2))) < 8


def test_an_effect_leans_and_leaves_its_color_to_the_game():
    page = Image.new("RGB", (200, 200), (4, 4, 4))
    ImageDraw.Draw(page).rectangle((95, 40, 104, 159), fill=(255, 160, 40))
    upright, _ = sculpting.by_its_light(page)
    lying, _ = sculpting.by_its_light(page, 90)
    assert upright.getchannel("A").getbbox() == (95, 40, 105, 160) and lying.getchannel("A").getbbox() == (40, 95, 160, 105)
    how = parse(THINGS).finish_of("flame")
    made = np.asarray(finishing.finished(lying, how, effect=True))
    # It fills its picture up to a clear rim, whatever margins it was drawn with.
    assert made.shape == (32, 32, 4) and made[:, :2, 3].max() == 0 and made[16, 3, 3] > 200 and made[16, 28, 3] > 200
    # Red is the shade, green the share of light, blue the heat, alpha the shape.
    assert tuple(made[16, 16, :2]) == (255, 191) and abs(int(made[16, 16, 2]) - 30) < 3 and made[16, 16, 3] > 240 and made[2, 16, 1] == 0


def test_a_portrait_shows_the_head_down_to_the_measured_chest(tmp_path):
    drawing = Image.new("RGBA", (200, 400))
    paint = ImageDraw.Draw(drawing)
    paint.rectangle((70, 40, 129, 359), fill=(60, 70, 90, 255))
    paint.rectangle((85, 40, 114, 99), fill=(210, 160, 130, 255))  # the head
    drawing.save(tmp_path / "front.png")
    face = np.asarray(finishing.portrait(tmp_path / "front.png", {"height": 1.8, "chest": 1.08}, 96))
    # 40 % of the figure: the head fills the upper half, and the body fades out below and at the sides.
    assert face.shape == (96, 96, 4) and tuple(face[20, 48]) == (210, 160, 130, 255) and tuple(face[70, 48, :3]) == (60, 70, 90)
    assert face[-1, :, 3].max() == 0 and face[:, 0, 3].max() == 0 and face[1, 48, 3] == 0
    taller = np.asarray(finishing.portrait(tmp_path / "front.png", {"height": 1.8, "chest": 0.9}, 96))
    assert (taller[:, :, :3] == (210, 160, 130)).all(axis=2).sum() < (face[:, :, :3] == (210, 160, 130)).all(axis=2).sum()
    # A muzzle that hangs in front of the chest is shown whole. One that is held above it changes nothing.
    beast = {"height": 1.8, "chest": 1.08, "head": [1.0, 0.6], "nose": [0.9, 0.8]}
    lowered = np.asarray(finishing.portrait(tmp_path / "front.png", beast, 96))
    reaching = np.asarray(finishing.portrait(tmp_path / "front.png", {"height": 1.8, "chest": 0.8}, 96))
    raised = np.asarray(finishing.portrait(tmp_path / "front.png", {**beast, "head": [1.6, 0.6], "nose": [1.5, 0.8]}, 96))
    assert (lowered == reaching).all() and (raised == face).all()
    program = parse(BASE.replace("phase idle", 'sculpt body 1.8 "A squire"\nphase idle', 1) + VIEWS + "portrait 96\n")
    assert parse(expanded_source(program)).portrait == 96 and sculpting.facing(program, program.parts[0]) == "front"
    with pytest.raises(ValueError, match="pass the folder of program sculpt"):
        spriting.sprites(program, b"", {}, tmp_path / "sprites")


def test_a_program_names_its_kit(tmp_path, blender):
    program = parse(BASE + "kit armour\n" + VIEWS)
    assert packing.compiled(program)[1]["revision"] == program.revision
    with pytest.raises(ValueError, match="add a line kit armour, kit diorama or kit emblem"):
        packing.compiled(parse(BASE + VIEWS))
    (tmp_path / "squire.forge").write_text(BASE + "kit armour\n" + VIEWS, encoding="utf-8")
    assert main(["program", "sprites", str(tmp_path / "squire.forge"), "--blender", "blender", "--out", str(tmp_path / "made")]) == 0
    assert main(["program", "preview", str(tmp_path / "squire.forge"), "--out", str(tmp_path / "squire.glb")]) == 0
    assert (tmp_path / "squire.glb").read_bytes() == (tmp_path / "made" / "model.glb").read_bytes()


def test_a_strict_reader_can_load_every_manifest(tmp_path, blender):
    """A list inside a list, a map with any names as keys and an empty value each stop the JSON reader of one engine or another."""
    program = parse(BASE + VIEWS + "mask red weapon\n")
    spriting.sprites(program, *biped.preview(program), tmp_path, blender="blender")
    made = json.loads((tmp_path / "sprites.json").read_text(encoding="utf-8"))

    def plain(value):
        if isinstance(value, dict):
            return all(plain(v) for v in value.values())
        if isinstance(value, list):
            return all(not isinstance(v, list) and plain(v) for v in value)
        return value is not None

    assert made["schema_version"] == 4 and plain(made)
    assert all(set(cell) == set(spriting.CELL) for sheet in made["sheets"] for cell in sheet["cells"])
    assert "contact" not in made["sheets"][0] and {s["contact"] for s in made["sheets"] if s["sheet"] == "attack"} == {4}


def test_sheets_that_would_come_out_the_same_are_not_rendered_again(tmp_path, blender):
    program = parse(BASE + VIEWS)
    model = biped.preview(program)
    first = spriting.sprites(program, *model, tmp_path, blender="blender", reuse=True)
    again = spriting.sprites(program, *model, tmp_path, blender="blender", reuse=True)
    assert len(blender) == 1 and again["reused"] and "reused" not in first and again["sheets"] == first["sheets"]
    faster = parse(BASE + VIEWS.replace("sheet idle idle 4 6", "sheet idle idle 4 8"))
    spriting.sprites(faster, *biped.preview(faster), tmp_path, blender="blender", reuse=True)
    assert len(blender) == 2
    # A sheet that somebody removed, and a quick look at one action, are no finished set.
    next(tmp_path.glob("sheets/*.png")).unlink()
    spriting.sprites(faster, *biped.preview(faster), tmp_path, blender="blender", reuse=True)
    spriting.sprites(faster, *biped.preview(faster), tmp_path, blender="blender", only=["idle"])
    spriting.sprites(faster, *biped.preview(faster), tmp_path, blender="blender", reuse=True)
    assert len(blender) == 5
    spriting.sprites(faster, *biped.preview(faster), tmp_path, blender="blender")
    assert len(blender) == 6


def test_the_last_digits_of_another_processor_are_no_change():
    model, _ = biped.preview(parse(BASE + VIEWS))
    doc, binary = timing._unpack_glb(model)
    corners = next(a for a in doc["accessors"] if a["componentType"] == 5126 and a["type"] == "VEC3")
    at, size = doc["bufferViews"][corners["bufferView"]].get("byteOffset", 0), 12 * corners["count"]

    def moved(by):
        places = np.frombuffer(binary[at:at + size], "<f4") + np.float64(by)
        return timing._pack_glb(doc, binary[:at] + places.astype("<f4").tobytes() + binary[at + size:])

    made = spriting._made_from({"at": 0.1}, model, RENDER)
    assert moved(2e-10) != model and spriting._made_from({"at": 0.1 + 1e-12}, moved(2e-10), RENDER) == made
    assert spriting._made_from({"at": 0.1}, moved(1e-4), RENDER) != made and spriting._made_from({"at": 0.2}, model, RENDER) != made


def test_a_pack_delivers_finished_pictures_and_only_what_changed(tmp_path, drawn):
    pack = _pack(tmp_path, 'deliver "things.forge" to "Art/Things"\n', things=THINGS)
    work, game = tmp_path / "work", tmp_path / "game"
    first = packing.build(pack, work, game, blender="blender")
    # The wall is a material of something else.
    assert first["written"] == 2 and sorted(p.name for p in (game / "Art/Things").iterdir()) == ["flame.png", "sword.png"]
    sword = np.asarray(Image.open(game / "Art/Things/sword.png"))
    assert sword.shape == (64, 64, 4) and tuple(sword[32, 25, :3]) == finishing.OUTLINE and sword[32, 25, 3] > 150 and tuple(sword[32, 31]) == (200, 210, 220, 255)
    assert tuple(np.asarray(Image.open(game / "Art/Things/flame.png"))[16, 16, :2]) == (255, 191)
    assert packing.build(pack, work, game, blender="blender")["written"] == 0
    # A picture that is no longer asked for leaves the game, with the note an engine kept beside it.
    (game / "Art/Things/flame.png.meta").write_text("guid", encoding="utf-8")
    (game / "Art/Things/own.png").write_text("not ours", encoding="utf-8")
    _pack(tmp_path, 'deliver "things.forge" to "Art/Things"\n', things=THINGS.replace("finish all 64 64 outline 2\nfinish flame 32 32 tint 0.75", "finish sword 64 64"))
    assert packing.build(pack, work, game, blender="blender")["written"] == 1
    assert sorted(p.name for p in (game / "Art/Things").iterdir()) == ["own.png", "sword.png"]
    index = json.loads((work / "pack.json").read_text(encoding="utf-8"))
    member = index["members"][0]
    assert index["status"] == "needs_review" and member["files"] == ["Art/Things/sword.png"] and member["delivers"] == ["pictures"]
    assert member["models"] == ["z-image-turbo"] and member["licences"] and member["revision"] == read(tmp_path / "things.forge").revision


def test_a_pack_names_single_pictures_and_sends_facts_elsewhere(tmp_path, drawn, blender):
    lines = 'deliver "arrow.forge" to "Art/arrow.png" facts "Data/arrow.json"\ndeliver "t*.forge" to "Art/Pages/*.jpg"\n'
    pack = _pack(tmp_path, lines, arrow=ARROW, title=PAGE, things=THINGS)
    made = packing.build(pack, tmp_path / "work", tmp_path / "game", only=["arrow", "title"], blender="blender")
    assert [m["delivers"] for m in made["members"]] == [["still"], ["pictures"]] and made["files"] == 3
    assert packing.build(pack, tmp_path / "work", tmp_path / "game", only=["arrow", "title"], blender="blender")["written"] == 0 and len(blender) == 1
    with Image.open(tmp_path / "game/Art/arrow.png") as arrow, Image.open(tmp_path / "game/Art/Pages/title.jpg") as page:
        assert arrow.size == (60, 60) and arrow.mode == "RGBA" and (page.format, page.size) == ("JPEG", (90, 160))
    facts = json.loads((tmp_path / "game/Data/arrow.json").read_text(encoding="utf-8"))
    # Half the size it was rendered at, so half the pixels for a metre and the ground point in the middle.
    assert facts["size"] == [60, 60] and facts["pixels_per_metre"] == 50 and facts["origin"] == [30, 30] and facts["placed"] == []
    plan = packing.build(pack, tmp_path / "work", tmp_path / "other", dry_run=True, blender="blender")
    assert [(m["name"], m["to"]) for m in plan["members"]] == [("arrow", "Art/arrow.png"), ("things", "Art/Pages/things.jpg"), ("title", "Art/Pages/title.jpg")]
    assert not (tmp_path / "other").exists()
    # A picture under its own name takes its facts along only when the pack says where to.
    _pack(tmp_path, 'deliver "arrow.forge" to "Art/arrow.png"\n')
    assert packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")["files"] == 1 and not (tmp_path / "game/Data/arrow.json").exists()
    # One program is a pack of itself.
    alone = packing.build(tmp_path / "arrow.forge", tmp_path / "alone", tmp_path / "plain", blender="blender")
    assert alone["pack"] == "arrow" and sorted(p.name for p in (tmp_path / "plain").iterdir()) == ["still.json", "still.png"]
    assert main(["program", "build", str(tmp_path / "arrow.forge"), "--work", str(tmp_path / "alone"), "--blender", "blender", "--out", str(tmp_path / "plain")]) == 0


def test_a_pack_delivers_a_figure_whole(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS + "mask red weapon\n")
    made = packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")
    manifest = json.loads((tmp_path / "game/Units/squire/sprites.json").read_text(encoding="utf-8"))
    assert made["files"] == 65 and all((tmp_path / "game/Units/squire" / s[name]).is_file() for s in manifest["sheets"] for name in ("file", "mask"))
    assert not list((tmp_path / "game").rglob("model.glb")) and packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")["written"] == 0 and len(blender) == 1
    assert "compare" not in made
    # The figures of a pack are one set, so a build says which of them does not belong.
    _pack(tmp_path, 'deliver "s*.forge" to "Units/*"\n', sergeant=BASE + "kit armour\n" + VIEWS, soldier=(BASE + "kit armour\n" + VIEWS).replace("#2255AA", "#F2E8D0"))
    three = packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")
    assert [m["name"] for m in three["members"]] == ["sergeant", "soldier", "squire"] and len(blender) == 3
    assert three["outside"] == json.loads((tmp_path / "work/compare/compare.json").read_text(encoding="utf-8"))["outside"] and (tmp_path / "work/compare/compare.png").is_file()


def test_a_figure_a_stopped_build_left_unfinished_does_not_stop_the_next(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "*.forge" to "Units/*"\n', **{name: BASE + "kit armour\n" + VIEWS for name in ("one", "two", "three", "four")})

    def built(*only):
        return packing.build(pack, tmp_path / "work", tmp_path / "game", only=list(only), blender="blender")

    assert "unfinished" not in built()
    manifest = tmp_path / "work/sprites/two/sprites.json"
    manifest.unlink()

    other = built("one")
    assert other["unfinished"] == ["two"] and "compare" in other

    assert "unfinished" not in built("two") and manifest.is_file()


def test_the_line_endings_of_a_checkout_are_no_change(tmp_path):
    for name, text in {"unix": b"one = 1\ntwo = 2\n", "windows": b"one = 1\r\ntwo = 2\r\n", "other": b"one = 1\ntwo = 3\n"}.items():
        (tmp_path / name / "code").mkdir(parents=True)
        (tmp_path / name / "code" / "render.py").write_bytes(text)
    unix, windows, other = (tmp_path / name for name in ("unix", "windows", "other"))
    # Git gives the same file other line endings on another machine. Neither a sheet nor a model is made again for that.
    model, _ = biped.preview(parse(BASE))
    sheets = [spriting._made_from({"view": 1}, model, folder / "code" / "render.py") for folder in (unix, windows, other)]
    assert sheets[0] == sheets[1] != sheets[2]
    assert packing._folders([unix]) == packing._folders([windows]) != packing._folders([other])


def test_what_is_made_of_the_same_things_is_not_modelled_again(tmp_path, blender, monkeypatch):
    squire = BASE + "kit armour\n" + VIEWS
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\ndeliver "arrow.forge" to "Art/arrow.png"\n', squire=squire, arrow=ARROW)
    work, game = tmp_path / "work", tmp_path / "game"
    packing.build(pack, work, game, blender="blender")
    modelled, compiled = [], packing.compiled

    def counted(program, *rest, **more):
        modelled.append(program.asset)
        return compiled(program, *rest, **more)

    monkeypatch.setattr(packing, "compiled", counted)
    again = packing.build(pack, work, game, blender="blender")
    assert modelled == [] and again["written"] == 0 and len(blender) == 2
    # Other words are another figure. The arrow stays as it is.
    _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\ndeliver "arrow.forge" to "Art/arrow.png"\n', squire=squire.replace("sheet idle idle 4 6", "sheet idle idle 4 8"))
    packing.build(pack, work, game, blender="blender")
    assert modelled == ["squire"] and len(blender) == 3
    # Sheets that somebody took away or rendered for a quick look are not the ones the build left.
    next((work / "sprites/squire/sheets").glob("*.png")).unlink()
    packing.build(pack, work, game, blender="blender")
    program = read(tmp_path / "squire.forge")
    spriting.sprites(program, *biped.preview(program), work / "sprites/squire", blender="blender", only=["idle"])
    packing.build(pack, work, game, blender="blender")
    assert modelled == ["squire"] * 3 and len(blender) == 6
    # A drawing is part of what a program is made of, and so is the forge.
    art = tmp_path / "art"
    (art / "body").mkdir(parents=True)
    (art / "body/front.png").write_bytes(b"one")
    first = packing.made_of(program, art)
    assert first == packing.made_of(program, art) != packing.made_of(program, None)
    (art / "body/front.png").write_bytes(b"two")
    monkeypatch.setattr(packing, "_forge", lambda: "another forge")
    assert len({first, packing.made_of(program, art), packing.made_of(program, None)}) == 3
    packing.build(pack, work, game, blender="blender")
    # Which of the two is compiled first does not matter: one is prepared while the other is made.
    assert sorted(modelled) == ["arrow"] + ["squire"] * 4 and len(blender) == 6


@pytest.mark.parametrize(("lines", "reason"), [
    ('deliver "things.forge" to "../Things"\n', "is not inside"),
    ('deliver "things.forge" to "Art"\ndeliver "more/things.forge" to "More"\n', "are called things"),
    ('deliver "things.forge" to "Art"\ndeliver "title.forge" to "Art"\n', "would be delivered to Art"),
    ('deliver "things.forge" to "Art/sword.png"\n', "names one picture, but it delivers flame.png, sword.png"),
    ('deliver "title.forge" to "Art" portrait "Faces/title.png"\n', "makes no portrait.png"),
    ('deliver "plain.forge" to "Art"\n', "nothing to deliver"),
    ('deliver "things.forge" into "Art"\n', "line 2: expected deliver"),
    ('deliver "none*.forge" to "Art"\n', "no program matches"),
    ('reader godot to "Editor"\n', "expected reader ENGINE to .PLACE., once for an engine, with one of: unity"),
    ('reader unity to "Editor"\nreader unity to "Other"\n', "line 3: expected reader"),
    ('reader unity to "../Editor"\n', "reader unity: ../Editor is not inside"),
    ('reader unity to "Art"\ndeliver "things.forge" to "Art"\n', "would be delivered to Art"),
])
def test_a_wrong_pack_says_why(tmp_path, drawn, lines, reason):
    (tmp_path / "more").mkdir()
    (tmp_path / "more/things.forge").write_text(THINGS, encoding="utf-8")
    pack = _pack(tmp_path, lines, things=THINGS, title=PAGE, plain=THINGS.split("finish")[0])
    with pytest.raises(ValueError, match=reason):
        packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")


def test_every_program_is_asked_before_the_first_is_drawn(tmp_path, drawn, capsys):
    armed = BASE.replace("phase idle", 'sculpt body 1.8 "A squire"\nsculpt weapon 1.2 "A sword"\nphase idle', 1) + "kit armour\n" + VIEWS
    pack = _pack(tmp_path, 'deliver "*.forge" to "Art/*"\n', axe=THINGS, bare=THINGS.split("finish")[0],
                 spearman=armed.replace("hand_right sword", "hand_right spear"), plain=armed.replace('sculpt weapon 1.2 "A sword"\n', ""))
    where = ["--work", str(tmp_path / "work"), "--out", str(tmp_path / "game")]
    for more in ([], ["--dry-run"]):
        assert main(["program", "build", str(pack), *where, *more]) == 2
        said = capsys.readouterr().err
        for reason in ("bare: it has nothing to deliver", "spearman: unsupported shape spear for weapon; use axe, club, dagger", "plain: kit shapes do not match a sculpted body; add a sculpt line for weapon"):
            assert reason in said
    # Not even the program without a fault was drawn, and a figure that cannot be built is not drawn on its own either.
    assert not (tmp_path / "work").exists() and not (tmp_path / "game").exists()
    assert main(["program", "sculpt", str(tmp_path / "spearman.forge"), "--out", str(tmp_path / "art")]) == 2 and not (tmp_path / "art").exists()


def test_a_pack_brings_the_reader_that_knows_its_files(tmp_path, monkeypatch):
    """A reader copied by hand goes out of date. Every name it reads has to be one the forge writes."""
    run = subprocess.run
    shooter = FAKE.replace('"launch_m": {}', '"launch_m": {"attack": {t: [0.2, 1.0] for t in whole["turns"]}}')
    assert shooter != FAKE
    monkeypatch.setattr(spriting.subprocess, "run", lambda command, **options: run([sys.executable, "-c", shooter, command[-1]], **options))
    pack = _pack(tmp_path, 'reader unity to "Editor/Forge"\ndeliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    work, game = tmp_path / "work", tmp_path / "game"
    made = packing.build(pack, work, game, blender="blender")
    reader = game / "Editor/Forge/ForgeSprites.cs"
    assert made["readers"] == [{"engine": "unity", "to": "Editor/Forge", "written": 1}]
    assert reader.read_bytes() == (packing.engines()["unity"] / "ForgeSprites.cs").read_bytes()
    again = packing.build(pack, work, game, blender="blender")
    assert (again["readers"][0]["written"], again["written"]) == (0, 0)

    source = reader.read_text(encoding="utf-8")

    def reads(name):
        body = source.split(f"public sealed class {name}\n", 1)[1].split("public sealed class ", 1)[0]
        return set(re.findall(r"^\s+public [\w\[\]]+ (\w+)(?: = [^;]+)?;", body, re.M))

    # Everything a manifest can say: a sculpted body with its portrait, a sheet with a camera of its own, a mask, a bow.
    lines = VIEWS + "sheet page idle 3 6 loop\nview page 8 200 directions 1\nmask red weapon\n"
    program = parse(BASE.replace("phase idle", 'sculpt body 1.8 "A squire"\nphase idle', 1) + lines + "portrait 64\n")
    model, report = biped.preview(parse(BASE + lines))
    Image.new("RGBA", (64, 128), (60, 70, 90, 255)).save(tmp_path / "front.png")
    (tmp_path / "art/body").mkdir(parents=True)
    (tmp_path / "front.png").replace(tmp_path / "art/body/front.png")
    joints = {"height": 1.8, "chest": 1.08, "neck": [1.5, 0.0], "shoulder": [0.2, 1.4]}
    spriting.sprites(program, model, {**report, "joints": joints}, tmp_path / "whole", blender="blender", art=tmp_path / "art")
    whole = json.loads((tmp_path / "whole/sprites.json").read_text(encoding="utf-8"))
    glance = spriting.sprites(program, model, {**report, "joints": joints}, tmp_path / "glance", blender="blender", art=tmp_path / "art", only=["idle"])
    assert reads("Cell") == set(spriting.CELL)
    assert reads("Sheet") and reads("Sheet") <= {key for sheet in whole["sheets"] for key in sheet}
    assert reads("Figure") and reads("Figure") <= set(whole) | set(glance)
    assert int(re.search(r"const int Schema = (\d+);", source).group(1)) == whole["schema_version"]
    # A pack that no longer asks for the reader takes it out of the game, with the note the engine kept beside it.
    (game / "Editor/Forge/ForgeSprites.cs.meta").write_text("guid", encoding="utf-8")
    _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n')
    assert packing.build(pack, work, game, blender="blender")["readers"] == [] and not list((game / "Editor/Forge").iterdir())


def test_a_work_folder_belongs_to_one_pack(tmp_path, drawn):
    pack = _pack(tmp_path, 'deliver "things.forge" to "Art"\n', things=THINGS)
    packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")
    with pytest.raises(ValueError, match="has no program nobody"):
        packing.build(pack, tmp_path / "work", tmp_path / "game", only=["nobody"], blender="blender")
    with pytest.raises(ValueError, match="use another work folder"):
        packing.build(pack, tmp_path / "work", tmp_path / "elsewhere", blender="blender")


def test_a_work_folder_moves_with_its_game(tmp_path, drawn):
    """Made on one computer and carried to another, where the folders lie under another path."""
    here, there = tmp_path / "laptop", tmp_path / "desktop/for fun"
    here.mkdir()
    pack = _pack(here, 'deliver "things.forge" to "Art"\n', things=THINGS)
    first = packing.build(pack, here / "work", here / "game", blender="blender")
    assert json.loads((here / "work/pack.json").read_text(encoding="utf-8"))["out"] == "../game"
    there.parent.mkdir(parents=True)
    here.rename(there)
    again = packing.build(there / pack.name, there / "work", there / "game", blender="blender")
    assert again["files"] == first["files"] and again["written"] == 0
    # What an older forge wrote down as a whole path is still read.
    index = there / "work/pack.json"
    index.write_text(json.dumps(json.loads(index.read_text(encoding="utf-8")) | {"out": str((there / "game").resolve())}), encoding="utf-8")
    assert packing.build(there / pack.name, there / "work", there / "game", blender="blender")["written"] == 0
    with pytest.raises(ValueError, match="use another work folder"):
        packing.build(there / pack.name, there / "work", there / "elsewhere", blender="blender")


def test_a_kept_effect_leans_when_its_turn_changes(tmp_path, monkeypatch):
    """An effect has no cut-out, so a new turn was taken for nothing new and the old picture stayed."""
    calls = []

    class Comfy:
        def __init__(self, *_, **__):
            pass

        def generate(self, *, workflow, destination, timeout_seconds):
            calls.append(workflow)
            destination.mkdir(parents=True, exist_ok=True)
            page = Image.new("RGB", (200, 200), (4, 4, 4))
            ImageDraw.Draw(page).rectangle((95, 40, 104, 159), fill=(255, 160, 40))
            page.save(destination / "drawing.png")
            return [destination / "drawing.png"]

    monkeypatch.setattr(sculpting, "StudioComfyClient", Comfy)
    upright = 'asset 1 fire "Fire"\npart flame static - - ember #F08A2C\npicture flame effect 1 "A flame"'

    def shape():
        with Image.open(tmp_path / "flame" / "front.png") as picture:
            return picture.getchannel("A").getbbox()

    sculpting.sculpt(parse(upright + "\n"), tmp_path)
    assert shape() == (95, 40, 105, 160)
    assert sculpting.sculpt(parse(upright + " turn 90\n"), tmp_path)["parts"]["flame"]["drawing"]["cut_again"] and shape() == (40, 95, 160, 105)
    assert "cut_again" not in sculpting.sculpt(parse(upright + " turn 90\n"), tmp_path)["parts"]["flame"]["drawing"] and len(calls) == 1


@pytest.mark.parametrize("stage", ["drawings", "models", "files"])
def test_failed_batch_keeps_previous_delivery_and_names_only_failed_members(tmp_path, monkeypatch, stage):
    pack = _pack(tmp_path, 'deliver "one.forge" to "A"\ndeliver "two.forge" to "B"\n', one=THINGS, two=THINGS)
    monkeypatch.setattr(sculpting, "sculpt_together", lambda *a, **kw: {"two": "timeout"})
    monkeypatch.setattr(packing, "make", lambda *a, **kw: pytest.fail("unexpected implicit retry"))
    work, out = tmp_path / "work", tmp_path / "out"
    result = packing.build(pack, work, out, stop_after=stage)
    assert result["status"] == "blocked" and result["failed"] == {"two": "timeout"}
    assert result["retry_only"] == ["two"]
    assert not out.exists() and not (work / "pack.json").exists()


def test_check_work_before_starting_a_drawing(tmp_path, monkeypatch, drawn):
    pack = _pack(tmp_path, 'deliver "things.forge" to "Art"\n', things=THINGS)
    packing.build(pack, tmp_path / "work", tmp_path / "game", blender="blender")
    monkeypatch.setattr(sculpting, "sculpt_together", lambda *a, **kw: pytest.fail("started a drawing"))
    with pytest.raises(ValueError, match="use another work folder"):
        packing.build(pack, tmp_path / "work", tmp_path / "elsewhere", stop_after="drawings")


def test_kept_drawings_are_taken_as_they_are_and_a_missing_one_is_named_first(tmp_path, monkeypatch, drawn):
    pack = _pack(tmp_path, 'deliver "title.forge" to "Art/title.jpg"\ndeliver "cover.forge" to "Art/cover.jpg"\n', title=PAGE, cover=PAGE.replace("asset 1 title", "asset 1 cover"))
    work, game = tmp_path / "work", tmp_path / "game"
    packing.build(pack, work, game, only=["title"])
    receipt = work / "art/title/emblem/drawing.json"
    # Its record names another workflow than its words give today, as after its base was painted anew on another computer.
    receipt.write_text(json.dumps({"model": "z-image-turbo", "workflow_sha256": "of another day"}), encoding="utf-8")
    picture = (work / "art/title/emblem/front.png").read_bytes()
    for maker in ("sculpt", "sculpt_together", "draw"):
        monkeypatch.setattr(sculpting, maker, lambda *a, **kw: pytest.fail("made something on the graphics card"))
    (game / "Art/title.jpg").unlink()
    assert packing.build(pack, work, game, only=["title"], kept=True)["written"] == 1
    assert (work / "art/title/emblem/front.png").read_bytes() == picture
    with pytest.raises(ValueError, match="cover: nothing is kept for emblem: no drawing"):
        packing.build(pack, work, game, kept=True)
    with pytest.raises(ValueError, match="makes no drawings"):
        packing.build(pack, work, game, kept=True, stop_after="models")


def test_a_kept_model_has_to_be_the_one_its_record_names(tmp_path):
    program = parse('asset 1 squire "A squire"\npart body skin - - armour #888888\nsculpt body 1.8 "A squire" seed 3\n')
    folder = tmp_path / "body"
    folder.mkdir()
    (folder / "front.png").write_bytes(b"a drawing")
    (folder / "drawing.json").write_text('{"model": "z-image-turbo"}', encoding="utf-8")
    (folder / "mesh.glb").write_bytes(b"a model")
    (folder / "geometry.json").write_text(json.dumps({"worker": "one", "mesh_sha256": "of another model"}), encoding="utf-8")
    with pytest.raises(ValueError, match="body: no model"):
        sculpting.as_kept(program, tmp_path)
    (folder / "geometry.json").write_text(json.dumps({"worker": "one", "mesh_sha256": sculpting.sha256_file(folder / "mesh.glb")}), encoding="utf-8")
    with pytest.raises(ValueError, match="body: no sides"):
        sculpting.as_kept(program, tmp_path)
    for side in ("left", "right"):
        (folder / f"{side}.png").write_bytes(b"a side")
    assert sculpting.as_kept(program, tmp_path)["parts"]["body"]["geometry"]["worker"] == "one"


def test_the_next_model_is_compiled_while_a_program_renders_and_comes_out_the_same(tmp_path, monkeypatch, blender):
    squire = BASE + "kit armour\n" + VIEWS
    lines = "".join(f'deliver "{name}.forge" to "Units/*"\n' for name in ("squire", "warden"))
    pack = _pack(tmp_path, lines, squire=squire, warden=squire.replace("asset 1 squire", "asset 1 warden"))
    alone = [packing.build(pack, tmp_path / "alone", tmp_path / "a", only=[name], blender="blender")["members"][0] for name in ("squire", "warden")]
    begun, modelled, compiled, run = Event(), [], packing.compiled, spriting.subprocess.run

    def counted(program, *rest, **more):
        modelled.append(program.asset)
        if program.asset == "warden":
            begun.set()
        return compiled(program, *rest, **more)

    def render(command, **options):
        assert begun.wait(60), "the second model waited until the first program was rendered"
        return run(command, **options)

    monkeypatch.setattr(packing, "compiled", counted)
    monkeypatch.setattr(spriting.subprocess, "run", render)
    both = packing.build(pack, tmp_path / "both", tmp_path / "b", blender="blender")
    assert sorted(modelled) == ["squire", "warden"] and [m["files"] for m in both["members"]] == [m["files"] for m in alone]
    for name in ("squire", "warden"):
        assert (tmp_path / "both/sprites" / name / "model.glb").read_bytes() == (tmp_path / "alone/sprites" / name / "model.glb").read_bytes()
    # Nothing is prepared that nobody needs.
    modelled.clear()
    assert packing.build(pack, tmp_path / "both", tmp_path / "b", blender="blender")["written"] == 0 and modelled == []


def test_audit_compares_images_and_source_without_writing(tmp_path, blender):
    from text2model_forge.asset_language.sprite_audit import audit

    text = BASE + "kit armour\n" + VIEWS + "mask red weapon\n"
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=text)
    work, out = tmp_path / "work", tmp_path / "game"
    assert audit(pack, work, out)["status"] == "mismatch" and not work.exists()
    packing.build(pack, work, out, blender="blender")
    assert audit(pack, work, out)["status"] == "matched"
    mask = next((out / "Units/squire/masks").glob("*.png"))
    mask.write_bytes(b"old")
    report = audit(pack, work, out)
    assert report["status"] == "mismatch" and mask.name in str(report["members"][0]["differences"])
    assert mask.read_bytes() == b"old"
    with pytest.raises(ValueError, match="no sprite"):
        audit(pack, work, out, only=["absent"])


def test_audit_refuses_paths_outside_the_pack(tmp_path):
    from text2model_forge.asset_language.sprite_audit import audit

    pack = _pack(tmp_path, 'deliver "squire.forge" to "../bad"\n', squire=BASE + VIEWS)
    with pytest.raises(ValueError, match="outside"):
        audit(pack, tmp_path / "work", tmp_path / "game")


def test_delivery_safety(tmp_path, monkeypatch):
    root = tmp_path / "out"
    root.mkdir()
    for name in ("old.png", "old.png.meta", "old.png.notes", "next.png"):
        (root / name).write_bytes(b"mine")
    with pytest.raises(ValueError):
        packing._deliver(root, {"next.png": b"new"}, ["../outside"])
    assert (root / "next.png").read_bytes() == b"mine"
    with monkeypatch.context() as m:
        def refuse(*args):
            raise OSError("in use")

        m.setattr(Path, "replace", refuse)
        with pytest.raises(OSError, match="in use"):
            packing._deliver(root, {"next.png": b"new"}, ["old.png"])
        assert (root / "next.png").read_bytes() == b"mine"
        assert len(list(root.iterdir())) == 4
    packing._deliver(root, {"next.png": b"new"}, ["old.png"])
    assert sorted(p.name for p in root.iterdir()) == ["next.png", "old.png.notes"]


def test_preview_estimate(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    work, out = tmp_path / "work", tmp_path / "out"
    estimate = packing.build(pack, work, out, dry_run=True)["estimate"]
    assert estimate["sheets"]["new"] == 32 and not work.exists() and not blender
    assert not packing.build(pack, work, out, stop_after="drawings", dry_run=True)["estimate"]["sheets"]["new"]
    packing.build(pack, work, out, blender="blender")
    assert packing.build(pack, work, out, dry_run=True)["estimate"]["sheets"]["reuse"] == 32
    (tmp_path / "squire.forge").write_text(BASE + "kit armour\n" + VIEWS.replace("30 40", "31 40"))
    changed = packing.build(pack, work, out, dry_run=True)
    assert changed["estimate"]["sheets"]["unknown"] == 32
    assert "revision" in str(changed["members"][0]["estimate"])


def test_audit_details(tmp_path, blender):
    from text2model_forge.asset_language.sprite_audit import audit

    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    work, out = tmp_path / "work", tmp_path / "out"
    assert audit(pack, work, out)["categories"]["missing_work"] == 1
    packing.build(pack, work, out, blender="blender")
    manifest = out / "Units/squire/sprites.json"
    data = json.loads(manifest.read_text())
    data["sheets"][0]["loose"] = [78]
    manifest.write_text(json.dumps(data))
    result = audit(pack, work, out, contacts=tmp_path / "pages", directions=["northwest", "north"])
    assert result["categories"] == {"measurements_only": 1}
    assert [r["direction"] for r in result["members"][0]["contacts"]][:2] == ["northwest", "north"]
    assert Path(result["pages"][0]).is_file()
    with pytest.raises(ValueError):
        audit(pack, work, out, contacts=work / "no")
    with pytest.raises(FileExistsError):
        audit(pack, work, out, contacts=tmp_path / "pages")
    png = manifest.parent / data["sheets"][0]["file"]
    with Image.open(png) as source:
        image = source.convert("RGBA")
    image.save(png, compress_level=0)
    assert "encoding" in audit(pack, work, out)["categories"]
    image.putpixel((0, 0), (0, 0, 0, 123))
    image.save(png)
    assert "pixels" in audit(pack, work, out)["categories"]
    png.unlink()
    assert "missing_delivery" in audit(pack, work, out)["categories"]


def test_review_order():
    from text2model_forge.asset_language.sprite_audit import review

    rows = [{"name": str(i), "grips": [{"slot": "weapon", "surface_m": i / 100, "fist_radius_m": .05, "origin_drift_m": 0}]} for i in range(15)]
    assert [r["name"] for r in review(rows)] == ["14", "13", "12", "11", "10", "9"]


def test_grip_guide():
    from text2model_forge.asset_language.look_pages import grip_guide

    source = Image.new("RGBA", (80, 100))
    ImageDraw.Draw(source).rectangle((30, 10, 50, 89), fill="white")
    shown = grip_guide(source, .25, .1)
    assert source.getbbox() == (30, 10, 51, 90)
    assert shown.getpixel((36, 70)) != source.getpixel((36, 70))
    assert shown.getpixel((40, 70)) == source.getpixel((40, 70))

    narrow = Image.new("RGBA", (4, 100), "white")
    assert grip_guide(narrow, .25, .1).width >= 14
