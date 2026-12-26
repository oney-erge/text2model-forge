"""An effect gets a life: its still picture streams, grows, travels, turns, fades and flickers, and leaves as a sheet
of frames in the manifest of a figure.

The pictures are made here, since these rules depend on no drawing model."""

import json
import re

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter
from test_program_sprites import BASE, VIEWS

from text2model_forge.asset_language import effect_motion, finishing, packing, reviewing, sculpting, spriting
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.settings import resolve_settings

STILL = """asset 1 effects "What burns and what is thrown up"
part flame static - - ember #F08A2C
picture flame effect 1 "A flame" turn 90
part burst static flame scenery ember #F08A2C
picture burst effect 2 "A blast"
part sword static flame scenery sword #E4EEF7
picture sword object 1 "A sword"
finish flame 32 32 tint 0.75
finish burst 64 64
finish sword 48 48 outline 2
"""
LIVES = "life flame 1 8 loop flow up 0.6 flicker 0.3\nlife burst 0.5 16 grow 0.25 1 flow out 2 fade out 0.3\n"
SIDE = 100  # pixels of a drawing of one metre


def drawing(shape="disc"):
    """A drawing of one metre: a disc of 40 centimetres in its middle, or a bar that stands on the middle."""
    picture = Image.new("RGBA", (SIDE, SIDE))
    paint = ImageDraw.Draw(picture)
    if shape == "disc":
        paint.ellipse((30, 30, 69, 69), fill=(255, 160, 40, 255))
    else:
        paint.rectangle((46, 10, 53, 49), fill=(255, 160, 40, 255))
    return picture.filter(ImageFilter.GaussianBlur(1))


def life(words):
    return parse(STILL + f"life burst {words}\n").lives[0]


def moments(words, ages, picture=None, **how):
    """The light of an effect at these ages, each as numbers from 0 to 1 around the middle of the drawing."""
    frames, pixels = effect_motion.shown(picture or drawing(), 1.0, life(words), ages, **how)
    assert pixels == SIDE and len({frame.size for frame in frames}) == 1
    around = []
    for frame in frames:
        page = Image.new("L", (140, 140))
        page.paste(frame.getchannel("A"), (70 - frame.width // 2, 70 - frame.height // 2))
        around.append(np.asarray(page, dtype=float) / 255)
    return around


def where(light):
    """The middle of what shows, in metres to the right of the middle of the picture and above it, and how wide and tall it is."""
    rows, columns = np.nonzero(light > 0.5)
    weight = light.sum()
    spot = (light.sum(0) @ np.arange(140) + 0.5 * weight - 70 * weight) / weight / SIDE, (70 * weight - light.sum(1) @ np.arange(140) - 0.5 * weight) / weight / SIDE
    return spot, ((np.ptp(columns) + 1) / SIDE, (np.ptp(rows) + 1) / SIDE)


def test_a_life_survives_expansion_and_leaves_old_revisions_alone(tmp_path):
    still = parse(STILL)
    # The number a program without a life had before there were lives.
    assert still.revision == "2253c0d8685d9271758ef09a7732a37497e1b8605ed24f04257a733061a66e04" and "lives" not in still.model_dump()
    program = parse(STILL + LIVES)
    assert parse(expanded_source(program)) == program and program.revision != still.revision
    flame, burst = program.lives
    assert (flame.frames, flame.loop, [m.motion for m in flame.motions]) == (8, True, ["flow", "flicker"])
    assert (burst.frames, burst.loop, burst.motions[0].start, burst.motions[2].seconds) == (8, False, 0.25, 0.3)
    # An effect with a life leaves as a sheet and no longer as one picture.
    assert packing.kinds(still) == ["pictures"] and packing.kinds(program) == ["effects", "pictures"]
    assert [p.id for p in packing.delivered(still)] == ["flame", "burst", "sword"] and [p.id for p in packing.delivered(program)] == ["sword"]
    # What a set shares is said once, and a program's own life wins.
    (tmp_path / "shared.forge").write_text(LIVES, encoding="utf-8")
    (tmp_path / "own.forge").write_text(STILL + 'include "shared.forge"\nlife flame 2 4 loop flicker 0.5\n', encoding="utf-8")
    own = {found.part: found for found in read(tmp_path / "own.forge").lives}
    assert own["flame"].seconds == 2 and own["burst"].frames == 8


@pytest.mark.parametrize(("lines", "reason"), [
    ("life sword 1 8", "a part with a picture effect line, not sword"),
    ("life flame 1 8\nlife flame 2 8", "an effect has one life"),
    ("life flame 1.03 8", "a whole number of frames"),
    ("life flame 9 8", "a whole number of frames, 1 to 64"),
    ("life flame 1 8 wobble 3", "expected life PART SECONDS FPS"),
    ("life flame 1 8 flow up", "expected life PART SECONDS FPS"),
    ("life flame 1 8 flow sideways 1", "'up', 'down', 'left', 'right', 'out', 'in', 'clockwise' or 'counterclockwise'"),
    ("life flame 1 8 drift clockwise 1", "'up', 'down', 'left', 'right', 'out' or 'in'"),
    ("life flame 1 8 fade out 2", "fades for longer than it lives"),
    ("life flame 1 8 loop fade out 0.5", "has to fade in again"),
    ("life flame 2 8 loop spin 90", "can spin by a multiple of 180 degrees a second"),
])
def test_a_wrong_life_says_why(lines, reason):
    with pytest.raises(ValueError, match=reason):
        parse(STILL + lines + "\n")
    with pytest.raises(ValueError, match="a program of their own"):
        parse(BASE + VIEWS + 'part flame static body scenery ember #F08A2C\npicture flame effect 1 "A flame"\nlife flame 1 8\n')


def test_every_motion_does_what_its_word_says():
    # It grows about its middle, from half its size to one and a half times, fast at first.
    small, between, large = (where(light) for light in moments("1 8 grow 0.5 1.5", [0.0, 0.5, 1.0]))
    assert [round(size[0], 1) for _, size in (small, between, large)] == [0.2, 0.5, 0.6] and max(abs(v) for spot, _ in (small, large) for v in spot) < 0.01
    # It travels as far as the line says, in metres. Laid on its side, its up is to the right.
    start, end = (where(light)[0] for light in moments("1 8 drift up 0.25", [0.0, 1.0]))
    assert np.allclose(start, (0, 0), atol=0.01) and np.allclose(end, (0, 0.25), atol=0.01)
    assert np.allclose(where(moments("1 8 drift up 0.25", [1.0], lean=90.0)[0])[0], (0.25, 0), atol=0.01)
    # What runs outwards keeps its thickness and leaves the middle empty.
    ring = moments("1 8 drift out 0.2", [1.0])[0]
    assert ring[70, 70] == 0 and ring[70, 70 + 30] > 0.9 and abs(where(ring)[1][0] - 0.8) < 0.03
    # It turns to the right: what stood on the middle lies to the right of it a quarter turn later.
    spot, size = where(moments("1 8 spin 90", [1.0], drawing("bar"))[0])
    assert np.allclose(spot, (0.2, 0), atol=0.02) and size[0] > 3 * size[1]
    # Its light comes and goes, and its shape stays.
    full = moments("1 8", [0.5])[0]
    for words, ages, shares in (("1 8 fade out 0.5", [0.25, 0.75, 1.0], [1, 0.5, 0]), ("1 8 fade in 0.5 fade out 0.25", [0.0, 0.25, 0.6, 0.875], [0, 0.5, 1, 0.5])):
        assert np.allclose([light.sum() / full.sum() for light in moments(words, ages)], shares, atol=0.01)
    wavering = [light.sum() / full.sum() for light in moments("1 8 flicker 0.4", [k / 16 for k in range(16)])]
    assert 0.6 <= min(wavering) < 0.75 and 0.85 < max(wavering) <= 1 and where(moments("1 8 flicker 0.4", [0.3])[0])[1] == where(full)[1]


def test_a_flow_bends_the_shape_from_its_source_on_and_keeps_its_matter():
    bar = drawing("bar")
    still = moments("1 8", [0.5], bar)[0]
    early, late = moments("1 8 flow up 0.5", [0.2, 0.6], bar)
    # The foot of a flame is where it burns. The whirls travel up from there and bend what is above.
    assert np.abs(early - still)[67:72].max() < 0.15 and np.abs(early - still)[30:45].max() > 0.4 and np.abs(early - late).max() > 0.4
    # Whirls hardly press anything together or tear it apart, so about as much shows as before.
    assert abs(early.sum() / still.sum() - 1) < 0.1 and abs(late.sum() / still.sum() - 1) < 0.1
    # The way of a flow turns with a picture that was laid on its side: then it streams to the right.
    lying = bar.rotate(-90)
    flat = moments("1 8", [0.5], lying)[0]
    bent = moments("1 8 flow up 0.5", [0.2], lying, lean=90.0)[0]
    assert np.abs(bent - flat)[:, 68:73].max() < 0.15 and np.abs(bent - flat)[:, 95:112].max() > 0.4
    # Around the middle and out of it, the same rule holds: the middle of what streams outwards stays.
    out = moments("1 8 flow out 0.5", [0.2])[0]
    disc = moments("1 8", [0.5])[0]
    assert np.abs(out - disc)[66:74, 66:74].max() < 0.02 and np.abs(out - disc).max() > 0.2
    assert np.abs(moments("1 8 flow clockwise 0.5", [0.2])[0] - disc).max() > 0.2
    # All ways around the middle or to it meet there, so a whirl has no room in the middle and what stands on it stays.
    for way in ("clockwise", "in"):
        around = np.abs(moments(f"1 8 flow {way} 0.5", [0.6], bar)[0] - still)
        assert around[64:70].max() < 0.2 and around.max() > 0.25, way
    # Another seed gives other whirls, and the same seed the same ones.
    assert np.array_equal(moments("1 8 flow up 0.5", [0.2], bar, seed=7)[0], moments("1 8 flow up 0.5", [0.2], bar, seed=7)[0])
    assert np.abs(moments("1 8 flow up 0.5", [0.2], bar, seed=7)[0] - early).max() > 0.2


def test_how_far_whirls_bend_is_a_setting(monkeypatch):
    bar = drawing("bar")
    still = moments("1 8", [0.5], bar)[0]
    calm = resolve_settings(run_overrides={"effects": {"bend": 0.0}})
    monkeypatch.setattr(effect_motion, "resolve_settings", lambda: calm)
    assert np.abs(moments("1 8 flow up 0.5", [0.2], bar)[0] - still).max() < 0.001
    for profile in ("simple", "advanced"):
        effects = resolve_settings(profile=profile).get("effects")
        assert effects["supersample"] >= 1 and effects["coarse"] >= 1 and 0 < effects["bend"] < 1 and effects["drag"] >= 1, profile


def test_a_loop_leads_back_into_its_first_frame():
    words = "flow up 0.6 flow clockwise 0.3 drift right 0.1 grow 0.8 1.2 spin 360 flicker 0.4"
    first, quarter, again = moments(f"1 8 loop {words}", [0.0, 0.25, 1.0], drawing("bar"))
    # After the last frame comes the first one, and nothing jumps between them.
    assert np.abs(again - first).max() < 0.001 and np.abs(quarter - first).max() > 0.5
    start, end = moments(f"1 8 {words}", [0.0, 1.0], drawing("bar"))
    assert np.abs(end - start).max() > 0.5
    # A loop that fades goes dark where it closes.
    dark = moments("1 8 loop fade in 0.25 fade out 0.25", [0.0, 0.5, 1.0])
    assert dark[0].max() == dark[2].max() == 0 and dark[1].max() > 0.9
    # A frame stands for the middle of the time it is shown, so no frame of a life is empty at its ends.
    assert effect_motion.ages(life("0.5 8 loop")) == [0.125, 0.375, 0.625, 0.875]


def test_a_life_leaves_as_one_sheet_that_holds_every_moment():
    program = parse(STILL + "life burst 0.5 16 grow 0.25 1 fade out 0.25\n")
    image, facts = effect_motion.sheet(drawing(), 2.0, program.lives[0], program.finish_of("burst"))
    assert (facts["sheet"], facts["file"], facts["frames"], facts["fps"], facts["loop"]) == ("burst", "sheets/burst.png", 8, 16.0, False) and "direction" not in facts
    assert facts["size"] == list(image.size) and len(facts["cells"]) == 8 and all(set(cell) == set(spriting.CELL) for cell in facts["cells"])
    widths = [cell["width"] for cell in facts["cells"]]
    # The widest moment fills the picture up to a clear rim, and every frame is cut to what it shows.
    assert 50 <= max(widths) <= 64 and widths[0] < 0.5 * max(widths) and all(cell["width"] <= 64 and cell["height"] <= 64 for cell in facts["cells"])
    # Its middle is where a game puts it: every cell says where that is, and all of them agree.
    for cell in facts["cells"]:
        frame = image.crop((cell["x"], cell["y"], cell["x"] + cell["width"], cell["y"] + cell["height"]))
        light = np.asarray(frame.getchannel("A"), dtype=float)
        if light.sum():
            assert abs(light.sum(0) @ np.arange(cell["width"]) / light.sum() + 0.5 - cell["foot_x"]) < 0.6
            assert abs(light.sum(1) @ np.arange(cell["height"]) / light.sum() + 0.5 - cell["foot_y"]) < 0.6
    # The disc is 80 centimetres of a drawing of two metres. At the end of its life it is as large as it was drawn, in metres.
    grown, sizes = effect_motion.sheet(drawing(), 2.0, parse(STILL + "life burst 0.5 16 grow 0.25 1\n").lives[0], program.finish_of("burst"))
    last = sizes["cells"][-1]
    shown = np.asarray(grown.crop((last["x"], last["y"], last["x"] + last["width"], last["y"] + last["height"])).getchannel("A"))
    assert abs((np.ptp(np.nonzero(shown.max(0) > 127)[0]) + 1) / sizes["pixels_per_metre"] - 0.8) < 0.05
    # The same life gives the same bytes.
    again, same = effect_motion.sheet(drawing(), 2.0, program.lives[0], program.finish_of("burst"))
    assert again.tobytes() == image.tobytes() and same == facts
    # Without a size the frames keep the pixels of the drawing.
    bare = parse(STILL.replace("finish burst 64 64\n", "") + "life burst 0.5 16 grow 0.25 1\n")
    assert effect_motion.sheet(drawing(), 2.0, bare.lives[0], bare.finish_of("burst"))[1]["pixels_per_metre"] == SIDE / 2
    with pytest.raises(ValueError, match="shows nothing"):
        effect_motion.sheet(Image.new("RGBA", (SIDE, SIDE)), 1.0, program.lives[0], None)


@pytest.mark.parametrize("look", ("", "look real\n"))
def test_an_effect_is_asked_for_alone_whatever_its_words_are(look):
    """A pillar of light and a flame were drawn on burnt ground, unless their own words said that they float."""
    program = parse(STILL.replace("\n", "\n" + look, 1))
    for part in program.parts[:2]:
        words, backdrop = sculpting.prompt(program, part)
        first, rest = words.split(": ", 1)
        assert backdrop == "none" and first.startswith("One single ") and first.endswith("floating alone in empty darkness")
        # The words of the program follow whole, and what must not be there is named once more at the end.
        assert rest.startswith(part.picture.looks) and "past all four edges" in rest and rest.endswith("No ground, no wall, no people, no weapons, no frame, no text.")
        assert "background" not in words and "room" not in words
        (fact,) = reviewing.facts(program, part, sculpting.role(part))
        assert "no ground" in fact


def test_a_moving_effect_leaves_its_color_to_the_game_and_fills_its_picture_like_a_still():
    program = parse(STILL + "life flame 1 4 loop\n")
    how = program.finish_of("flame")
    image, facts = effect_motion.sheet(drawing(), 1.0, program.lives[0], how)
    cell = facts["cells"][0]
    moving = np.asarray(image.crop((cell["x"], cell["y"], cell["x"] + cell["width"], cell["y"] + cell["height"])))
    # Red is the shade, green the share of light, blue the heat, alpha the shape, as on a still effect.
    middle = moving[round(cell["foot_y"]), round(cell["foot_x"])]
    assert tuple(middle[:2]) == (255, 191) and abs(int(middle[2]) - 30) < 4 and middle[3] > 240 and moving[0, 0, 1] == 0
    # A life in which nothing happens shows the still, at the size the still leaves with.
    still = np.asarray(finishing.finished(drawing(), how, effect=True))
    whole = np.zeros_like(still)
    left, top = round(16 - cell["foot_x"]), round(16 - cell["foot_y"])
    whole[top:top + cell["height"], left:left + cell["width"]] = moving
    assert still.shape == (32, 32, 4) and np.abs(whole[:, :, 3].astype(int) - still[:, :, 3]).max() < 60 and abs(int(whole[:, :, 3].sum()) - int(still[:, :, 3].sum())) < 0.06 * still[:, :, 3].sum()


@pytest.fixture
def drawn(monkeypatch):
    """Drawings without a GPU."""

    def sculpt(program, out, **_):
        for part in (p for p in program.parts if p.picture):
            (out / part.id).mkdir(parents=True, exist_ok=True)
            drawing("disc" if part.picture.use == "effect" else "bar").save(out / part.id / ("front.png" if part.picture.use == "effect" else "geometry.png"))
        return {"parts": {p.id: {"drawing": {"model": "z-image-turbo"}} for p in program.parts if p.picture}}

    monkeypatch.setattr(sculpting, "sculpt", sculpt)


def test_a_pack_delivers_an_effect_that_moves_in_the_manifest_of_a_figure(tmp_path, drawn):
    (tmp_path / "effects.forge").write_text(STILL + LIVES, encoding="utf-8")
    (tmp_path / "game.pack").write_text('pack 1 camp\nreader unity to "Editor/Forge"\ndeliver "effects.forge" to "Art/Effects"\n', encoding="utf-8")
    work, game = tmp_path / "work", tmp_path / "game"
    first = packing.build(tmp_path / "game.pack", work, game)
    assert first["members"][0]["delivers"] == ["effects", "pictures"]
    assert sorted(p.relative_to(game / "Art/Effects").as_posix() for p in (game / "Art/Effects").rglob("*") if p.is_file()) == ["sheets/burst.png", "sheets/flame.png", "sprites.json", "sword.png"]
    made = json.loads((game / "Art/Effects/sprites.json").read_text(encoding="utf-8"))

    def plain(value):
        if isinstance(value, dict):
            return all(plain(v) for v in value.values())
        if isinstance(value, list):
            return all(not isinstance(v, list) and plain(v) for v in value)
        return value is not None

    # The file a figure has, so the reader of an engine needs no second one: the same schema, cells as objects, nothing empty.
    assert made["schema_version"] == 4 and plain(made) and (made["asset"], made["revision"], made["status"]) == ("effects", read(tmp_path / "effects.forge").revision, "needs_review")
    flame, burst = made["sheets"]
    assert (flame["sheet"], flame["frames"], flame["fps"], flame["loop"]) == ("flame", 8, 8.0, True) and (burst["sheet"], burst["loop"]) == ("burst", False)
    # An effect keeps an even pace, and says so as a figure does.
    assert flame["seconds"] == [0.125] * 8 and all(len(sheet["seconds"]) == sheet["frames"] for sheet in made["sheets"])
    with Image.open(game / "Art/Effects" / burst["file"]) as sheet:
        assert list(sheet.size) == burst["size"] and all(cell["x"] + cell["width"] <= sheet.width and cell["y"] + cell["height"] <= sheet.height for cell in burst["cells"])
    # Every name in it is one the reader reads, and what the reader refuses a file for is all there.
    source = (game / "Editor/Forge/ForgeSprites.cs").read_text(encoding="utf-8")

    def reads(name):
        body = source.split(f"public sealed class {name}\n", 1)[1].split("public sealed class ", 1)[0]
        return set(re.findall(r"^\s+public [\w\[\]]+ (\w+)(?: = [^;]+)?;", body, re.M))

    assert set(made) - {"status"} <= reads("Figure") and all(set(sheet) - {"above_ground"} <= reads("Sheet") for sheet in made["sheets"])
    assert made["model_sha256"] and all(len(sheet["cells"]) == sheet["frames"] and len(sheet["size"]) == 2 for sheet in made["sheets"])
    # An effect faces nowhere, so its state has the name of the effect alone.
    assert "direction" not in flame and "string.IsNullOrEmpty(direction) ? sheet : sheet + \"_\" + direction" in source
    # A build after which nothing has changed writes nothing. Another life is another sheet.
    assert packing.build(tmp_path / "game.pack", work, game)["written"] == 0
    (tmp_path / "effects.forge").write_text(STILL + LIVES.replace("flicker 0.3", "flicker 0.6"), encoding="utf-8")
    assert packing.build(tmp_path / "game.pack", work, game)["written"] == 2
    # Without its life an effect is one picture again, and its sheet leaves the game with the note an engine kept beside it.
    (game / "Art/Effects/sheets/burst.png.meta").write_text("guid", encoding="utf-8")
    (tmp_path / "effects.forge").write_text(STILL + LIVES.splitlines()[0] + "\n", encoding="utf-8")
    packing.build(tmp_path / "game.pack", work, game)
    assert sorted(p.relative_to(game / "Art/Effects").as_posix() for p in (game / "Art/Effects").rglob("*") if p.is_file()) == ["burst.png", "sheets/flame.png", "sprites.json", "sword.png"]
    # Sheets are nothing without the file that says where their frames are, so they do not go under the name of one picture.
    (tmp_path / "flame.forge").write_text(STILL.split("part burst")[0] + "finish flame 32 32\nlife flame 1 4 loop\n", encoding="utf-8")
    (tmp_path / "one.pack").write_text('pack 1 one\ndeliver "flame.forge" to "Art/flame.png"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="names one picture, but it delivers sheets/flame.png, sprites.json; name a folder"):
        packing.build(tmp_path / "one.pack", tmp_path / "other", tmp_path / "elsewhere")
