"""Lines that keep a whole set together: shared dress, tone, light and glow, and the comparison of finished sprites."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from text2model_forge.asset_language import reviewing, sculpting, spriting, toning
from text2model_forge.asset_language.program import Glow, Tone
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.settings import resolve_settings

SHARED = """style "Dark oil paint"
dress "Everyone wears old mail"
tone light 0.45 contrast 0.12 color 0.05 within 0.1
light dusk strength 0.9
glow #FF7A1E strength 2 reach 0.4
"""
WORDS = 'asset 1 guard "A guard"\n' + SHARED + """part body skin - - plate #2F62C9
sculpt body 1.8 "A tired guard" seed 3
part head skin body neck visor #8FA7C4
part weapon rigid_held body hand_right sword #E4EEF7
sculpt weapon 1.2 "A sword" grip 0.15
"""


def noise(middle, spread, tint=(0, 0, 0), side=64, seed=0):
    rng = np.random.default_rng(seed)
    grey = np.clip(rng.normal(middle, spread, (side, side, 1)), 0, 255)
    rgba = np.concatenate([np.clip(grey + tint, 0, 255), np.full((side, side, 1), 255.0)], axis=2).astype(np.uint8)
    rgba[:8, :, 3] = 0
    return Image.fromarray(rgba)


def test_shared_lines_survive_expansion_and_stay_out_of_older_programs():
    first = parse(WORDS)
    assert parse(expanded_source(first)) == first
    assert (first.light.mood, first.tone.within, first.glow.strength) == ("dusk", 0.1, 2.0)
    plain = parse('asset 1 old "An old one"\npart body skin - - plate #112233\n').model_dump()
    assert not {"dress", "tone", "light", "glow", "stance"} & set(plain)
    for line, reason in (("tone light 0.4", "expected tone"), ("light noon", "day"), ("glow orange", "#RRGGBB|pattern"), ('dress "a"\ndress "b"', "unexpected directive")):
        with pytest.raises(ValueError, match=reason):
            parse(f'asset 1 x "X"\n{line}\npart body skin - - plate #112233\n')


def test_a_set_says_once_what_every_drawing_has_to_show(tmp_path):
    """A road through a graveyard came out as asphalt with yellow lines. Words about the look do not keep a period."""
    (tmp_path / "set.forge").write_text('must all "Nothing in it is modern"\n', encoding="utf-8")
    (tmp_path / "guard.forge").write_text(WORDS.replace("\n", '\ninclude "set.forge"\n', 1) + 'must weapon "It has one blade"\n', encoding="utf-8")
    guard = read(tmp_path / "guard.forge")
    assert parse(expanded_source(guard)) == guard and "facts" not in parse(WORDS).model_dump()
    asked = {p.id: reviewing.facts(guard, p, sculpting.role(p))[1:] for p in guard.parts if p.sculpt}
    assert asked == {"body": ["Nothing in it is modern"], "weapon": ["Nothing in it is modern", "It has one blade"]}
    with pytest.raises(ValueError, match="every part"):
        parse('asset 1 x "X"\npart all skin - - plate #112233\n')


def test_the_dress_is_drawn_on_bodies_and_not_on_what_they_hold():
    guard = parse(WORDS)
    body, _, weapon = guard.parts
    assert "old mail" in sculpting.prompt(guard, body)[0]
    assert "old mail" not in sculpting.prompt(guard, weapon)[0] and "Dark oil paint" in sculpting.prompt(guard, weapon)[0]


def test_scenery_has_its_own_direction():
    """A style that names steel and leather put armour on a drawing of grass and leather straps on a gravestone."""
    words = """asset 1 field "A field"
style "Worn steel"
{}part ground static - - meadow #4A4E38
picture ground surface 7 "Moss"
part fir static ground scenery tree #26332B
sculpt fir 3 "A fir"
part badge static ground scenery icon #26332B
picture badge icon 1 "A crossed pair of swords"
"""
    plain, field = parse(words.format("")), parse(words.format('setting "Muted earth colors"\n'))
    assert parse(expanded_source(field)) == field and "setting" not in plain.model_dump()
    said = {part.id: sculpting.prompt(field, part)[0] for part in field.parts}
    assert ["Muted earth" in said[i] for i in ("ground", "fir", "badge")] == [True, True, False]
    assert ["Worn steel" in said[i] for i in ("ground", "fir", "badge")] == [False, False, True]
    assert all("Worn steel" in sculpting.prompt(plain, part)[0] for part in plain.parts)


def test_paint_inside_the_tone_is_left_alone_and_the_rest_moves_to_its_edge():
    picture = noise(110, 30)
    seen = toning.measure(picture)
    close = Tone(light=seen["light"] * 1.05, contrast=seen["contrast"], color=0.01, within=1.0)
    assert toning.hold([picture], close)[0][0] is picture
    dark, bright = noise(40, 20, (0, 6, 20)), noise(165, 12, (0, 6, 20), seed=1)
    tone = Tone(light=0.5, contrast=0.1, color=0.03, within=0.1)
    for drawn in (dark, bright):
        (held,), report = toning.hold([drawn], tone)
        after = report["tone"]
        # Rounding and clipping may leave it a hair outside.
        assert 0.44 < after["light"] < 0.56 and 0.085 < after["contrast"] < 0.115
        assert np.array_equal(np.asarray(held)[:, :, 3], np.asarray(drawn)[:, :, 3])
    # Front and back get one correction, so a darker back stays darker.
    (front, back), _ = toning.hold([noise(60, 20), noise(40, 20, seed=2)], tone)
    assert toning.measure(front)["light"] > toning.measure(back)["light"]


def test_only_paint_of_the_named_color_glows():
    picture = Image.new("RGB", (40, 10), (90, 92, 96))
    picture.paste((255, 122, 30), (10, 0, 20, 10))
    picture.paste((96, 60, 40), (20, 0, 30, 10))
    picture.paste((40, 70, 160), (30, 0, 40, 10))
    light = np.asarray(toning.shine(picture, Glow(paint="#FF7A1E")))
    assert light[5, 15, 0] > 200 and not light[5, [5, 25, 35]].any()
    assert toning.shine(picture, None) is None


def test_every_mood_has_its_lamps():
    guard = parse(WORDS)
    settings = resolve_settings()
    day = spriting._lamps(guard.model_copy(update={"light": None}), settings)
    dusk = spriting._lamps(guard, settings)
    assert day["suns"][0]["strength"] == 2.75 and day["sky"]["strength"] == 0.56
    assert dusk["suns"][0]["strength"] == pytest.approx(0.9 * settings.get("sprites.light.dusk")["key"]["strength"])
    for mood in ("day", "overcast", "dusk", "night"):
        assert set(settings.get(f"sprites.light.{mood}")) == {"sky", "key", "fill", "rim"}


def test_comparison_names_the_set_that_does_not_belong(tmp_path):
    for name, picture in {"one": noise(100, 25), "two": noise(105, 25, seed=1), "three": noise(98, 25, seed=2), "pale": noise(220, 25, seed=3)}.items():
        (tmp_path / name / "sheets").mkdir(parents=True)
        picture.save(tmp_path / name / "sheets" / "idle.png")
        sheet = {"file": "sheets/idle.png", "cells": [{"x": 0, "y": 0, "width": 64, "height": 64, "foot_x": 32.0, "foot_y": 60.0}], "above_ground": 52.0}
        body = {"proportions": {"head": 0.3 if name == "two" else 0.18, "shoulders": 0.4}} if name != "one" else {}
        (tmp_path / name / "sprites.json").write_text(json.dumps({"pixels_per_metre": 96, "elevation": 30.0, "sheets": [sheet], **body}), encoding="utf-8")
    folders = [tmp_path / n for n in ("one", "two", "three", "pale")]
    report = toning.compare(folders, tmp_path / "out")
    assert report["outside"] == ["pale", "two"] and "light" in report["sets"]["pale"]["outside"] and report["one_scale"]
    assert list(report["sets"]["two"]["outside"]) == ["head"] and "head" not in report["sets"]["one"]
    assert (tmp_path / "out" / "compare.png").is_file()
    # A large view for a menu has a camera of its own. A set is measured on a sheet that shares the camera of the others.
    noise(98, 6, seed=4).resize((192, 192)).save(tmp_path / "three" / "sheets" / "figure.png")
    view = {"file": "sheets/figure.png", "pixels_per_metre": 288, "cells": [{"x": 0, "y": 0, "width": 192, "height": 192, "foot_x": 96.0, "foot_y": 180.0}], "above_ground": 156.0}
    manifest = json.loads((tmp_path / "three" / "sprites.json").read_text(encoding="utf-8"))
    (tmp_path / "three" / "sprites.json").write_text(json.dumps({**manifest, "sheets": [view, *manifest["sheets"]]}), encoding="utf-8")
    again = toning.compare(folders, tmp_path / "out")
    assert again["sets"]["three"] == report["sets"]["three"] and again["one_scale"] and again["outside"] == report["outside"]
    # A set that has nothing but such a view is not at the scale of the others, and the report says so.
    (tmp_path / "three" / "sprites.json").write_text(json.dumps({**manifest, "sheets": [view]}), encoding="utf-8")
    assert not toning.compare(folders, tmp_path / "out")["one_scale"]
    with pytest.raises(ValueError, match="at least three"):
        toning.compare(folders[:2], tmp_path / "out")
