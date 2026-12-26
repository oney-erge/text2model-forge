"""Pages that show drawings and faulty frames at a size a person can judge them at."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from text2model_forge.asset_language import look_pages, packing, sculpting, sheet_making
from text2model_forge.settings import resolve_settings

RED, BLUE = (200, 40, 40), (40, 60, 200)


def _drawing(folder, *views, **more):
    folder.mkdir(parents=True)
    for name, colour in views:
        Image.new("RGBA", (100, 240), (*colour, 255)).save(folder / f"{name}.png")
    (folder / "drawing.json").write_text(json.dumps({"prompt": "One single mender of nets alone. " * 8, "seed": 7, "views": {name: [100, 240] for name, _ in views}} | more), encoding="utf-8")
    return folder


def test_drawings_are_shown_large_with_every_word_they_were_made_from(tmp_path):
    body = _drawing(tmp_path / "art/body", ("front", RED), ("back", BLUE), refused=[{"seed": 7, "reason": "two tails"}], drawn_seed=108)
    (page,) = look_pages.drawings([("mender, body", body), ("mender, weapon", tmp_path / "art/weapon")], tmp_path / "look")
    seen = np.asarray(Image.open(page)).astype(int)
    for colour in (RED, BLUE):
        there = (np.abs(seen - colour).max(axis=2) < 30).any(axis=1).sum()
        assert there >= 0.95 * look_pages.TALL  # each view as tall as a drawing has to be to see a third hand
    # Ten figures do not fit one page, and pages of an earlier look go away.
    many = [(f"figure {i}", body) for i in range(20)]
    pages = look_pages.drawings(many, tmp_path / "look")
    assert len(pages) > 1 and all(Image.open(p).height <= look_pages.HIGH + 200 and Image.open(p).width <= look_pages.WIDE + 8 for p in pages)
    assert look_pages.drawings(many[:1], tmp_path / "look") == [page] and len(list((tmp_path / "look").iterdir())) == 1
    assert look_pages.drawings([], tmp_path / "look") == []


def test_the_frames_a_fault_is_about_are_laid_beside_their_neighbors(tmp_path):
    frames = []
    for x in (20, 21, 70, 23, 24):
        frame = Image.new("RGBA", (130, 60))
        ImageDraw.Draw(frame).rectangle((x, 10, x + 14, 49), fill=(*(BLUE if x == 70 else RED), 255))
        frames.append(frame)
    image, facts = sheet_making.pack(frames, (40, 50), (256,))
    folder = tmp_path / "wolf"
    (folder / "sheets").mkdir(parents=True)
    image.save(folder / "sheets/walk_south.png")
    cells = [dict(zip(("x", "y", "width", "height", "foot_x", "foot_y"), cell)) for cell in facts["cells"]]
    from text2model_forge.asset_language.sheet_facts import measure

    entry = {"sheet": "walk", "direction": "south", "file": "sheets/walk_south.png", "frames": 5, "loop": True, "cells": cells, "seconds": [0.1] * 5}
    (folder / "sprites.json").write_text(json.dumps({"sheets": measure(folder, [entry], resolve_settings())}), encoding="utf-8")
    pages = look_pages.faults([folder], tmp_path / "look", resolve_settings())
    seen = np.asarray(Image.open(pages[0])).astype(int)
    blue, red = ((np.abs(seen - colour).max(axis=2) < 40).any(axis=0) for colour in (BLUE, RED))
    # The odd frame stands between the two beside it.
    assert blue.any() and red[: np.flatnonzero(blue)[0]].any() and red[np.flatnonzero(blue)[-1]:].any()


def test_a_build_stops_after_its_drawings(tmp_path, monkeypatch):
    (tmp_path / "cart.forge").write_text('asset 1 cart "A cart"\npart cart static - - cart #8A6A40\npicture cart object 1 "A hay cart"\nfinish cart 64 64\n', encoding="utf-8")
    asked = []

    def together(programs, root, *, comfy_url=None, stop_after="geometry"):
        asked.append(stop_after)
        for program, out in programs:
            if not (out / "cart").is_dir():
                _drawing(out / "cart", ("front", RED))
        return {}

    monkeypatch.setattr(sculpting, "sculpt_together", together)
    made = [packing.build(tmp_path / "cart.forge", tmp_path / "work", tmp_path / "game", stop_after=stop) for stop in ("drawings", "models")]
    assert asked == ["drawing", "geometry"] and [m["status"] for m in made] == ["drawn", "modelled"]
    assert all(len(m["look"]) == 1 for m in made) and not (tmp_path / "game").exists()
