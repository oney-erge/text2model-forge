"""An effect that moves: what the one picture of a fire, a puff of smoke or a ring of dust does over its life.

`picture PART effect` draws it once. A `life` line says how long it lives and what happens in that time, as motions
that add up:

    flow     its matter streams one way while its shape stays: whirls travel along it and bend it
    drift    the whole of it travels
    grow     it gets larger or smaller about its middle
    spin     it turns about its middle
    fade     it comes out of nothing, or goes back to it
    flicker  its light wavers

Nothing here knows a flame from smoke. The first four say where the matter at a place was in the drawing, the last two
how much of its light is left, so any of them go together: a flame is a flow with a flicker, a blast grows and fades
while it streams outwards. Everything is worked out in metres and seconds from the still picture alone, without a model
and without a graphics card. The frames leave as one sheet for each effect, in the manifest a figure has, so a game
plays an effect the way it plays an action.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ..settings import resolve_settings
from .finishing import RIM, VISIBLE, tinted
from .program import Finish, Life, Program
from .spriting import CELL, SCHEMA, pack, seconds

# A way that is the same everywhere, in degrees to the right of up.
STRAIGHT = {"up": 0.0, "right": 90.0, "down": 180.0, "left": 270.0}
# What leaves the middle begins there. What goes to it comes from anywhere.
FROM_THE_MIDDLE = {"out": (1.0, 0.0), "in": (-1.0, -math.inf)}
AROUND = {"clockwise": 1.0, "counterclockwise": -1.0}
WHOLE = 2 * math.pi


def _share(*about) -> float:
    """A number from 0 to 1 that follows from what it is about, the same on every machine."""
    return int.from_bytes(hashlib.sha256(" ".join(map(str, about)).encode()).digest()[:8], "big") / 2**64


def ages(life: Life) -> list[float]:
    """How far through its life each frame is. A frame is shown for a while and stands for the middle of that time."""
    return [(2 * frame + 1) / (2 * life.frames) for frame in range(life.frames)]


def _course(way: str, lean: float, x, y, reach: float):
    """A way through the picture: how far every point is along it and aside of it in metres, where it points there,
    after how many metres along and aside the same place comes again, where it begins, and how much room a whirl has
    there as a share of its room at the rim. A straight way never comes back and has no beginning."""
    if way in STRAIGHT:
        angle = math.radians(STRAIGHT[way] + lean)
        ahead = math.sin(angle), math.cos(angle)
        return x * ahead[0] + y * ahead[1], x * ahead[1] - y * ahead[0], ahead, (None, None), -math.inf, 1.0
    far = np.maximum(np.hypot(x, y), 1e-9)
    # Metres along the rim of the effect, to the right from its top.
    rim = np.arctan2(x, y) * reach
    # All ways around the middle or through it meet there. The nearer to it, the shorter is the same share of a turn.
    room = np.minimum(far / reach, 1.0)
    if way in FROM_THE_MIDDLE:
        sign, begins = FROM_THE_MIDDLE[way]
        return sign * far, rim, (sign * x / far, sign * y / far), (None, WHOLE * reach), begins, room
    sign = AROUND[way]
    return sign * rim, -sign * far, (sign * y / far, -sign * x / far), (WHOLE * reach, None), -math.inf, room


def _gone(age: float, loop: bool, drag: float) -> float:
    """How much of its way something has behind it. What is thrown starts fast and comes to rest. In a loop it goes and returns."""
    return (1 - math.cos(WHOLE * age)) / 2 if loop else 1 - (1 - min(1.0, age)) ** drag


def _whirls(flow, at: int, life: Life, course, span: dict, seed: int, age: float, settings):
    """How far the whirls of a flow move the matter at every place, in metres to the right and up.

    The whirls are waves that travel along the way at the speed of the flow. Matter moves along their crests, so it is
    hardly pressed together or torn apart. Nothing moves at the source, where the way begins, and a whirl moves the
    matter by a share of its own size, so nothing moves in the middle of a way around it either. In a loop every wave
    passes a whole number of times, so the last frame leads back into the first."""
    along, aside, ahead, again, _, room = course
    eddy = settings.get("effects.eddy") * 2 * span["reach"]
    # A whirl is drawn out along the way it travels. A way that comes back holds a whole number of whirls.
    length = [around / max(1, round(around / size)) if around else size for around, size in zip(again, (eddy * settings.get("effects.stretch"), eddy))]
    push_along = push_aside = steep = 0.0
    detail = settings.get("effects.detail")
    for m in range(1, detail + 1):
        for n in range(-detail, detail + 1):
            # A whirl of half the size has a quarter of the strength.
            strength = WHOLE / (m * m + n * n)
            passes = m * flow.speed * life.seconds / length[0]
            if life.loop:
                passes = max(1, round(passes))
            slope = strength * np.cos(WHOLE * (m * along / length[0] + n * aside / length[1] - passes * age + _share(seed, at, m, n)))
            push_along = push_along + slope * n / length[1]
            push_aside = push_aside - slope * m / length[0]
            steep += strength ** 2 * ((m / length[0]) ** 2 + (n / length[1]) ** 2) / 2
    low, high = span[flow.to]
    free = 1.0 if again[0] else np.clip((along - low) / max(1e-9, high - low), 0, 1)
    reach = free * room * settings.get("effects.bend") * eddy / math.sqrt(steep)
    return reach * (push_along * ahead[0] + push_aside * ahead[1]), reach * (push_along * ahead[1] - push_aside * ahead[0])


def _wavering(depth: float, at: int, life: Life, seed: int, age: float, rate: float) -> float:
    """How much of its light a flicker leaves at this moment."""
    waves = [(1 / k, max(1, round(k * rate * life.seconds)) if life.loop else k * rate * life.seconds, _share(seed, at, k)) for k in (1, 2, 3)]
    dim = sum(strength * math.sin(WHOLE * (turns * age + phase)) for strength, turns, phase in waves) / sum(strength for strength, _, _ in waves)
    return 1 - depth * (0.5 + 0.5 * dim)


def _finer(coarse: np.ndarray, step: int, side: int) -> np.ndarray:
    """What is known at every `step`-th pixel of a square, at every pixel."""
    at = np.arange(side) / step
    low = np.minimum(at.astype(np.intp), len(coarse) - 2)
    part = at - low
    rows = coarse[low] * (1 - part)[:, None] + coarse[low + 1] * part[:, None]
    return rows[:, low] * (1 - part) + rows[:, low + 1] * part


def _between(still: np.ndarray, column, row) -> np.ndarray:
    """The picture at places between its pixels. It has one clear pixel around it, and outside of that is nothing."""
    high, wide = still.shape[:2]
    column, row = np.clip(column + 1, 0, wide - 1), np.clip(row + 1, 0, high - 1)
    left, top = np.minimum(column.astype(np.intp), wide - 2), np.minimum(row.astype(np.intp), high - 2)
    right, down = (column - left)[..., None], (row - top)[..., None]
    return ((still[top, left] * (1 - right) + still[top, left + 1] * right) * (1 - down)
            + (still[top + 1, left] * (1 - right) + still[top + 1, left + 1] * right) * down)


def shown(picture: Image.Image, metres: float, life: Life, moments: list[float], *, lean: float = 0.0, seed: int = 42, side: int | None = None) -> tuple[list[Image.Image], float]:
    """The effect at these ages, from 0 at the start of its life to 1 at its end, and the pixels of the pictures for a metre.

    `picture` covers `metres` and its middle is the middle of the effect. `lean` is how far it was turned after it was
    described, so that its ways turn with it. `side` is the number of pixels to work at. Every picture has the same
    size and the same middle, with room for the whole life."""
    settings = resolve_settings()
    drawn = picture.convert("RGBA")
    if side and side < max(drawn.size):
        drawn = drawn.resize(tuple(max(1, round(v * side / max(drawn.size))) for v in drawn.size), Image.Resampling.LANCZOS)
    pixels = drawn.width / metres
    paint = np.asarray(drawn, dtype=np.float64) / 255
    seen = paint[:, :, 3] > VISIBLE / 255
    if not seen.any():
        raise ValueError("the picture of the effect shows nothing")
    # A drawing ends at its edge, and a picture that grows, travels or turns shows that edge. So it ends softly there.
    soft = settings.get("effects.edge") * max(drawn.size)
    paint[:, :, 3] *= np.minimum.outer(*(np.clip((np.minimum(np.arange(n), n - 1 - np.arange(n)) + 0.5) / soft, 0, 1) for n in drawn.size[::-1]))
    # Color counts by how much of it is there, or the clear pixels beside an edge would darken it.
    still = np.zeros((drawn.height + 2, drawn.width + 2, 4))
    still[1:-1, 1:-1] = np.dstack([paint[:, :, :3] * paint[:, :, 3:], paint[:, :, 3]])
    kinds = {name: [(at, m) for at, m in enumerate(life.motions) if m.motion == name] for name in ("flow", "drift", "grow", "spin", "fade", "flicker")}

    def place(columns, rows, size):
        """Metres to the right of the middle and above it."""
        return (columns + 0.5 - size[0] / 2) / pixels, (size[1] / 2 - rows - 0.5) / pixels

    rows, columns = np.nonzero(seen)
    x, y = place(columns, rows, drawn.size)
    reach = float(max(np.abs(x).max(), np.abs(y).max()))
    # Where the matter of each flow begins and ends on its way.
    span = {"reach": reach} | {m.to: (float(a.min()), float(a.max())) for _, m in kinds["flow"] for a in [_course(m.to, lean, x, y, reach)[0]]}
    largest = math.prod(max(m.start, m.end) for _, m in kinds["grow"])
    room = (math.hypot(*drawn.size) / 2 if kinds["spin"] else max(drawn.size) / 2) * largest / pixels + sum(m.metres for _, m in kinds["drift"])
    if kinds["flow"]:
        room += 3 * settings.get("effects.bend") * settings.get("effects.eddy") * 2 * reach
    half = math.ceil(room * pixels) + 2 * RIM
    # Everything that moves is smooth, so where the matter was is worked out at every few pixels.
    step = settings.get("effects.coarse")
    knots = np.arange(0, 2 * half + step - 1, step, dtype=np.float64)
    x, y = place(*np.meshgrid(knots, knots), (2 * half, 2 * half))
    drag, pictures = settings.get("effects.drag"), []
    for age in moments:
        seconds, way = age * life.seconds, _gone(age, life.loop, drag)
        at_x, at_y, there, light = x, y, np.ones_like(x), 1.0
        # Back along everything that moved the whole effect, to where this matter is in the drawing.
        for _, drift in kinds["drift"]:
            along, _, ahead, _, begins, _ = _course(drift.to, lean, at_x, at_y, reach)
            # Nothing comes from before the beginning of a way: what leaves the middle leaves it empty.
            there = there * (along - drift.metres * way >= begins)
            at_x, at_y = at_x - drift.metres * way * ahead[0], at_y - drift.metres * way * ahead[1]
        size = math.prod(m.start + (m.end - m.start) * way for _, m in kinds["grow"])
        angle = math.radians(sum(m.degrees for _, m in kinds["spin"]) * seconds)
        at_x, at_y = (at_x * math.cos(angle) - at_y * math.sin(angle)) / size, (at_x * math.sin(angle) + at_y * math.cos(angle)) / size
        move_x = move_y = 0.0
        for at, flow in kinds["flow"]:
            right, up = _whirls(flow, at, life, _course(flow.to, lean, at_x, at_y, reach), span, seed, age, settings)
            move_x, move_y = move_x + right, move_y + up
        for _, fade in kinds["fade"]:
            light *= min(1.0, max(0.0, (seconds if fade.to == "in" else life.seconds - seconds) / fade.seconds))
        for at, flicker in kinds["flicker"]:
            light *= _wavering(flicker.depth, at, life, seed, age, settings.get("effects.flicker_rate"))
        column, row = (at_x + move_x) * pixels + drawn.width / 2 - 0.5, drawn.height / 2 - 0.5 - (at_y + move_y) * pixels
        made = _between(still, _finer(column, step, 2 * half), _finer(row, step, 2 * half)) * (light * _finer(there, step, 2 * half))[..., None]
        shape = made[:, :, 3:]
        color = np.divide(made[:, :, :3], shape, out=np.zeros_like(made[:, :, :3]), where=shape > 0)
        pictures.append(Image.fromarray(np.rint(255 * np.clip(np.dstack([color, shape]), 0, 1)).astype(np.uint8)))
    return pictures, pixels


def held(frames: list[Image.Image], size: tuple[int, int] | None, shrunk: float = 1.0) -> tuple[list[Image.Image], float]:
    """Every frame in a picture of one size that the widest moment fills from the middle outwards, up to a clear rim.

    A still effect leaves the same way (`centred` in finishing.py), so an effect is as large with a life as without
    one. `shrunk` is the size of the frames as a share of the drawing's. Without a size the frames keep their pixels.
    Returns the frames and how many times larger they are now."""
    boxes = [box for frame in frames if (box := frame.getchannel("A").point(lambda value: 255 * (value > VISIBLE)).getbbox())]
    if not boxes:
        raise ValueError("nothing of the effect shows at any moment of its life")
    middle = frames[0].width / 2, frames[0].height / 2
    half = max(abs(edge - middle[i % 2]) for box in boxes for i, edge in enumerate(box)) + 2 * RIM * shrunk
    if not size:
        half = math.ceil(half)
        size = (2 * half + 2 * RIM, 2 * half + 2 * RIM)
    inner = tuple(side - 2 * RIM for side in size)
    cut = tuple(round(v) for v in (middle[0] - half, middle[1] - half, middle[0] + half, middle[1] + half))
    made = []
    for frame in frames:
        made.append(Image.new("RGBA", size))
        made[-1].paste(frame.crop(cut).resize(inner, Image.Resampling.LANCZOS), (RIM, RIM))
    return made, inner[0] / (2 * half)


def sheet(picture: Image.Image, metres: float, life: Life, how: Finish | None, *, lean: float = 0.0, seed: int = 42) -> tuple[Image.Image, dict]:
    """The life of one effect as a sheet of frames, and what a game has to know to play it."""
    settings = resolve_settings()
    size = (how.width, how.height) if how and how.width else None
    frames, pixels = shown(picture, metres, life, ages(life), lean=lean, seed=seed, side=settings.get("effects.supersample") * max(size) if size else None)
    frames, larger = held(frames, size, pixels * metres / picture.width)
    if how and how.tint is not None:
        frames = [tinted(frame, how.tint) for frame in frames]
    # The middle of the effect is the point a game puts it at, as the ground under a figure is.
    image, facts = pack(frames, (frames[0].width / 2, frames[0].height / 2), (settings.get("sprites.preferred_sheet"), settings.get("sprites.largest_sheet")))
    return image, {
        "sheet": life.part, "file": f"sheets/{life.part}.png", "frames": life.frames, "fps": life.fps, "loop": life.loop,
        "seconds": seconds(life.frames, life.fps), "pixels_per_metre": round(pixels * larger, 3), **facts, "cells": [dict(zip(CELL, cell)) for cell in facts["cells"]],
    }


def effects(program: Program, art: Path, out: Path) -> dict:
    """The sheets of every effect of a program that has a life, and `sprites.json` beside them. `art` holds the drawings."""
    parts = {part.id: part for part in program.parts}
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    for old in out.glob("sheets/*.png"):
        old.unlink()
    drawn, sheets = hashlib.sha256(), []
    for life in program.lives:
        about = parts[life.part].picture
        drawing = art / life.part / "front.png"
        drawn.update(drawing.read_bytes())
        with Image.open(drawing) as picture:
            image, facts = sheet(picture, about.size, life, program.finish_of(life.part), lean=about.turn or 0.0, seed=about.seed)
        image.save(out / facts["file"], optimize=True)
        sheets.append(facts)
    # An effect has no model. Its drawings are what its sheets were made from.
    result = {"schema_version": SCHEMA, "asset": program.asset, "revision": program.revision, "model_sha256": drawn.hexdigest(), "status": "needs_review", "sheets": sheets}
    (out / "sprites.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
