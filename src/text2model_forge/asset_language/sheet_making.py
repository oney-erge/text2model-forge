"""Turn rendered pictures into the frames and sheets a game loads: shrink, outline, cut and pack them, and say how long each frame is shown.

What is in this file decides what a sheet looks like, so a change here renders every figure of a game again. What only looks
at finished sheets belongs into `sheet_facts`, and what Blender is asked for into `spriting`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from .finishing import VISIBLE, outlined


def _at_least(values: Sequence[float], least: float) -> list[float]:
    """The same sum in shares of at least `least` each: what is too short is raised, and the others give it in proportion.
    When there is not enough for all, everybody gets the same."""
    if least * len(values) >= sum(values):
        return [sum(values) / len(values)] * len(values)
    raised: set[int] = set()
    while True:
        left = sum(values) - least * len(raised)
        scale = left / sum(value for i, value in enumerate(values) if i not in raised)
        short = {i for i, value in enumerate(values) if i not in raised and value * scale < least}
        if not short:
            return [least if i in raised else value * scale for i, value in enumerate(values)]
        raised |= short


def seconds(frames: int, fps: float, contact: int | None = None, lasts: Sequence[float] | None = None, shortest: float = 0.0) -> list[float]:
    """How long each frame of a sheet is shown, in seconds. Together they take frames / fps, as they did at an even pace.

    `lasts` is how long the figure itself is nearest to each frame. The frames before a blow share the time up to its
    contact frame in that proportion, and those from the contact on share the rest. So the blow lands when it always
    did, and a reader that plays every frame for 1 / fps is still right about both. Without `lasts` the pace is even.

    No frame is shorter than `shortest`, as far as the time of its stretch allows: a screen that shows a new picture
    more rarely than that would leave out the very frames in which a blade passes."""
    ends, edges = [0, *([contact] if contact else []), frames], [0.0]
    for first, last in zip(ends, ends[1:]):
        # A millisecond at least, so the times of the frames always rise.
        real = [max(1e-3, value) for value in lasts[first:last]] if lasts else [1.0] * (last - first)
        real = _at_least([value / sum(real) * (last - first) for value in real], shortest * fps)
        for value in np.cumsum(real) / sum(real):
            edges.append((first + value * (last - first)) / fps)
    # The edges are rounded and not the lengths, so the sum is exact.
    edges = [round(edge, 4) for edge in edges]
    return [round(b - a, 4) for a, b in zip(edges, edges[1:])]


def canvas_of(cells: list[list]) -> tuple[int, int, int, int]:
    """How far a picture has to reach left, above, right and below of the feet to hold all these cells."""
    return tuple(max(reach) for reach in zip(*((x, y, w - x, h - y) for _, _, _, w, h, x, y in cells)))


def framed(layers: list[Image.Image], size: tuple[int, int], outline: int) -> Image.Image:
    """Shrink the figure, draw its outline and lay the streak of its blade over it."""
    frame, grow = Image.new("RGBA", size), layers[0].width // size[0]
    boxes = [box for layer in layers if (box := layer.getbbox())]
    if not boxes:
        return frame
    # Most of a frame is empty. The work is done where something shows, with room for the outline and the filters.
    # The part is square, because Pillow shrinks a tall one in another order, with slightly different edges.
    room = outline + 8
    left, top, right, low = (pick(box[i] for box in boxes) // grow for i, pick in enumerate((min, min, max, max)))
    left, top = max(0, left - room), max(0, top - room)
    side = max(right - left, low - top) + 1 + room
    part = min(side, size[0] - left), min(side, size[1] - top)
    shown = [grow * v for v in (left, top, left + part[0], top + part[1])]
    image, *above = [layer.crop(shown).resize(part, Image.Resampling.LANCZOS) for layer in layers]
    if outline:
        image = outlined(image, outline)
    for streak in above:
        image = Image.alpha_composite(image, streak)
    frame.paste(image, (left, top))
    return frame


def moment(folder: Path, pictures: list[dict], canvas: tuple[int, int, int, int], grow: int, outline: int, turns: Sequence[str], marks: dict | None = None) -> dict:
    """One moment from every direction, out of the pictures that Blender left in `folder`, each with several directions in it.
    A streak is a second picture, with the same directions in it. `marks` is the picture of its masks."""
    files, (left, above, right, below) = {}, canvas
    size = round((left + right) / grow), round((above + below) / grow)
    for name in {name for cells in (*pictures, marks or {}) for name, *_ in cells.values()}:
        with Image.open(folder / name) as image:
            files[name] = image.convert("RGBA")

    def cut(name, x, y, width, height, *feet):
        """One direction, with its feet where they are in every other frame of the action."""
        cell = files[name].crop((x, y, x + width, y + height))
        edges = [round(v) for v in (feet[0] - left, feet[1] - above, feet[0] + right, feet[1] + below)]
        return cell if edges == [0, 0, width, height] else cell.crop(edges)

    def marked(turn):
        """How much of each pixel belongs to the parts of a color. Where nothing is, it is black."""
        shown = cut(*marks[turn])
        return Image.composite(shown.convert("RGB"), Image.new("RGB", shown.size), shown.getchannel("A")).resize(size, Image.Resampling.BOX)

    return {turn: (framed([cut(*cells[turn]) for cells in pictures], size, outline), marked(turn) if marks else None) for turn in turns}


def _shelves(sizes: list[tuple[int, int]], width: int) -> tuple[list[tuple[int, int]], int]:
    """A place for every cell, in rows with the tall ones first, and the height of all rows."""
    places, x, y, row = [(0, 0)] * len(sizes), 0, 0, 0
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i][1]):
        if x + sizes[i][0] > width:
            x, y, row = 0, y + row, 0
        places[i] = x, y
        x, row = x + sizes[i][0], max(row, sizes[i][1])
    return places, y + row


def pack(frames: list[Image.Image], pivot: tuple[float, float], limits: tuple[int, ...]) -> tuple[Image.Image, dict]:
    """Cut every frame to what it shows and lay the cells close together. Each cell says where the ground under the
    figure is, so one wide swing takes no room in the frames beside it."""
    width, height = frames[0].size
    boxes = [f.getchannel("A").point(lambda v: 255 * (v > VISIBLE)).getbbox() for f in frames]
    if not any(boxes):
        raise ValueError("nothing is visible; check the camera's height")
    if any(b and (b[0] <= 0 or b[1] <= 0 or b[2] >= width or b[3] >= height) for b in boxes):
        raise ValueError("the figure is cut off at the edge of the picture; give the camera a larger view")
    # Two clear pixels on every side, so neighbours never bleed into each other. An empty frame has a small clear cell.
    cells = [(max(0, b[0] - 2), max(0, b[1] - 2), min(width, b[2] + 2), min(height, b[3] + 2)) if b else (0, 0, 4, 4) for b in boxes]
    sizes = [(c[2] - c[0], c[3] - c[1]) for c in cells]
    for limit in limits:
        # Multiples of four stay compressible on every platform.
        tries = [(wide * tall, max(wide, tall), wide) for wide in range(math.ceil(max(w for w, _ in sizes) / 4) * 4, limit + 1, 16)
                 if (tall := math.ceil(_shelves(sizes, wide)[1] / 4) * 4) <= limit]
        if tries:
            break
    else:
        raise ValueError(f"{len(frames)} frames of up to {max(w for w, _ in sizes)} by {max(h for _, h in sizes)} pixels do not fit a sheet of {limits[-1]}; use fewer frames or pixels")
    area, _, wide = min(tries)
    sheet = Image.new("RGBA", (wide, area // wide))
    places, x, y = _shelves(sizes, wide)[0], *pivot
    for frame, cell, box, place in zip(frames, cells, boxes, places):
        if box:
            sheet.paste(frame.crop(cell), place)
    return sheet, {
        "size": list(sheet.size), "cells": [[*place, *size, round(x - cell[0], 3), round(y - cell[1], 3)] for place, size, cell in zip(places, sizes, cells)],
        "above_ground": round(y - min(b[1] for b in boxes if b), 2),
    }


def pack_mask(frames: list[Image.Image], facts: dict, pivot: tuple[float, float], scale: float) -> Image.Image:
    """The masks of a sheet, laid out like the sheet itself, so the same coordinates find a frame and its mask."""
    sheet = Image.new("RGB", tuple(facts["size"]))
    for frame, (x, y, width, height, *foot) in zip(frames, facts["cells"]):
        left, top = (round(a - b) for a, b in zip(pivot, foot))
        sheet.paste(frame.crop((left, top, left + width, top + height)), (x, y))
    return sheet.resize([4 * math.ceil(side * scale / 4) for side in sheet.size], Image.Resampling.BOX)
