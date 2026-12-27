"""Pages for the person who decides: drawings before they become models, and the frames of finished figures that were measured to be wrong.

A third hand, a second tail or an ear tag is plain to see when a drawing is large, and nobody sees it in a small one. So every
drawing is shown at the size it has to be judged at, with every word it was made from: also those that came from the title of the
program and from what its set shares.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw

BACK, GROUND, INK, NOTE = (30, 30, 30), (106, 101, 95), (240, 240, 240), (255, 170, 90)
WIDE, HIGH = 1840, 2000  # of a page: about what a screen shows without making it smaller
TALL, LINE = 480, 13  # height of a drawing, and of a line of text
STRIP = 300  # height of a frame of a finished figure


def _cell(picture: Image.Image, title: str, notes: Sequence[str], words: str) -> Image.Image:
    """One picture with what is known about it below."""
    wide = max(330, picture.width + 12)
    rows = [(line, ink) for text, ink in [(title, INK), *((note, NOTE) for note in notes), (words, (190, 190, 190))] for line in textwrap.wrap(text, wide // 6)]
    cell = Image.new("RGB", (wide, picture.height + 10 + LINE * len(rows)), GROUND)
    cell.paste(picture, ((wide - picture.width) // 2, 4), picture if picture.mode == "RGBA" else None)
    pen = ImageDraw.Draw(cell)
    pen.rectangle((0, picture.height + 6, wide, cell.height), fill=BACK)
    for i, (line, ink) in enumerate(rows):
        pen.text((4, picture.height + 7 + LINE * i), line, fill=ink, font_size=11)
    return cell


def _pages(cells: list[Image.Image], out: Path, name: str) -> list[str]:
    """Lay the cells out in rows on as many pages as they need. Pages of an earlier look under this name are taken away."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{name}_*.jpg"):
        if old.stem[len(name) + 1:].isdigit():
            old.unlink()
    rows: list[list[Image.Image]] = []
    for cell in cells:
        if not rows or sum(c.width + 8 for c in rows[-1]) + cell.width > WIDE:
            rows.append([])
        rows[-1].append(cell)
    pages: list[list[list[Image.Image]]] = []
    for row in rows:
        tall = max(cell.height for cell in row) + 8
        if not pages or sum(max(c.height for c in r) + 8 for r in pages[-1]) + tall > HIGH:
            pages.append([])
        pages[-1].append(row)
    made = []
    for number, page in enumerate(pages, 1):
        board, y = Image.new("RGB", (max(sum(c.width + 8 for c in row) for row in page), sum(max(c.height for c in row) + 8 for row in page)), BACK), 0
        for row in page:
            x = 0
            for cell in row:
                board.paste(cell, (x, y))
                x += cell.width + 8
            y += max(cell.height for cell in row) + 8
        path = out / f"{name}_{number}.jpg"
        board.save(path, quality=90)
        made.append(str(path))
    return made


def grip_guide(source: Image.Image, grip: float, diameter: float) -> Image.Image:
    """Annotate an upright drawing. The bracket is an estimate, never an acceptance test."""
    image = source.copy()
    alpha = image.getchannel("A").point(lambda v: 255 if v >= 128 else 0)
    if not (box := alpha.getbbox()):
        return image
    left, top, right, bottom = box
    y = min(bottom - 1, round(bottom - grip * (bottom - top)))
    line = alpha.crop((0, y, image.width, y + 1)).getbbox()
    mid = (line[0] + line[2]) // 2 if line else (left + right) // 2
    radius = max(1, round(diameter * (bottom - top) / 2))
    pad = max(0, radius + 14 - min(mid, image.width - mid))
    if pad:
        image = Image.new("RGBA", (source.width + pad * 2, source.height))
        image.paste(source, (pad, 0))
        mid += pad
    pen = ImageDraw.Draw(image)
    for x in range(0, image.width, 6):
        if x + 3 < mid - radius or x > mid + radius:
            pen.line((x, y, x + 3, y), fill="#74edff", width=2)
    for x in (mid - radius, mid + radius):
        pen.line((x, y - 8, x, y + 8), fill="#ffcd52", width=2)
    return image


def drawing_notes(program, folder: Path) -> dict:
    """Review the requested grip and requirements alongside the actual drawing."""
    from .embody import FIST, sized

    def size(part):
        here = folder / part.id
        if (here / "base/front.png").is_file() and (here / "front.png").is_file():
            return sized(part, here).sculpt.size
        return part.sculpt.size

    body = next((p for p in program.parts if p.id == "body" and p.sculpt), None)
    result = {}
    for p in program.parts:
        guide = None
        if body and p.sculpt and p.id in ("weapon", "offhand") and p.kind == "rigid_held":
            guide = (p.sculpt.grip, 2 * FIST * size(body) / size(p))
        result[p.id] = (guide, [*program.facts, *p.facts])
    return result


def drawings(parts: Sequence[tuple[str, Path]], out: Path, *, checks: dict | None = None) -> list[str]:
    """Pages with these drawings, each given as its title and its folder. A folder without a drawing is left out."""
    cells = []
    for title, folder in parts:
        if not (folder / "drawing.json").is_file() or not (folder / "front.png").is_file():
            continue
        receipt = json.loads((folder / "drawing.json").read_text(encoding="utf-8"))
        guide, facts = (checks or {}).get(title, (None, []))
        views = []
        for name in receipt.get("views") or ("front",):
            with Image.open(folder / f"{name}.png") as image:
                view = image.convert("RGBA")
            size = TALL / max(view.height, view.width / 2)  # something long and flat is not shown wider than two of the others
            views.append(view.resize((max(1, round(view.width * size)), max(1, round(view.height * size))), Image.Resampling.LANCZOS))
        if guide:
            views = [grip_guide(view, *guide) for view in views]
        whole, x = Image.new("RGBA", (sum(v.width for v in views) + 16 * (len(views) - 1), max(v.height for v in views))), 0
        for view in views:
            whole.paste(view, (x, whole.height - view.height))
            x += view.width + 16
        seed = receipt.get("drawn_seed", receipt["seed"])
        notes = [f"seed {one['seed']} was refused: {one['reason']}" for one in receipt.get("refused", ())]
        if guide:
            notes.append(f"Cyan: grip {guide[0]:.0%} from base. Gold: approximate fist width.")
        notes.extend(f"Check: {fact}" for fact in facts)
        cells.append(_cell(whole, f"{title}, seed {seed}", [*notes, *([f"FAULT: {receipt['fault']}"] if "fault" in receipt else [])], receipt["prompt"]))
    return _pages(cells, out, "drawings")


def faults(folders: Sequence[Path], out: Path, settings) -> list[str]:
    """Pages with the frames that a sentence under `faults` is about: each beside the one before and the one after it, from the
    direction that shows it worst."""
    from .sheet_facts import found, frames_of

    cells = []
    for folder in folders:
        for sentence, sheet, frame in found(json.loads((folder / "sprites.json").read_text(encoding="utf-8"))["sheets"], settings):
            frames = frames_of(folder, sheet)
            row = [frames[(frame + step) % len(frames)] for step in ((-1, 0, 1) if len(frames) > 2 else range(len(frames)))]
            box = [pick(b[i] for f in row if (b := f.getbbox())) for i, pick in enumerate((min, min, max, max))]
            size = STRIP / (box[3] - box[1])
            row = [f.crop(box).resize((max(1, round((box[2] - box[0]) * size)), STRIP), Image.Resampling.LANCZOS) for f in row]
            strip = Image.new("RGBA", (sum(f.width + 8 for f in row), STRIP))
            for i, picture in enumerate(row):
                strip.paste(picture, (i * (picture.width + 8), 0), picture)
            cells.append(_cell(strip, f"{folder.name}, frame {frame} of {sheet['sheet']} from the {sheet['direction']}", [sentence], ""))
    return _pages(cells, out, "faults")
