"""Turn a compiled kit program into game sprites: directional frames, packed sheets and one manifest.

The program says what to show. `camera` fixes the angle and the scale, and each `sheet` line names a phase, a
frame count and a rate. A `view` line gives one sheet a camera of its own. The camera and the lights never move. The
figure turns, so every direction is lit from the same side of the screen, and one scale for all programs keeps their
relative sizes true. A program without
sheets, such as a set, gives one still picture for each direction.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageStat

from ..paths import as_written, resource_root
from ..settings import resolve_settings
from .finishing import outlined, portrait
from .material import linear_rgb
from .program import Camera, Program, Sheet
from .sculpting import facing

# Turned about the up axis by this many degrees, a figure faces that way. South faces the camera.
YAW = {"south": 0, "southeast": 45, "east": 90, "northeast": 135, "north": 180, "northwest": -135, "west": -90, "southwest": -45}
TURNS = {1: ("south",), 4: ("south", "east", "north", "west"), 8: tuple(YAW)}
TRAVEL = ("walk", "run", "march")
VISIBLE = 8
# What a cell says about a frame: where it is in its sheet, and where the ground under the figure is in it.
CELL = ("x", "y", "width", "height", "foot_x", "foot_y")
BACKDROP = (58, 56, 46)  # behind a quick look
# The manifest says how long each frame lasts and what was measured on its sheets since 4.
SCHEMA = 4
HELD = ("rigid_held", "rigid_mounted")


def times(phase: dict, sheet: Sheet) -> list[float]:
    """Clip times of one sheet at an even pace. A loop leaves out its last frame, which repeats the first.

    For an action that plays once only the ends of its `spans` are final. The frames between them go to where the
    figure moves, which is known when the model stands in Blender (`spread` in render_program_sprites.py)."""
    start, end, n = phase["start_s"], phase["end_s"], sheet.frames
    length = end - start
    if phase["action"] in TRAVEL:
        # One gait cycle from the middle, clear of the first and last strides.
        whole = phase.get("cycles") or phase["steps"] / 2
        cycle = length / whole
        first = start + cycle * max(0, math.floor((whole - 1) / 2))
        return [first + cycle * i / n for i in range(n)]
    if sheet.loop:
        return [start + length * i / n for i in range(n)]
    if sheet.contact is None:
        # The rest pose at both ends of a reaction is left out, but a fall has to end where it lands.
        lead, tail = (0.0, 1.0) if phase["action"] == "fall" else (0.06, 0.94)
        return [start + length * (lead + (tail - lead) * i / max(1, n - 1)) for i in range(n)]
    # The blow lands on its own frame. The wind-up and the recovery share the others.
    blow, k = phase["contact_s"], sheet.contact
    lead = start + 0.22 * (blow - start)
    tail = blow + 0.93 * (end - blow)
    after = max(1, n - k - 1)
    return [lead + (blow - lead) * i / k for i in range(k)] + [blow + (tail - blow) * (i / after) ** 1.15 for i in range(n - k)]


def spans(phase: dict, sheet: Sheet) -> list[list[int]]:
    """The stretches of a sheet whose frames go to where the figure moves, each from its first frame to its last.

    A cycle keeps its even pace, since it is played round and round. In a blow the frame on which it lands stays, so
    the wind-up and the recovery are a stretch each."""
    if sheet.loop or phase["action"] in TRAVEL:
        return []
    ends = [0, *([sheet.contact] if sheet.contact else []), sheet.frames - 1]
    return [[first, last] for first, last in zip(ends, ends[1:]) if last - first > 1]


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


def plan(program: Program, report: dict) -> list[dict]:
    """What Blender has to render, in order."""
    if not program.camera:
        raise ValueError("add a camera line first: camera ELEVATION PIXELS_PER_METRE")
    if not program.sheets:
        return [{"name": "still", "action": "still", "times": [0.0], "spans": [], "travel": False, "start_z": 0.0, "fps": 1.0, "loop": False, "contact": None}]
    phases, out = {p["phase"]: p for p in report["intervals"]}, []
    for sheet in program.sheets:
        phase = phases[sheet.phase]
        if sheet.contact is not None and "contact_s" not in phase:
            raise ValueError(f"{sheet.id} asks for a contact frame, but {sheet.phase} strikes nothing")
        # Only what cuts leaves a streak, and only while it swings.
        swing = {"swing": [phase["start_s"], phase["end_s"]]} if program.trail and phase["action"] == "swing" else {}
        out.append({
            **swing, "name": sheet.id, "action": phase["action"], "times": times(phase, sheet), "spans": spans(phase, sheet), "travel": phase["action"] in TRAVEL,
            "start_z": phase["start_z"], "fps": sheet.fps, "loop": sheet.loop, "contact": sheet.contact,
        })
    return out


def _seen(camera: Camera, grow: int, largest: int) -> dict:
    """What Blender needs to know about a camera. Without a size the picture fits the figure."""
    size = [grow * 2 * round(m * camera.pixels / 2) for m in (camera.width, camera.height)] if camera.width else None
    if size and max(size) > largest:
        raise ValueError("the picture is too large; use fewer pixels per metre or a smaller view")
    return {"size": size, "up": camera.up, "pixels": camera.pixels * grow, "elevation": camera.elevation, "room": camera.outline + 3, "turns": {name: YAW[name] for name in TURNS[camera.directions]}}


def _lamps(program: Program, settings) -> dict:
    """The lamps of the program's mood. Without a light line it is day."""
    mood, strength = (program.light.mood, program.light.strength) if program.light else ("day", 1.0)
    lamps = settings.get(f"sprites.light.{mood}")
    dim = lambda lamp: {**lamp, "strength": strength * lamp["strength"]}  # noqa: E731
    return {"sky": dim(lamps["sky"]), "suns": [dim(lamps[name]) for name in ("key", "fill", "rim")]}


def _trail(program: Program) -> dict:
    """What leaves a streak: everything a hand strikes with."""
    if not program.trail:
        return {}
    parts = [p.id for p in program.parts if p.kind == "rigid_held" and p.id != "bow"]
    return {"trail": {"parts": parts, "color": linear_rgb(program.trail.paint), "seconds": program.trail.seconds, "strength": program.trail.strength}}


def _masks(program: Program) -> dict:
    """The color that marks each part. A piece of skin takes that of the skin it belongs to; what is held and not named stays black."""
    if not program.masks:
        return {}
    named = {name: [float(mask.channel == color) for color in ("red", "green", "blue")] for mask in program.masks for name in mask.parts}
    parts = {part.id: part for part in program.parts}

    def color(part):
        whole = parts.get(part.parent) if part.kind == "skin" else None
        return named.get(part.id) or (color(whole) if whole else [0.0, 0.0, 0.0])

    return {"masks": {part.id: color(part) for part in program.parts}}


def _held(program: Program) -> dict:
    """What the figure holds or wears on an arm. How much of each is seen is measured in every frame."""
    parts = [part.id for part in program.parts if part.kind in HELD]
    return {"held": parts} if parts else {}


def steps(frames: Sequence[Image.Image], loop: bool) -> list[float]:
    """The share of the figure that changes from each frame to the next, and in a loop from the last to the first.

    The frames have one size and the feet at one place. A pixel that the figure enters or leaves counts whole, one
    that only changes its shade counts by how much."""
    seen = [frame.convert("RGBa").split() for frame in frames]
    solid = [ImageStat.Stat(bands[3]).sum[0] for bands in seen]
    found = []
    for i in range(len(frames) - (not loop)):
        j = (i + 1) % len(frames)
        change = None
        for a, b in zip(seen[i], seen[j]):
            band = ImageChops.difference(a, b)
            change = band if change is None else ImageChops.lighter(change, band)
        found.append(round(2 * ImageStat.Stat(change).sum[0] / max(1.0, solid[i] + solid[j]), 4))
    return found


def _usual(moved: Sequence[float]) -> float:
    """The usual step of a sheet: the middle one of those in which anything moves."""
    real = [step for step in moved if step > 0]
    return float(np.median(real)) if real else 0.0


def _equal(moved: Sequence[float], frames: int, same: float) -> list[int]:
    """The longest row of frames that hardly differ: each step in it is at most `same` of the usual one. A loop goes
    on from its last frame to its first."""
    least, best, row = same * _usual(moved), [], []
    # Twice round a loop, so a row that runs over its end is found whole.
    for i in range(len(moved) * (2 if len(moved) == frames else 1)):
        row = [*(row or [i % frames]), (i + 1) % frames] if moved[i % len(moved)] <= least else []
        best = row[:frames] if len(row) > len(best) else best
    return best


def measured(frames: Sequence[Image.Image], loop: bool, same: float) -> dict:
    """What a sheet shows of its motion: every step, the largest one beside the usual one, and how many frames in a
    row are equal."""
    moved = steps(frames, loop)
    usual, most = _usual(moved), int(np.argmax(moved)) if moved else 0
    return {
        "steps": moved, "largest_step": round(moved[most] / usual, 2) if usual else 0.0, "largest_step_at": (most + 1) % len(frames),
        "equal_frames": max(1, len(_equal(moved, len(frames), same))),
    }


def shares(counts: Sequence[int], asked: int) -> dict:
    """How much of a held part each frame shows, beside the frame of this sheet and direction that shows most of it.
    `most` is that frame's share of the points that were asked about."""
    most = max(counts, default=0)
    return {"most": round(most / max(1, asked), 3), "share": [round(count / most, 3) if most else 0.0 for count in counts]}


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _rows(frames: Sequence[int]) -> str:
    """Frames as a reader says them: frame 4, frames 6 to 10, frames 2 and 3 and 6 to 10."""
    rows = []
    for frame in frames:
        if rows and rows[-1][1] == frame - 1:
            rows[-1][1] = frame
        else:
            rows.append([frame, frame])
    said = [str(first) if first == last else f"{first} {'and' if last == first + 1 else 'to'} {last}" for first, last in rows]
    return f"frame{'' if len(frames) == 1 else 's'} {_listed(said)}"


def faults(sheets: Sequence[dict], settings) -> list[str]:
    """What a person should look at before a figure goes into a game, in plain sentences. One sentence names every
    direction that shows the same fault of a sheet."""
    hidden, jump, same = (settings.get(f"sprites.{name}") for name in ("hidden", "jump", "same"))
    found: dict[tuple, list[str]] = {}
    for sheet in sheets:
        name, said = sheet["sheet"], []
        for part in sheet.get("seen", ()):
            gone = [i for i, share in enumerate(part["share"]) if share < hidden]
            if len(gone) == len(part["share"]):
                said.append(f"the {part['part']} is never seen")
            elif gone:
                # One frame can be most of an action: the pose after a blow is held, and it is one picture now.
                held = f", for {sum(sheet['seconds'][i] for i in gone):.2f} of {sum(sheet['seconds']):.2f} seconds" if sheet.get("seconds") else ""
                said.append(f"the {part['part']} is hidden in {_rows(gone)}{held}")
        if sheet["largest_step"] > jump:
            said.append(f"the figure jumps into frame {sheet['largest_step_at']}")
        if sheet["equal_frames"] > 1:
            said.append(f"{_rows(sorted(_equal(sheet['steps'], sheet['frames'], same)))} are equal")
        for sentence in said:
            found.setdefault((name, sentence), []).append(sheet)
    out = []
    for (name, sentence), where in found.items():
        turns = [sheet["direction"] for sheet in where]
        everywhere = len(turns) > 1 and len(turns) == sum(sheet["sheet"] == name for sheet in sheets)
        worst = f", {'up to ' if len(where) > 1 else ''}{max(sheet['largest_step'] for sheet in where):g} times its usual step" if "jumps" in sentence else ""
        out.append(f"{name}, {'all directions' if everywhere else _listed(turns)}: {sentence}{worst}")
    return out


def _canvas(cells: list[list]) -> tuple[int, int, int, int]:
    """How far a picture has to reach left, above, right and below of the feet to hold all these cells."""
    return tuple(max(reach) for reach in zip(*((x, y, w - x, h - y) for _, _, _, w, h, x, y in cells)))


def _finish(layers: list[Image.Image], size: tuple[int, int], outline: int) -> Image.Image:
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


def _pack_mask(frames: list[Image.Image], facts: dict, pivot: tuple[float, float], scale: float) -> Image.Image:
    """The masks of a sheet, laid out like the sheet itself, so the same coordinates find a frame and its mask."""
    sheet = Image.new("RGB", tuple(facts["size"]))
    for frame, (x, y, width, height, *foot) in zip(frames, facts["cells"]):
        left, top = (round(a - b) for a, b in zip(pivot, foot))
        sheet.paste(frame.crop((left, top, left + width, top + height)), (x, y))
    return sheet.resize([4 * math.ceil(side * scale / 4) for side in sheet.size], Image.Resampling.BOX)


def _placed(report: dict, camera, pivot: tuple[float, float], yaw: float) -> dict:
    """Where every set piece of a scene is in the picture: its foot and its top, in pixels from the top left corner. Its shape and
    its color say what it is, so a game can light every lamp in its own color."""
    turn, tilt = math.radians(yaw), math.radians(camera.elevation)
    spots = []
    for piece in report.get("generated", []):
        for x, z, height in piece.get("stands", []):
            right, near = x * math.cos(turn) + z * math.sin(turn), z * math.cos(turn) - x * math.sin(turn)
            foot = [pivot[0] + right * camera.pixels, pivot[1] + near * math.sin(tilt) * camera.pixels]
            top = [foot[0], foot[1] - height * math.cos(tilt) * camera.pixels]
            spots.append({**{name: piece[name] for name in ("part", "shape", "paint")}, "foot": [round(v, 1) for v in foot], "top": [round(v, 1) for v in top]})
    return {"placed": spots} if spots else {}


def _body(joints: dict) -> dict:
    """The figure without its weapon. The shares let a set be compared, whatever the size of each figure."""
    height = joints["height"]
    return {"body_m": height, "proportions": {"head": round(1 - joints["neck"][0] / height, 4), "shoulders": round(2 * joints["shoulder"][0] / height, 4)}}


def _look(out: Path, sheets: list[dict]) -> Path:
    """One picture of these sheets: a row for each direction, the frames side by side with the feet on one line."""
    rows = []
    for sheet in sheets:
        cells = np.array([[round(cell[name]) for name in CELL] for cell in sheet["cells"]])
        left, above = cells[:, 4].max(), cells[:, 5].max()
        size = int(left + (cells[:, 2] - cells[:, 4]).max()), int(above + (cells[:, 3] - cells[:, 5]).max())
        row = Image.new("RGB", (size[0] * len(cells), size[1]), BACKDROP)
        with Image.open(out / sheet["file"]) as image:
            for i, (x, y, width, height, foot, ground) in enumerate(cells.tolist()):
                frame = image.crop((x, y, x + width, y + height)).convert("RGBA")
                row.paste(frame, (i * size[0] + int(left) - foot, int(above) - ground), frame)
        rows.append(row)
    picture, y = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), BACKDROP), 0
    for row in rows:
        picture.paste(row, (0, y))
        y += row.height
    picture.save(out / "look.png")
    return out / "look.png"


def _made_from(job: dict, model: bytes, script: Path) -> str:
    """Everything a set of sheets depends on: what Blender is asked, the model, and the code that renders and packs."""
    code = [as_written(script), as_written(Path(__file__)), as_written(Path(__file__).with_name("finishing.py"))]
    return hashlib.sha256(b"".join(hashlib.sha256(piece).digest() for piece in (json.dumps(job, sort_keys=True).encode(), model, *code))).hexdigest()


def sprites(program: Program, model: bytes, report: dict, out: Path, *, blender: Path | None = None, only: Sequence[str] = (),
            art: Path | None = None, reuse: bool = False) -> dict:
    """Render and pack `model`, which was compiled from `program`. `out` must be new or a folder this command made.

    `only` names the sheets to render while an action is worked on. The manifest then says that the others are missing.
    `art` holds the drawings, for a portrait. With `reuse`, sheets that were made from exactly the same model, request and
    code are left as they are."""
    if program.portrait and not art:
        raise ValueError("a portrait is cut from the drawing of the body; pass the folder of program sculpt")
    job = plan(program, report)
    if unknown := sorted(set(only) - {entry["name"] for entry in job}):
        raise ValueError(f"the program has no sheet {', '.join(unknown)}; it has {', '.join(entry['name'] for entry in job)}")
    missing = [entry["name"] for entry in job if only and entry["name"] not in only]
    job = [entry for entry in job if entry["name"] not in missing]
    settings, camera = resolve_settings(), program.camera
    manifest = out / "sprites.json"
    # The manifest comes last. After a failure, the job and the model tell whose folder it is.
    ours = manifest.is_file() or all((out / name).is_file() for name in ("job.json", "model.json", "model.glb"))
    if out.exists() and any(out.iterdir()) and not ours:
        raise ValueError(f"{out} holds other files; use a new folder")
    grow = settings.get("sprites.supersample")
    largest, own = settings.get("sprites.largest_render"), {s.id: s.view for s in program.sheets if s.view}
    seen_by = _seen(camera, grow, largest)
    job = [{**entry, "view": _seen(own[entry["name"]], grow, largest)} if entry["name"] in own else entry for entry in job]
    script = resource_root() / "blender" / "render_program_sprites.py"
    asked = {
        **seen_by, "grow": grow, "largest": largest, "most": settings.get("sprites.picture_pixels"), "samples": settings.get("sprites.samples"), "shadow_steps": settings.get("sprites.shadow_steps"), "light": _lamps(program, settings), **_trail(program), **_masks(program),
        "moments_between": settings.get("sprites.moments_between"), **({**_held(program), "seen_points": settings.get("sprites.seen_points")} if settings.get("sprites.seen_points") else {}), "sheets": job,
    }
    made_from = _made_from({**asked, "portrait": program.portrait, "mask_scale": settings.get("sprites.mask_scale"), "limits": [settings.get("sprites.preferred_sheet"), settings.get("sprites.largest_sheet")], "faults": [settings.get(f"sprites.{name}") for name in ("hidden", "jump", "same", "shortest")]}, model, script)
    if reuse and not only and manifest.is_file():
        before = json.loads(manifest.read_text(encoding="utf-8"))
        files = [before.get("portrait"), *(name for sheet in before["sheets"] for name in (sheet["file"], sheet.get("mask")))]
        if before.get("made_from") == made_from and all((out / name).is_file() for name in files if name):
            return {k: v for k, v in before.items() if k != "sheets"} | {"sheets": len(before["sheets"]), "manifest": str(manifest), "reused": True}
    out.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)
    shutil.rmtree(out / "frames", ignore_errors=True)
    for old in (*out.glob("sheets/*.png"), *out.glob("masks/*.png")):
        old.unlink()
    (out / "model.glb").write_bytes(model)
    (out / "model.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "job.json").write_text(json.dumps(asked, indent=2) + "\n", encoding="utf-8")
    from .build_review import _blender

    # A Mac has only Metal.
    for graphics in [[]] if sys.platform == "darwin" else [["--gpu-backend", name] for name in settings.get("sprites.graphics")]:
        done = subprocess.run(
            [str(blender or _blender()), "-b", *graphics, "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--", str(out.resolve())],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=settings.get("sprites.timeout_seconds"),
        )
        # After its first picture a failure has another reason.
        if not done.returncode or any((out / "frames").glob("*")):
            break
    (out / "render.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode:
        raise ValueError(f"Blender failed, see {out / 'render.log'}: {(done.stderr or done.stdout).strip()[-300:]}")
    seen = json.loads((out / "rendered.json").read_text(encoding="utf-8"))
    limits = (settings.get("sprites.preferred_sheet"), settings.get("sprites.largest_sheet"))
    (out / "sheets").mkdir(exist_ok=True)
    if program.masks:
        (out / "masks").mkdir(exist_ok=True)

    def finish(pictures, canvas, camera, marks=None):
        """One moment from every direction. A streak is a second picture, with the same directions in it. `marks` is the picture of its masks."""
        files, (left, above, right, below) = {}, canvas
        size = round((left + right) / grow), round((above + below) / grow)
        for name in {name for cells in (*pictures, marks or {}) for name, *_ in cells.values()}:
            with Image.open(out / "frames" / name) as image:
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

        return {turn: (_finish([cut(*cells[turn]) for cells in pictures], size, camera.outline), marked(turn) if marks else None) for turn in TURNS[camera.directions]}

    def sheet(entry, turn, frames, canvas, camera):
        frames, marks = zip(*frames)
        # The point on the ground under the figure, from the top left corner of a frame.
        pivot = canvas[0] / grow, canvas[1] / grow
        name = f"sheets/{entry['name']}_{turn}.png"
        if program.sheets:
            image, facts = pack(frames, pivot, limits)
        else:
            image = frames[0]
            facts = {"size": list(image.size), "cells": [[0, 0, *image.size, *(round(p, 3) for p in pivot)]], **_placed(report, camera, pivot, YAW[turn])}
        image.save(out / name, optimize=True)
        if program.masks:
            facts["mask"] = f"masks/{entry['name']}_{turn}.png"
            _pack_mask(marks, facts, pivot, settings.get("sprites.mask_scale")).save(out / facts["mask"], optimize=True)
        covered = [{"part": part, **shares(counts[turn], seen.get("seen_points", 0))} for part, counts in seen.get("seen", {}).get(entry["name"], {}).items()]
        return {
            "sheet": entry["name"], "direction": turn, "file": name, "frames": len(frames), "fps": entry["fps"], "loop": entry["loop"],
            "seconds": seconds(len(frames), entry["fps"], entry["contact"], seen.get("lasts", {}).get(entry["name"]), settings.get("sprites.shortest")),
            **({"contact": entry["contact"]} if entry["contact"] is not None else {}), **({"pixels_per_metre": camera.pixels, "elevation": camera.elevation} if entry["name"] in own else {}),
            **facts, "cells": [dict(zip(CELL, cell)) for cell in facts["cells"]], **{key: seen[key][entry["name"]][turn] for key in ("launch_m", "tip_m") if entry["name"] in seen.get(key, {})},
            **measured(frames, entry["loop"], settings.get("sprites.same")), **({"seen": covered} if covered else {}),
        }

    # Pillow lets go of the interpreter while it shrinks and compresses, so threads are enough.
    sheets = []
    with ThreadPoolExecutor() as pool:
        for entry in job:
            shown, eye = seen["frames"][entry["name"]], own.get(entry["name"], camera)
            canvas = _canvas([cell for pictures in shown for cells in pictures for cell in cells.values()])
            moments = list(pool.map(lambda pictures, marks: finish(pictures, canvas, eye, marks), shown, seen.get("masks", {}).get(entry["name"], [None] * len(shown))))  # noqa: B023
            sheets += pool.map(lambda turn: sheet(entry, turn, [moment[turn] for moment in moments], canvas, eye), TURNS[eye.directions])  # noqa: B023
    face = {}
    if program.portrait:
        body = next(p for p in program.parts if p.kind == "skin" and p.sculpt)
        drawing = art / body.id / f"{facing(program, body)}.png"
        if not drawing.is_file():
            raise ValueError(f"a portrait is cut from the drawing that shows the face, and {drawing} is missing; draw the sides (sculpt.side_keep above 0)")
        portrait(drawing, report["joints"], program.portrait).save(out / "portrait.png", optimize=True)
        face = {"portrait": "portrait.png"}
    result = {
        "schema_version": SCHEMA, "asset": program.asset, "revision": program.revision, "model_sha256": hashlib.sha256(model).hexdigest(), **({} if only else {"made_from": made_from}),
        "status": "needs_review", "blender": seen["blender"], "pixels_per_metre": camera.pixels, "elevation": camera.elevation,
        # Without the weapon, for a name plate or a health bar.
        **(_body(report["joints"]) if "joints" in report else {}), **({"masks": {m.channel: m.parts for m in program.masks}} if program.masks else {}), **({"missing": missing} if missing else {}), **face,
        # What a person should look at. A build goes on whatever stands here.
        "faults": faults(sheets, settings), "sheets": sheets,
    }
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # The sheets hold every finished frame. The raw ones take hundreds of megabytes for one fighter.
    shutil.rmtree(out / "frames")
    look = {"look": str(_look(out, sheets))} if only else {}
    return {k: v for k, v in result.items() if k != "sheets"} | {"sheets": len(sheets), "manifest": str(manifest), **look}
