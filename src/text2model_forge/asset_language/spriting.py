"""Turn a compiled kit program into game sprites: directional frames, packed sheets and one manifest.

The program says what to show. `camera` fixes the angle and the scale, and each `sheet` line names a phase, a
frame count and a rate. The camera and the lights never move. The figure turns, so every direction is lit from
the same side of the screen, and one scale for all programs keeps their relative sizes true. A program without
sheets, such as a set, gives one still picture for each direction.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageFilter

from ..paths import resource_root
from ..settings import resolve_settings
from .material import linear_rgb
from .program import Program, Sheet

# Turned about the up axis by this many degrees, a figure faces that way. South faces the camera.
YAW = {"south": 0, "southeast": 45, "east": 90, "northeast": 135, "north": 180, "northwest": -135, "west": -90, "southwest": -45}
TURNS = {1: ("south",), 4: ("south", "east", "north", "west"), 8: tuple(YAW)}
TRAVEL = ("walk", "run", "march")
OUTLINE = (26, 18, 16)
VISIBLE = 8


def times(phase: dict, sheet: Sheet) -> list[float]:
    """Clip times of one sheet. A loop leaves out its last frame, which repeats the first."""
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


def plan(program: Program, report: dict) -> list[dict]:
    """What Blender has to render, in order."""
    if not program.camera:
        raise ValueError("add a camera line first: camera ELEVATION PIXELS_PER_METRE")
    if not program.sheets:
        return [{"name": "still", "action": "still", "times": [0.0], "travel": False, "start_z": 0.0, "fps": 1.0, "loop": False, "contact": None}]
    phases, out = {p["phase"]: p for p in report["intervals"]}, []
    for sheet in program.sheets:
        phase = phases[sheet.phase]
        if sheet.contact is not None and "contact_s" not in phase:
            raise ValueError(f"{sheet.id} asks for a contact frame, but {sheet.phase} strikes nothing")
        # Only what cuts leaves a streak, and only while it swings.
        swing = {"swing": [phase["start_s"], phase["end_s"]]} if program.trail and phase["action"] == "swing" else {}
        out.append({
            **swing, "name": sheet.id, "action": phase["action"], "times": times(phase, sheet), "travel": phase["action"] in TRAVEL,
            "start_z": phase["start_z"], "fps": sheet.fps, "loop": sheet.loop, "contact": sheet.contact,
        })
    return out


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
        rim = Image.new("RGBA", part, (*OUTLINE, 255))
        rim.putalpha(image.getchannel("A").filter(ImageFilter.MaxFilter(2 * outline + 1)).filter(ImageFilter.GaussianBlur(0.5)))
        image = Image.alpha_composite(rim, image)
    for streak in above:
        image = Image.alpha_composite(image, streak)
    frame.paste(image, (left, top))
    return frame


def pack(frames: list[Image.Image], pivot: tuple[float, float], limits: tuple[int, ...]) -> tuple[Image.Image, dict]:
    """Crop frames to what they cover together and lay them out in rows. The pivot stays on the ground under the figure."""
    width, height = frames[0].size
    boxes = [b for f in frames if (b := f.getchannel("A").point(lambda v: 255 * (v > VISIBLE)).getbbox())]
    if not boxes:
        raise ValueError("nothing is visible; check the camera's height")
    if any(b[0] <= 0 or b[1] <= 0 or b[2] >= width or b[3] >= height for b in boxes):
        raise ValueError("the figure is cut off at the edge of the picture; give the camera a larger view")
    x, y = pivot
    low = [max(0, min(*(b[i] for b in boxes), int(p)) - 2) for i, p in ((0, x), (1, y))]
    high = [min(s, max(*(b[i + 2] for b in boxes), int(p) + 1) + 2) for i, p, s in ((0, x, width), (1, y, height))]
    # Multiples of four stay compressible on every platform.
    cell = [math.ceil((b - a) / 4) * 4 for a, b in zip(low, high)]
    low = [max(0, min(a, s - c)) for a, c, s in zip(low, cell, (width, height))]
    for limit in limits:
        columns = max(1, min(len(frames), limit // cell[0]))
        rows = math.ceil(len(frames) / columns)
        if columns * cell[0] <= limit and rows * cell[1] <= limit:
            break
    else:
        raise ValueError(f"{len(frames)} frames of {cell[0]} by {cell[1]} pixels do not fit a sheet of {limits[-1]}; use fewer frames or pixels")
    sheet = Image.new("RGBA", (columns * cell[0], rows * cell[1]))
    for i, frame in enumerate(frames):
        sheet.paste(frame.crop((low[0], low[1], low[0] + cell[0], low[1] + cell[1])), (i % columns * cell[0], i // columns * cell[1]))
    return sheet, {
        "cell": cell, "columns": columns, "pivot": [round(x - low[0], 3), round(y - low[1], 3)],
        "above_ground": round(y - min(b[1] for b in boxes), 2),
    }


def _placed(report: dict, camera, pivot: tuple[float, float], yaw: float) -> dict:
    """Where every set piece of a scene is in the picture: its foot and its top, in pixels from the top left corner."""
    turn, tilt = math.radians(yaw), math.radians(camera.elevation)
    spots = []
    for piece in report.get("generated", []):
        for x, z, height in piece.get("stands", []):
            right, near = x * math.cos(turn) + z * math.sin(turn), z * math.cos(turn) - x * math.sin(turn)
            foot = [pivot[0] + right * camera.pixels, pivot[1] + near * math.sin(tilt) * camera.pixels]
            top = [foot[0], foot[1] - height * math.cos(tilt) * camera.pixels]
            spots.append({"part": piece["part"], "foot": [round(v, 1) for v in foot], "top": [round(v, 1) for v in top]})
    return {"placed": spots} if spots else {}


def _body(joints: dict) -> dict:
    """The figure without its weapon. The shares let a set be compared, whatever the size of each figure."""
    height = joints["height"]
    return {"body_m": height, "proportions": {"head": round(1 - joints["neck"][0] / height, 4), "shoulders": round(2 * joints["shoulder"][0] / height, 4)}}


def sprites(program: Program, model: bytes, report: dict, out: Path, *, blender: Path | None = None) -> dict:
    """Render and pack `model`, which was compiled from `program`. `out` must be new or a folder this command made."""
    job = plan(program, report)
    settings, camera = resolve_settings(), program.camera
    manifest = out / "sprites.json"
    if out.exists() and any(out.iterdir()) and not manifest.is_file():
        raise ValueError(f"{out} holds other files; use a new folder")
    grow = settings.get("sprites.supersample")
    largest, view = settings.get("sprites.largest_render"), {}
    if camera.width:
        size = [grow * 2 * round(m * camera.pixels / 2) for m in (camera.width, camera.height)]
        if max(size) > largest:
            raise ValueError("the picture is too large; use fewer pixels per metre or a smaller view")
        view = {"size": size, "up": camera.up}
    out.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)
    shutil.rmtree(out / "frames", ignore_errors=True)
    for old in out.glob("sheets/*.png"):
        old.unlink()
    (out / "model.glb").write_bytes(model)
    (out / "model.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    turns, light = TURNS[camera.directions], _lamps(program, settings)
    (out / "job.json").write_text(json.dumps({
        **view, "pixels": camera.pixels * grow, "elevation": camera.elevation, "grow": grow, "room": camera.outline + 3,
        "largest": largest, "most": settings.get("sprites.picture_pixels"), "samples": settings.get("sprites.samples"), "shadow_steps": settings.get("sprites.shadow_steps"), "light": light, "turns": {name: YAW[name] for name in turns}, **_trail(program), "sheets": job,
    }, indent=2) + "\n", encoding="utf-8")
    from .build_review import _blender

    script = resource_root() / "blender" / "render_program_sprites.py"
    done = subprocess.run(
        [str(blender or _blender()), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--", str(out.resolve())],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=settings.get("sprites.timeout_seconds"),
    )
    (out / "render.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode:
        raise ValueError(f"Blender failed, see {out / 'render.log'}: {(done.stderr or done.stdout).strip()[-300:]}")
    seen = json.loads((out / "rendered.json").read_text(encoding="utf-8"))
    limits = (settings.get("sprites.preferred_sheet"), settings.get("sprites.largest_sheet"))
    (out / "sheets").mkdir(exist_ok=True)

    def finish(pictures, canvas):
        """One moment from every direction. A streak is a second picture, with the same directions in it."""
        files, (left, above, right, below) = {}, canvas
        size = round((left + right) / grow), round((above + below) / grow)
        for name in {name for cells in pictures for name, *_ in cells.values()}:
            with Image.open(out / "frames" / name) as image:
                files[name] = image.convert("RGBA")

        def cut(name, x, y, width, height, *feet):
            """One direction, with its feet where they are in every other frame of the action."""
            cell = files[name].crop((x, y, x + width, y + height))
            edges = [round(v) for v in (feet[0] - left, feet[1] - above, feet[0] + right, feet[1] + below)]
            return cell if edges == [0, 0, width, height] else cell.crop(edges)

        return {turn: _finish([cut(*cells[turn]) for cells in pictures], size, camera.outline) for turn in turns}

    def sheet(entry, turn, frames, canvas):
        # The point on the ground under the figure, from the top left corner of a frame.
        pivot = canvas[0] / grow, canvas[1] / grow
        name = f"sheets/{entry['name']}_{turn}.png"
        if program.sheets:
            image, facts = pack(frames, pivot, limits)
        else:
            image, facts = frames[0], {"cell": list(frames[0].size), "columns": 1, "pivot": [round(p, 3) for p in pivot], **_placed(report, camera, pivot, YAW[turn])}
        image.save(out / name, optimize=True)
        return {
            "sheet": entry["name"], "direction": turn, "file": name, "frames": len(frames), "fps": entry["fps"], "loop": entry["loop"],
            "contact": entry["contact"], **facts, **{key: seen[key][entry["name"]][turn] for key in ("launch_m", "tip_m") if entry["name"] in seen.get(key, {})},
        }

    # Pillow lets go of the interpreter while it shrinks and compresses, so threads are enough.
    sheets = []
    with ThreadPoolExecutor() as pool:
        for entry in job:
            shown = seen["frames"][entry["name"]]
            canvas = _canvas([cell for pictures in shown for cells in pictures for cell in cells.values()])
            moments = list(pool.map(lambda pictures: finish(pictures, canvas), shown))  # noqa: B023
            sheets += pool.map(lambda turn: sheet(entry, turn, [moment[turn] for moment in moments], canvas), turns)  # noqa: B023
    result = {
        "schema_version": 1, "asset": program.asset, "revision": program.revision, "model_sha256": hashlib.sha256(model).hexdigest(),
        "status": "needs_review", "blender": seen["blender"], "pixels_per_metre": camera.pixels, "elevation": camera.elevation,
        # Without the weapon, for a name plate or a health bar.
        **(_body(report["joints"]) if "joints" in report else {}), "sheets": sheets,
    }
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # The sheets hold every finished frame. The raw ones take hundreds of megabytes for one fighter.
    shutil.rmtree(out / "frames")
    return {k: v for k, v in result.items() if k != "sheets"} | {"sheets": len(sheets), "manifest": str(manifest)}
