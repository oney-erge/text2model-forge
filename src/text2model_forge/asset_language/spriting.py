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
from PIL import Image

from ..paths import as_written, resource_root
from ..settings import resolve_settings
from .finishing import portrait
from .material import linear_rgb
from .program import FACING, Camera, Program, Sheet
from .sculpting import facing
from .sheet_facts import faults, measure, measured_from, shares
from .sheet_making import canvas_of, moment, pack, pack_mask, seconds
from .timing import _unpack_glb

TRAVEL = ("walk", "run", "march")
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
        if phase.get("release") and sheet.contact is None:
            raise ValueError(f"{sheet.id} needs a contact frame for its release")
        # Only what cuts leaves a streak, and only until the blow is over: the way back leaves none.
        swing = {"swing": [phase["start_s"], phase["goes_back_s"]]} if program.trail and phase["action"] == "swing" and not phase.get("release") else {}
        out.append({
            **({"release": phase["release"]} if phase.get("release") else {}),
            **swing, "name": sheet.id, "action": phase["action"], "times": times(phase, sheet), "spans": spans(phase, sheet), "travel": phase["action"] in TRAVEL,
            "start_z": phase["start_z"], "fps": sheet.fps, "loop": sheet.loop, "contact": sheet.contact,
        })
    return out


def _seen(camera: Camera, grow: int, largest: int) -> dict:
    """What Blender needs to know about a camera. Without a size the picture fits the figure."""
    size = [grow * 2 * round(m * camera.pixels / 2) for m in (camera.width, camera.height)] if camera.width else None
    if size and max(size) > largest:
        raise ValueError("the picture is too large; use fewer pixels per metre or a smaller view")
    return {"size": size, "up": camera.up, "pixels": camera.pixels * grow, "elevation": camera.elevation, "room": camera.outline + 3, "turns": {name: FACING[name] for name in camera.sides}}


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


def _unheld(report: dict) -> list[str]:
    """What a hand closes on nothing for, see `beside` in embody and `solve` in holding."""
    hands = report.get("hands", {})
    short = hands.get("second_hand", {}).get("off_m", 0.0)
    return [*([f"all sheets: the second hand stays up to {100 * short:.0f} cm away from what it helps to hold; give the weapon another grip or the program another stance"]
              if short > 1.5 * hands.get("finger_m", 1.0) else []), *(f"all sheets: the hand closes on nothing, no part of the {part['slot']} is where it is held; give its sculpt line another grip"
            for part in report.get("equipment", ()) if part.get("held") == "nothing")]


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


def _rounded(value):
    """Numbers to a millionth: a thousandth of a millimetre, or of a pixel in the paint. Minus zero is zero."""
    if isinstance(value, dict):
        return {key: _rounded(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(one) for one in value]
    return round(value, 6) + 0.0 if isinstance(value, float) else value


def _as_seen(model: bytes) -> list[bytes]:
    """What of a model can be seen. Two processors put the same figure together with other last digits, 2e-10 metres apart at
    most, and such a model is not another one."""
    doc, binary = _unpack_glb(model)
    holds = [{a["componentType"] for a in doc.get("accessors", []) if a.get("bufferView") == i} for i in range(len(doc.get("bufferViews", [])))]
    pieces = [json.dumps(_rounded(doc), sort_keys=True).encode()]
    for view, kinds in zip(doc.get("bufferViews", []), holds):
        piece = binary[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]]
        # 5126 is a 32 bit float. Pictures, corner numbers and views that mix kinds are compared as they are.
        pieces.append((np.frombuffer(piece, "<f4").round(6) + 0.0).tobytes() if kinds == {5126} else bytes(piece))
    return pieces


def _made_from(job: dict, model: bytes, script: Path) -> str:
    """Everything a set of sheets depends on: what Blender is asked, the model, and the code that renders and packs. What only
    measures finished sheets is not part of it, see `measured_from`."""
    code = [as_written(script), *(as_written(Path(__file__).with_name(name)) for name in ("sheet_making.py", "finishing.py"))]
    return hashlib.sha256(b"".join(hashlib.sha256(piece).digest() for piece in (json.dumps(_rounded(job), sort_keys=True).encode(), *_as_seen(model), *code))).hexdigest()


def sprites(program: Program, model: bytes, report: dict, out: Path, *, blender: Path | None = None, only: Sequence[str] = (),
            art: Path | None = None, reuse: bool = False, library=None) -> dict:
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
        "moments_between": 0 if program.pace == "even" else settings.get("sprites.moments_between"), **({**_held(program), "seen_points": settings.get("sprites.seen_points"), "inside": settings.get("sprites.inside")} if settings.get("sprites.seen_points") else {}), "sheets": job,
    }
    made_from = _made_from({**asked, "portrait": program.portrait, "mask_scale": settings.get("sprites.mask_scale"), "limits": [settings.get("sprites.preferred_sheet"), settings.get("sprites.largest_sheet")], "shortest": settings.get("sprites.shortest")}, model, script)
    measures = measured_from(settings)
    if library and not only:
        from ..schemas import AssetStage
        from .packing import _sheet_files
        from .program import key

        action = key(["sprites", made_from, program.revision, hashlib.sha256(model).hexdigest()])
        library.fetch(action, out)
    if reuse and not only and manifest.is_file():
        before = json.loads(manifest.read_text(encoding="utf-8"))
        files = [before.get("portrait"), *(name for sheet in before["sheets"] for name in (sheet["file"], sheet.get("mask")))]
        if before.get("made_from") == made_from and all((out / name).is_file() for name in files if name):
            if before.get("measured_from") != measures:
                # The pictures are the same. Only what is said about them follows from other code or other limits.
                sheets = measure(out, before["sheets"], settings)
                before = {**before, "measured_from": measures, "faults": [*_unheld(report), *faults(sheets, settings)], "sheets": sheets}
                manifest.write_text(json.dumps(before, indent=2) + "\n", encoding="utf-8")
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

    def sheet(entry, turn, frames, canvas, camera):
        frames, marks = zip(*frames)
        # The point on the ground under the figure, from the top left corner of a frame.
        pivot = canvas[0] / grow, canvas[1] / grow
        name = f"sheets/{entry['name']}_{turn}.png"
        if program.sheets:
            image, facts = pack(frames, pivot, limits)
        else:
            image = frames[0]
            facts = {"size": list(image.size), "cells": [[0, 0, *image.size, *(round(p, 3) for p in pivot)]], **_placed(report, camera, pivot, FACING[turn])}
        image.save(out / name, optimize=True)
        if program.masks:
            facts["mask"] = f"masks/{entry['name']}_{turn}.png"
            pack_mask(marks, facts, pivot, settings.get("sprites.mask_scale")).save(out / facts["mask"], optimize=True)
        under = seen.get("sunk", {}).get(entry["name"], {})
        covered = [{"part": part, **shares(counts[turn], seen.get("seen_points", 0)), **({"inside": [round(count / seen["seen_points"], 3) for count in under[part]]} if part in under else {})}
                   for part, counts in seen.get("seen", {}).get(entry["name"], {}).items()]
        return {
            "sheet": entry["name"], "direction": turn, "file": name, "frames": len(frames), "fps": entry["fps"], "loop": entry["loop"],
            "seconds": seconds(len(frames), entry["fps"], entry["contact"], seen.get("lasts", {}).get(entry["name"]), settings.get("sprites.shortest")),
            **({"contact": entry["contact"]} if entry["contact"] is not None else {}), **({"pixels_per_metre": camera.pixels, "elevation": camera.elevation} if entry["name"] in own else {}),
            **({"release": entry["release"]} if "release" in entry else {}),
            # In how many frames the blade leaves its streak.
            **({"streak": sum(len(pictures) > 1 for pictures in seen["frames"][entry["name"]])} if "swing" in entry else {}),
            **facts, "cells": [dict(zip(CELL, cell)) for cell in facts["cells"]], **{key: seen[key][entry["name"]][turn] for key in ("launch_m", "tip_m") if entry["name"] in seen.get(key, {})},
            **({"seen": covered} if covered else {}),
        }

    # Pillow lets go of the interpreter while it shrinks and compresses, so threads are enough.
    sheets = []
    with ThreadPoolExecutor() as pool:
        for entry in job:
            shown, eye = seen["frames"][entry["name"]], own.get(entry["name"], camera)
            canvas = canvas_of([cell for pictures in shown for cells in pictures for cell in cells.values()])
            moments = list(pool.map(lambda pictures, marks: moment(out / "frames", pictures, canvas, grow, eye.outline, eye.sides, marks), shown, seen.get("masks", {}).get(entry["name"], [None] * len(shown))))  # noqa: B023
            sheets += pool.map(lambda turn: sheet(entry, turn, [shot[turn] for shot in moments], canvas, eye), eye.sides)  # noqa: B023
    # Asked of the finished files, as it is when only a measure has changed.
    sheets, face = measure(out, sheets, settings), {}
    if program.portrait:
        body = next(p for p in program.parts if p.kind == "skin" and p.sculpt)
        drawing = art / body.id / f"{facing(program, body)}.png"
        if not drawing.is_file():
            raise ValueError(f"a portrait is cut from the drawing that shows the face, and {drawing} is missing; draw the sides (sculpt.side_keep above 0)")
        portrait(drawing, report["joints"], program.portrait).save(out / "portrait.png", optimize=True)
        face = {"portrait": "portrait.png"}
    result = {
        "schema_version": SCHEMA, "asset": program.asset, "revision": program.revision, "model_sha256": hashlib.sha256(model).hexdigest(), **({} if only else {"made_from": made_from, "measured_from": measures}),
        "status": "needs_review", "blender": seen["blender"], "pixels_per_metre": camera.pixels, "elevation": camera.elevation,
        # Without the weapon, for a name plate or a health bar.
        **(_body(report["joints"]) if "joints" in report else {}), **({"masks": {m.channel: m.parts for m in program.masks}} if program.masks else {}), **({"missing": missing} if missing else {}), **face,
        # What a person should look at. A build goes on whatever stands here.
        "faults": [*_unheld(report), *faults(sheets, settings)], "sheets": sheets,
    }
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if library and not only:
        library.publish(action, out, ["sprites.json", "model.glb", "model.json", *_sheet_files(result)], AssetStage.optimization)
    # The sheets hold every finished frame. The raw ones take hundreds of megabytes for one fighter.
    shutil.rmtree(out / "frames")
    look = {"look": str(_look(out, sheets))} if only else {}
    return {k: v for k, v in result.items() if k != "sheets"} | {"sheets": len(sheets), "manifest": str(manifest), **look}
