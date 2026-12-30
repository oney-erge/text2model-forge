"""From words to the files a game loads, in one command.

`program build` takes one program, or a pack: a file that lists the programs of a game and says where each one's work
goes. What a program delivers follows from what it says, so no list beside it has to repeat that:

    frame lines              the interface frames and frames.json
    sheet lines              sprites.json with its sheets, masks and the portrait
    a kit, a camera, no sheet  one still picture and still.json, which says where every placed thing stands in it
    a model line             model.json and light models with their levels and clips, a file for each figure or piece of a set
    scan lines               the surfaces, skies and lands as they are, for a game that lays its own ground, and scans.json with their credits
    finish lines             the pictures they name, at the size and with the edges they ask for
    life lines               sprites.json with one sheet for each effect that moves, in place of its picture

Everything is drawn, modelled and rendered in a work folder that keeps what has not changed: a program whose words,
drawings and forge are the ones of the last build is not modelled or rendered again. Only finished files reach the
game, a file that is the same as before is not written again, and a file that is no longer made is taken away.
A pack can also ask for the reader of its engine, the code that turns these files into what the engine plays, so the
reader in a game is always the one that knows the files beside it.
"""

from __future__ import annotations

import hashlib
import io
from importlib.util import find_spec
import json
import os
import shlex
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
from PIL import Image

from ..paths import as_written, resource_root
from ..settings import resolve_settings
from .finishing import encoded, finished
from .program import Program, key
from .syntax import read

KITS = ("armour", "diorama", "emblem")
NAME_A_KIT = f"kit {', kit '.join(KITS[:-1])} or kit {KITS[-1]}"
PICTURES = (".png", ".jpg", ".jpeg")
# Files of a member that a pack may send somewhere else than the rest.
SIDE = {"facts": "still.json", "portrait": "portrait.png"}


def compiled(program: Program, art: Path | None = None, kit: str | None = None):
    """The model of a program and what was measured on it, from its own shapes or from sculpted parts."""
    kit = kit or program.kit
    if kit == "armour" and art:
        from .embody import preview

        return preview(program, art)
    if kit == "armour":
        from .biped import preview
    elif kit == "diorama":
        from .diorama import preview

        return preview(program, art)
    elif kit == "emblem":
        from .emblem import preview
    else:
        raise ValueError(f"say which kit compiles {program.asset}: add a line {NAME_A_KIT}")
    return preview(program)


def check(program: Program) -> None:
    """Refuse what the program's kit cannot build. The text alone tells, so it is asked before anything is drawn or modelled."""
    if not {"sprites", "still", "models"} & set(kinds(program)):
        if loose := [p.id for p in program.parts if p.solid and p.scan]:
            raise ValueError(f"{', '.join(loose)}: a scanned object leaves the forge as a model. Add the lines kit diorama and model")
        return
    if program.kit == "armour" and any(p.sculpt for p in program.parts):
        from .embody import checked
    elif program.kit == "armour":
        from .biped import checked
    elif program.kit == "diorama":
        from .diorama import checked
    elif program.kit == "emblem":
        from .emblem import checked
    else:
        raise ValueError(f"say which kit compiles {program.asset}: add a line {NAME_A_KIT}")
    checked(program)


def delivered(program: Program) -> list:
    """The parts whose pictures leave the forge: those a finish line names, and with `finish all` every picture but the materials.
    An effect with a life leaves as a sheet."""
    named, moving = {f.target for f in program.finishes}, {life.part for life in program.lives}
    return [p for p in program.parts if p.picture and p.id not in moving and (p.id in named or ("all" in named and p.picture.use != "surface"))]


def scanned(program: Program) -> list:
    """The parts whose scans leave the forge as they are. A set that is only rendered uses them up, and its picture needs no credits."""
    return [p for p in program.parts if p.scan and not p.solid] if program.model or not program.kit else []


def kinds(program: Program) -> list[str]:
    made = ["frames"] if program.frames else []
    if program.sheets:
        made.append("sprites")
    elif program.camera and program.kit:
        # A camera alone may come from the lines a set shares. Only a program that names its kit is rendered.
        made.append("still")
    if program.model:
        made.append("models")
    if scanned(program):
        made.append("scans")
    return made + (["effects"] if program.lives else []) + (["pictures"] if delivered(program) else [])


def engines() -> dict[str, Path]:
    """The game engines this forge has a reader for, and the folder of each reader."""
    return {folder.name: folder for folder in sorted((resource_root() / "readers").iterdir()) if folder.is_dir()}


def members(source: Path) -> tuple[str, list[dict], dict[str, str]]:
    """The programs of a pack and where their work goes, and where the readers it asks for go. One program is a pack of itself."""
    text = source.read_text(encoding="utf-8-sig")
    rows = [(n, shlex.split(line)) for n, line in enumerate(text.splitlines(), 1) if line.strip() and not line.lstrip().startswith("#")]
    if not rows or rows[0][1][:1] != ["pack"]:
        return source.stem, [{"name": source.stem, "program": source, "to": "."}], {}
    if len(rows[0][1]) != 3 or rows[0][1][1] != "1":
        raise ValueError("start with pack 1 NAME")
    found, readers = [], {}
    for n, tokens in rows[1:]:
        if tokens[0] == "reader":
            if len(tokens) != 4 or tokens[2] != "to" or tokens[1] not in engines() or tokens[1] in readers:
                raise ValueError(f'line {n}: expected reader ENGINE to "PLACE", once for an engine, with one of: {", ".join(engines())}')
            readers[tokens[1]] = tokens[3]
            continue
        usage = f'line {n}: expected deliver "PROGRAM" to "PLACE" [{" ".join(f"{name} PLACE" for name in SIDE)}]'
        if len(tokens) < 4 or len(tokens) % 2 or tokens[0] != "deliver" or tokens[2] != "to" or set(tokens[4::2]) - set(SIDE) or len(set(tokens[4::2])) != len(tokens[4::2]):
            raise ValueError(usage)
        programs = sorted(source.parent.glob(tokens[1])) if "*" in tokens[1] else [source.parent / tokens[1]]
        if not programs:
            raise ValueError(f"line {n}: no program matches {tokens[1]}")
        for program in programs:
            # A star stands for the name of each program that the line matches.
            place = {name: where.replace("*", program.stem) for name, where in zip(["to", *tokens[4::2]], tokens[3::2])}
            found.append({"name": program.stem, "program": program, **place})
    names = [member["name"] for member in found]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"two programs of the pack are called {', '.join(twice)}; their work would share a folder")
    return rows[0][1][2], found, readers


def _sources(report: dict) -> dict:
    """Which models made the parts of a program, and under which licences. A build never clears them."""
    from ..model_installer import catalog_model

    parts = report.get("parts", {}).values()
    geometry = [part["geometry"] for part in parts if "geometry" in part]
    drawn = sorted({part["drawing"]["model"] for part in parts if "model" in part.get("drawing", {})})
    licences = {catalog_model("concept-z-image-turbo").license_name} if drawn else set()
    scans = [part["scan"] for part in parts if "scan" in part]
    credits = {scan["source"]: {key: scan[key] for key in ("source", "title", "library", "authors", "licence", "page")} for scan in scans}
    return {
        "models": sorted({*drawn, *(made["worker"] for made in geometry)}),
        "licences": sorted(licences | {name for made in geometry for name in made.get("licences", {}).values()} | {scan["licence"] for scan in scans}),
        **({"scans": [credits[source] for source in sorted(credits)]} if credits else {}),
    }


def _paints(folder: Path, scan: dict) -> list:
    """The pictures that give a scan its colour. A plant has the colour of its leaves, which are cut out of a picture, and not that of its stem."""
    if scan["use"] == "surface":
        return [folder / scan["files"]["color"]]
    if scan["use"] != "object":
        return []
    from .library import thing

    doc, blob = thing(folder)
    materials = doc.get("materials", [])
    materials = [material for material in materials if material.get("alphaMode") == "MASK"] or materials
    entries = [material.get("pbrMetallicRoughness", {}).get("baseColorTexture") for material in materials]
    views = [doc["bufferViews"][doc["images"][number]["bufferView"]] for number in sorted({doc["textures"][entry["index"]]["source"] for entry in entries if entry})]
    return [io.BytesIO(blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]]) for view in views]


def _tones(part, paints: list) -> dict:
    """The colour a part is meant to have and the one its scan has on average, both in linear light. A meadow is green from afar because
    of its grass, which no scan of the soil shows, so the game needs the first for what lies too far away to grow anything on. And plants
    that were scanned in different light only stand in one meadow when the game brings each of them to its own colour."""
    linear = lambda colour: np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)
    seen = []
    for paint in paints:
        with Image.open(paint) as opened:
            # Smaller by a mean that leaves out what is cut away.
            small = np.asarray(opened.convert("RGBA").resize([max(side // 4, 1) for side in opened.size], Image.Resampling.BOX), float) / 255
        seen.append(linear(small[small[..., 3] > 0.5][:, :3]))
    if not sum(map(len, seen)):
        return {}
    meant = np.array([int(part.paint[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return {"meant": [round(float(c), 4) for c in linear(meant)], "average": [round(float(c), 4) for c in np.concatenate(seen).mean(0)]}


def _heights(folder: Path, scan: dict) -> dict:
    """Which part of the range from 0 to 1 a scanned height map fills: what only a hundredth of it lies under, its mean, and what only a
    hundredth lies over. One cliff goes from 0.72 to 0.91. A game that takes it for the whole range gets a flat wall of the wrong brightness."""
    if scan["use"] != "surface" or "height" not in scan["files"]:
        return {}
    with Image.open(folder / scan["files"]["height"]) as opened:
        whole = 255 if opened.mode in ("L", "LA", "RGB", "RGBA") else 65535
        values = np.asarray(opened, float) / whole
    values = values if values.ndim == 2 else values[..., 0]
    low, high = np.percentile(values, (1, 99))
    return {"heights": [round(float(n), 4) for n in (low, values.mean(), high)]}


def _scans(program: Program, art: Path) -> dict:
    """The scanned surfaces, skies and lands of a program under the names of their parts, and one file that says what they are and who made them."""
    from .library import brought

    files, about = {}, []
    for part in program.parts:
        if not part.scan:
            continue
        scan = brought(art / part.id)
        own = {} if part.solid else {role: f"{part.id}_{file}" if role != "sky" else f"{part.id}.hdr" for role, file in scan["files"].items()}
        files |= {own[role]: (art / part.id / file).read_bytes() for role, file in scan["files"].items() if role in own}
        about.append({"part": part.id, **{key: scan[key] for key in ("use", "source", "title", "library", "authors", "licence", "page", "metres", "normal", "points", "lowest", "highest", "boxes") if key in scan}, **_tones(part, _paints(art / part.id, scan)), **_heights(art / part.id, scan), "files": own})
    return files | {"scans.json": {"schema_version": 1, "asset": program.asset, "revision": program.revision, "scans": about}}


def _still(folder: Path, program: Program) -> tuple[Image.Image, dict]:
    """The one picture of a set, and where its things stand in the finished picture."""
    made = json.loads((folder / "sprites.json").read_text(encoding="utf-8"))
    sheet = made["sheets"][0]
    with Image.open(folder / sheet["file"]) as image:
        image.load()  # without a finish line it is handed on as it is, after the file was closed
        picture = finished(image, program.finish_of("still"))
    grow = [new / old for new, old in zip(picture.size, sheet["size"])]

    def at(point):
        return [round(value * scale, 2) for value, scale in zip(point, grow)]

    facts = {
        "schema_version": 1, "asset": made["asset"], "revision": made["revision"], "status": made["status"], "size": list(picture.size),
        "pixels_per_metre": round(made["pixels_per_metre"] * grow[0], 3), "elevation": made["elevation"],
        # The point on the ground that the program measures from.
        "origin": at([sheet["cells"][0]["foot_x"], sheet["cells"][0]["foot_y"]]),
        "placed": [{**thing, "foot": at(thing["foot"]), "top": at(thing["top"])} for thing in sheet.get("placed", [])],
    }
    return picture, facts


def _folders(roots) -> str:
    """Every file under these folders as one number."""
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*"), key=lambda found: found.relative_to(root).as_posix()):
            if path.is_file() and "__pycache__" not in path.parts:
                digest.update(path.relative_to(root).as_posix().encode() + as_written(path))
    return digest.hexdigest()


@cache
def _forge() -> str:
    """This forge as one number: its code, its profiles and everything it hands to other programs."""
    return _folders((Path(__file__).resolve().parents[1], resource_root()))


def made_of(program: Program, art: Path | None) -> str:
    """Everything the work on a program follows from: its words, each drawing and part made for it, this forge and its settings."""
    digest = hashlib.sha256(f"{program.revision} {_forge()} {key(resolve_settings().values)}".encode())
    for path in sorted(art.rglob("*")) if art else ():
        if path.is_file():
            digest.update(path.relative_to(art).as_posix().encode() + path.read_bytes())
    return digest.hexdigest()


def _whole(index: Path, names) -> dict | None:
    """What a finished folder says about itself, if every file it names is still there."""
    if not index.is_file():
        return None
    made = json.loads(index.read_text(encoding="utf-8"))
    return made if all((index.parent / name).is_file() for name in names(made) if name) else None


def _sheet_files(manifest: dict) -> list:
    return [manifest.get("portrait"), *(name for sheet in manifest["sheets"] for name in (sheet["file"], sheet.get("mask")))]


def _stand(folder: Path, made: str, before: dict | None) -> bool:
    """Whether the sheets in `folder` are the ones this program was last built into, so its model is not needed again."""
    before = before or {}
    kept = _whole(folder / "sprites.json", _sheet_files) if before.get("made_of") == made else None
    return bool(kept and kept.get("made_from") and kept["made_from"] == before.get("sheets_of"))


def _wanted(program: Program) -> list[str]:
    """What a program delivers, or the reason why it cannot be made."""
    made = kinds(program)
    if not made:
        raise ValueError("it has nothing to deliver. Give it frame lines, a camera, a model line, or a finish line for a picture")
    check(program)
    return made


def make(member: dict, work: Path, *, blender: Path | None = None, comfy_url: str | None = None, before: dict | None = None, kept: bool = False,
         ready: tuple[str, Future] | None = None) -> tuple[dict, dict[str, bytes | Image.Image]]:
    """Draw, model, render and finish one program in the work folder. Returns what it is and its finished files by name.

    `before` is what the last build wrote down about it. Frames and sheets that were made of the same things stay as they are.
    `ready` is its model, compiled while the program before it was rendered, and what that model was made of.
    """
    program = member.get("resolved") or read(member["program"])
    production = member.get("production")
    made = _wanted(program)
    art, files, about = work / "art" / member["name"], {}, {}
    if any(p.made for p in program.parts):
        from .sculpting import as_kept, sculpt

        about = _sources(as_kept(program, art) if kept else sculpt(program, art, comfy_url=comfy_url))
    else:
        art = None
    # Asked after the drawing, which is part of what the rest is made of.
    about["made_of"] = made_of(program, art)
    same = (before or {}).get("made_of") == about["made_of"]
    if program.frames:
        from .framing import frames

        folder = work / "frames" / member["name"]
        report = (_whole(folder / "frames.json", lambda made: [frame["file"] for frame in made["frames"]]) if same else None) or frames(program, art, folder)
        files |= {name: (folder / name).read_bytes() for name in ["frames.json", *(frame["file"] for frame in report["frames"])]}
    @cache
    def full():
        if ready and ready[0] == about["made_of"]:
            return ready[1].result()
        return production.compile(program, art) if production else compiled(program, art)

    if {"sprites", "still"} & set(made):
        from .spriting import sprites

        folder = work / "sprites" / member["name"]
        if _stand(folder, about["made_of"], before):
            about["reused"] = True
        else:
            about["reused"] = bool(sprites(program, *full(), folder, blender=blender, art=art, reuse=True, **({"library": production.library} if production else {})).get("reused"))
        manifest = json.loads((folder / "sprites.json").read_text(encoding="utf-8"))
        about["sheets_of"] = manifest.get("made_from")
        # What was measured on the sheets and a person should look at. It is said and stops nothing.
        about["faults"] = manifest.get("faults", [])
        if program.sheets:
            files |= {"sprites.json": manifest} | {name: (folder / name).read_bytes() for name in _sheet_files(manifest) if name}
        else:
            files["still.png"], files["still.json"] = _still(folder, program)
    if program.model:
        from .models import files_of, models

        folder = work / "models" / member["name"]
        manifest = _whole(folder / "model.json", files_of) if same else None
        if manifest is None or manifest["made_from"] != before.get("models_of"):
            manifest = models(program, *full(), folder, blender=blender, reuse=True, **({"library": production.library} if production else {}))
        about["models_of"] = manifest["made_from"]
        files |= {"model.json": {key: value for key, value in manifest.items() if key != "reused"}} | {name: (folder / name).read_bytes() for name in files_of(manifest)}
    if "scans" in made or program.model and any(p.scan for p in program.parts):
        files |= _scans(program, art)
    if program.lives:
        from .effect_motion import effects

        folder = work / "effects" / member["name"]
        manifest = (_whole(folder / "sprites.json", _sheet_files) if same else None) or effects(program, art, folder)
        files |= {"sprites.json": manifest} | {name: (folder / name).read_bytes() for name in _sheet_files(manifest) if name}
    for part in delivered(program):
        folder = art / part.id
        with Image.open(next(path for path in (folder / "geometry.png", folder / "front.png") if path.is_file())) as image:
            files[f"{part.id}.png"] = finished(image, program.finish_of(part.id), effect=part.picture.use == "effect")
    return {"name": member["name"], "program": str(member["program"]), "asset": program.asset, "revision": program.revision, "delivers": made, **about}, files


def _placed(member: dict, files: dict) -> dict[str, bytes | Image.Image]:
    """Every finished file under the place the pack gives it."""
    place = Path(member["to"])
    for name, file in SIDE.items():
        if name in member and file not in files:
            raise ValueError(f"it makes no {file} to send to {member[name]}")
    aside = {file: member[name] for name, file in SIDE.items() if name in member}
    if "portrait.png" in aside:
        files = files | {"sprites.json": {key: value for key, value in files["sprites.json"].items() if key != "portrait"}}
    if place.suffix.lower() in PICTURES:
        pictures = [name for name in files if name.endswith(".png") and name not in aside]
        # Sheets are nothing without the file that says where their frames are.
        if len(pictures) != 1 or "sprites.json" in files:
            raise ValueError(f"{member['to']} names one picture, but it delivers {', '.join(sorted(set(files) - set(aside)))}; name a folder")
        # What is known about a still goes where the pack sends it, or nowhere.
        return {member["to"]: files[pictures[0]]} | {where: files[name] for name, where in aside.items()}
    return {aside.get(name) or (place / name).as_posix(): file for name, file in files.items()}


def _bytes(file, name: str, quality: int) -> bytes:
    if isinstance(file, dict):
        return (json.dumps(file, indent=2) + "\n").encode("utf-8")
    return file if isinstance(file, bytes) else encoded(file, Path(name).suffix, quality)


def _replace(target: Path, data: bytes):
    """A failed write must leave the previous file readable."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=target.parent, prefix=".forge-", suffix=".tmp", delete=False)
    try:
        with temp:
            temp.write(data)
        Path(temp.name).replace(target)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _deliver(root: Path, files: dict[str, bytes], before: list[str]) -> int:
    """Only retire recorded files and their engine metadata. Validate the whole list before writing."""
    root = root.resolve()

    def destination(name):
        relative = Path(name)
        path = root / relative
        if (relative.anchor or ".." in relative.parts or not relative.parts or path.resolve() != path
                or not path.resolve().is_relative_to(root) or path.is_dir()):
            raise ValueError(f"unsafe delivery path {name}")
        return path

    targets = {destination(name): data for name, data in files.items()}
    if len(targets) != len(files):
        raise ValueError("duplicate delivery path")
    obsolete = {destination(name) for name in before} - targets.keys()
    metadata = {destination(str(path.relative_to(root)) + ".meta") for path in obsolete}
    written = 0
    for target, data in targets.items():
        if not target.is_file() or target.read_bytes() != data:
            _replace(target, data)
            written += 1
    for path in (obsolete | metadata) - targets.keys():
        path.unlink(missing_ok=True)
    return written


def _out_seen_from(work: Path, root: Path) -> str:
    """The way from the work folder to where its files were delivered. A work folder and its game move to another computer together."""
    try:
        return Path(os.path.relpath(root, work.resolve())).as_posix()
    except ValueError:
        # Another drive: there is no way from one to the other, and the two cannot move together.
        return str(root)


def _out_from(work: Path, written: str) -> Path:
    """Where a work folder delivered to, from what it wrote down: a way from itself, or a whole path."""
    return (work.resolve() / written).resolve()


def build(source: Path, work: Path, out: Path, *, only: list[str] | None = None, blender: Path | None = None, comfy_url: str | None = None, dry_run: bool = False, stop_after: str = "files",
          production: Path | None = None, cache_dir: Path | None = None, kept: bool = False) -> dict:
    """Build a program or a pack into `out`. `work` keeps drawings, models and sheets between runs, and what was delivered.

    With `stop_after` "models" only the graphics card's part is done, for all programs together. The build that comes later finds it
    and does the rest, also while this one already works on other programs: this one writes nothing but the folders of its own.
    "drawings" stops before the models. Both leave pages in the folder `look` of `work` that show the drawings large, and a whole
    build leaves some with the frames that its `faults` are about.

    With `kept` every drawing and model is taken as it lies in `work`, and nothing is made on the graphics card but the sheets."""
    if kept and (stop_after != "files" or production):
        raise ValueError("--kept makes no drawings and no models: it goes neither with --stop-after nor with --production")
    pack, found, readers = members(source)
    run = None
    if production:
        from .production import Production

        run = Production(production, work, out.resolve(), found, readers, cache_dir, only)
        only = run.selected if only else None
    elif cache_dir:
        raise ValueError("a shared cache needs --production")
    if unknown := sorted(set(only or ()) - {member["name"] for member in found}):
        raise ValueError(f"the pack has no program {', '.join(unknown)}")
    root = out.resolve()
    places = [(member["name"], member[name]) for member in found for name in ("to", *SIDE) if name in member] + [(f"reader {engine}", place) for engine, place in readers.items()]
    for owner, place in places:
        if not (root / place).resolve().is_relative_to(root):
            raise ValueError(f"{owner}: {place} is not inside {out}")
    if twice := sorted({place for _, place in places if [p for _, p in places].count(place) > 1}):
        raise ValueError(f"two programs would be delivered to {', '.join(twice)}")
    chosen = found if only is None or (not run and not only) else [m for m in found if m["name"] in only]
    # Every program is asked before the first is drawn, so nothing fails hours later that its text could have told.
    wanted, refused, programs = {}, [], {}
    needs_scipy = []
    for member in chosen:
        try:
            program = read(member["program"])
            if run:
                program = run.profile.apply(member["name"], program)
                member.update(resolved=program, production=run)
            programs[member["name"]] = program
            wanted[member["name"]] = _wanted(program)
            if any(p.id == "body" and p.sculpt and p.kind == "skin" for p in program.parts):
                needs_scipy.append(member["name"])
        except ValueError as reason:
            refused.append(f"{member['name']}: {reason}")
    if refused:
        raise ValueError("\n".join(refused))
    extra = {"production": run.plan(programs, stop_after)} if run else {}
    if dry_run:
        from .build_estimate import estimate

        totals, details = estimate(programs, work, stop_after)
        return {"pack": pack, "status": "dry_run", "readers": readers, "estimate": totals, **extra,
                "members": [{"name": m["name"], "delivers": wanted[m["name"]], "to": m["to"], "estimate": details[m["name"]]} for m in chosen]}
    if kept:
        from .sculpting import as_kept

        for name, program in programs.items():
            try:
                as_kept(program, work / "art" / name)
            except (ValueError, OSError) as reason:
                refused.append(f"{name}: {reason}")
        if refused:
            raise ValueError("\n".join(refused))
    index = work / "pack.json"
    before = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
    if before.get("production") and not run:
        raise ValueError("this work folder has a production profile. Pass --production or choose a fresh work folder")
    if before and (before.get("pack"), _out_from(work, before.get("out", ""))) != (pack, root):
        raise ValueError(f"{work} holds the work of the pack {before.get('pack')} for {_out_from(work, before.get('out', ''))}; use another work folder")
    if needs_scipy and stop_after == "files" and find_spec("scipy") is None:
        raise ValueError(f"{needs_scipy[0]}: sculpted bodies require scipy for binding. Install the handling extra with pip install .[handling]")
    if run:
        run.art(programs, drawings=stop_after == "drawings")
    failed = {}
    if not kept and (stop_after != "files" or len(chosen) > 1):
        from .sculpting import sculpt_together

        failed = sculpt_together([(programs[member["name"]], work / "art" / member["name"]) for member in chosen], work / "art", comfy_url=comfy_url,
                                 stop_after="drawing" if stop_after == "drawings" else "geometry")
    if failed:
        return {"pack": pack, "status": "blocked", "failed": failed, "retry_only": sorted(failed),
                "members": [{"name": m["name"]} | ({"failed": failed[m["name"]]} if m["name"] in failed else {}) for m in chosen]}
    if stop_after != "files":
        if run:
            run.art(programs, save=True, drawings=stop_after == "drawings")
        from .look_pages import drawing_notes, drawings

        shown, checks = [], {}
        for name, program in programs.items():
            folder = work / "art" / name
            notes = drawing_notes(program, folder)
            for part in program.parts:
                if part.sculpt or part.picture:
                    title = f"{name}, {part.id}"
                    shown.append((title, folder / part.id))
                    checks[title] = notes[part.id]
        return {"pack": pack, "status": "drawn" if stop_after == "drawings" else "modelled", "look": drawings(shown, work / "look", checks=checks), **extra, "members": [{"name": m["name"]} for m in chosen]}
    known = {member["name"]: member for member in before.get("members", [])}
    quality = resolve_settings().get("deliver.picture_quality")
    # The reader goes first: it is the one that knows the files this build is about to write.
    read_by = []
    scene_only = run and not chosen
    for engine, place in readers.items():
        if scene_only:
            break
        files = {(Path(place) / file.relative_to(engines()[engine])).as_posix(): file.read_bytes() for file in sorted(engines()[engine].rglob("*")) if file.is_file()}
        earlier = [name for old in before.get("readers", []) if old["engine"] == engine for name in old["files"]]
        read_by.append({"engine": engine, "to": place, "files": sorted(files), "written": _deliver(root, files, earlier)})
    if scene_only:
        read_by = [dict(old, written=0) for old in before.get("readers", [])]
    for old in before.get("readers", []):
        if not scene_only and old["engine"] not in readers:
            _deliver(root, {}, old["files"])

    def record():
        index.parent.mkdir(parents=True, exist_ok=True)
        _replace(index, (json.dumps({"schema_version": 1, "pack": pack, "out": _out_seen_from(work, root), "status": "needs_review", "readers": read_by, **({"production": run.index()} if run else {}), "members": [known[m["name"]] for m in found if m["name"] in known]}, indent=2) + "\n").encode("utf-8"))

    def prepared(name: str) -> tuple[str, Future] | None:
        """The model of the program whose turn is next, compiled while Blender works on the one before. A production keeps its own models."""
        program = programs[name]
        if run or not {"sprites", "still"} & set(wanted[name]):
            return None
        art = work / "art" / name if any(p.made for p in program.parts) else None
        made = made_of(program, art)
        return None if _stand(work / "sprites" / name, made, known.get(name)) else (made, beside.submit(compiled, program, art))

    record()
    # One, so there is never more than one model waiting, and one Blender at a time as before.
    with ThreadPoolExecutor(1) as beside:
        ready = None
        for member, after in zip(chosen, [*chosen[1:], None]):
            started = monotonic()
            coming = prepared(after["name"]) if after else None
            try:
                about, files = make(member, work, blender=blender, comfy_url=comfy_url, before=known.get(member["name"]), kept=kept, ready=ready)
                files = {name: _bytes(file, name, quality) for name, file in _placed(member, files).items()}
            except (ValueError, OSError) as reason:
                raise ValueError(f"{member['name']}: {reason}") from reason
            ready = coming
            if run:
                run.record(member["name"], programs[member["name"]], about, files)
            written = _deliver(root, files, known.get(member["name"], {}).get("files", []))
            known[member["name"]] = {**about, "to": member["to"], "files": sorted(files), "written": written, "seconds": round(monotonic() - started, 1)}
            record()
    if run:
        run.art(programs, save=True)
        run.illustrate(comfy_url, record)
        record()
    built = [known[member["name"]] for member in chosen]
    # The figures of a pack are one set. Three of them are enough to say which one does not belong.
    figures = [work / "sprites" / m["name"] for m in found if "sprites" in known.get(m["name"], {}).get("delivers", ())]
    # The manifest of a figure comes last. A build that was stopped leaves one without it, which is made again when it is asked for.
    unfinished = [folder.name for folder in figures if not (folder / "sprites.json").is_file()]
    figures = [folder for folder in figures if folder.name not in unfinished]
    odd = {"unfinished": unfinished} if unfinished else {}
    if wrong := [work / "sprites" / m["name"] for m in built if m.get("faults") and m["name"] not in unfinished]:
        from .look_pages import faults

        odd["look"] = faults(wrong, work / "look", resolve_settings())
    if not scene_only and len(figures) >= 3:
        from .toning import compare

        odd |= {"compare": str(work / "compare" / "compare.png"), "outside": compare(figures, work / "compare")["outside"]}
    return {
        "pack": pack, "status": "needs_review", "index": str(index), **extra, **odd, "readers": [{key: reader[key] for key in ("engine", "to", "written")} for reader in read_by],
        "files": sum(len(m["files"]) for m in built) + (len(run.scenes) if run else 0),
        "written": sum(m["written"] for m in built) + (sum(s["written"] for s in run.report["scenes"].values()) if run else 0),
        "members": [{key: m[key] for key in ("name", "delivers", "to", "written", "seconds")} | {"files": len(m["files"])} | ({"faults": len(m["faults"])} if m.get("faults") else {}) for m in built],
    }
