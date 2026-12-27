"""One optional, versioned production profile for an asset pack and its illustrations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image, ImageColor, ImageChops
from pydantic import Field

from ..hashing import sha256_file
from ..schemas import AssetStage, StrictModel
from ..settings import resolve_settings
from . import illustrations, packing, sculpting
from .build_library import Library, local
from .illustrations import Illustration, Identity, Style
from .program import FACING, Id, Program, key, recipes
from .syntax import read

Sides = Annotated[list[Literal[tuple(FACING)]], Field(min_length=1, max_length=8)]


class Target(StrictModel):
    directions: Sides | None = None
    views: dict[Id, Sides] = Field(default_factory=dict)
    required: dict[Id, Sides] = Field(default_factory=dict)
    pixels_per_metre: int | None = Field(None, ge=8, le=1024)
    visibility: float | None = Field(None, ge=0, le=1)


class Asset(StrictModel):
    target: Id | None = None
    style: Id | None = None
    free_arms: bool = False
    fit_grips: list[Id] = Field(default_factory=list)
    strikes: dict[Id, Id] = Field(default_factory=dict)


class Profile(StrictModel):
    version: Literal[1]
    namespace: Id
    targets: dict[Id, Target] = Field(default_factory=dict)
    assets: dict[str, Asset] = Field(default_factory=dict)
    styles: dict[Id, Style] = Field(default_factory=dict)
    identities: dict[Id, Identity] = Field(default_factory=dict)
    scenes: dict[Id, Illustration] = Field(default_factory=dict)

    def apply(self, name, program):
        """Resolve the profile once, before checking, costing or building."""
        asset = self.assets.get(name)
        if not asset:
            return program
        data = program.model_dump(mode="json")
        if asset.style:
            if asset.style not in self.styles:
                raise ValueError(f"unknown asset style {asset.style}")
            if words := self.styles[asset.style].words:
                data["style"] = words
        parts = {p["id"]: p for p in data["parts"]}
        if asset.free_arms:
            if "body" not in parts:
                raise ValueError("free_arms needs a body")
            parts["body"]["free_arms"] = True
        for part in asset.fit_grips:
            if part not in parts:
                raise ValueError(f"unknown grip {part}")
            parts[part]["fit_grip"] = True
        phases = {p["id"]: p for p in data.get("phases", [])}
        for phase, strike in asset.strikes.items():
            if phase not in phases:
                raise ValueError(f"unknown phase {phase}")
            phases[phase]["strike"] = strike
        if asset.target:
            if asset.target not in self.targets or not program.sheets:
                raise ValueError(f"unknown or inapplicable sprite target {asset.target}")
            target = self.targets[asset.target]
            sheets = {s["id"]: s for s in data["sheets"]}
            if extra := (target.views.keys() | target.required.keys()) - sheets.keys():
                raise ValueError(f"unknown target sheets {sorted(extra)}")
            for sheet, record in sheets.items():
                # Keep dedicated cameras (such as a close portrait) unless explicitly named.
                if "view" in record and sheet not in target.views:
                    continue
                view = dict(record.get("view") or data["camera"])
                if sides := target.views.get(sheet, target.directions):
                    view["directions"] = tuple(sides)
                if target.pixels_per_metre:
                    view["pixels"] = target.pixels_per_metre
                record["view"] = view
        resolved = Program.model_validate(data)
        if asset.target:
            for sheet in resolved.sheets:
                required = set(target.required.get(sheet.id, []))
                if missing := required - set((sheet.view or resolved.camera).sides):
                    raise ValueError(f"{sheet.id} would lose required directions {sorted(missing)}")
        return resolved


def _request(program, piece, settings):
    # The sculptor repeats the workflow, geometry and side checks after a cache restore.
    # Binding choices and strikes never participate in the drawing job.
    spec = piece.model_dump(mode="json", exclude={"free_arms", "fit_grip", "drape", "facts"})
    return key(["art", sha256_file(Path(sculpting.__file__)), program.subject, program.stands,
                program.look, program.manner(piece), program.dress if piece.kind == "skin" else None,
                spec, settings.get("sculpt"), settings.get("quality.standard")])


def _art_files(folder):
    for path in folder.rglob("*"):
        rel = path.relative_to(folder)
        if (path.is_file() and path.suffix.lower() in {".json", ".glb", ".png", ".jpg", ".webp"}
                and all(p in {"raw", "base", "sides"} for p in rel.parts[:-1])):
            yield rel.as_posix()


def _diagnose(folder, target):
    """Only visible deliveries matter. The last held frame is the test for a thrown object."""
    manifest = json.loads((folder / "sprites.json").read_bytes())
    findings = []
    for sheet in manifest["sheets"]:
        if sheet.get("contact") is None or target.visibility is None:
            continue
        event = sheet.get("release", {})
        index = sheet["contact"] - int(event.get("detach", False))
        for item in sheet.get("seen", []):
            if item["share"][index] < target.visibility:
                findings.append({"sheet": sheet["sheet"], "direction": sheet["direction"], "part": item["part"],
                                 "frame": index, "visible": item["share"][index],
                                 "remedy": "Check the projectile handoff" if event else "Inspect pose and silhouette at contact"})
    return findings


def fitting_review(model):
    binding = model.get("binding", {})
    findings = []
    if binding.get("arms_not_separated"):
        findings.append({"part": "body", "issue": binding["arms_not_separated"],
                         "remedy": "Inspect the arm at full reach. Try free_arms or a source with separated hands"})
    for part in model.get("equipment", []):
        if part.get("held") == "nothing":
            findings.append({"part": part["slot"], "issue": "empty grip", "remedy": "Move grip onto the shaft"})
        if part.get("grip_fit", {}).get("changed"):
            findings.append({"part": part["slot"], "issue": "handle reshaped", "remedy": "Inspect taper and texture at the fist"})
    return findings


class Production:
    def __init__(self, path, work, root, found, readers, cache_dir, only):
        self.profile = Profile.model_validate_json(path.read_bytes())
        self.folder, self.work, self.root = path.parent, work, root
        self.history = Library(work / "history")
        self.library = Library(cache_dir) if cache_dir else self.history
        self.settings = resolve_settings()
        self.report = {"namespace": self.profile.namespace, "assets": {}, "scenes": {}}
        self.members = {m["name"]: m for m in found}
        self.only = set(only or ())
        self.selected = self.only.copy()
        roots = [work.resolve(), root.resolve()] + ([cache_dir.resolve()] if cache_dir else [])
        if any(a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j):
            raise ValueError("use separate production work, cache and delivery folders")
        if bad := self.profile.assets.keys() - self.members.keys():
            raise ValueError(f"unknown assets {sorted(bad)}")
        if overlap := self.profile.scenes.keys() & self.members.keys():
            raise ValueError(f"ambiguous scene names {sorted(overlap)}")
        occupied = [root / m[k] for m in found for k in ("to", *packing.SIDE) if k in m]
        occupied += [root / place for place in readers.values()]
        self.scenes = {}
        index = work / "pack.json"
        self.before = json.loads(index.read_bytes()).get("production", {}) if index.is_file() else {}
        if selected := self.only - self.members.keys() - self.profile.scenes.keys():
            raise ValueError(f"unknown production assets {sorted(selected)}")
        for name, scene in self.profile.scenes.items():
            dest = local(root, scene.to)
            if dest.suffix.lower() != ".png" or any(dest.is_relative_to(p) or p.is_relative_to(dest) for p in occupied):
                raise ValueError(f"scene {name} needs a distinct PNG destination")
            occupied.append(dest)
            if scene.style and scene.style not in self.profile.styles:
                raise ValueError(f"unknown style {scene.style}")
            ImageColor.getcolor(self.profile.styles.get(scene.style, Style()).background, "RGBA")
            list(scene.boxes())
            for edit in scene.edits:
                with Image.open(local(self.folder, edit.mask)) as image:
                    if image.size != scene.size or not image.convert("L").getbbox():
                        raise ValueError("edit mask must match the scene and select pixels")
            dependencies = set()
            for actor in scene.references():
                identity = self.profile.identities.get(actor)
                if not identity:
                    raise ValueError(f"unknown identity {actor}")
                if identity.asset:
                    if identity.asset not in self.members:
                        raise ValueError(f"unknown reference asset {identity.asset}")
                    dependencies.add(identity.asset)
                else:
                    with Image.open(local(self.folder, identity.image)) as image:
                        image.verify()
            if not self.only or name in self.only or dependencies & self.only:
                old = self.before.get("scenes", {}).get(name, {})
                if dest.exists():
                    if old.get("to") != scene.to or not old.get("id"):
                        raise ValueError(f"untracked scene destination {dest}. Choose a new location")
                    if old.get("sha256") and sha256_file(dest) != old["sha256"]:
                        raise ValueError(f"scene {name} was edited outside the pack. Preserve the edit before rebuilding")
                self.scenes[name] = scene
                self.selected.discard(name)
                self.selected.update(dependencies)
        if self.before and self.before.get("namespace") != self.profile.namespace:
            raise ValueError("another production namespace owns this work folder")

    def sources(self, scene):
        result = {}
        for actor in scene.references():
            identity = self.profile.identities[actor]
            if identity.image:
                path = local(self.folder, identity.image)
            elif identity.part:
                path = local(self.work, f"art/{identity.asset}/{identity.part}/front.png")
            else:
                path = local(self.work, f"sprites/{identity.asset}/portrait.png")
            result[actor] = path
        return result

    def plan(self, programs, stop_after):
        for name, program in programs.items():
            previous = self.before.get("assets", {}).get(name, {})
            inputs = recipes(program)
            inputs["delivery"] = program.revision
            for part in program.parts:
                if part.made and not part.scan:
                    inputs["art/" + part.id] = _request(program, part, self.settings)
            cached = []
            for part in program.parts:
                if part.made and not part.scan:
                    stage = "drawing" if stop_after == "drawings" or not part.sculpt else "geometry"
                    if self.library.available(key([stage, inputs["art/" + part.id]])):
                        cached.append(part.id)
            old = previous.get("inputs", {})
            self.report["assets"][name] = {"asset": program.asset, "revision": program.revision, "inputs": inputs, "cached_parts": cached,
                                          "changed": sorted(k for k in old.keys() | inputs.keys() if old.get(k) != inputs.get(k))}
        for name, scene in self.scenes.items():
            for actor in scene.references():
                identity = self.profile.identities[actor]
                if identity.asset:
                    p = programs[identity.asset]
                    if identity.part:
                        if not any(i.id == identity.part and (i.picture or i.sculpt) for i in p.parts):
                            raise ValueError(f"{actor} needs a drawable part")
                    elif not p.portrait:
                        raise ValueError(f"{actor} needs an asset with a portrait")
            self.scene_plan(name, scene, dry=True)
        return self.report

    def scene_plan(self, name, scene, dry=False):
        style = self.profile.styles.get(scene.style, Style())
        sources = self.sources(scene)
        facts = illustrations.recipe(scene, style, self.profile.identities, sources, self.folder)
        old = self.before.get("scenes", {}).get(name, {})
        pending = any(self.report["assets"][i.asset]["changed"] for a in scene.references()
                      if (i := self.profile.identities[a]).asset)
        digest = key(facts)
        changed = (digest != old.get("recipe") or scene.to != old.get("to") or (dry and pending)
                   or not (self.root / scene.to).is_file())
        result = {"recipe": digest, "to": scene.to, "changed": changed}
        self.report["scenes"][name] = result
        return sources, facts, style, result

    def art(self, programs, *, save=False, drawings=False):
        for name, p in programs.items():
            for piece in p.parts:
                if not piece.made or piece.scan:
                    continue
                folder = self.work / "art" / name / piece.id
                stage = "drawing" if drawings or not piece.sculpt else "geometry"
                action = key([stage, self.report["assets"][name]["inputs"]["art/" + piece.id]])
                if save:
                    self.library.publish(action, folder, _art_files(folder), AssetStage.concept if stage == "drawing" else AssetStage.geometry)
                elif (not (folder / ("mesh.glb" if stage == "geometry" else "front.png")).exists()
                      and self.library.fetch(action, folder, complete=True)):
                    self.report["assets"][name].setdefault("restored", []).append(piece.id)

    def compile(self, program, art):
        """Keep the compiled rig and clip across framing, portrait and export changes."""
        fields = program.model_dump(mode="json", exclude={"portrait", "model", "masks", "light", "trail", "finishes", "facts"})
        if program.kit == "armour":
            fields.pop("camera", None)
            fields["sheets"] = [(s.phase, s.loop) for s in program.sheets]
        inputs = {}
        if art:
            for piece in program.parts:
                folder = art / piece.id
                for name in _art_files(folder):
                    if not name.startswith("raw/"):
                        inputs[f"{piece.id}/{name}"] = sha256_file(folder / name)
        action = key(["compile", packing._forge(), fields, inputs, self.settings.values])
        if saved := self.library.hit(action):
            return saved["model.glb"], {**json.loads(saved["model.json"]), "revision": program.revision}
        data, about = packing.compiled(program, art)
        self.library.save({"model.glb": data, "model.json": json.dumps(about, allow_nan=False).encode()},
                          {"asset": program.asset}, AssetStage.motion, action)
        return data, about

    def record(self, name, program, about, files):
        detail = self.report["assets"][name]
        info = self.profile.assets.get(name, Asset())
        facts = {"namespace": self.profile.namespace, "name": name, "program": program.model_dump(mode="json"),
                 "models": about.get("models", []), "licences": about.get("licences", []), "inputs": detail["inputs"]}
        identifier = self.history.save(files, facts)
        detail.update(id=identifier, status="needs_review")
        if info.target:
            folder = self.work / "sprites" / name
            detail["review"] = _diagnose(folder, self.profile.targets[info.target])
            model = folder / "model.json"
            if model.exists():
                detail["review"].extend(fitting_review(json.loads(model.read_bytes())))
        self._compare(name, files, detail, "assets")

    def _compare(self, name, files, detail, section):
        previous = self.before.get(section, {}).get(name, {})
        if previous.get("id") and previous["id"] != detail["id"]:
            _, saved = self.history.load(previous["id"])
            changed = []
            for file in sorted(files.keys() | saved.keys()):
                if saved.get(file) == files.get(file):
                    continue
                item = {"file": file}
                if file in files and file in saved and file.lower().endswith(".png"):
                    import io

                    with Image.open(io.BytesIO(saved[file])) as a, Image.open(io.BytesIO(files[file])) as b:
                        if a.size == b.size:
                            delta = ImageChops.difference(a.convert("RGBA"), b.convert("RGBA"))
                            item["bounds"] = delta.getbbox(alpha_only=False)
                        else:
                            item["resized"] = True
                changed.append(item)
            detail.update(previous=previous["id"], differences=changed)

    def illustrate(self, comfy_url, checkpoint):
        for name, scene in self.scenes.items():
            sources, facts, style, detail = self.scene_plan(name, scene)
            if any(not path.is_file() for path in sources.values()):
                raise ValueError(f"{name} needs all reference images")
            previous = self.before.get("scenes", {}).get(name, {})
            if not detail["changed"] and previous.get("id"):
                _, files = self.history.load(previous["id"])
                identifier = previous["id"]
            else:
                image = illustrations.render(scene, style, sources, facts, self.folder, self.library, comfy_url)
                files = {scene.to: image}
                identifier = self.history.save(files, {"namespace": self.profile.namespace, "name": name, **facts})
            detail.update(id=identifier, status="needs_review")
            self._compare(name, files, detail, "scenes")
            detail["written"] = packing._deliver(self.root, files, [])
            detail["sha256"] = sha256_file(self.root / scene.to)
            checkpoint()

    def index(self):
        result = {"namespace": self.profile.namespace}
        for section in ("assets", "scenes"):
            done = {name: detail for name, detail in self.report[section].items() if "id" in detail}
            result[section] = {**self.before.get(section, {}), **done}
        return result
