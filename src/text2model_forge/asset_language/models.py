"""Models a real-time engine can draw many of: few triangles, their relief on a picture, several levels, a clip for each action.

`compiled` gives the full model that the sheets are rendered from, with a hundred thousand triangles or more. Here each
of its meshes becomes one light mesh for every level of the program's `model` line:

    painted by the forge     fewer triangles, cut into pieces on one new picture, with paint, glow and relief baked onto it
    from a library           fewer triangles, on the picture and the relief it came with
    a shape of a kit         as it is, since it is light already

The bones, their weights and the clips go along. A figure is one file, and in a set every piece is one, so a game can put
it anywhere. `model.json` says what there is, where the pieces of the set stand and how near every level is to its source.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from ..paths import as_written, resource_root
from ..settings import resolve_settings
from .appearance_audit import _first_hit
from .embody import followed
from .gltf_parts import Carrier, picture, store
from .program import Program
from .spriting import TRAVEL, times
from .texture_regions import _array
from .timing import _pack_glb, _read, _unpack_glb

LOOK = 512  # pixels across the pictures that compare a level with its source. Each level is shown half as large as the one before
SCRIPT = "build_program_models.py"


class _Mesh:
    """One mesh of the full model as the forge works on it: points that triangles share, and a corner's own place on the picture."""

    def __init__(self, doc: dict, blob: bytes, index: int):
        self.index, self.name = index, doc["meshes"][index].get("name", f"mesh_{index}")
        self.primitives = doc["meshes"][index]["primitives"]
        self.materials = [p.get("material") for p in self.primitives]
        looks = [doc["materials"][m] if m is not None else {} for m in self.materials]
        painted = [look.get("pbrMetallicRoughness", {}).get("baseColorTexture") for look in looks]
        # Shapes that blend into each other have to keep their points.
        simple = not any("targets" in p for p in self.primitives) and all("TEXCOORD_0" in p["attributes"] for p in self.primitives)
        self.way = "keep" if not simple or None in painted else "bake" if len(looks) == 1 and "normalTexture" not in looks[0] else "thin"
        loose, faces, uv, normals, which, skin, start = [], [], [], [], [], [], 0
        for i, primitive in enumerate(self.primitives):
            has = primitive["attributes"]
            loose.append(_array(doc, blob, has["POSITION"], 3).astype(float))
            corner = _array(doc, blob, primitive["indices"], 1).reshape(-1, 3).astype(np.int64)
            faces.append(corner + start)
            normals.append(_array(doc, blob, has["NORMAL"], 3).astype(float))
            uv.append(_array(doc, blob, has["TEXCOORD_0"], 2).astype(float) if "TEXCOORD_0" in has else np.zeros((len(loose[-1]), 2)))
            which.append(np.full(len(corner), i))
            if "JOINTS_0" in has:
                skin.append((_array(doc, blob, has["JOINTS_0"], 4), _array(doc, blob, has["WEIGHTS_0"], 4)))
            start += len(loose[-1])
        loose, faces, normals = np.concatenate(loose), np.concatenate(faces), np.concatenate(normals)
        self.uv, self.which = np.concatenate(uv)[faces], np.concatenate(which)
        # The picture cuts a mesh open. Closed again, it can lose triangles without tearing along those cuts.
        _, first, same = np.unique(loose.astype(np.float32), axis=0, return_index=True, return_inverse=True)
        self.points, self.faces, self.normals = loose[first], same.reshape(-1)[faces], normals[first]
        flat = (self.faces[:, 0] == self.faces[:, 1]) | (self.faces[:, 1] == self.faces[:, 2]) | (self.faces[:, 2] == self.faces[:, 0])
        self.faces, self.uv, self.which, self.facing = self.faces[~flat], self.uv[~flat], self.which[~flat], normals[faces[~flat]]
        self.skin = tuple(np.concatenate(part)[first] for part in zip(*skin)) if skin else None
        a, b, c = self.points[self.faces].transpose(1, 0, 2)
        self.area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)

    def whole(self) -> dict:
        """All of it, in the form in which Blender hands over a light one."""
        return {"points": self.points, "faces": self.faces, "uv": np.stack([self.uv[..., 0], 1 - self.uv[..., 1]], axis=-1), "normals": self.facing, "materials": self.which}


def _look(doc: dict, blob: bytes, material: dict) -> tuple[np.ndarray, dict]:
    """The paint of a material with what its mask leaves of it, and how its place on the picture is moved."""
    entry = material["pbrMetallicRoughness"]["baseColorTexture"]
    image = doc["images"][doc["textures"][entry["index"]]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    with Image.open(io.BytesIO(blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]])) as opened:
        return np.asarray(opened.convert("RGBA" if material.get("alphaMode") == "MASK" else "RGB"), np.float32) / 255, entry.get("extensions", {}).get("KHR_texture_transform", {})


def _seen(points, normals, faces, uv, which, paints, turn, frame, side):
    """One side of a mesh without any light: where it is, its paint, and which way it faces there. `normals` and `uv` belong to corners."""
    angle, (middle, span) = math.radians(turn), frame
    towards = np.array([math.sin(angle), 0.0, math.cos(angle)])
    right = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    away = points - middle
    pixels = np.stack([away @ right, -away[:, 1]], axis=1) * (side - 8) / span + side / 2
    _, ids, bary = _first_hit(pixels, away @ towards, faces, (side, side))
    there = ids >= 0
    face, weight = ids[there], bary[there]
    spot = np.einsum("ijk,ij->ik", uv[face], weight)
    colour, solid = np.zeros((len(face), 3), np.float32), np.ones(len(face), bool)
    for i, (paint, moved) in enumerate(paints):
        mine = which[face] == i
        if not mine.any():
            continue
        at, turned = spot[mine] * np.array(moved.get("scale", (1, 1))), moved.get("rotation", 0.0)
        at = np.stack([at[:, 0] * math.cos(turned) + at[:, 1] * math.sin(turned), at[:, 1] * math.cos(turned) - at[:, 0] * math.sin(turned)], axis=1) + np.array(moved.get("offset", (0, 0)))
        high, wide = paint.shape[:2]
        found = paint[np.floor((at[:, 1] % 1) * high).astype(int).clip(0, high - 1), np.floor((at[:, 0] % 1) * wide).astype(int).clip(0, wide - 1)]
        colour[mine], solid[mine] = found[:, :3], found[:, 3] >= 0.5 if paint.shape[2] == 4 else True
    # What a mask cut away is not there. A leaf behind the hole is missed, on both pictures alike.
    there[there], colour, face, weight = solid, colour[solid], face[solid], weight[solid]
    facing = np.einsum("ijk,ij->ik", normals[face], weight)
    lit = np.clip(facing @ (towards + 0.7 * np.array([0, 1, 0]) + 0.5 * right), 0, None) / 1.4
    shown = np.full((side, side, 3), 0.16, np.float32)
    shown[there] = colour * (0.35 + 0.65 * lit[:, None])
    flat = np.zeros((side, side, 3), np.float32)
    flat[there] = colour
    return there, flat, shown


def _alike(one, other) -> tuple[float, float]:
    """How much of two outlines agrees, a pixel more or less, and how far their paint is apart where it is worst.

    Grain that moved by a pixel is still the same paint, so each spot stands for the area around it, a twelfth of the
    picture wide. The worst fiftieth of them counts. On average, an arm that turned black is lost among the rest."""
    from scipy.ndimage import binary_dilation, uniform_filter

    (here, paint, _), (there, repaint, _) = one, other
    wider, both = np.ones((3, 3), bool), here & there
    missed = (here & ~binary_dilation(there, wider)) | (there & ~binary_dilation(here, wider))
    around = round(len(here) / 12)
    weight = uniform_filter(both.astype(np.float32), around)
    apart = np.abs(uniform_filter((paint - repaint) * both[..., None], (around, around, 0))).mean(axis=2) / np.maximum(weight, 1e-6)
    counts = both & (weight > 0.3)
    return 1 - float(missed.sum() / max(1, (here | there).sum())), float(np.quantile(apart[counts], 0.98)) if counts.any() else 0.0


def _worked(out: Path, jobs: list[dict], settings, blender: Path | None) -> dict:
    """Let Blender make the light meshes, a few at once because most of its steps use one core. Nothing of it needs a graphics card."""
    from .build_review import _blender

    program = str(blender or _blender())
    asked = {name: settings.get(f"models.{name}") for name in ("crumb", "charts_smooth", "small_chart", "unwrap_steps", "margin_pixels", "samples")}

    def one(job):
        folder = out / job["name"]
        (folder / "job.json").write_text(json.dumps({"settings": asked, **job}, indent=1), encoding="utf-8")
        done = subprocess.run(
            [program, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(resource_root() / "blender" / SCRIPT), "--", str(folder)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=settings.get("models.timeout_seconds"))
        (folder / "blender.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        if done.returncode or not (folder / "made.json").is_file():
            raise ValueError(f"Blender failed, see {folder / 'blender.log'}: {(done.stderr or done.stdout).strip()[-300:]}")
        return json.loads((folder / "made.json").read_text(encoding="utf-8"))["levels"]

    # The one with the most triangles takes longest, so it goes first.
    jobs = sorted(jobs, key=lambda job: -job["levels"][0]["faces"])
    with ThreadPoolExecutor(settings.get("models.at_once")) as pool:
        return dict(zip([job["name"] for job in jobs], pool.map(one, jobs)))


def _asked(program: Program, meshes: list[_Mesh], settings) -> dict[int, list[dict]]:
    """How many triangles and pixels each mesh of one file gets on every level. They are shared by how much surface there is to cover."""
    heavy = [m for m in meshes if m.way != "keep"]
    if not heavy:
        return {}
    whole, largest, want = sum(m.area for m in heavy), max(m.area for m in heavy), program.model
    least, smallest = settings.get("models.least_faces"), settings.get("models.smallest_texture")
    out = {}
    for mesh in heavy:
        side = want.texture * 2 ** round(math.log2(math.sqrt(mesh.area / largest)))
        out[mesh.index] = [{"name": f"level_{k}", "faces": min(len(mesh.faces), max(least, round(want.faces * mesh.area / whole * settings.get("models.level_share") ** k))),
                            "texture": int(max(smallest, side / 2 ** k))} for k in range(want.levels)]
    return out


def _smaller(doc: dict, blob: bytearray, side: int) -> tuple[dict, bytes]:
    """The same file with no picture larger than this. A picture that already fits keeps its bytes."""
    made, out = copy.deepcopy(doc), bytearray()
    pictures = {image["bufferView"]: image for image in made.get("images", ())}
    for number, view in enumerate(made["bufferViews"]):
        data = bytes(blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]])
        if number in pictures:
            with Image.open(io.BytesIO(data)) as image:
                if max(image.size) > side:
                    grow, packed = side / max(image.size), io.BytesIO()
                    small = image.resize([max(1, round(v * grow)) for v in image.size], Image.LANCZOS)
                    small.save(packed, "PNG") if image.format == "PNG" else small.convert("RGB").save(packed, "JPEG", quality=92, subsampling=0)
                    data = packed.getvalue()
        out.extend(b"\0" * (-len(out) % 4))
        view.update(byteOffset=len(out), byteLength=len(data))
        out.extend(data)
    out.extend(b"\0" * (-len(out) % 4))
    made["buffers"] = [{"byteLength": len(out)}]
    return made, bytes(out)


class _File:
    """One file of one level while it is put together."""

    def __init__(self, program: Program, source: dict, blob: bytes, extras: dict):
        self.doc = {"asset": {"version": "2.0", "extras": {"status": "unreviewed", "revision": program.revision, **extras}}, "scene": 0, "scenes": [{"nodes": [0]}],
                    "nodes": [], "materials": [], "meshes": [], "bufferViews": [], "accessors": []}
        self.blob = bytearray()
        self.source, self.carrier = source, Carrier(source, blob, self.doc, self.blob)

    def light(self, mesh: _Mesh, arrays, pictures: dict[str, bytes]) -> tuple[int, dict]:
        """Add a light mesh. Returns its index and its arrays by corner, for the comparison."""
        points, faces, uv, normals, which = (arrays[name] for name in ("points", "faces", "uv", "normals", "materials"))
        uv = np.stack([uv[..., 0], 1 - uv[..., 1]], axis=-1)  # a glTF picture starts at the top
        primitives, sheet = [], None
        if pictures:
            sheet = {role: picture(self.doc, self.blob, data, "image/png") for role, data in pictures.items()}
        for i, number in enumerate(mesh.materials):
            mine = which == i
            if not mine.any():
                continue
            corner = faces[mine].ravel()
            # Rounded for the search only: a point is split where the picture is cut, not by the last bit of a number.
            key = np.concatenate([corner[:, None], np.round(uv[mine].reshape(-1, 2) * 65536), np.round(normals[mine].reshape(-1, 3) * 1024)], axis=1)
            _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
            place, facing = points[corner[first]], normals[mine].reshape(-1, 3)[first]
            has = {"POSITION": store(self.doc, self.blob, place, "VEC3", 34962), "NORMAL": store(self.doc, self.blob, facing, "VEC3", 34962),
                   "TEXCOORD_0": store(self.doc, self.blob, uv[mine].reshape(-1, 2)[first], "VEC2", 34962)}
            if mesh.skin:
                joints, weights = followed(mesh.points, mesh.normals, *mesh.skin, place, facing)
                has.update(JOINTS_0=store(self.doc, self.blob, joints, "VEC4", 34962, 5123), WEIGHTS_0=store(self.doc, self.blob, weights, "VEC4", 34962))
            if sheet:
                material = copy.deepcopy(self.source["materials"][number])
                material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": sheet["color"]}
                if "gloss" in sheet:
                    material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": sheet["gloss"]}
                material["normalTexture"] = {"index": sheet["normal"]}
                if "glow" in sheet:
                    material["emissiveTexture"] = {"index": sheet["glow"]}
                self.carrier._used(material)
                self.doc["materials"].append(material)
                number = len(self.doc["materials"]) - 1
            else:
                number = self.carrier.take("materials", number)
            primitives.append({"attributes": has, "indices": store(self.doc, self.blob, back.reshape(-1), "SCALAR", 34963, 5125), "material": number})
        self.doc["meshes"].append({"name": mesh.name, "primitives": primitives})
        return len(self.doc["meshes"]) - 1, {"points": points, "faces": faces, "uv": uv, "normals": normals, "which": which}

    def figure(self, meshes: dict[int, int]) -> None:
        """All joints as they are, with these meshes in place of the full ones."""
        self.doc.update(nodes=copy.deepcopy(self.source["nodes"]), scenes=copy.deepcopy(self.source["scenes"]))
        for node in self.doc["nodes"]:
            if "mesh" in node:
                node["mesh"] = meshes[node["mesh"]]
        if self.source.get("skins"):
            self.doc["skins"] = [{**skin, **({"inverseBindMatrices": self.carrier.take("accessors", skin["inverseBindMatrices"])} if "inverseBindMatrices" in skin else {})} for skin in self.source["skins"]]

    def clips(self, clip, phases: list[dict], rate: int) -> list[dict]:
        """One clip for each phase, on the spot and from its own second zero. Who walks is moved by the game, at the speed its feet have."""
        nodes, report, made = self.doc["nodes"], [], []
        carried = next(n for n in self.source["scenes"][0]["nodes"])
        default = {"translation": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0, 1.0), "scale": (1.0, 1.0, 1.0)}
        for phase in phases:
            travel, length = phase["action"] in TRAVEL, phase["end_s"] - phase["start_s"]
            if travel:
                # One whole cycle, the one that the sheets show.
                whole = length / (phase.get("cycles") or phase["steps"] / 2)
                at = np.array(times(phase, SimpleNamespace(frames=max(2, round(whole * rate)), loop=True, contact=None)))
                at = np.append(at, at[0] + whole)
            else:
                at = np.linspace(phase["start_s"], phase["end_s"], max(2, round(length * rate) + 1))
            clock, channels, samplers, poses = store(self.doc, self.blob, at - at[0], "SCALAR"), [], [], []
            speed = 0.0
            for (node, path) in sorted(clip.tracks):
                if path == "weights":
                    values = clip.sample(node, path, at, ())
                else:
                    values = clip.sample(node, path, at, default[path])
                    if node == carried and path == "translation":
                        values = values.copy()
                        if travel:
                            speed = float((values[-1, 2] - values[0, 2]) / (at[-1] - at[0]))
                            values[:, 2] -= values[0, 2] + speed * (at - at[0]) - nodes[carried].get("translation", (0, 0, 0))[2]
                        else:
                            values[:, 2] -= phase["start_z"]
                poses.append(np.abs(values[-1] - values[0]).max() if path != "rotation" else min(np.abs(values[-1] - values[0]).max(), np.abs(values[-1] + values[0]).max()))
                channels.append({"sampler": len(samplers), "target": {"node": node, "path": path}})
                samplers.append({"input": clock, "interpolation": "LINEAR", "output": store(
                    self.doc, self.blob, values.ravel() if path == "weights" else values, {"rotation": "VEC4", "weights": "SCALAR"}.get(path, "VEC3"))})
            events = {}
            if "release" in phase:
                events["release"] = {**phase["release"], "time_s": round(phase["contact_s"] - phase["start_s"], 5)}
            made.append({"name": phase["phase"], "channels": channels, "samplers": samplers,
                         **({"extras": events} if events else {})})
            moved = phase["end_z"] - phase["start_z"]
            report.append({"name": phase["phase"], "action": phase["action"], "seconds": round(float(at[-1] - at[0]), 4), "loops": bool(max(poses) < 0.005) and "contact_s" not in phase,
                           **({"speed_m_s": round(speed, 4)} if travel else {"moves_m": round(moved, 4)} if abs(moved) > 1e-4 else {}),
                           **({"contact_s": round(phase["contact_s"] - phase["start_s"], 4)} if "contact_s" in phase and not travel else {}),
                           **events, **({"strike": phase["strike"]} if phase.get("strike") else {})})
        self.doc["animations"] = made
        return report

    def whole(self) -> tuple[dict, bytearray]:
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        for name in ("materials", "meshes"):
            if not self.doc[name]:
                self.doc.pop(name)
        return self.doc, self.blob


def _made_from(program: Program, data: bytes, report: dict, asked: dict) -> str:
    code = [as_written(resource_root() / "blender" / SCRIPT), *(as_written(Path(__file__).with_name(name)) for name in ("models.py", "gltf_parts.py", "spriting.py"))]
    facts = json.dumps([program.model.model_dump(mode="json"), report.get("intervals"), asked], sort_keys=True).encode()
    return hashlib.sha256(b"".join(hashlib.sha256(piece).digest() for piece in (data, facts, *code))).hexdigest()


def models(program: Program, data: bytes, report: dict, out: Path, *, blender: Path | None = None, reuse: bool = False, library=None) -> dict:
    """Write the light models of `data`, which was compiled from `program`, with `model.json` and a picture that compares each level with its source."""
    if program.model is None:
        raise ValueError("add a line such as: model 20000 levels 3 texture 2048")
    settings, manifest = resolve_settings(), out / "model.json"
    made_from = _made_from(program, data, report, settings.get("models"))
    if library:
        from ..schemas import AssetStage
        from .program import key

        action = key(["models", made_from, program.revision])
        library.fetch(action, out)
    before = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    if reuse and before.get("made_from") == made_from and all((out / name).is_file() for name in files_of(before)):
        return {**before, "reused": True}
    if out.exists() and any(out.iterdir()) and not any((out / name).is_file() for name in ("model.json", "making.json")):
        raise ValueError(f"{out} holds other files; use a new folder")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    out = out.resolve()
    # The manifest comes last. After a failure this file tells whose folder it is.
    (out / "making.json").write_text(json.dumps({"asset": program.asset, "made_from": made_from}) + "\n", encoding="utf-8")
    doc, blob = _unpack_glb(data)
    used = sorted({node["mesh"] for node in doc["nodes"] if "mesh" in node})
    owners = {index: next(node for node in doc["nodes"] if node.get("mesh") == index) for index in used}
    # The ground of a set is a picture as large as the set. A game lays its own, from the surfaces.
    left = [owners[i]["extras"]["part_id"] for i in used if program.kit == "diorama" and owners[i]["extras"]["part_id"] in ("ground", "road")]
    used = [i for i in used if owners[i]["extras"]["part_id"] not in left]
    if not used:
        raise ValueError("it has nothing but its ground, so there is no model to make")
    meshes = {i: _Mesh(doc, blob, i) for i in used}
    groups = {owners[i]["extras"]["part_id"]: [i] for i in used} if program.kit == "diorama" else {program.asset: used}
    wanted, jobs = {}, []
    for members in groups.values():
        wanted |= _asked(program, [meshes[i] for i in members], settings)
    for i, levels in wanted.items():
        mesh, name = meshes[i], f"mesh_{i}"
        # A level that may have as many triangles as there are is the model itself.
        if not (lighter := [level for level in levels if level["faces"] < len(mesh.faces)]):
            continue
        (out / name).mkdir()
        np.savez(out / name / "mesh.npz", **{key: value for key, value in mesh.whole().items() if key != "normals"})
        job = {"name": name, "levels": lighter}
        if mesh.way == "bake":
            look = doc["materials"][mesh.materials[0]]
            for role, entry in (("color", look["pbrMetallicRoughness"]["baseColorTexture"]), ("gloss", look["pbrMetallicRoughness"].get("metallicRoughnessTexture")), ("glow", look.get("emissiveTexture"))):
                if entry:
                    view = doc["bufferViews"][doc["images"][doc["textures"][entry["index"]]["source"]]["bufferView"]]
                    job[role] = f"{role}.png"
                    (out / name / job[role]).write_bytes(blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]])
        jobs.append(job)
    built = _worked(out, jobs, settings, blender) if jobs else {}
    clip = _read(data, report["clip"]) if report.get("clip") and report.get("intervals") else None
    made, rows, clips = [], [], []
    for name, members in groups.items():
        levels = []
        for k in range(program.model.levels if any(i in wanted for i in members) else 1):
            file, placed, near = _File(program, doc, blob, {"part_id": name, "level": k}), {}, []
            for i in members:
                mesh = meshes[i]
                if i not in wanted:
                    placed[i] = file.carrier.take("meshes", i)
                    continue
                folder = out / f"mesh_{i}"
                if entry := next((made_ for made_ in built.get(folder.name, ()) if made_["name"] == f"level_{k}"), None):
                    with np.load(folder / f"level_{k}.npz") as arrays:
                        placed[i], light = file.light(mesh, arrays, {role: (folder / file_).read_bytes() for role, file_ in entry.get("pictures", {}).items()})
                else:
                    entry = {"triangles": len(mesh.faces)}
                    placed[i], light = file.light(mesh, mesh.whole(), {})
                near.append((mesh, light, entry, wanted[i][k]))
            if program.kit == "diorama":
                file.doc["nodes"] = [{"name": name, "mesh": placed[members[0]], "extras": {"part_id": name}}]
            else:
                file.figure(placed)
            if clip and k == 0:
                clips = file.clips(clip, report["intervals"], settings.get("models.frames"))
            document, packed = file.whole()
            if near:
                document, packed = _smaller(document, packed, max(want["texture"] for *_, want in near))
            path = f"{name}.glb" if k == 0 else f"{name}_LOD{k}.glb"
            (out / path).write_bytes(_pack_glb(document, packed))
            triangles = sum(document["accessors"][p["indices"]]["count"] // 3 for m in document["meshes"] for p in m["primitives"])
            compared = [_compared(doc, blob, mesh, light, entry, out / f"mesh_{mesh.index}", max(64, LOOK >> k)) for mesh, light, entry, _ in near]
            rows += [(f"{name} {mesh.name if len(members) > 1 else ''} {'full' if k == 0 else ''}", mesh.index, k, result.pop("picture"), len(mesh.faces), entry["triangles"]) for (mesh, _, entry, _), result in zip(near, compared)]
            levels.append({"file": path, "triangles": triangles, **({"texture": max(want["texture"] for *_, want in near), "alike_at_px": max(64, LOOK >> k),
                           "outline": round(min(r["outline"] for r in compared), 4), "paint": round(max(r["paint"] for r in compared), 4)} if compared else {})})
        places = [node for node in doc["nodes"] if node.get("mesh") in members]
        box = [np.min([meshes[i].points.min(axis=0) for i in members], axis=0), np.max([meshes[i].points.max(axis=0) for i in members], axis=0)]
        made.append({
            "name": name, "full_triangles": sum(len(meshes[i].faces) for i in members), "levels": levels,
            **({"box": [round(float(v), 4) for v in box[1] - box[0]], "stands": [
                {"x": round(node["translation"][0], 4), "z": round(node["translation"][2], 4), "turn": round(math.degrees(2 * math.atan2(*(node.get("rotation", (0, 0, 0, 1))[n] for n in (1, 3)))), 2),
                 "scale": round(node.get("scale", (1, 1, 1))[0], 4)} for node in places]} if program.kit == "diorama" else {})})
    if rows:
        _sheet(rows, out / "compare.png")
    worst = [(m["name"], level) for m in made for level in m["levels"] if level.get("outline", 1) < settings.get("models.least_outline") or level.get("paint", 0) > settings.get("models.most_paint")]
    result = {
        "schema_version": 1, "asset": program.asset, "revision": program.revision, "status": "needs_review", "axes": "metres, y up, the front looks along z",
        "made_from": made_from, "models": made, **({"clips": clips, "frames_per_second": settings.get("models.frames")} if clips else {}), **({"left_out": left} if left else {}),
    }
    if worst:
        (out / "making.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        name, level = worst[0]
        raise ValueError(f"{level['file']} is too far from its source: {level['outline']:.0%} of its outline agrees and its paint is {level['paint']:.3f} away. "
                         f"See {out / 'compare.png'}, and give the model line more triangles or fewer levels")
    for job in jobs:
        shutil.rmtree(out / job["name"])
    (out / "making.json").unlink()
    manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if library:
        library.publish(action, out, ["model.json", *files_of(result)], AssetStage.optimization)
    return result


def files_of(manifest: dict) -> list[str]:
    """The files a manifest speaks of."""
    return [level["file"] for model in manifest["models"] for level in model["levels"]]


def _compared(doc, blob, mesh: _Mesh, light: dict, entry: dict, folder: Path, side: int) -> dict:
    """A level and its source from four sides, at the size that level is for."""
    source = [_look(doc, blob, doc["materials"][number]) for number in mesh.materials]
    if entry.get("pictures"):
        with Image.open(folder / entry["pictures"]["color"]) as image:
            own = [(np.asarray(image.convert("RGB"), np.float32) / 255, {})]
    else:
        own = source
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    frame = (low + high) / 2, float(np.linalg.norm((high - low)[[0, 2]]) if np.linalg.norm((high - low)[[0, 2]]) > high[1] - low[1] else high[1] - low[1])
    outline, paint, pictures = [], [], []
    for turn in (0, 90, 180, 270):
        full = _seen(mesh.points, mesh.normals[mesh.faces], mesh.faces, mesh.uv, mesh.which, source, turn, frame, side)
        thin = _seen(light["points"], light["normals"], light["faces"], light["uv"], light["which"], own, turn, frame, side)
        agrees, apart = _alike(full, thin)
        outline.append(agrees)
        paint.append(apart)
        pictures.append((full[2], thin[2]))
    return {"outline": min(outline), "paint": max(paint), "picture": pictures}


def _sheet(rows, path: Path) -> None:
    """Every level beside its source, one row each: four sides of the source, then four of the level."""
    cell = LOOK // 2
    sheet = Image.new("RGB", (8 * cell, len(rows) * (cell + 18)), (24, 24, 24))
    words = ImageDraw.Draw(sheet)
    for row, (name, _, level, pictures, full, few) in enumerate(rows):
        top = row * (cell + 18)
        words.text((6, top + 3), f"{name.strip()}: {full:,} triangles", fill=(230, 230, 230))
        words.text((4 * cell + 6, top + 3), f"level {level}: {few:,} triangles", fill=(230, 230, 230))
        for i, pair in enumerate(pictures):
            for half, picture_ in enumerate(pair):
                image = Image.fromarray((np.clip(picture_, 0, 1) * 255).astype(np.uint8)).resize((cell, cell), Image.LANCZOS)
                sheet.paste(image, ((half * 4 + i) * cell, top + 18))
    sheet.save(path)
