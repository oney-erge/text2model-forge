"""Build textured walk fixtures and replay the .forge equipment edits.

python -m scripts.hybrid_equipment.build --sources PAIR/old --out NEW_DIRECTORY
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from text2model_forge.asset_language.program import Program, apply, compile_program
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.asset_language.timing import _pack_glb

from .geometry import Mesh, handle, partition, read_mesh
from .motion import skeleton, tracks, weights

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/asset-language/hybrid"


@dataclass
class Fixture:
    source: Program
    binding: dict
    body: Mesh
    weapon: Mesh
    textures: dict
    split: dict


def decode(source, folder, binding, infer_grip=False):
    original, textures = read_mesh(
        folder / f"{source.asset}-raw.glb", source.reference_sha256
    )
    if infer_grip:
        from .propose import suggest

        # Only the right hand is supported by this experiment. Ignore all grip labels.
        binding = {**binding, **suggest(original, "right")}
    region, report = partition(original, binding)
    if infer_grip:
        report["proposal"] = {
            k: binding[k]
            for k in (
                "grip",
                "cut_y",
                "seed_radius",
                "shaft_radius",
                "circular_sections",
            )
        }
    return Fixture(
        source,
        binding,
        original.take(~region),
        original.take(region, binding["grip"]),
        textures,
        report,
    )


def intent(program):
    parts = {part.id: part for part in program.parts}
    if (
        set(parts) != {"body", "weapon"}
        or parts["body"].kind != "skin"
        or parts["weapon"].kind != "rigid_held"
        or parts["weapon"].parent != "body"
        or parts["weapon"].socket != "hand_right"
    ):
        raise ValueError("Expected one skinned body with one rigid item in hand_right")
    if (
        len(program.phases) != 1
        or program.phases[0].action != "walk"
        or program.phases[0].target != "body"
    ):
        raise ValueError("This experiment supports one walk phase")
    return parts["weapon"]


class Scene:
    def __init__(self):
        self.blob = bytearray()
        self.doc = {
            key: []
            for key in (
                "nodes",
                "meshes",
                "bufferViews",
                "accessors",
                "textures",
                "images",
                "materials",
            )
        }
        self.doc.update(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": []}])
        self.materials = {}

    def push(self, table, record):
        self.doc[table].append(record)
        return len(self.doc[table]) - 1

    def block(self, data):
        key = self.push(
            "bufferViews",
            {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)},
        )
        self.blob.extend(data)
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        return key

    def array(self, values, kind, dtype="<f4", *, bounds=False):
        data = np.asarray(values, dtype=dtype)
        if not np.isfinite(data).all():
            raise ValueError("Invalid GLB data")
        attrs = {
            "type": kind,
            "count": len(data),
            "bufferView": self.block(data.tobytes()),
            "componentType": {"<u4": 5125, "u1": 5121, "<f4": 5126}[dtype],
        }
        if bounds:
            attrs["min"] = np.atleast_1d(data.min(axis=0)).tolist()
            attrs["max"] = np.atleast_1d(data.max(axis=0)).tolist()
        return self.push("accessors", attrs)

    def textured_material(self, fixture):
        name = fixture.source.asset
        if name not in self.materials:
            pbr = {}
            for slot, (mime, data) in fixture.textures.items():
                image = self.push(
                    "images", {"mimeType": mime, "bufferView": self.block(data)}
                )
                pbr[slot] = {"index": self.push("textures", {"source": image})}
            self.materials[name] = self.push(
                "materials", {"name": name, "pbrMetallicRoughness": pbr}
            )
        return self.materials[name]

    def primitive(self, mesh, material, skin=None, textured=True):
        normals = mesh.normals.astype(float)
        length = np.linalg.norm(normals, axis=1)
        normals[length < 1e-8] = [0.0, 1.0, 0.0]
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        attrs = {
            "POSITION": self.array(mesh.positions, "VEC3", bounds=True),
            "NORMAL": self.array(normals, "VEC3"),
        }
        if textured:
            attrs["TEXCOORD_0"] = self.array(mesh.uv, "VEC2")
        if skin is not None:
            joints, influence = skin
            attrs.update(
                JOINTS_0=self.array(joints, "VEC4", "u1"),
                WEIGHTS_0=self.array(influence, "VEC4"),
            )
        indices = self.array(mesh.triangles.ravel(), "SCALAR", "<u4")
        for index in [*attrs.values(), indices]:
            view = self.doc["accessors"][index]["bufferView"]
            self.doc["bufferViews"][view]["target"] = (
                34963 if index == indices else 34962
            )
        return {"material": material, "attributes": attrs, "indices": indices}

    def node(self, name, parent=None, **fields):
        node = self.push("nodes", {"name": name, **fields})
        if parent is None:
            self.doc["scenes"][0]["nodes"].append(node)
        else:
            self.doc["nodes"][parent].setdefault("children", []).append(node)
        return node

    def encode(self):
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        return _pack_glb(self.doc, self.blob)


def animate(scene, body, duration):
    rig = skeleton(body.binding)
    motion = tracks(rig, body.binding)
    ids, inverse = {}, []
    animation = {"name": "walk", "samplers": [], "channels": []}
    timeline = scene.array(
        np.linspace(0, duration, len(motion["hips"][0])), "SCALAR", bounds=True
    )
    for name, (parent, point) in rig.items():
        local = point if parent is None else point - rig[parent][1]
        node = ids[name] = scene.node(name, ids.get(parent), translation=local.tolist())
        matrix = np.eye(4)
        matrix[:3, 3] = -point
        inverse.append(matrix.T.ravel())
        for path, kind, samples in zip(
            ("translation", "rotation"), ("VEC3", "VEC4"), motion[name]
        ):
            animation["channels"].append(
                {
                    "target": {"node": node, "path": path},
                    "sampler": len(animation["samplers"]),
                }
            )
            animation["samplers"].append(
                {"input": timeline, "output": scene.array(samples, kind)}
            )
    scene.doc["animations"] = [animation]
    scene.doc["skins"] = [
        {
            "joints": list(ids.values()),
            "skeleton": ids["hips"],
            "inverseBindMatrices": scene.array(inverse, "MAT4"),
        }
    ]
    skin = weights(body.body.positions, body.binding, rig)
    primitive = scene.primitive(body.body, scene.textured_material(body), skin)
    geometry = scene.push("meshes", {"name": "body", "primitives": [primitive]})
    scene.node("body", mesh=geometry, skin=0)
    return ids


def assemble(program, bodies, inventory):
    item = intent(program)
    body = bodies[program.asset]
    if (
        program.reference_sha256 != body.source.reference_sha256
        or program.parts[0] != body.source.parts[0]
    ):
        raise ValueError("The input body does not match the bound reference")
    held = inventory.get((item.shape, item.paint))
    if held is None:
        raise ValueError("Unbound shape or material")
    phase = program.phases[0]
    duration = phase.seconds / phase.rate
    scene = Scene()
    ids = animate(scene, body, duration)
    body_digest = hashlib.sha256(scene.blob).hexdigest()
    scale = body.binding["socket_scale"][item.shape]
    grip_material = scene.push(
        "materials",
        {
            "name": "grip interior",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.105, 0.039, 0.021, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
            },
        },
    )
    primitives = [
        scene.primitive(held.weapon, scene.textured_material(held)),
        scene.primitive(handle(held.binding), grip_material, textured=False),
    ]
    mesh = scene.push("meshes", {"name": item.shape, "primitives": primitives})
    scene.node(
        item.id,
        ids[item.socket],
        mesh=mesh,
        scale=[scale] * 3,
        extras={"shape": item.shape, "source_sha256": held.source.reference_sha256},
    )
    scene.doc["asset"]["extras"] = {
        "revision": program.revision,
        "asset": program.asset,
    }
    payload = scene.encode()
    return payload, {
        "revision": program.revision,
        "asset": program.asset,
        "body_source": body.source.reference_sha256,
        "weapon_source": held.source.reference_sha256,
        "socket": item.socket,
        "shape": item.shape,
        "duration_seconds": duration,
        "scale": scale,
        "body_buffer_sha256": body_digest,
        "source_split": body.split,
        "weapon_triangles": len(held.weapon.triangles),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
    }


def build(sources, out, examples=EXAMPLES, infer_grip=False):
    if sources.resolve() == out.resolve():
        raise ValueError(
            "Use a separate output directory to protect the original walks"
        )
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty directory to preserve previous builds")
    bindings = json.loads((examples / "bindings.json").read_text(encoding="utf8"))
    bodies, inventory = {}, {}
    for name, binding in bindings.items():
        program = read(examples / f"{name}.forge")
        part = intent(program)
        if program.asset != name or (part.shape, part.paint) in inventory:
            raise ValueError("Ambiguous fixture binding")
        fixture = bodies[name] = decode(program, sources, binding, infer_grip)
        inventory[part.shape, part.paint] = fixture
    out.mkdir(parents=True, exist_ok=True)
    for name, fixture in bodies.items():
        source = fixture.source
        original = None
        variants = [(name, source)] + [
            (path.stem, apply(source, parse_patch(path.read_text(encoding="utf8"))))
            for path in sorted(examples.glob(name + "-*.edit"))
        ]
        for label, program in variants:
            payload, record = assemble(program, bodies, inventory)
            if source != program:
                plan = compile_program(program, source)
                record.update(
                    parent_revision=source.revision,
                    build=plan["build"],
                    reuse=plan["reuse"],
                )
                if record["body_buffer_sha256"] != original:
                    raise ValueError("Equipment change touched body or motion")
            else:
                original = record["body_buffer_sha256"]
            with (out / f"{label}.glb").open("xb") as stream:
                stream.write(payload)
            with (out / f"{label}.json").open("x", encoding="utf8") as stream:
                stream.write(json.dumps(record, indent=2) + "\n")
            print(label, record["shape"], len(payload), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    parser.add_argument(
        "--infer-grip",
        action="store_true",
        help="estimate the vertical handle and hand extent from the source surface",
    )
    args = parser.parse_args()
    build(args.sources, args.out, args.examples, args.infer_grip)
