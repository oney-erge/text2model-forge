"""T2 by itself: export a trained run as a bundle, and animate a person's own character with it.

    forge-motion sample --model BUNDLE --rig my_character.glb --prompt "She turns around and waves." --out animated.glb
    forge-motion check --clip animated.glb [--action punch]
    forge-motion judge --model T3-BUNDLE --clip animated.glb
    forge-motion export --run RUN --reader READER --out BUNDLE

The character may be a skinned .glb or .gltf, a .bvh or the Forge's own .json. A GLB comes back as it was, with one more
animation; any of them can also be written as .bvh or .npz."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import struct
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, quat_multiply, quat_normalize

CLIP = "openai/CLIP ViT-B/32"
CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
SENTENCES = "sentence-transformers/all-MiniLM-L6-v2"          # what the small reader reads a sentence with (Apache-2.0)
MODEL_FIELDS = ("dim", "depth", "heads", "v2", "paired_props", "styles", "action_input", "predicts", "root_mode", "window", "joint_text",
                "parameters", "manifest_sha256", "licence")


def export_bundle(run: Path, out: Path, reader: Path | None = None, not_taught: Path | None = None, taught: Path | None = None,
                  recordings: Path | None = None, body: list[Path] | None = None) -> dict:
    """``taught``: the list of sentences the model is asked, where an exam has cut it to the ones the model shows (else every sentence
    of the cache, ``said.lessons``). ``recordings``: the file of ``recordings_build``. ``body``: the skeletons (Forge .json) on which people's
    motion is made before it is moved onto a person's character: ``body.json`` for every action, ``body-ACTION.json`` for one that was
    taught on other skeletons."""
    import torch
    from safetensors.torch import save_file

    from .data import stats_file

    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if meta.get("kind") != "t2":
        raise ValueError("A T2 run is required")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Export to an empty bundle directory")
    config = {key: meta[key] for key in MODEL_FIELDS if key in meta}
    config.update(format=1, text_encoder=CLIP, text_encoder_revision=CLIP_REVISION,
                  training={"prop_dropout": meta.get("training", {}).get("prop_dropout")})
    stats = stats_file(config.get("root_mode", "world"))
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    config["checkpoint_step"] = state["step"]
    out.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in state["ema"].items()}, out / "model.safetensors")
    shutil.copyfile(Path(meta["cache"]) / stats, out / stats)
    # The small reader: everyday words to the actions T2 was taught; and a second one that knows what nobody taught: it only tells the person.
    for folder, place in ((reader, out / "reader"), (not_taught if reader is not None else None, out / "reader/not-taught")):
        if folder is None:
            continue
        saved = torch.load(Path(folder) / "reader.pt", map_location="cpu", weights_only=True)
        place.mkdir()
        save_file({name: tensor.contiguous() for name, tensor in saved["head"].items()}, place / "reader.safetensors")
        own = (Path(folder) / "encoder").is_dir()          # a sentence encoder that was trained along goes with it; else the public one is used
        if own:
            shutil.copytree(Path(folder) / "encoder", place / "encoder")
        (place / "reader.json").write_text(json.dumps({k: v for k, v in saved.items() if k != "head"} | {"encoder": "encoder" if own else SENTENCES}, indent=1), encoding="utf-8")
    from .recordings import FILE
    from .said import lessons

    known = lessons(Path(meta["cache"])) if taught is None else json.loads(taught.read_text(encoding="utf-8"))
    (out / "taught.json").write_text(json.dumps(known, indent=1) + "\n", encoding="utf-8")
    for one in body or ():
        if not re.fullmatch(r"body(-[a-z_]+)?\.json", one.name):
            raise ValueError(f"{one.name}: a body is named body.json, or body-ACTION.json for one action")
        (out / one.name).write_text(ArticulationSpec.model_validate_json(one.read_text(encoding="utf-8")).model_dump_json(), encoding="utf-8")
    if recordings is not None:
        shutil.copyfile(recordings, out / FILE)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def holds_its_arms(spec: ArticulationSpec) -> bool:
    """Whether a person rests with an elbow bent by more than 40 degrees: a character that already stands as it holds its things (a
    sword up, a shield before it). Its motion is made on its own skeleton, which keeps that hold; moved over from a body with
    straight arms, a knight carried its sword across its legs (24 December)."""
    from text2model_forge.articulation.motion import rest_world

    place, part = rest_world(spec)[:, :3, 3], {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    for side in "lr":
        if not all(f"{name}_{side}" in part for name in ("upper_arm", "lower_arm", "hand")):
            continue
        upper = place[part[f"lower_arm_{side}"]] - place[part[f"upper_arm_{side}"]]
        lower = place[part[f"hand_{side}"]] - place[part[f"lower_arm_{side}"]]
        long = float(np.linalg.norm(upper) * np.linalg.norm(lower))
        if long > 1e-9 and float(upper @ lower) / long < np.cos(np.radians(40.0)):
            return True
    return False


def made_on_itself(spec: ArticulationSpec, people) -> bool:
    """Whether the motion of a character from a file is made on its own skeleton. A person's is made on a body the model learned and
    moved over: the character is a body it has not seen. With a model of people's motion (``people``) that holds for every person; the
    older model alone keeps a person that rests with bent arms on its own skeleton (25 December: a free woman who rests so and holds
    nothing moved 21 cm in two seconds there when she was asked to walk; on the known body she walks, and a knight keeps its sword)."""
    return spec.family != "humanoid" or people is None and holds_its_arms(spec)


class Sampler:
    def __init__(self, bundle: Path, device: str = "cpu"):
        from safetensors.torch import load_file

        from .data import load_stats
        from .model import FlowT2

        config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        if config.get("format") != 1 or config.get("text_encoder") != CLIP:
            raise ValueError("Unsupported T2 bundle")
        self.model = FlowT2(dim=config["dim"], depth=config["depth"], heads=config["heads"],
                            v2=config.get("v2", False), paired_props=config.get("paired_props", False),
                            styles=len(config.get("styles") or []), predicts=config.get("predicts", "velocity"),
                            actions=len(config.get("action_input") or []))
        self.model.load_state_dict(load_file(bundle / "model.safetensors"))
        self.model.to(device).eval()
        self.config = config
        self.stats = load_stats(bundle, config.get("root_mode", "world"))
        self.device = device
        self.text_cache: dict = {}
        self._reader = self._other = None
        from .recordings import Recordings
        from .said import offered

        self.recordings = Recordings.beside(bundle)
        self.taught = json.loads((bundle / "taught.json").read_text(encoding="utf-8")) if (bundle / "taught.json").exists() else {}
        self.bodies = {file.stem[5:]: ArticulationSpec.model_validate_json(file.read_text(encoding="utf-8"))
                       for file in sorted([*bundle.glob("body.json"), *bundle.glob("body-*.json")])}          # "" is the one for every other action
        self.people = None
        if (bundle / "people.json").exists():
            from .people import People

            self.people = People.beside(bundle, self.bodies.get(""), device)
        if (bundle / "reader/reader.json").exists():
            from .reader_small import SmallReader

            self._reader = SmallReader.load(bundle / "reader")
            # The people's model also learned what no action's own words name (a cart that is pushed, a table that is wiped): no rule
            # reads those. With them the reader finds the closest action for 19 of 37 such requests, without them for 8 (26 December).
            unnamed = {action: {sentence: None for sentence, passes in sentences.items() if passes is None}
                       for action, sentences in (self.people.taught if self.people is not None else {}).items()}
            people = {action: self.taught.get("humanoid", {}).get(action, {}) | unnamed.get(action, {})
                      for action in dict.fromkeys([*self.taught.get("humanoid", {}), *(a for a, said in unnamed.items() if said)])}
            self._reader.taught = offered(self.taught | ({"humanoid": people} if people else {}),
                                          self.recordings.sentences() if self.recordings else None)
            if (bundle / "reader/not-taught/reader.json").exists():
                self._other = SmallReader.load(bundle / "reader/not-taught")

    def sample_batch(self, requests: list[dict], cfg: float = 3.0) -> list[MotionClip]:
        from .core_body import sample_clips

        return sample_clips(self.model, self.config, self.stats, requests, source="forge-t2", frames=self.config["window"],
                            cfg=cfg, device=self.device, text_cache=self.text_cache)

    def direct(self, spec: ArticulationSpec, prompt: str, *, seed: int = 1, reader_model: str | None = None, action: str | None = None,
               recordings: bool = True, own_body: bool = True) -> dict:
        """A request in everyday words, with several actions if it names them: read, each action sampled and checked, joined.

        ``reader_model``: a language model in Ollama reads the request in place of the bundle's small reader. On the 322 sealed
        sentences qwen3.5:9b names the action of 292 and the bundle's own reader of 305 (24 December), so nobody needs it.

        ``action``: the one action, named by the person; the words still say how (24 December: a named action was asked in the raw
        words, which the model answers less often than a sentence it was taught). ``seed``: another number, another eight tries.

        ``recordings`` False: the model alone, without the bundle's recordings (they need a credit, ``credits`` in the result).

        ``own_body`` False, for a person's skeleton that came from a file: the motion is made on a body that the model learned and
        then moved onto ``spec`` by the solver that moves the recordings. Asked for a character it had not seen, the model left the
        arms of a body that rests in a T spread through a walk, and laid an orc down to walk; on its own bodies the same requests
        looked right (24 December)."""
        import functools

        from . import direct as D

        if action:
            from .reader_small import items_in, times_in

            if action not in D.actions_for(spec.family):
                raise ValueError(f"{action!r} is no action of this body; it has {', '.join(sorted(D.actions_for(spec.family)))}")
            named = D.Step(action, times_in(prompt), tuple(items_in(prompt)), D.style_of(prompt))
            steps = D.with_way_and_speed(prompt, [named])
            if spec.family != "humanoid":
                named.way = ""
        elif self._reader is None and not reader_model:
            raise ValueError("this bundle has no reader: name the action with --action")
        else:
            ask = functools.partial(D.ask_ollama, model=reader_model) if reader_model else self._reader.ask
            steps = D.read_request(prompt, spec.family, ask=ask)
        taken = getattr(self, "recordings", None) if recordings else None
        # The people's model knows its own body only: a person's motion that is made there and moved over is asked in its sentences.
        people = getattr(self, "people", None) if spec.family == "humanoid" and not own_body else None
        taught = getattr(self, "taught", None) or {}
        if people is not None:
            taught = taught | {"humanoid": taught.get("humanoid", {}) | people.taught}
        curved: set[str] = set()
        if taught or taken is not None:
            from .said import in_a_curve, phrase

            phrase(steps, spec.family, taught, recorded=taken.sentences() if taken is not None else None)
            curved = {said for step in steps for said in (step.sentence, step.nearest) if in_a_curve(said, step)}
        made: dict = {}
        known = action_of = None
        if spec.family == "humanoid" and not own_body:
            from .manifest import fixture_rigs, retarget_window

            # The bundle's own body, a skeleton of the recordings the model learned most from. On a Forge body, whose arms rest lowered,
            # a plain walk swung its hands by 0.04 body heights; on that one by 0.14 to 0.19, as real walks do (24 December).
            # An action goes to the body that taught it: on that one a dance was a man who gestures, and a run hunched and jerked.
            from .make_motion import action_of

            bodies = getattr(self, "bodies", None) or {}
            known = {"": fixture_rigs()[1][1], **bodies}

        def sample(spec, sentence, number, *_, **__):
            key = (sentence, number)
            if key not in made:                             # the director asks for eight tries one at a time: a GPU makes them together
                numbers = range(number, number + (8 if str(getattr(self, "device", "cuda")).startswith("cuda") else 1))
                if people is not None:
                    body, clips = people.body.spec, people.clips([sentence] * len(numbers), [k + seed - 1 for k in numbers])
                    if sentence in curved:
                        from text2model_forge.learn.synth.style_library import straighten

                        clips = [straighten(body, clip)[0] for clip in clips]
                else:
                    body = spec if known is None else known.get(action_of(sentence, "humanoid"), known[""])
                    clips = self.sample_batch([dict(spec=body, prompt=sentence, seed=k + seed - 1) for k in numbers])
                if known is not None:                       # onto the person's own body; planted and judged there like any clip
                    clips = [retarget_window(body, clip, spec, by_leg=True, gate=False)[0] for clip in clips]
                made.update({(sentence, k): clip for k, clip in zip(numbers, clips)})
            return made[key]

        result = D.direct(spec, steps, sample=sample, references={}, seed=seed, captured=False, recordings=taken)
        if not action and getattr(self, "_other", None) is not None and self._other.not_taught(spec.family, prompt):
            nearest = ", ".join(step.action for step in steps) or "none"
            result["not_taught"] = f'"{prompt}" does not read as an action this model was taught. The nearest taught action is: {nearest}.'
        return result


def skeleton_glb(spec: ArticulationSpec, clip: MotionClip, path: Path) -> None:
    """Write an animated joint hierarchy with simple visible bones, independent of Blender."""
    nodes: list[dict] = [{"rotation": [-2**-0.5, 0, 0, 2**-0.5], "children": []}]
    meshes, views, accessors, samplers, channels = [], [], [], [], []
    data = bytearray()

    def array(values: np.ndarray, kind: str, *, bounds: bool = False) -> int:
        values = np.asarray(values, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite GLB data")
        raw = values.tobytes()
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw)
        spec = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(values), "type": kind}
        if bounds:
            spec.update(min=np.atleast_1d(values.min(axis=0)).tolist(), max=np.atleast_1d(values.max(axis=0)).tolist())
        accessors.append(spec)
        return len(accessors) - 1

    def channel(node: int, prop: str, values: np.ndarray, kind: str) -> None:
        samplers.append({"input": clock, "output": array(values, kind), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": prop}})

    clock = array(np.arange(clip.frames) / clip.fps, "SCALAR", bounds=True)
    by_id = {joint.joint_id: i for i, joint in enumerate(spec.joints, 1)}
    clip_order = {name: i for i, name in enumerate(clip.joint_ids)}
    for joint in spec.joints:
        node = {"name": joint.joint_id, "translation": list(joint.translation),
                "rotation": list(joint.rotation_xyzw)}
        nodes.append(node)
    for joint in spec.joints:
        number = by_id[joint.joint_id]
        parent = by_id.get(joint.parent_id, 0)
        nodes[parent].setdefault("children", []).append(number)
        j = clip_order.get(joint.joint_id)
        if j is not None and joint.kind != "fixed":
            quats = quat_normalize(quat_multiply(np.asarray(joint.rotation_xyzw), clip.rotations[:, j]))
            signs = np.cumprod(np.r_[1, np.where(np.sum(quats[:-1] * quats[1:], axis=1) < 0, -1, 1)])
            channel(number, "rotation", quats * signs[:, None], "VEC4")
        offset = np.asarray(joint.translation)
        if parent:
            geometry = array(np.stack([np.zeros(3), offset]), "VEC3", bounds=True)
            meshes.append({"primitives": [{"attributes": {"POSITION": geometry}, "mode": 1}]})
            nodes[parent]["children"].append(len(nodes))
            nodes.append({"mesh": len(meshes) - 1})
        translation = clip.root_translation if not parent else None
        if j is not None and clip.translations is not None:
            from text2model_forge.articulation.motion import quat_to_matrix

            delta = clip.translations[:, j] @ quat_to_matrix(np.asarray(joint.rotation_xyzw)).T
            translation = delta if translation is None else translation + delta
        if translation is not None:
            channel(number, "translation", offset + translation, "VEC3")
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
            "buffers": [{"byteLength": len(data)}], "bufferViews": views, "accessors": accessors,
            "animations": [{"name": clip.name, "samplers": samplers, "channels": channels}]}
    if meshes:
        gltf["meshes"] = meshes
    header = json.dumps(gltf, ensure_ascii=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(data))
                     + struct.pack("<I4s", len(header), b"JSON") + header
                     + struct.pack("<I4s", len(data), b"BIN\x00") + data)


def write_clip(own, clip: MotionClip, path: Path, name: str) -> None:
    """``clip`` as the file's ending asks: the person's own GLB animated, a GLB of bones, a BVH, or the raw arrays."""
    from .own_skeleton import add_animation, safe_name

    path.parent.mkdir(parents=True, exist_ok=True)
    kind = path.suffix.lower()
    if kind == ".glb" and own.gltf is not None:
        add_animation(own, clip, path, name=safe_name(name))
    elif kind == ".glb":
        from .own_skeleton import root_on_the_floor

        skeleton_glb(own.spec, root_on_the_floor(own.spec, clip), path)
    elif kind == ".bvh":
        from .package_dataset import write_bvh

        write_bvh(own.spec, clip, path)
    elif kind == ".npz":
        clip.save(path)
    else:
        raise ValueError("Use an output path that ends in .glb, .bvh or .npz")


def judged(scorer, spec: ArticulationSpec, clip: MotionClip) -> dict:
    """What T3 says of a clip of any length: each 4 seconds read by themselves, the worst one decides."""
    window, parts = 120, []
    for start in range(0, max(clip.frames - 15, 1), window):
        piece = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[start:start + window],
                           root_translation=clip.root_translation[start:start + window] - clip.root_translation[start] + clip.root_translation[0])
        seen = scorer.look(spec, piece)
        frame, joint = np.unravel_index(int(seen["where"].argmax()), seen["where"].shape)
        best = sorted(seen["actions"].items(), key=lambda pair: -pair[1])[:3]
        parts.append({"from_s": round(start / clip.fps, 2), "damage": round(seen["damage"], 3), "worst_joint": seen["joints"][joint],
                      "worst_at_s": round((start + int(frame)) / clip.fps, 2), "shows": {name: round(share, 3) for name, share in best}})
    worst = max(parts, key=lambda part: part["damage"])
    limit = (scorer.meta.get("calibration") or {}).get("limit")
    return {"damaged": None if limit is None else worst["damage"] > limit, "damage": worst["damage"], "limit": limit,
            "worst_joint": worst["worst_joint"], "worst_at_s": worst["worst_at_s"], "parts": parts}


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge-motion", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="write a trained run as a bundle that needs nothing else")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--calibration", type=Path, help="for T3: a JSON file with the score above which a clip counts as damaged")
    export.add_argument("--reader", type=Path, help="a trained small reader to put in the bundle")
    export.add_argument("--taught", type=Path, help="the sentences to ask the model, as taught.json has them (default: every sentence of its cache)")
    export.add_argument("--recordings", type=Path, help="recordings.npz of forge_motion.recordings_build")
    export.add_argument("--body", type=Path, nargs="+", help="the skeletons people's motion is made on before it is moved onto a character: body.json, body-ACTION.json")
    export.add_argument("--not-taught", type=Path, help="a reader trained with a class for untaught actions: the bundle then says when a request is none it knows")
    sample = sub.add_parser("sample", help="animate a character from a sentence")
    sample.add_argument("--model", type=Path, required=True, help="the bundle")
    sample.add_argument("--rig", type=Path, required=True, help="your character: .glb, .gltf, .bvh or a Forge .json")
    sample.add_argument("--prompt", required=True)
    sample.add_argument("--family", default="humanoid", help="the kind of body: humanoid, quadruped, bird, dragon, serpent, arthropod")
    sample.add_argument("--bones", type=Path, help='a JSON file that names bones the reader does not know: {"MyThighBone.L": "thigh_l"}')
    sample.add_argument("--action", help="one action by name, checked by its rule; without it the bundle's reader reads the sentence")
    sample.add_argument("--reader-model", help="a language model in Ollama (qwen3.5:9b) reads the request in place of the small reader")
    sample.add_argument("--seed", type=int, default=1)
    sample.add_argument("--out", type=Path, required=True, help="where to write: .glb, .bvh or .npz")
    sample.add_argument("--device", default="cpu")
    sample.add_argument("--no-recordings", action="store_true", help="the model alone: do not use the bundle's recordings for what it does not show")
    sample.add_argument("--raw", action="store_true", help="the model's first answer to the sentence as it stands, unread and unchecked")
    sample.add_argument("--own-body", action="store_true", help="make a person's motion on the character's own skeleton; by default it is made on a body the model learned and moved onto the character")
    checks = sub.add_parser("check", help="measure what is wrong with a motion, where and when; needs no model")
    checks.add_argument("--clip", type=Path, required=True, help="an animated .glb or .bvh")
    checks.add_argument("--animation", help="which animation of the GLB (default: every one)")
    checks.add_argument("--action", help="also say whether it shows this action, by the action's rule")
    checks.add_argument("--family", default="humanoid")
    checks.add_argument("--bones", type=Path)
    judge = sub.add_parser("judge", help="does a motion hold together, where not, and which action does it show")
    judge.add_argument("--model", type=Path, required=True, help="the T3 bundle")
    judge.add_argument("--clip", type=Path, required=True, help="an animated .glb or .bvh")
    judge.add_argument("--animation", help="which animation of the GLB (default: every one)")
    judge.add_argument("--family", default="humanoid")
    judge.add_argument("--bones", type=Path)
    judge.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command in ("judge", "check"):
        from .own_skeleton import animations, load_skeleton, read_animation, read_bvh_motion

        try:
            own = load_skeleton(args.clip, family=args.family, roles=json.loads(args.bones.read_text(encoding="utf-8")) if args.bones else None)
            clips = ([read_bvh_motion(own, args.clip)] if args.clip.suffix.lower() == ".bvh"
                     else [read_animation(own, name) for name in ([args.animation] if args.animation else animations(own) or [None])])
        except ValueError as error:
            parser.error(str(error))
        if args.command == "check":
            from .check import check

            print(json.dumps({clip.name: check(own.spec, clip, args.action) for clip in clips}, indent=1))
            return
        from .t3_d3 import Scorer

        scorer = Scorer(args.model, args.device)
        print(json.dumps({clip.name: judged(scorer, own.spec, clip) for clip in clips}, indent=1))
        return
    if args.command == "export":
        if json.loads((args.run / "meta.json").read_text(encoding="utf-8")).get("kind") == "t3-d3":
            from .t3_d3 import export_critic

            print(json.dumps(export_critic(args.run, args.out, calibration=json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None), indent=2))
            return
        print(json.dumps(export_bundle(args.run, args.out, args.reader, args.not_taught, args.taught, args.recordings, args.body), indent=2))
        return
    from .own_skeleton import load_skeleton

    if args.out.suffix.lower() not in (".glb", ".bvh", ".npz"):
        parser.error("Use an output path that ends in .glb, .bvh or .npz")
    try:
        own = load_skeleton(args.rig, family=args.family, roles=json.loads(args.bones.read_text(encoding="utf-8")) if args.bones else None)
    except ValueError as error:
        parser.error(str(error))
    spec, reads, action = own.spec, (args.model / "reader/reader.json").exists() or bool(args.reader_model), args.action
    if not args.raw and not action and not reads:                 # say so before the model is loaded
        from .make_motion import action_of

        action = action_of(args.prompt, spec.family)
        if not action:
            parser.error("Specify --action for checked sampling, or use --raw")
    sampler = Sampler(args.model, args.device)
    if args.raw:
        clip, = sampler.sample_batch([dict(spec=spec, prompt=args.prompt, seed=args.seed)])
        result = {"source": "model", "mode": "raw", "checked": False, "clip": clip}
    else:
        try:
            own_body = args.own_body or args.rig.suffix.lower() == ".json" or made_on_itself(spec, getattr(sampler, "people", None))
            result = sampler.direct(spec, args.prompt, seed=args.seed, reader_model=args.reader_model, action=action, recordings=not args.no_recordings,
                                    own_body=own_body)
        except ValueError as error:
            parser.error(str(error))
    clip = result.pop("clip")
    if result.get("not_taught"):
        print("note: " + result["not_taught"], file=sys.stderr)
    if clip is None:
        # Say how the request was read: a misread sentence was every miss on the reserved sentences (23 December).
        read = ", ".join(step["action"] for step in result.get("steps", []))
        parser.exit(1, (result.get("why") or "no clip passed its check")
                    + (f" (the request was read as: {read}; if that is not what you meant, name the action with --action)" if read and not action else "") + "\n")
    from .check import check

    made = [step["action"] for step in result.get("steps", []) if step.get("made")] or ([action] if action else [])
    result["faults"] = check(spec, clip, made[0] if len(made) == 1 else None)["faults"]          # what the checker still finds in the clip handed over
    write_clip(own, clip, args.out, args.prompt)
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
