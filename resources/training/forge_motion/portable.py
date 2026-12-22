"""Export and run a standalone T2 model on a local articulation spec."""
from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, quat_multiply, quat_normalize

CLIP = "openai/CLIP ViT-B/32"
CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
MODEL_FIELDS = ("dim", "depth", "heads", "v2", "paired_props", "styles", "action_input", "predicts", "root_mode", "window", "joint_text",
                "parameters", "manifest_sha256", "licence")


def export_bundle(run: Path, out: Path) -> dict:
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
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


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

    def sample_batch(self, requests: list[dict], cfg: float = 3.0) -> list[MotionClip]:
        from .features import features_to_clip
        from .train import generate_batch

        features = generate_batch(self.model, self.config, self.stats, requests, frames=self.config["window"],
                                  cfg=cfg, device=self.device, text_cache=self.text_cache)
        return [features_to_clip(req["spec"], sample, name=req["prompt"], source="forge-t2",
                                 licence=self.config["licence"]["use"])
                for req, sample in zip(requests, features, strict=True)]

    def animate(self, spec: ArticulationSpec, prompt: str, action: str, seeds: tuple[int, ...]) -> dict:
        from .animate import animate
        from .deliver import finish_for_delivery

        clips = {}
        if self.device.startswith("cuda") and seeds:
            requests = [dict(spec=spec, prompt=prompt, seed=seed) for seed in seeds]
            clips = dict(zip(seeds, self.sample_batch(requests), strict=True))

        def sample(spec, prompt, seed):
            if seed not in clips:
                clips[seed], = self.sample_batch([dict(spec=spec, prompt=prompt, seed=seed)])
            return clips[seed]

        return animate(spec, spec.family, action, prompt, seeds=seeds, character=False, use_library=False,
                       sample=sample, finish=finish_for_delivery)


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


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge-motion")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("--model", type=Path, required=True)
    sample.add_argument("--rig", type=Path, required=True)
    sample.add_argument("--prompt", required=True)
    sample.add_argument("--action")
    sample.add_argument("--seed", type=int, default=1)
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--device", default="cpu")
    sample.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    if args.command == "export":
        print(json.dumps(export_bundle(args.run, args.out), indent=2))
        return
    spec = ArticulationSpec.model_validate_json(args.rig.read_text(encoding="utf-8"))
    action = args.action
    if not args.raw and not action:
        from .make_motion import action_of

        action = action_of(args.prompt, spec.family)
        if not action:
            parser.error("Specify --action for checked sampling, or use --raw")
    sampler = Sampler(args.model, args.device)
    if args.raw:
        clip, = sampler.sample_batch([dict(spec=spec, prompt=args.prompt, seed=args.seed)])
        result = {"source": "model", "mode": "raw", "checked": False, "clip": clip}
    else:
        result = sampler.animate(spec, args.prompt, action, (args.seed, args.seed + 1, args.seed + 2))
        result["action"] = action
    clip = result.pop("clip")
    if clip is None:
        parser.exit(1, result["why"] + "\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".glb":
        skeleton_glb(spec, clip, args.out)
    elif args.out.suffix.lower() == ".npz":
        clip.save(args.out)
    else:
        parser.error("Use a .glb or .npz output path")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
