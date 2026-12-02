"""Run an isolated PartCrafter research candidate on a prepared concept image.

This is an experimental comparison adapter, not a Studio worker or a claim
that semantic parts, materials, rigging or motion have been qualified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--parts", type=int, default=3, choices=range(1, 17))
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("output directory must be new")
    if not args.image.is_file() or not (args.weights / "model_index.json").is_file():
        raise ValueError("input image and downloaded model files are required")
    if not 1 <= args.steps <= 100 or not 1 <= args.tokens <= 2048:
        raise ValueError("inference must use a bounded step and token budget")
    code_revision = subprocess.run(["git", "-C", str(args.source), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip()
    args.output_dir.mkdir(parents=True)
    record = {"status": "failed", "input_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
              "model_revision": args.model_revision, "code_revision": code_revision, "parts_requested": args.parts,
              "seed": args.seed, "tokens": args.tokens, "steps": args.steps,
              "limitations": ["Generated parts have no independently verified semantic labels or alignment.",
                              "No rig, motion, surface fidelity, licensing or export qualification is established."]}
    started = time.monotonic()
    try:
        sys.path.insert(0, str(args.source.resolve()))
        import numpy as np
        import torch
        import trimesh
        from PIL import Image
        from src.pipelines.pipeline_partcrafter import PartCrafterPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("PartCrafter requires a CUDA-enabled GPU")
        image = Image.open(args.image).convert("RGBA")
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        pipeline = PartCrafterPipeline.from_pretrained(str(args.weights)).to("cuda", torch.float16)
        with torch.inference_mode():
            meshes = pipeline(image=[background] * args.parts, attention_kwargs={"num_parts": args.parts},
                              num_tokens=args.tokens, generator=torch.Generator(device="cuda").manual_seed(args.seed),
                              num_inference_steps=args.steps, guidance_scale=7.0, use_flash_decoder=False).meshes
        if len(meshes) != args.parts:
            raise RuntimeError(f"provider returned {len(meshes)} of {args.parts} requested parts")
        records = []
        scene = trimesh.Scene()
        palette = [[220, 145, 85, 255], [75, 155, 210, 255], [110, 190, 125, 255], [200, 100, 170, 255]]
        for index, mesh in enumerate(meshes):
            if mesh is None or len(mesh.vertices) < 3 or len(mesh.faces) < 1 or not np.isfinite(mesh.vertices).all():
                raise RuntimeError(f"provider produced invalid geometry for part {index}; no dummy mesh substituted")
            path = args.output_dir / f"part_{index:02d}.glb"
            mesh.export(path)
            colored = mesh.copy()
            colored.visual.vertex_colors = palette[index % len(palette)]
            scene.add_geometry(colored, node_name=f"part_{index:02d}")
            records.append({"part": index, "vertices": len(mesh.vertices), "faces": len(mesh.faces),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        scene.export(args.output_dir / "parts_colored.glb")
        record.update(status="generated_unqualified", parts=records)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        (args.output_dir / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
