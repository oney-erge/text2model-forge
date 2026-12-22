"""Text2Model external-worker wrapper for MIT TripoSG without BRIA RMBG or DiSo."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


SOURCE_REVISION = "fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c"
WEIGHTS_REVISION = "2c1c516d22d58db486a058d98d31bb6177344e06"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    # Repeat the pair to make several models with one load of the weights.
    parser.add_argument("--request", type=Path, required=True, action="append")
    parser.add_argument("--response", type=Path, required=True, action="append")
    return parser


def _valid_alpha(path: Path) -> bool:
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "RGBA":
            return False
        alpha = image.getchannel("A")
        low, high = alpha.getextrema()
        if low == high:
            return False
        histogram = alpha.histogram()
        pixels = image.width * image.height
        return histogram[0] >= pixels * 0.01 and histogram[255] >= pixels * 0.01


_loaded: dict = {}


def _pipeline(weights: Path):
    import torch
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    if weights not in _loaded:
        _loaded[weights] = TripoSGPipeline.from_pretrained(str(weights), local_files_only=True).to("cuda", torch.float16)
    return _loaded[weights]


def _run(request: dict) -> tuple[Path, dict]:
    import numpy as np
    import torch
    import trimesh

    source = Path(os.environ["TEXT2MODEL_FORGE_TRIPOSG_SOURCE"]).resolve()
    weights = Path(os.environ["TEXT2MODEL_FORGE_TRIPOSG_WEIGHTS"]).resolve()
    compat = Path(os.environ["TEXT2MODEL_FORGE_TRIPOSG_COMPAT"]).resolve()
    if not source.is_dir() or not weights.is_dir() or not compat.is_dir():
        raise FileNotFoundError("TripoSG source, weights, or compatibility directory is missing")
    sys.path[:0] = [p for p in (str(compat), str(source), str(source / "scripts")) if p not in sys.path]

    from image_process import prepare_image

    inputs = request.get("inputs", [])
    input_paths = request.get("input_paths", {})
    if len(inputs) != 1:
        raise ValueError("TripoSG requires exactly one input artifact")
    input_id = inputs[0]["artifact_id"]
    image_path = Path(input_paths[input_id]).resolve()
    if not _valid_alpha(image_path):
        raise ValueError(
            "TripoSG input must be an RGBA PNG with at least 1% transparent and 1% opaque pixels; "
            "Text2Model will not fall back to non-commercial BRIA RMBG."
        )

    parameters = request.get("parameters", {})
    seed = int(parameters.get("seed", 42))
    steps = int(parameters.get("num_inference_steps", 30))
    guidance = float(parameters.get("guidance_scale", 7.0))
    dense_depth = int(parameters.get("dense_octree_depth", 7))
    hierarchical_depth = int(parameters.get("hierarchical_octree_depth", 8))
    if not 1 <= steps <= 100:
        raise ValueError("num_inference_steps must be between 1 and 100")
    if not 6 <= dense_depth <= 8 or not dense_depth <= hierarchical_depth <= 9:
        raise ValueError("octree depths are outside the qualified safety range")
    target = int(parameters.get("decimation_target", 0))
    if target < 0:
        raise ValueError("decimation_target must be zero or a face count")

    torch.cuda.reset_peak_memory_stats()
    clock = [time.monotonic()]
    prepared = prepare_image(str(image_path), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=None)
    pipeline = _pipeline(weights)
    clock.append(time.monotonic())
    output = pipeline(
        image=prepared,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        num_inference_steps=steps,
        guidance_scale=guidance,
        use_flash_decoder=False,
        dense_octree_depth=dense_depth,
        hierarchical_octree_depth=hierarchical_depth,
    ).samples[0]
    if output[0] is None or output[1] is None:
        raise RuntimeError("TripoSG returned no mesh")
    clock.append(time.monotonic())
    mesh = trimesh.Trimesh(output[0].astype(np.float32), np.ascontiguousarray(output[1]))
    extracted = int(len(mesh.faces))
    if target and extracted > target:
        import fast_simplification

        points, faces = fast_simplification.simplify(
            np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32), 1 - target / extracted
        )
        mesh = trimesh.Trimesh(points, faces)
    output_root = Path(request["output_directory"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "triposg_candidate.glb"
    mesh.export(output_path)
    clock.append(time.monotonic())
    diagnostics = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "extracted_faces": extracted,
        "decimation_target": target,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "dense_octree_depth": dense_depth,
        "hierarchical_octree_depth": hierarchical_depth,
        "watertight": bool(mesh.is_watertight),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        **{f"{name}_seconds": round(b - a, 1) for name, a, b in zip(("load", "generate", "simplify"), clock, clock[1:])},
        "seed": seed,
        "source_revision": SOURCE_REVISION,
        "weights_revision": WEIGHTS_REVISION,
        "background_removal_model": "none_rgba_required",
        "extractor": "skimage_cpu_marching_cubes",
    }
    return output_path, diagnostics


def main() -> int:
    args = _parser().parse_args()
    if len(args.request) != len(args.response):
        raise SystemExit("every --request needs one --response")
    for request, response in zip(args.request, args.response):
        _answer(request, response)
    return 0


def _answer(request_path: Path, response_path: Path) -> None:
    started = time.monotonic()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    response: dict
    try:
        output_path, diagnostics = _run(request)
        diagnostics["elapsed_seconds"] = round(time.monotonic() - started, 3)
        response = {
            "schema_version": 1,
            "job_id": request["job_id"],
            "status": "succeeded",
            "outputs": [
                {
                    "path": str(output_path),
                    "media_type": "model/gltf-binary",
                    "role": "geometry_candidate",
                    "metadata": {
                        "candidate_id": "triposg-1.5b",
                        "source_revision": SOURCE_REVISION,
                        "weights_revision": WEIGHTS_REVISION,
                    },
                }
            ],
            "diagnostics": diagnostics,
            "warnings": [
                "Generated bodies remain topology targets until deformation-ready fitting passes."
            ],
        }
    except Exception as exc:
        response = {
            "schema_version": 1,
            "job_id": request.get("job_id", "unknown"),
            "status": "failed",
            "outputs": [],
            "diagnostics": {"elapsed_seconds": round(time.monotonic() - started, 3)},
            "warnings": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(response, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
