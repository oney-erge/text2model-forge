"""A picture into a shape with the MIT weights of TripoSG 1.5B.

Only the weights are TripoSG's. The networks are in triposg_network.py, so its Tencent-licensed files, the BRIA background
remover and the DiSo extractor are not needed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


# The version of TripoSG whose results this worker reproduces.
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


def _models(weights: Path) -> SimpleNamespace:
    if weights not in _loaded:
        import torch
        import triposg_network as network
        from transformers import BitImageProcessor, Dinov2Model

        # The weights stay in main memory. Each stage brings its own model to the card, see _on_card.
        _loaded[weights] = SimpleNamespace(
            sizes=BitImageProcessor.from_pretrained(weights / "feature_extractor_dinov2", local_files_only=True),
            eyes=Dinov2Model.from_pretrained(weights / "image_encoder_dinov2", local_files_only=True, torch_dtype=torch.float16),
            flow=network.load(network.Flow, weights / "transformer"),
            surface=network.load(network.Surface, weights / "vae"),
        )
    return _loaded[weights]


@contextmanager
def _on_card(*modules):
    """Hold these models on the card for one stage only.

    With all of them there, a desktop with a few programs open has too little memory left. Windows then moves part of
    the work to main memory without an error, and evaluating the surface takes ten times as long.
    """
    import torch

    held = [(weight, weight.data) for module in modules for weight in (*module.parameters(), *module.buffers())]
    try:
        for weight, kept in held:
            weight.data = kept.to("cuda")
        yield
    finally:
        # Nothing changes the weights, so leaving the card is only a matter of using the kept ones again.
        for weight, kept in held:
            weight.data = kept
        torch.cuda.empty_cache()


def _picture(path: Path):
    """The subject on white with a tenth of its size left free around it, as TripoSG was trained."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as opened:
        pixels = np.asarray(opened, np.float32) * np.float32(1 / 255)
    cover = pixels[..., 3:]
    rows, columns = (np.flatnonzero(cover[..., 0].any(axis)) for axis in (1, 0))
    seen = (pixels[..., :3] * cover + (1 - cover))[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    height, width = seen.shape[:2]
    side = max(height, width)
    above, left = (int(int(side * 0.1) + (side - size) / 2) for size in (height, width))
    square = np.ones((height + 2 * above, width + 2 * left, 3), np.float32)
    square[above:above + height, left:left + width] = seen
    return Image.fromarray((square * 255).astype(np.uint8))


def _latents(models, picture, seed: int, steps: int, guidance: float):
    """The shape as latents: noise that follows the flow in even steps, pushed away from what no picture would give."""
    import torch

    pixels = models.sizes(picture, return_tensors="pt").pixel_values
    with _on_card(models.eyes):
        seen = models.eyes(pixels.to("cuda", torch.float16)).last_hidden_state
    both = torch.cat([torch.zeros_like(seen), seen])
    latents = torch.randn(
        (1, 2048, models.flow.channels), generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda", dtype=seen.dtype)
    left = 1 - torch.arange(steps + 1, dtype=torch.float64) / steps
    left = left.to("cuda", torch.float32)
    with _on_card(models.flow):
        for now, after in zip(left, left[1:]):
            away, towards = models.flow(torch.cat([latents] * 2), (now * 1000).expand(2), both).chunk(2)
            latents = (latents.float() + (now - after) * (away + guidance * (towards - away))).to(seen.dtype)
        # Wait here, so the time of this stage is not counted in the next one.
        torch.cuda.synchronize()
    return latents


# TripoSG asks for every one of 256 cells a side first. Starting from 128 gives the same surface in half the time.
FIRST_DEPTH = 7
BOUND = 1.005  # half the side of the cube that TripoSG models in


def _decoder(surface, latents):
    """The field of this shape as a function of points."""
    import torch

    shape = surface.shape(latents)
    return lambda points: surface(points[None], shape)[0, :, 0].to(torch.float16)


def _near_surface(grid, unsure: float, reach: int):
    """Cells beside a change of sign or with a value closer to zero than `unsure`, and those up to `reach` cells away."""
    import torch
    import torch.nn.functional as nnf

    inside = (grid < 0).to(torch.float16)[None, None]
    touching = nnf.max_pool3d(inside, 3, 1, 1) + nnf.max_pool3d(1 - inside, 3, 1, 1) > 1
    near = touching | (grid.abs() < unsure)
    return nnf.max_pool3d(near.to(torch.float16), 2 * reach + 1, 1, reach)[0, 0] > 0


def _crossed(grid):
    """Cells on either side of a change of sign along an axis. Marching cubes places its points between these."""
    import torch

    inside, found = grid < 0, torch.zeros_like(grid, dtype=torch.bool)
    for axis in range(3):
        size = grid.shape[axis] - 1
        change = inside.narrow(axis, 0, size) ^ inside.narrow(axis, 1, size)
        found.narrow(axis, 0, size).logical_or_(change)
        found.narrow(axis, 1, size).logical_or_(change)
    return found


def _field(decode, coarse: int, fine: int, *, chunk: int = 50000, device: str = "cuda"):
    """TripoSG's field on a cube of 2**fine cells a side, asked for everywhere only on the coarse grid.

    Each finer level is asked for along the surface found so far, and then wherever that surface turns out to go on.
    So every cell that shapes the mesh holds the value a full grid would have. The others keep the coarser value,
    which has the right sign. `decode` takes points and gives one value for each."""
    import torch

    def place(index, cells):
        return (index.to(torch.float16) - cells / 2) * (BOUND / (cells / 2))

    cells = 2**coarse
    side = torch.arange(cells, device=device, dtype=torch.int16)
    grid = torch.cat([decode(place(part, cells)) for part in torch.cartesian_prod(side, side, side).split(chunk)]).view(cells, cells, cells)
    asked = [cells**3]
    corner = torch.cartesian_prod(*[torch.arange(2, device=device, dtype=torch.int16)] * 3)
    while cells < 2**fine:
        # Something thin can lie between the points of the first grid, so look further around what it found.
        near = _near_surface(grid, *((8.0, 1) if len(asked) == 1 else (3.0, 0)))
        done = torch.zeros_like(near)
        for axis in range(3):
            grid = grid.repeat_interleave(2, axis)
        asked.append(0)
        while near.any():
            done |= near
            for part in torch.nonzero(near).to(torch.int16).split(chunk // 8):
                index = (part[:, None] * 2 + corner).reshape(-1, 3)
                grid[tuple(index.long().T)] = decode(place(index, 2 * cells))
                asked[-1] += len(index)
            near = _crossed(grid).view(cells, 2, cells, 2, cells, 2).any(5).any(3).any(1) & ~done
        cells *= 2
    return grid, asked


def _surface(field):
    """Triangles where the field changes sign. The empty space around the subject is left out, which changes nothing."""
    import numpy as np
    from skimage import measure

    inside, box = field < 0, []
    for axis in range(3):
        filled = np.flatnonzero(inside.any(axis=tuple(a for a in range(3) if a != axis)))
        if not len(filled):
            raise RuntimeError("TripoSG returned no mesh")
        box.append(slice(max(filled[0] - 1, 0), filled[-1] + 2))
    points, faces, _, _ = measure.marching_cubes(np.ascontiguousarray(field[tuple(box)], np.float32), 0, method="lewiner")
    points += np.array([b.start for b in box], np.float32)
    return (points / len(field) * 2 * BOUND - BOUND).astype(np.float32), np.ascontiguousarray(faces)


def _run(request: dict) -> tuple[Path, dict]:
    import numpy as np
    import torch
    import trimesh

    weights = Path(os.environ["TEXT2MODEL_FORGE_TRIPOSG_WEIGHTS"]).resolve()
    if not weights.is_dir():
        raise FileNotFoundError("the TripoSG weights are missing")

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
    models = _models(weights)
    clock.append(time.monotonic())
    with torch.no_grad():
        latents = _latents(models, _picture(image_path), seed, steps, guidance)
        clock.append(time.monotonic())
        with _on_card(models.surface):
            field, asked = _field(_decoder(models.surface, latents), min(dense_depth, FIRST_DEPTH), hierarchical_depth)
            field = field.cpu().numpy()
    clock.append(time.monotonic())
    mesh = trimesh.Trimesh(*_surface(field))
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
        **{f"{name}_seconds": round(b - a, 1) for name, a, b in zip(("load", "generate", "decode", "mesh"), clock, clock[1:])},
        "field_queries": sum(asked),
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
