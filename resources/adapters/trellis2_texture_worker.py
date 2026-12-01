"""Texture an existing GLB with TRELLIS.2 and a selected transparent reference.

Runs in the separately installed TRELLIS.2 Linux environment. Coordinates are
restored after upstream's normalization; topology is independently checked by
the caller before its UVs can be applied to the original master.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PINNED_MODEL_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
PINNED_SOURCE_REVISION = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7132026)
    parser.add_argument("--resolution", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--texture-size", type=int, choices=[1024, 2048, 4096], default=1024)
    args = parser.parse_args()
    source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != PINNED_SOURCE_REVISION:
        raise RuntimeError(f"TRELLIS.2 source revision {revision} is not the qualified {PINNED_SOURCE_REVISION}")
    if (subprocess.run(["git", "-C", str(source), "diff", "--quiet"], check=False).returncode != 0
            or subprocess.run(["git", "-C", str(source), "diff", "--cached", "--quiet"], check=False).returncode != 0):
        raise RuntimeError("TRELLIS.2 source has tracked local changes; use a clean qualified checkout")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    sys.path.insert(0, str(source))
    os.chdir(source)
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from huggingface_hub import hf_hub_download
    import trellis2.modules.image_feature_extractor as ife
    import trellis2.pipelines.rembg as rembg
    from trellis2.pipelines import Trellis2TexturingPipeline
    from trellis2_worker import _NoNetworkRembg, _dinov3_extract_features_compat, _valid_alpha

    if not torch.cuda.is_available():
        raise RuntimeError("TRELLIS.2 texturing needs an available CUDA GPU")
    if not _valid_alpha(args.reference):
        raise ValueError("The approved reference must be an RGBA cutout with transparent background")
    names = ["texturing_pipeline.json"] + [f"ckpts/{name}.{extension}" for name in (
        "shape_enc_next_dc_f16c32_fp16", "tex_dec_next_dc_f16c32_fp16",
        "slat_flow_imgshape2tex_dit_1_3B_512_bf16", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
    ) for extension in ("json", "safetensors")]
    paths = {name: Path(hf_hub_download("microsoft/TRELLIS.2-4B", name, revision=PINNED_MODEL_REVISION))
             for name in names}
    snapshot = paths["texturing_pipeline.json"].parent
    dino_repo = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    dino_paths = {name: Path(hf_hub_download(dino_repo, name)) for name in ("config.json", "model.safetensors")}
    if dino_paths["config.json"].parent != dino_paths["model.safetensors"].parent:
        raise RuntimeError("DINO image encoder files do not belong to one snapshot")
    dino_snapshot = dino_paths["config.json"].parent
    rembg.BiRefNet = _NoNetworkRembg
    ife.DinoV3FeatureExtractor.extract_features = _dinov3_extract_features_compat
    original_dino = ife.DinoV3FeatureExtractor
    class RecordedDino(original_dino):
        def __init__(self, model_name, *other, **kwargs):
            super().__init__(str(dino_snapshot), *other, **kwargs)
    ife.DinoV3FeatureExtractor = RecordedDino
    started = time.perf_counter()
    pipeline = Trellis2TexturingPipeline.from_pretrained(str(snapshot), config_file="texturing_pipeline.json")
    pipeline.cuda()
    loaded = time.perf_counter()
    mesh = trimesh.load(args.mesh, force="scene").to_mesh()
    low, high = mesh.bounds
    center = (low + high) / 2
    extent = float((high - low).max())
    if extent <= 0:
        raise ValueError("The source mesh has no extent")
    with Image.open(args.reference) as source_image:
        image = source_image.convert("RGBA")
    generated = pipeline.run(mesh, image, seed=args.seed, resolution=args.resolution, texture_size=args.texture_size)
    generated.vertices = np.asarray(generated.vertices) * (extent / 0.99999) + center
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generated.export(args.output)
    report = {"schema_version": 1, "backend": "trellis2_existing_mesh", "source_revision": revision,
              "model_revision": PINNED_MODEL_REVISION, "model_hashes": {name: digest(path) for name, path in paths.items()},
              "image_encoder": "facebook/dinov3-vitl16-pretrain-lvd1689m", "input_sha256": digest(args.mesh),
              "license_sources": {"trellis2": "https://github.com/microsoft/TRELLIS.2/blob/main/LICENSE",
                                  "image_encoder": "https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m",
                                  "dependencies": "https://github.com/microsoft/TRELLIS.2#%EF%B8%8F-license"},
              "image_encoder_revision": dino_snapshot.name,
              "image_encoder_hashes": {name: digest(path) for name, path in dino_paths.items()},
              "reference_sha256": digest(args.reference), "output_sha256": digest(args.output),
              "resolution": args.resolution, "texture_size": args.texture_size, "seed": args.seed,
              "model_load_seconds": round(loaded - started, 3), "inference_seconds": round(time.perf_counter() - loaded, 3)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
