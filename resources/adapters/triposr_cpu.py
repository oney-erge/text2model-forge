"""Standalone CPU reconstruction experiment using a pinned local TripoSR checkout."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resolution", type=int, nargs="+", default=[256])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not all(64 <= n <= 384 for n in args.resolution) or not 1 <= args.threads <= 16:
        raise ValueError(
            "CPU experiment expects a grid of 64–384 and at most 16 threads"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(args.source_root.resolve()))
    import numpy as np
    import torch
    from PIL import Image
    from tsr.system import TSR

    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(2)
    start = time.monotonic()
    model = TSR.from_pretrained(
        str(args.weights), config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    model.eval()
    load = time.monotonic() - start
    image = Image.open(args.image).convert("RGBA")
    rows, cols = np.where(np.asarray(image)[:, :, 3] > 127)
    if not len(rows) or (len(rows) == image.width * image.height):
        raise ValueError("provide an isolated foreground image with alpha")
    image = image.crop(
        (int(cols.min()), int(rows.min()), int(cols.max() + 1), int(rows.max() + 1))
    )
    side = round(max(image.size) / 0.85)
    canvas = Image.new("RGBA", (side, side), (128, 128, 128, 255))
    canvas.alpha_composite(
        image, ((side - image.width) // 2, (side - image.height) // 2)
    )
    conditioned = canvas.convert("RGB")
    conditioned.save(args.out / "conditioned.png")
    start = time.monotonic()
    with torch.inference_mode():
        scene = model([conditioned], device="cpu")
    report = {
        "image_sha256": digest(args.image),
        "weights_sha256": digest(args.weights / "model.ckpt"),
        "load_seconds": load,
        "encode_seconds": time.monotonic() - start,
        "device": "cpu",
        "threads": args.threads,
        "meshes": [],
    }
    for resolution in args.resolution:
        start = time.monotonic()
        with torch.inference_mode():
            mesh = model.extract_mesh(scene, True, resolution=resolution)[0]
        mesh.fix_normals()
        path = args.out / f"mesh-{resolution}.glb"
        mesh.export(path)
        report["meshes"].append(
            {
                "resolution": resolution,
                "vertices": len(mesh.vertices),
                "faces": len(mesh.faces),
                "watertight": bool(mesh.is_watertight),
                "seconds": time.monotonic() - start,
                "sha256": digest(path),
            }
        )
        (args.out / "reconstruction.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(report["meshes"][-1], flush=True)


if __name__ == "__main__":
    main()
