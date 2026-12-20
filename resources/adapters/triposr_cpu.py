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


def _colored_glb(mesh, rgb, vertex_color_space):
    """Write renderer samples as linear glTF colors without a byte round trip."""
    import numpy as np

    values = np.asarray(rgb, dtype=np.float32)
    if (
        values.shape != (len(mesh.vertices), 3)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("expected one finite [0, 1] RGB sample per vertex")
    # In the pinned TripoSR source, TSR.render and the PNG baker send the
    # renderer output directly to display bytes. glTF COLOR_0 is linear.
    if vertex_color_space == "srgb":
        values = np.where(
            values <= 0.04045,
            values / 12.92,
            ((values + 0.055) / 1.055) ** 2.4,
        )
    elif vertex_color_space != "linear":
        raise ValueError("unknown input vertex color space")

    # Trimesh's color visual quantizes to uint8. Its general attributes
    # retain float32, important for distinguishing dark shades in linear RGB.
    def declare_color(tree):
        attrs = tree["meshes"][0]["primitives"][0]["attributes"]
        attrs["COLOR_0"] = attrs.pop("_LINEAR_RGB")

    mesh.vertex_attributes["_LINEAR_RGB"] = values
    try:
        return mesh.export(file_type="glb", tree_postprocessor=declare_color)
    finally:
        del mesh.vertex_attributes["_LINEAR_RGB"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resolution", type=int, nargs="+", default=[256])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--vertex-color-space",
        choices=("srgb", "linear"),
        default="srgb",
        help=(
            "Renderer RGB input space. The pinned TripoSR uses sRGB for its PIL "
            "and PNG outputs. Choose linear only for a renderer that already "
            "returns linear RGB. GLB vertex colors are always linear floats."
        ),
    )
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
        "renderer_color_space": args.vertex_color_space,
        "glb_vertex_color_space": "linear",
        "glb_vertex_color_type": "float32",
        "meshes": [],
    }
    for resolution in args.resolution:
        start = time.monotonic()
        with torch.inference_mode():
            # Query colors once at the same vertices as TSR.extract_mesh,
            # before Trimesh can round the samples to 8-bit vertex colors.
            mesh = model.extract_mesh(scene, False, resolution=resolution)[0]
            positions = torch.tensor(
                np.asarray(mesh.vertices), dtype=scene.dtype, device=scene.device
            )
            rgb = model.renderer.query_triplane(model.decoder, positions, scene[0])[
                "color"
            ]
            rgb = rgb.detach().cpu().numpy()
        mesh.fix_normals()
        path = args.out / f"mesh-{resolution}.glb"
        path.write_bytes(_colored_glb(mesh, rgb, args.vertex_color_space))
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
