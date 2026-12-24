"""Reconstruct additional image hypotheses locally. These are never observed rear views."""

from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from PIL import Image

from ..hashing import sha256_bytes, sha256_json
from ..studio_comfy import BACKDROPS, StudioComfyClient, make_chroma_alpha, qwen_image_edit_2511_workflow
from .local_construction import _loopback, _NoRedirect

CAMERAS = {
    "back": "180 degrees. Show only the straight BACK view of the character facing away. "
            "The back of the head and heels face the camera. No face is visible.",
    "right": "90 degrees. Show only a strict side profile, nose pointing to the LEFT edge of the image. "
             "One shoulder occludes the other. The boots overlap.",
    "left": "90 degrees. Show only a strict side profile, nose pointing to the RIGHT edge of the image. "
            "One shoulder occludes the other. The boots overlap.",
}


def propose_view(construction: Path, output: Path, *, view, comfy_url, seed=42, steps=28, dry_run=False):
    if view not in CAMERAS or not 0 <= seed < 2**64 or not 1 <= steps <= 80:
        raise ValueError("invalid camera, seed or sampler steps")
    url = _loopback(comfy_url)
    manifest = json.loads((construction / "construction.json").read_bytes())
    front = (construction / "construction.png").read_bytes()
    key = manifest["backdrop"]
    if (manifest.get("status") != "needs_review" or key not in BACKDROPS
            or manifest.get("image_sha256") != sha256_bytes(front)):
        raise ValueError("use a matching construction cutout")
    with Image.open(io.BytesIO(front)) as original:
        clean = original.convert("RGBA")
        if clean.getchannel("A").getextrema() != (0, 255):
            raise ValueError("a view needs a transparent body cutout")
        plate = Image.new("RGB", clean.size, BACKDROPS[key][0])
        plate.paste(clean, mask=clean.getchannel("A"))
        buf = io.BytesIO()
        plate.save(buf, format="PNG")
    payload = buf.getvalue()
    name = sha256_bytes(payload) + ".png"
    prompt = (
        f"Rotate the camera around this exact 3D model by {CAMERAS[view]} "
        "Keep the same identity, body shape, clothes, materials and lighting. Freeze the original "
        "standing pose with straight arms held slightly out, fingers down, legs apart. Orthographic "
        f"full length, same framing, single character on the same flat solid {key} background. "
        "Show the entire head and both boots. No new equipment, no text, no extra views."
    )
    workflow = qwen_image_edit_2511_workflow(
        prompt=prompt, negative_prompt="front view, collage, labels, text, weapons, cropped, extra limbs",
        seed=seed, prefix="Text2ModelForge/view_" + view, source_image="text2model_studio/" + name,
    )
    for node in ("8", "9"):
        workflow[node]["class_type"] = "TextEncodeQwenImageEditPlus"
        args = workflow[node]["inputs"]
        args["image1"] = args.pop("image")
    workflow["7"]["inputs"].update(megapixels=0.78, resolution_steps=16)
    workflow["13"]["inputs"]["steps"] = steps
    output.mkdir(parents=True, exist_ok=False)
    record = dict(schema_version=1, status="dry_run" if dry_run else "requested", evidence="generated",
                  view=view, source_sha256=sha256_bytes(front), input_sha256=sha256_bytes(payload),
                  workflow=workflow, workflow_sha256=sha256_json(workflow), visual_approval=False)

    def save():
        (output / "view.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    save()
    if dry_run:
        return record
    client = StudioComfyClient(url, timeout=15, opener=build_opener(ProxyHandler({}), _NoRedirect()))
    try:
        if client.upload_image(name, payload) != workflow["6"]["inputs"]["image"]:
            raise ValueError("unexpected uploaded image name")
        files = client.generate(workflow=workflow, destination=output / "raw", timeout_seconds=450)
        if len(files) != 1 or files[0].suffix.lower() != ".png":
            raise ValueError("expected one PNG")
        record["raw_sha256"] = sha256_bytes(files[0].read_bytes())
        record["cutout"] = make_chroma_alpha(files[0], output / "view.png", key=key)
        record.update(status="needs_review", image_sha256=sha256_bytes((output / "view.png").read_bytes()))
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    return record
