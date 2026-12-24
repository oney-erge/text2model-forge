"""Bounded visual color repair of a resolved material on an editable revision."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import numpy as np
from pydantic import Field

from ..schemas import StrictModel
from .material import linear_rgb
from .runtime import Selection
from .timing import _unpack_glb


class Observation(StrictModel):
    part: str
    matches: bool
    proposed_color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    reason: str = Field(min_length=1, max_length=400)


def material_error(data, bindings, part, color):
    doc, _ = _unpack_glb(data)
    selected = [b for b in bindings if isinstance(b, Selection) and b.part == part]
    if not selected:
        raise ValueError("color optimization needs a resolved constant material")
    target = np.asarray(linear_rgb(color))
    errors = []
    for binding in selected:
        primitive = doc["meshes"][binding.mesh]["primitives"][binding.primitive]
        material = (
            doc["materials"][primitive["material"]] if "material" in primitive else {}
        )
        factor = material.get("pbrMetallicRoughness", {}).get(
            "baseColorFactor", [1.0, 1.0, 1.0, 1.0]
        )
        errors.append(float(np.linalg.norm(np.asarray(factor[:3]) - target)))
    return max(errors)


def observe(client, model, image: Path, part: str, target: str):
    source = image.read_bytes()
    if (
        image.suffix.lower() not in {".png", ".jpg", ".jpeg"}
        or len(source) > 12_000_000
    ):
        raise ValueError("provide a neutral PNG or JPEG render under 12 MB")
    mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
    return client.request(
        model=model,
        response_model=Observation,
        temperature=0,
        max_tokens=400,
        messages=[
            {
                "role": "system",
                "content": "Inspect the actual rendered asset for the specified part and requested color. Report whether it matches. When the part is visible and mismatched, propose the exact requested hexadecimal color. Leave proposed_color null when the part cannot be judged or already matches. Do not propose other changes.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Part {part}. Required sRGB color {target}.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{base64.b64encode(source).decode()}"
                        },
                    },
                ],
            },
        ],
    )


def repair(project, part, target, render: Path, generation, observer):
    from .program import Patch, SetPart, apply

    linear_rgb(target)
    with project.lock:
        head = project._read_head()
        project._expect(head, generation)
        parent, data = project._read_revision(head.selected)
    if parent.bindings is None:
        raise ValueError("visual repair requires a multi-bound editable import")
    before = material_error(data, parent.bindings, part, target)
    image_hash = hashlib.sha256(render.read_bytes()).hexdigest()
    observation = Observation.model_validate(observer(render, part, target))
    evidence = {
        "parent": parent.id,
        "source_sha256": parent.glb_sha256,
        "render_sha256": image_hash,
        "part": part,
        "target": target.lower(),
        "before_error": before,
        "observation": observation.model_dump(mode="json"),
    }
    if (
        observation.matches
        or observation.part != part
        or observation.proposed_color is None
        or observation.proposed_color.lower() != target.lower()
        or before < 1e-7
    ):
        with project.lock:
            project._expect(project._read_head(), generation)
            return {
                **project.show(),
                "color_repair": {**evidence, "accepted": False, "after_error": before},
            }
    patch = Patch(
        base=parent.program.revision,
        edits=[SetPart(op="paint", part=part, value=target.lower())],
    )
    program = apply(parent.program, patch)
    candidate, output = project._edit_bound(parent, data, patch, program)
    after = material_error(output, candidate.bindings, part, target)
    if after >= before:
        raise ValueError("proposed visual repair did not improve the measured material")
    candidate.report["color_repair"] = {
        **evidence,
        "accepted": True,
        "after_error": after,
    }
    return project._publish(candidate, output, generation)
