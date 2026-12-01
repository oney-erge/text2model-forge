"""Experimental part-colour observations, bound to concept and unlit render hashes.

Part boxes are model-located, so these observations do not independently pass
or fail a production gate until the localization is calibrated.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from .anchors import ConceptAnchors
from .requirements import Requirement
from .schemas import StrictModel
from .surface_color import delta_e_2000
from .surface_registration import _lab


class PartColorObservation(StrictModel):
    requirement_id: str
    subject: str
    result: Literal["pass", "fail", "unknown"]
    reference_box: tuple[int, int, int, int] | None = None
    target_box: tuple[int, int, int, int] | None = None
    target_crop: str | None = None
    target_crop_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reference_lab: tuple[float, float, float] | None = None
    observed_lab: tuple[float, float, float] | None = None
    delta_e_2000: float | None = None
    matching_color_share: float | None = Field(default=None, ge=0, le=1)
    reason: str = ""


class SurfacePartObservations(StrictModel):
    version: Literal[1] = 1
    reference_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    albedo_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    localization: Literal["vision_model"] = "vision_model"
    authoritative: Literal[False] = False
    parts: list[PartColorObservation] = Field(default_factory=list)


def measure_parts(anchors: ConceptAnchors, requirements: list[Requirement], render: Path,
                  locate: Callable[[str, Path], list[int] | None], *,
                  crop_directory: Path | None = None) -> SurfacePartObservations:
    requested = {item.id: item for item in requirements if item.kind in {"color", "material"}}
    selected = [anchor for anchor in anchors.parts if any(item in requested for item in anchor.requirement_ids)]
    with Image.open(render) as source:
        rgba = np.asarray(source.convert("RGBA"))
    def find(anchor):
        if anchor.status != "located" or anchor.dominant_lab is None:
            return None
        try:
            return locate(anchor.subject.replace("_", " "), render)
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(selected)))) as pool:
        boxes = list(pool.map(find, selected))
    observations = []
    for index, (anchor, box) in enumerate(zip(selected, boxes)):
        valid = (anchor.status == "located" and anchor.dominant_lab is not None and box is not None
                 and len(box) == 4 and all(type(value) is int and 0 <= value <= 1000 for value in box)
                 and box[2] - box[0] >= 5 and box[3] - box[1] >= 5)
        seen_lab = None
        delta = None
        matching_share = None
        crop_path = None
        crop_hash = None
        if valid:
            height, width = rgba.shape[:2]
            x1, y1, x2, y2 = (int(box[0] * width / 1000), int(box[1] * height / 1000),
                              int(box[2] * width / 1000), int(box[3] * height / 1000))
            crop = rgba[y1:y2, x1:x2]
            pixels = crop[crop[:, :, 3] >= 250, :3]
            if len(pixels) >= 8:
                if len(pixels) > 16000:
                    pixels = pixels[np.linspace(0, len(pixels) - 1, 16000, dtype=np.int64)]
                labs = _lab(pixels)
                distances = delta_e_2000(labs, np.array([anchor.dominant_lab]))
                matches = distances <= 15
                matching_share = float(np.mean(matches))
                # A rim or emblem can be the largest single histogram bin.
                # Compare the established concept colour to the whole part
                # and only accept it when a substantial area carries it.
                relevant = matches if matching_share >= 0.25 else np.ones(len(pixels), dtype=bool)
                seen_lab = np.median(labs[relevant], axis=0)
                delta = float(np.median(distances[relevant]))
                if crop_directory is not None:
                    crop_directory.mkdir(parents=True, exist_ok=True)
                    name = f"part_{index:02d}.png"
                    destination = crop_directory / name
                    Image.fromarray(crop, "RGBA").save(destination)
                    crop_path = f"{crop_directory.name}/{name}"
                    crop_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
        for requirement_id in anchor.requirement_ids:
            if requirement_id not in requested:
                continue
            values = {"requirement_id": requirement_id, "subject": anchor.subject,
                      "reference_box": anchor.box, "reference_lab": anchor.dominant_lab}
            if seen_lab is None:
                observations.append(PartColorObservation(**values, result="unknown",
                                                         reason="part could not be located in both images"))
                continue
            result = ("pass" if matching_share >= 0.25 and delta <= 12 else
                      "fail" if matching_share < 0.1 and delta >= 20 else "unknown")
            reason = "Model-located bounding boxes are not yet calibrated for automatic gating."
            if requested[requirement_id].kind == "material":
                # A matching brown color, for example, does not distinguish
                # wood from brown plastic. Keep the useful color measurement
                # without claiming that it verifies the material itself.
                result = "unknown"
                reason = "Color similarity does not establish material; the located box is also uncalibrated."
            observations.append(PartColorObservation(
                **values, target_box=tuple(box), observed_lab=tuple(round(float(x), 2) for x in seen_lab),
                target_crop=crop_path, target_crop_sha256=crop_hash,
                delta_e_2000=round(delta, 2), matching_color_share=round(matching_share, 4), result=result,
                reason=reason))
    digest = hashlib.sha256(render.read_bytes()).hexdigest()
    return SurfacePartObservations(reference_sha256=anchors.image_sha256, albedo_sha256=digest, parts=observations)
