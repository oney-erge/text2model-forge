"""Concept part anchors bound to the exact image selected at D1."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image
from pydantic import Field

from .requirements import Requirement
from .schemas import StrictModel
from .surface_registration import _lab


class PartAnchor(StrictModel):
    subject: str
    requirement_ids: list[str]
    status: Literal["located", "unavailable"]
    box: tuple[int, int, int, int] | None = None  # image coordinates normalized to 0..1000
    crop: str | None = None
    crop_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    dominant_rgb: tuple[int, int, int] | None = None
    dominant_lab: tuple[float, float, float] | None = None
    material: str | None = None
    requested_count: int | None = None


class ConceptAnchors(StrictModel):
    version: Literal[1] = 1
    image_sha256: str
    cutout_sha256: str
    parts: list[PartAnchor] = Field(default_factory=list)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_anchors(image: Path, cutout: Path, requirements: list[Requirement], folder: Path,
                    locate: Callable[[str, Path], list[int] | None] | None) -> ConceptAnchors:
    """Locate each distinct relevant subject once; failed or dubious boxes stay unavailable."""
    groups: dict[str, list[Requirement]] = {}
    for item in requirements:
        if item.kind in {"part", "count", "material", "color", "placement"} and item.verifier != "none":
            groups.setdefault(item.subject, []).append(item)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(cutout) as source:
        rgba = source.convert("RGBA")
    def find(subject: str) -> list[int] | None:
        if locate is None:
            return None
        try:
            return locate(subject.replace("_", " "), image)
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(groups)))) as pool:
        boxes = list(pool.map(find, groups))
    parts: list[PartAnchor] = []
    for index, ((subject, entries), raw) in enumerate(zip(groups.items(), boxes)):
        values = dict(subject=subject, requirement_ids=[item.id for item in entries],
                      material=next((item.value for item in entries if item.kind == "material"), None),
                      requested_count=next((item.count for item in entries if item.kind == "count"), None))
        if (raw is None or len(raw) != 4 or any(not isinstance(x, int) or not 0 <= x <= 1000 for x in raw)
                or raw[2] - raw[0] < 5 or raw[3] - raw[1] < 5):
            parts.append(PartAnchor(**values, status="unavailable"))
            continue
        region = (int(raw[0] * rgba.width / 1000), int(raw[1] * rgba.height / 1000),
                  int(raw[2] * rgba.width / 1000), int(raw[3] * rgba.height / 1000))
        crop = rgba.crop(region)
        array = np.asarray(crop)
        pixels = array[array[:, :, 3] >= 250, :3]
        if len(pixels) < 8:
            parts.append(PartAnchor(**values, status="unavailable"))
            continue
        # Select a common color group, then its median actual color. A single
        # rare highlight should not become the anchor for the whole part.
        bins = pixels // 32
        keys = bins[:, 0].astype(int) * 64 + bins[:, 1].astype(int) * 8 + bins[:, 2].astype(int)
        winner = np.bincount(keys, minlength=512).argmax()
        rgb = np.median(pixels[keys == winner], axis=0).astype(int)
        lab = _lab(rgb[None, :])[0]
        name = f"part_{index:02d}.png"
        crop.save(folder / name)
        parts.append(PartAnchor(**values, status="located", box=tuple(raw), crop=name,
                                crop_sha256=_digest(folder / name),
                                dominant_rgb=tuple(int(x) for x in rgb),
                                dominant_lab=tuple(round(float(x), 2) for x in lab)))
    return ConceptAnchors(image_sha256=_digest(image), cutout_sha256=_digest(cutout), parts=parts)
