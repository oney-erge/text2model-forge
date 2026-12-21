"""Deterministic D1 quality gates that run before an image reaches a VLM.

These checks intentionally measure only properties pixels can prove: usable
alpha extraction, a complete centered silhouette, dynamic range, edge detail,
and resolution. Semantic identity remains the VLM and human gate's job.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageStat
from pydantic import Field

from .schemas import StrictModel


class ConceptQualityAssessment(StrictModel):
    score: float = Field(ge=0, le=1)
    hard_requirements_satisfied: bool
    reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, float | int | bool | str | None] = Field(default_factory=dict)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


# Share of the subject the cut-out may remove. Six green goblins keyed on the green backdrop measured 58-94% (one left
# only its sword, which was then reconstructed, rigged and approved); 102 sound cut-outs measured at most 20%.
_MAXIMUM_SUBJECT_KEYED = 0.35
# Of the subject, at most, coloured like the backdrop. A shield drawn green on a green backdrop kept its whole outline and
# was made green (59%); every other concept of the exam measures 0.0% (19 December).
_MAXIMUM_SUBJECT_IN_BACKDROP_COLOUR = 0.30
_NEAR_BACKDROP = 0.12        # chromaticity distance


def crop_to_subject(path: Path, out: Path, *, pad: float = 0.04) -> Path:
    """The render cropped to its subject (by alpha, or by difference from the corner colour), so a small asset fills
    the picture a reviewer looks at. A picture with nothing to crop is saved unchanged."""
    from PIL import ImageChops

    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] < 250:
        box = alpha.point(lambda value: 255 if value > 8 else 0).getbbox()
    else:
        rgb = rgba.convert("RGB")
        background = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
        box = ImageChops.difference(rgb, background).convert("L").point(lambda value: 255 if value > 14 else 0).getbbox()
    if box:
        margin = int(pad * max(rgba.size))
        rgba = rgba.crop((max(0, box[0] - margin), max(0, box[1] - margin),
                          min(rgba.width, box[2] + margin), min(rgba.height, box[3] + margin)))
    out.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(out)
    return out


def backdrop_coloured_share(source: Path, cutout: Path, *, key: str | None = None) -> float:
    """Measure both close chromaticity and strong use of the actual screen key."""
    with Image.open(source) as picture:
        small = (max(1, picture.width // 4), max(1, picture.height // 4))
        rgb = np.asarray(picture.convert("RGB").resize(small, Image.Resampling.BILINEAR), dtype=np.float32)
    with Image.open(cutout) as cut:
        alpha = np.asarray(cut.convert("RGBA").getchannel("A").resize(small, Image.Resampling.NEAREST))
    chroma = rgb / (rgb.sum(axis=-1, keepdims=True) + 1.0)
    edge = np.concatenate([part.reshape(-1, 3) for part in (chroma[:3], chroma[-3:], chroma[:, :3], chroma[:, -3:])])
    subject = chroma[alpha > 127]
    if not len(subject):
        return 0.0
    screen = np.median(edge, axis=0)
    near = np.linalg.norm(subject - screen, axis=1) < _NEAR_BACKDROP
    # Preserving a sleeve during flood fill does not establish that the
    # entire subject is safe against that screen. Reject strong key colours
    # even across differences in saturation, while retaining cream and grey.
    channels = {"green": ((1,), (0, 2)), "blue": ((2,), (0, 1)), "magenta": ((0, 2), (1,))}
    if key in channels:
        high, low = channels[key]

        def dominant(values):
            return values[..., high].min(axis=-1) - values[..., low].max(axis=-1) > _NEAR_BACKDROP

        if dominant(screen):
            near |= dominant(subject)
    return float(near.mean())


def keyed_subject_share(source: Path, cutout: Path) -> float:
    """How much of the subject the cut-out removed: removed pixels coloured like nothing on the frame's edge.

    Compared by chromaticity, so a vignetted or shaded backdrop still counts as backdrop.
    """
    with Image.open(source) as picture:
        small = (max(1, picture.width // 4), max(1, picture.height // 4))
        rgb = np.asarray(picture.convert("RGB").resize(small, Image.Resampling.BILINEAR), dtype=np.float32)
    with Image.open(cutout) as cut:
        alpha = np.asarray(cut.convert("RGBA").getchannel("A").resize(small, Image.Resampling.NEAREST))
    chroma = rgb / (rgb.sum(axis=-1, keepdims=True) + 1.0)
    edge = np.concatenate([part.reshape(-1, 3) for part in (chroma[:3], chroma[-3:], chroma[:, :3], chroma[:, -3:])])
    edge = edge[:: max(1, len(edge) // 256)]
    removed = chroma[alpha < 128]
    if not len(removed):
        return 0.0
    nearest = np.full(len(removed), np.inf, dtype=np.float32)
    for part in np.array_split(edge, 8):
        nearest = np.minimum(nearest, np.abs(removed[:, None, :] - part[None]).sum(axis=-1).min(axis=1))
    foreign = int((nearest > 0.15).sum())
    return foreign / float(int((alpha >= 128).sum()) + foreign + 1)


def assess_concept_image(
    source: Path,
    alpha_source: Path | None,
    *,
    minimum_score: float,
    backdrop: str = "green",
) -> ConceptQualityAssessment:
    """Score a concept without claiming to understand its semantic content."""

    reasons: list[str] = []
    with Image.open(source).convert("RGB") as image:
        width, height = image.size
        grayscale = image.convert("L")
        variance = float(ImageStat.Stat(grayscale).var[0])
        edge_mean = float(ImageStat.Stat(grayscale.filter(ImageFilter.FIND_EDGES)).mean[0])

    nonblank = variance > 1.0
    if not nonblank:
        reasons.append("image is effectively blank")

    target_area = 768 * 1024
    resolution_score = _clamp(math.sqrt((width * height) / target_area))
    contrast_score = _clamp(math.sqrt(max(0.0, variance)) / 48.0)
    edge_score = _clamp(edge_mean / 18.0)

    meaningful_alpha = False
    keyed_share = 0.0
    backdrop_share = 0.0
    span = 0.0
    thin = False
    foreground_fraction = 1.0
    border_touch_fraction = 1.0
    center_offset = 1.0
    layout_score = 0.0
    if alpha_source is None or not alpha_source.is_file():
        reasons.append("no safe edge-connected background mask was produced")
    else:
        with Image.open(alpha_source).convert("RGBA") as rgba:
            alpha = rgba.getchannel("A")
            mask = alpha.point(lambda value: 255 if value >= 128 else 0)
            histogram = mask.histogram()
            foreground_pixels = int(histogram[255])
            total_pixels = max(1, rgba.width * rgba.height)
            foreground_fraction = foreground_pixels / total_pixels
            bbox = mask.getbbox()
            if bbox is not None and foreground_pixels:
                x0, y0, x1, y1 = bbox
                center_x = (x0 + x1) / 2 / rgba.width
                center_y = (y0 + y1) / 2 / rgba.height
                center_offset = math.sqrt((center_x - 0.5) ** 2 + (center_y - 0.5) ** 2)
                border = list(mask.crop((0, 0, rgba.width, 1)).tobytes())
                border += list(mask.crop((0, rgba.height - 1, rgba.width, rgba.height)).tobytes())
                border += list(mask.crop((0, 1, 1, max(2, rgba.height - 1))).tobytes())
                border += list(
                    mask.crop((rgba.width - 1, 1, rgba.width, max(2, rgba.height - 1))).tobytes()
                )
                border_touch_fraction = sum(value > 0 for value in border) / max(1, len(border))
                span = max((x1 - x0) / rgba.width, (y1 - y0) / rgba.height)
            # A sword or spear fills the frame lengthwise yet covers a few percent of it: of 30 single-sword pictures 29
            # were rejected, and only two crossed swords were "big" enough.
            thin = 0.01 <= foreground_fraction < 0.05 and span >= 0.6
            meaningful_alpha = thin or 0.05 <= foreground_fraction <= 0.90

        size_score = _clamp(1.0 - abs(foreground_fraction - 0.42) / 0.42)
        if thin:
            size_score = max(size_score, _clamp(span))
        centered_score = _clamp(1.0 - center_offset / 0.35)
        isolation_score = _clamp(1.0 - border_touch_fraction / 0.08)
        layout_score = 0.45 * size_score + 0.35 * centered_score + 0.20 * isolation_score
        if not meaningful_alpha:
            reasons.append(
                f"foreground occupies {foreground_fraction:.1%}; expected an isolated full asset between 5% and 90% "
                "(or a long thin one spanning most of the frame)"
            )
        keyed_share = keyed_subject_share(source, alpha_source)
        if keyed_share > _MAXIMUM_SUBJECT_KEYED:
            reasons.append(
                f"the cut-out removed {keyed_share:.0%} of the subject: its colour is too close to the {backdrop} "
                f"backdrop. Describe it in a colour other than {backdrop}"
            )
        backdrop_share = backdrop_coloured_share(source, alpha_source, key=backdrop)
        if backdrop_share > _MAXIMUM_SUBJECT_IN_BACKDROP_COLOUR:
            reasons.append(
                f"{backdrop_share:.0%} of the subject is too close to the {backdrop} backdrop. Use another colour.")
        if border_touch_fraction > 0.08:
            reasons.append("foreground touches too much of the image border and may be cropped")
        if center_offset > 0.35:
            reasons.append("foreground is too far from the frame center")

    score = _clamp(
        0.15 * resolution_score
        + 0.20 * contrast_score
        + 0.20 * edge_score
        + 0.30 * layout_score
        + 0.15 * float(meaningful_alpha)
    )
    if score < minimum_score:
        reasons.append(f"deterministic quality score {score:.3f} is below required {minimum_score:.3f}")
    hard_passed = bool(
        nonblank
        and meaningful_alpha
        and foreground_fraction <= 0.90
        and border_touch_fraction <= 0.08
        and center_offset <= 0.35
        and keyed_share <= _MAXIMUM_SUBJECT_KEYED
        and backdrop_share <= _MAXIMUM_SUBJECT_IN_BACKDROP_COLOUR
        and score >= minimum_score
    )
    return ConceptQualityAssessment(
        score=round(score, 4),
        hard_requirements_satisfied=hard_passed,
        reasons=reasons,
        metrics={
            "quality_score": round(score, 4),
            "quality_gate_passed": hard_passed,
            "meaningful_alpha": meaningful_alpha,
            "foreground_fraction": round(foreground_fraction, 4),
            "border_touch_fraction": round(border_touch_fraction, 4),
            "center_offset": round(center_offset, 4),
            "keyed_subject_share": round(keyed_share, 4),
            "backdrop_coloured_share": round(backdrop_share, 4),
            "contrast_score": round(contrast_score, 4),
            "edge_score": round(edge_score, 4),
            "resolution_score": round(resolution_score, 4),
        },
    )
