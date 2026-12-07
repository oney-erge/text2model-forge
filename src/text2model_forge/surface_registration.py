"""Conservative registration of an approved cutout against rendered mesh views.

The available orbit cameras are searched, not inferred from the concept alone.
Pixels outside the shared silhouette are never eligible for concept projection.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class ReferenceRegistration:
    view_index: int
    iou: float
    image: Image.Image
    agreement: Image.Image
    scale: float
    offset: tuple[int, int]
    # The reference's subject box (pixels) and size: with scale and offset they carry a concept box into the
    # registered image (surface edits, N.4 item 5).
    crop_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    source_size: tuple[int, int] = (0, 0)


def _lab(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339],
                             [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]])
    xyz /= [0.95047, 1.0, 1.08883]
    t = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack((116 * t[..., 1] - 16, 500 * (t[..., 0] - t[..., 1]),
                     200 * (t[..., 1] - t[..., 2])), axis=-1)


def flatten_palette(image: Image.Image, clusters: int = 8) -> Image.Image:
    """Quantize in Lab, choosing real source colours so colour space round trips cannot drift."""
    rgba = np.asarray(image.convert("RGBA")).copy()
    # Replace only thin, dark strokes surrounded by substantially lighter
    # neighbours; broad dark surfaces remain dark. The alpha guard below
    # independently excludes the cutout's exterior outline.
    rgb_image = Image.fromarray(rgba[:, :, :3], "RGB")
    median = np.asarray(rgb_image.filter(ImageFilter.MedianFilter(5)))
    light = _lab(rgba[:, :, :3])[:, :, 0]
    median_light = _lab(median)[:, :, 0]
    strokes = (rgba[:, :, 3] >= 250) & (light < 20) & (median_light > light + 20)
    rgba[strokes, :3] = median[strokes]
    pixels = rgba[rgba[:, :, 3] >= 250, :3]
    if len(pixels) == 0:
        return image.copy()
    sample = pixels[::max(1, len(pixels) // 16000)]
    values = _lab(sample)
    # Deterministic farthest-point initialization preserves rare, distinct accents.
    centers = [values[len(values) // 2]]
    for _ in range(min(clusters, len(values)) - 1):
        distances = np.min(((values[:, None] - np.array(centers)[None]) ** 2).sum(axis=2), axis=1)
        centers.append(values[int(np.argmax(distances))])
    centers = np.array(centers)
    for _ in range(8):
        labels = ((values[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        for index in range(len(centers)):
            if np.any(labels == index):
                centers[index] = values[labels == index].mean(axis=0)
    representatives = np.array([sample[np.argmin(((values - center) ** 2).sum(axis=1))] for center in centers])
    all_lab = _lab(pixels)
    # Work in chunks to avoid a large temporary for high-resolution references.
    mapped = np.empty_like(pixels)
    for start in range(0, len(pixels), 32768):
        labels = ((all_lab[start:start + 32768, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        mapped[start:start + 32768] = representatives[labels]
    rgba[rgba[:, :, 3] >= 250, :3] = mapped
    return Image.fromarray(rgba, "RGBA")


def register_reference(reference: Image.Image, views: list[Image.Image], *, flatten: str = "palette",
                       edge_px: int = 3) -> ReferenceRegistration:
    if flatten not in {"palette", "none"}:
        raise ValueError("reference flatten must be palette or none")
    if not 3 <= edge_px <= 12:
        raise ValueError("reference edge guard must be between 3 and 12 pixels")
    reference = reference.convert("RGBA")
    alpha = reference.getchannel("A")
    bounds = alpha.getbbox()
    if bounds is None or alpha.getextrema()[0] >= 250:
        raise ValueError("Reference requires a subject cutout with transparent alpha")
    if not views:
        raise ValueError("Registration requires rendered views")
    cutout = reference.crop(bounds)
    if flatten == "palette":
        cutout = flatten_palette(cutout)
    # Compare low-resolution silhouettes; fitting the same affine transform on the
    # full-resolution cutout preserves the pixels used for the actual projection.
    size = 96
    best = None
    for index, original in enumerate(views):
        mask = original.convert("RGBA").getchannel("A").resize((size, size), Image.Resampling.NEAREST)
        target = np.asarray(mask) >= 250
        box = mask.getbbox()
        if box is None or not target.any():
            continue
        base = min((box[2] - box[0]) / cutout.width, (box[3] - box[1]) / cutout.height)
        for multiplier in (0.9, 0.95, 1.0, 1.05, 1.1):
            scale = base * multiplier
            width, height = max(1, round(cutout.width * scale)), max(1, round(cutout.height * scale))
            source = cutout.getchannel("A").resize((width, height), Image.Resampling.NEAREST)
            for dy in (-4, -2, 0, 2, 4):
                for dx in (-4, -2, 0, 2, 4):
                    x = round((box[0] + box[2] - width) / 2) + dx
                    y = round((box[1] + box[3] - height) / 2) + dy
                    canvas = Image.new("L", (size, size))
                    canvas.paste(source, (x, y))
                    candidate = np.asarray(canvas) >= 250
                    union = np.count_nonzero(candidate | target)
                    iou = np.count_nonzero(candidate & target) / union if union else 0.0
                    if best is None or iou > best[0]:
                        best = (iou, index, scale, x, y)
    if best is None:
        raise ValueError("Rendered views have no visible silhouette")
    iou, index, scale, x, y = best
    width, height = views[index].size
    if width != height:
        raise ValueError("Registration currently requires square rendered views")
    factor = width / size
    aligned = Image.new("RGBA", (width, height))
    aligned.paste(cutout.resize((max(1, round(cutout.width * scale * factor)),
                                 max(1, round(cutout.height * scale * factor))), Image.Resampling.LANCZOS),
                  (round(x * factor), round(y * factor)))
    target = np.asarray(views[index].convert("RGBA").getchannel("A")) >= 250
    source = np.asarray(aligned.getchannel("A")) >= 250
    agreement = Image.fromarray(np.where(target & source, 255, 0).astype(np.uint8), "L")
    # A three-pixel guard avoids silhouette and cutout-outline bleed.
    agreement = agreement.filter(ImageFilter.MinFilter(2 * edge_px + 1))
    aligned.putalpha(agreement)
    return ReferenceRegistration(index, float(iou), aligned, agreement, scale * factor,
                                 (round(x * factor), round(y * factor)), tuple(int(v) for v in bounds),
                                 tuple(int(v) for v in reference.size))
