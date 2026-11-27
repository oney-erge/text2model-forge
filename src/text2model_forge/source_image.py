"""Subject cutout for image-first projects: a reference image in, a transparent-background subject out.

Deliberately deterministic. ``studio_comfy.make_chroma_alpha`` already explains why a learned background-removal
model is not an option for this pipeline (such models ship gated, territory-restricted licences that lineage
rightly refuses for a release export), and why a green-screen test is not enough for a reference *photo*: a
green-skinned orc would be cut away with its backdrop. So the cutout comes from, in order:

1. the image's own alpha channel, when it has a meaningful one;
2. a plain background: estimated from the border, grown inward from the border only, so anything enclosed by the
   subject (white eyes, a hole in a shield) stays.

An image with a busy background fails closed with a reason and the ways forward, rather than guessing where the
subject ends. Nothing here depends on the subject's colours.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class SubjectCutoutError(ValueError):
    """The reference image cannot be cut out reliably; the message says why and what to do."""


_WORK_EDGE = 512


def alpha_statistics(path: Path) -> dict[str, Any]:
    """The same figures make_chroma_alpha reports for an RGBA image, for any RGBA file."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
    total = alpha.size
    transparent = float((alpha < 16).sum()) / total
    opaque = float((alpha > 239).sum()) / total
    return {
        "width": int(alpha.shape[1]),
        "height": int(alpha.shape[0]),
        "transparent_fraction": round(transparent, 6),
        "opaque_fraction": round(opaque, 6),
        "meaningful_alpha": bool(0.02 <= transparent <= 0.95 and opaque >= 0.03),
    }


def _border_pixels(array):
    import numpy as np

    return np.concatenate([array[0, :], array[-1, :], array[:, 0], array[:, -1]])


def _alpha_mask(rgba_path: Path):
    import numpy as np
    from PIL import Image

    with Image.open(rgba_path) as image:
        if "A" not in image.getbands() and image.mode != "P":
            return None
        alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
    transparent = float((alpha < 250).mean())
    if not 0.02 <= transparent <= 0.97:
        return None
    return alpha > 127


def _plain_background_mask(rgb_path: Path):
    """Foreground mask from an image whose background is a flat colour or gentle gradient."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    with Image.open(rgb_path) as source:
        full = source.convert("RGB")
    scale = min(1.0, _WORK_EDGE / max(full.size))
    small = full.resize((max(8, round(full.width * scale)), max(8, round(full.height * scale))), Image.BILINEAR) if scale < 1 else full
    array = np.asarray(small).astype(np.int16)
    height, width = array.shape[:2]

    # One reference colour per side, so a top-to-bottom or left-to-right gradient still counts as one background.
    sides = [np.median(side, axis=0) for side in (array[0, :], array[-1, :], array[:, 0], array[:, -1])]
    border = _border_pixels(array)
    nearest = np.min([np.abs(border - side).max(axis=1) for side in sides], axis=0)
    uniform_fraction = float((nearest <= 28).mean())
    if uniform_fraction < 0.80:
        raise SubjectCutoutError(
            f"the background is not plain enough to cut out reliably ({uniform_fraction:.0%} of the border is one colour, "
            "need 80%). Use a reference with a plain background, save it as a PNG with the background already removed, "
            "or describe the asset in words instead."
        )

    distance = np.min([np.abs(array - side).max(axis=2) for side in sides], axis=0)
    # .copy(): fromarray shares the array's read-only buffer, and ImageDraw.floodfill swallows the resulting
    # ValueError, so without it nothing would be filled and the whole frame would read as subject.
    similar = Image.fromarray(np.where(distance <= 34, 255, 0).astype(np.uint8)).copy()
    # Grow the background inward from the border only; a pixel the border cannot reach is part of the subject.
    marker = 128
    seeds = [(x, 0) for x in range(width)] + [(x, height - 1) for x in range(width)]
    seeds += [(0, y) for y in range(height)] + [(width - 1, y) for y in range(height)]
    pixels = similar.load()
    for x, y in seeds:
        if pixels[x, y] == 255:
            ImageDraw.floodfill(similar, (x, y), marker)
    background = np.asarray(similar) == marker
    foreground = Image.fromarray((~background * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    foreground = foreground.resize(full.size, Image.BILINEAR).point(lambda value: 255 if value > 127 else 0)
    return np.asarray(foreground) > 127, [int(v) for v in np.median(border, axis=0)], uniform_fraction


def extract_subject_cutout(rgb_path: Path, output: Path, *, rgba_path: Path | None = None) -> dict[str, Any]:
    """Write ``output`` as the subject on a transparent background and return its alpha figures plus how it was made.

    ``rgb_path`` is the reference as plain RGB; ``rgba_path`` the original when it carried an alpha channel.
    Raises SubjectCutoutError, with the reason, when the subject cannot be separated reliably.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    method = "alpha"
    background_rgb: list[int] | None = None
    uniform = 1.0
    mask = _alpha_mask(rgba_path) if rgba_path is not None and rgba_path.is_file() else None
    if mask is None:
        method = "plain_background"
        mask, background_rgb, uniform = _plain_background_mask(rgb_path)
    foreground_fraction = float(mask.mean())
    if foreground_fraction < 0.03:
        raise SubjectCutoutError("almost nothing was left after removing the background; the subject may match it in colour")
    if foreground_fraction > 0.92:
        raise SubjectCutoutError("the cutout kept nearly the whole frame, so the background was not separated from the subject")
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows[0] <= 0 and rows[-1] >= mask.shape[0] - 1 and cols[0] <= 0 and cols[-1] >= mask.shape[1] - 1 and foreground_fraction > 0.75:
        raise SubjectCutoutError("the subject fills the entire frame; use a reference with the whole subject and some margin")

    with Image.open(rgb_path) as source:
        rgb = source.convert("RGB")
    if mask.shape != (rgb.height, rgb.width):
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(rgb.size, Image.BILINEAR)) > 127
    alpha = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    result = rgb.convert("RGBA")
    result.putalpha(alpha)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output, format="PNG")
    stats = alpha_statistics(output)
    stats.update({"cutout_method": method, "background_uniformity": round(uniform, 4)})
    if background_rgb is not None:
        stats["background_rgb"] = "%d,%d,%d" % tuple(background_rgb)
    return stats
