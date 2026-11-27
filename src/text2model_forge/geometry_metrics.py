"""Deterministic image-vs-mesh measurements that give the judge and the optimizer a number to argue with.

The Qwen reviewer is good at "does this still look like the concept" and bad at measuring it. These
functions measure it, so a proposal can be checked against a figure instead of an impression.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

_CANVAS = 256


def _alpha_mask(path: Path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    return np.asarray(rgba)[:, :, 3] > 127


def _normalize(mask):
    """Crop a boolean mask to its bounding box and fit it, aspect preserved, onto a centred square canvas."""
    import numpy as np
    from PIL import Image

    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return np.zeros((_CANVAS, _CANVAS), dtype=bool), 0.0
    cropped = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    height, width = cropped.shape
    scale = (_CANVAS - 4) / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = Image.fromarray((cropped * 255).astype("uint8")).resize(new_size, Image.NEAREST)
    canvas = Image.new("L", (_CANVAS, _CANVAS), 0)
    canvas.paste(resized, ((_CANVAS - new_size[0]) // 2, (_CANVAS - new_size[1]) // 2))
    return np.asarray(canvas) > 127, height / max(1, width)


def _mesh_mask(points, axis_h: int, axis_v: int):
    """Splat surface samples onto a grid and close pinholes: a cheap, deterministic orthographic silhouette."""
    import numpy as np
    from PIL import Image, ImageFilter

    h = points[:, axis_h]
    v = points[:, axis_v]
    span = max(float(h.max() - h.min()), float(v.max() - v.min()), 1e-9)
    size = 512
    x = np.clip(((h - h.min()) / span * (size - 6) + 3).astype(int), 0, size - 1)
    y = np.clip(((v.max() - v) / span * (size - 6) + 3).astype(int), 0, size - 1)
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[y, x] = 255
    image = Image.fromarray(canvas).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(3))
    return np.asarray(image) > 127


def silhouette_agreement(concept_rgba: Path, glb: Path, *, samples: int = 120_000, seed: int = 0) -> dict[str, Any]:
    """How well the generated mesh's outline matches the approved concept's alpha cut-out.

    Image-to-3D backends disagree about which way a model faces, so the mesh is projected along its two
    horizontal axes, mirrored or not, and the best of the four agreements is reported with the view that
    produced it. That is deliberately generous: it separates "recognisably the same shape" from "a blob",
    which is the failure the judge needs a number for, and is not a pixel-accurate fidelity measure.
    """
    import numpy as np
    import trimesh

    concept_mask = _alpha_mask(concept_rgba)
    target, target_aspect = _normalize(concept_mask)
    if not target.any():
        return {"silhouette_iou": None, "silhouette_note": "concept has no foreground"}
    scene = trimesh.load(glb, force="scene")
    meshes = [item for item in scene.geometry.values() if isinstance(item, trimesh.Trimesh)]
    if not meshes:
        return {"silhouette_iou": None, "silhouette_note": "no mesh geometry"}
    mesh = trimesh.util.concatenate(meshes)
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        points, _ = trimesh.sample.sample_surface(mesh, samples)
    finally:
        np.random.set_state(rng_state)
    points = np.asarray(points)
    best_iou, best_view, best_aspect = -1.0, "", 0.0
    # glTF is Y-up: horizontal axes are X and Z, vertical is Y.
    for view, axis_h in (("front", 0), ("side", 2)):
        mask, aspect = _normalize(_mesh_mask(points, axis_h, 1))
        for mirrored in (False, True):
            candidate = mask[:, ::-1] if mirrored else mask
            union = np.logical_or(candidate, target).sum()
            iou = float(np.logical_and(candidate, target).sum() / union) if union else 0.0
            if iou > best_iou:
                best_iou, best_aspect = iou, aspect
                best_view = view + ("_mirrored" if mirrored else "")
    aspect_error = abs(float(np.log(max(best_aspect, 1e-6) / max(target_aspect, 1e-6))))
    return {
        "silhouette_iou": round(best_iou, 4),
        "silhouette_view": best_view,
        "silhouette_aspect_error": round(aspect_error, 4),
    }


def adjust_cutout(path: Path, *, erosion_px: int, padding_fraction: float) -> dict[str, Any]:
    """Erode the cut-out's edge and pad the subject away from the frame, in place.

    Both are deterministic image operations the optimizer may request (``geometry.prepare_input``) when an
    image-to-3D backend chokes on halo pixels or on a subject that touches the image border.
    """
    from PIL import Image, ImageFilter

    with Image.open(path) as source:
        image = source.convert("RGBA")
    if erosion_px > 0:
        image.putalpha(image.getchannel("A").filter(ImageFilter.MinFilter(2 * erosion_px + 1)))
    if padding_fraction > 0:
        width, height = image.size
        pad_x, pad_y = int(width * padding_fraction), int(height * padding_fraction)
        canvas = Image.new("RGBA", (width + 2 * pad_x, height + 2 * pad_y), (0, 0, 0, 0))
        canvas.paste(image, (pad_x, pad_y))
        image = canvas
    image.save(path)
    return {"cutout_erosion_px": erosion_px, "cutout_padding_fraction": padding_fraction}
