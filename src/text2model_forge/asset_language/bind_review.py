"""Visual record for an imported humanoid, after verifying both bind transforms."""

import hashlib

import numpy as np
from PIL import Image, ImageDraw

from .appearance_audit import _render, _surface
from .timing import _unpack_glb


def _views(source, size):
    points, faces, materials, sides = _surface(*_unpack_glb(source))
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    scale = .94 * size / np.ptp(points[:, :2], axis=0).max()
    for rotation in (np.ones(3), np.array([-1, 1, -1])):
        rgb, _, visible = _render(
            (points - center) * rotation, faces, materials, sides,
            np.full(2, size / 2), scale, (size, size),
        )
        if not visible.any():
            raise ValueError("empty bind view")
        yield Image.fromarray(rgb)


def inspect_bind(source, bound, directory, size=540):
    directory.mkdir()
    board = Image.new("RGB", (2 * size, 2 * (size + 28)), "#161b22")
    draw = ImageDraw.Draw(board)
    for row, (label, data) in enumerate((("Imported", source), ("Rebound", bound))):
        for col, view in enumerate(_views(data, size)):
            x, y = col * size, row * (size + 28)
            draw.text((x + 12, y + 6), f"{label}    {('front', 'back')[col]}", fill="white")
            board.paste(view, (x, y + 28))
    path = directory / "comparison.png"
    board.save(path)
    return {
        "input_kind": "rigged-glb", "raw": {"sha256": hashlib.sha256(source).hexdigest()},
        "bound_sha256": hashlib.sha256(bound).hexdigest(), "image_sha256": None,
        "comparison": str(path), "comparison_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "status": "unreviewed", "blockers": [], "visual_approval": False,
    }
