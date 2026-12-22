"""Cut interface frames out of drawn materials: a metal rim around a face, for panels, buttons and bars.

A `frame` line names two parts with a `picture ... surface` line, one for the rim and one for the face. The shape is
exact and the materials are drawn, so every frame of an interface has the same light, the same metal and corners that
can be stretched as nine slices. Light comes from above and a little from the left, as it does on icons and figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .program import Frame, Program

FINE = 3  # samples along each side of a pixel
INK = np.array([10, 8, 7]) / 255
LAMP = np.array([-0.36, -0.93])  # towards the light, in picture axes
REACH = 640  # frame pixels covered by one drawing of a material
CALM = 2 / 3  # how much of a drawing's width is used


def _distance(frame: Frame):
    """How deep each sample lies inside the outline, and the way out of it."""
    w, h = frame.width, frame.height
    y, x = (np.mgrid[0:h * FINE, 0:w * FINE] + 0.5) / FINE
    px, py = np.abs(x - w / 2), np.abs(y - h / 2)
    out = np.maximum(px - w / 2, py - h / 2)
    if frame.cut:
        out = np.maximum(out, (px - w / 2 + py - h / 2 + frame.cut) / np.sqrt(2))
    if frame.round:
        r = min(frame.round, w / 2, h / 2)
        qx, qy = px - w / 2 + r, py - h / 2 + r
        out = np.where((qx > 0) & (qy > 0), np.hypot(qx, qy) - r, out)
    dy, dx = np.gradient(out)
    size = np.maximum(np.hypot(dx, dy), 1e-9)
    return x, y, -out, dx / size * LAMP[0] + dy / size * LAMP[1]


def calm(image: Image.Image) -> Image.Image:
    """The evenest square of a drawn material. Image models like to dress up corners, and a frame would show the ornament cut in half."""
    from scipy.ndimage import gaussian_filter

    small = 96
    size = round(CALM * small)
    grey = np.asarray(image.convert("L").resize((small, small), Image.BOX), float)
    marks = np.pad(((grey - gaussian_filter(grey, small / 16)) ** 2).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    total = marks[size:, size:] - marks[:-size, size:] - marks[size:, :-size] + marks[:-size, :-size]
    top, left = np.unravel_index(total.argmin(), total.shape)
    wide, high = image.width / small, image.height / small
    return image.crop((round(left * wide), round(top * high), round((left + size) * wide), round((top + size) * high)))


def _material(art: Path, part: str, x, y, paint: str | None):
    """The drawn material at these places, optionally moved to a color while its marks stay."""
    with Image.open(art / part / "front.png") as image:
        side = round(CALM * REACH) * FINE
        tile = np.asarray(calm(image.convert("RGB")).resize((side, side), Image.LANCZOS), float) / 255
    # Mirrored repeats have no seams.
    fold = lambda v: (lambda k: np.where(k < side, k, 2 * side - 1 - k))((v * FINE).astype(int) % (2 * side))  # noqa: E731
    texture = tile[fold(y), fold(x)]
    if paint is None:
        return texture
    wanted = np.array([int(paint[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return wanted * texture / np.maximum(tile.mean(axis=(0, 1)), 0.02)


def _rivets(color, frame: Frame, x, y):
    """Four round heads on the rim's corners."""
    r = frame.rivet / 2
    inset = max(frame.edge / 2 + 2, r + 3) + 0.3 * frame.cut + 0.2 * frame.round
    px, py = np.minimum(x, frame.width - x) - inset, np.minimum(y, frame.height - y) - inset
    far = np.hypot(px, py)
    # The mirrored axes point inwards, so undo that for the light.
    sx, sy = np.where(x < frame.width / 2, px, -px), np.where(y < frame.height / 2, py, -py)
    head = np.clip(r - far + 0.5, 0, 1)[..., None]
    shadow = np.clip(1 - np.maximum(np.hypot(sx - 1, sy - 2) - r, 0) / 3, 0, 1)[..., None]
    color = color * (1 - 0.6 * shadow)
    slope = (sx * LAMP[0] + sy * LAMP[1]) / max(r, 1e-6)
    lit = np.clip(0.8 + 0.6 * slope, 0.15, 1.4)[..., None] + (np.clip(slope, 0, 1) ** 4)[..., None] * 0.4
    return color * (1 - head) + np.array([0.62, 0.60, 0.57]) * lit * head


def picture(frame: Frame, art: Path) -> Image.Image:
    x, y, depth, facing = _distance(frame)
    line, edge = 2.0, frame.edge
    inner = line + edge
    # The rim rises over its outer third, is flat, and falls again towards the face.
    third = max(edge * 0.34, 1e-6)
    rise = np.clip(1 - (depth - line) / third, 0, 1) - np.clip(1 - (inner - depth) / third, 0, 1)
    rim = _material(art, frame.rim, x, y, frame.metal) * np.clip(1 + 0.75 * rise * facing, 0.15, 2)[..., None]
    rim = rim + (np.clip(rise * facing - 0.55, 0, 1) * 0.35)[..., None]
    face = _material(art, frame.face, x, y, frame.paint) * frame.light
    # A raised face catches light at its top and loses it at the bottom. A pressed one does the opposite.
    down = np.clip((y - inner) / max(frame.height - 2 * inner, 1), 0, 1)
    face = face * (1 + frame.bulge * (0.5 - down))[..., None]
    if frame.bulge:
        near = np.clip(1 - (depth - inner) / 5, 0, 1)
        face = face * (1 + 0.6 * np.sign(frame.bulge) * near * facing)[..., None]
    # The rim shades the face beside it, more from the side the light comes from.
    beside = np.exp(-np.maximum(depth - inner, 0) / (0.05 * min(frame.width, frame.height) + 3))
    face = face * (1 - beside * (0.42 + 0.22 * np.clip(facing, 0, 1)) * (0.45 if frame.bulge > 0 else 1))[..., None]
    mix = lambda a, b, at: a + (b - a) * np.clip((depth - at) * FINE / 2 + 0.5, 0, 1)[..., None]  # noqa: E731
    color = mix(INK * np.ones(3), rim, line) if edge else mix(INK * np.ones(3), face, line)
    if edge:
        groove = mix(color, INK * np.ones(3), inner - 1)
        color = mix(groove, face, inner)
    if frame.rivet:
        color = _rivets(color, frame, x, y)
    alpha = np.clip(depth * FINE / 2 + 0.5, 0, 1) * frame.alpha
    # Shrink with the coverage counted in, so no dark or light line grows along the outline.
    block = lambda a: a.reshape(frame.height, FINE, frame.width, FINE, -1).mean(axis=(1, 3))  # noqa: E731
    cover = block(alpha[..., None])
    solid = block(np.clip(color, 0, 1) * alpha[..., None]) / np.maximum(cover, 1e-6)
    return Image.fromarray(np.rint(255 * np.concatenate([solid, cover], axis=2)).astype(np.uint8), "RGBA")


def frames(program: Program, art: Path, out: Path) -> dict:
    """Write one picture for each frame line and `frames.json` with the borders to slice them at."""
    if not program.frames:
        raise ValueError("add frame lines to say what to cut")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame in program.frames:
        for part in (frame.rim, frame.face):
            if not (art / part / "front.png").is_file():
                raise ValueError(f"{part} is not drawn yet; run program sculpt first")
        picture(frame, art).save(out / f"{frame.id}.png", optimize=True)
        rows.append({"name": frame.id, "file": f"{frame.id}.png", "size": [frame.width, frame.height], "border": frame.border})
    report = {"schema_version": 2, "revision": program.revision, "asset": program.asset, "status": "needs_review", "frames": rows}
    (out / "frames.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
