"""Hold drawings to one range of lightness, contrast and color, and compare finished sprites.

Drawings made from the same style words still differ from one another. One comes out nearly black, the next one
washed out. A `tone` line gives the range a set is held to. Paint inside the range stays as it was drawn. Paint
outside it moves to the nearest edge, so nothing is flattened to one average. All measures are in OKLab, where
equal steps look equal.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .program import Glow, Tone

_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_LINEAR = np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in np.arange(256) / 255])  # light of an sRGB step
STEPS = (0.62, 1.6)  # the most one drawing's contrast or color may be scaled


def to_lab(rgb):
    """OKLab from 8-bit sRGB."""
    return np.cbrt(_LINEAR[np.asarray(rgb, np.uint8)] @ _LMS.T) @ _LAB.T


def from_lab(lab):
    x = np.clip(((lab @ np.linalg.inv(_LAB).T) ** 3) @ np.linalg.inv(_LMS).T, 0, 1)
    return np.rint(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)


def _facts(lab):
    return {"light": float(lab[:, 0].mean()), "contrast": float(lab[:, 0].std()), "color": float(np.hypot(lab[:, 1], lab[:, 2]).mean())}


def measure(*pictures: Image.Image) -> dict[str, float]:
    """Mean lightness, its spread and the mean strength of the color, over what the pictures show."""
    seen = []
    for picture in pictures:
        rgba = np.asarray(picture.convert("RGBA"))
        seen.append(rgba[rgba[:, :, 3] >= 200][:, :3])
    pixels = np.concatenate(seen)
    if not len(pixels):
        raise ValueError("the picture is empty")
    return _facts(to_lab(pixels))


def _edge(value, middle, within):
    return float(np.clip(value, middle * (1 - within), middle * (1 + within)))


def hold(pictures: list[Image.Image], tone: Tone | None) -> tuple[list[Image.Image], dict]:
    """The same pictures, moved together to the nearest edge of the range. Views of one part keep their relation."""
    if tone is None:
        return pictures, {}
    before = measure(*pictures)
    want = {k: _edge(v, getattr(tone, k), tone.within) for k, v in before.items()}
    if all(abs(want[k] - before[k]) < 1e-6 for k in before):
        return pictures, {"tone": before}
    layers = [np.asarray(p.convert("RGBA")) for p in pictures]
    seen = [layer[:, :, 3] >= 200 for layer in layers]
    lab = [to_lab(layer[:, :, :3]) for layer in layers]
    lights = np.concatenate([values[mask][:, 0] for values, mask in zip(lab, seen)])
    # A power keeps black and white where they are, so deep shadows and highlights survive a change of the middle.
    # The mean falls ever more slowly as the power grows, so Newton's steps from the low end never go too far.
    power, most = 0.35, 2.8
    fall = np.log(np.maximum(lights, 1e-12))
    for _ in range(40):
        lifted = lights ** power
        step = (lifted.mean() - want["light"]) / max(1e-12, -(lifted * fall).mean())
        if step < 1e-9 or power == most:
            break
        power = min(most, power + step)
    spread = float(np.clip(want["contrast"] / max(lifted.std(), 1e-6), *STEPS))
    strength = float(np.clip(want["color"] / max(before["color"], 1e-6), *STEPS))
    out = []
    for layer, values in zip(layers, lab):
        light = np.clip(values[:, :, 0], 0, 1) ** power
        light = np.clip(lifted.mean() + spread * (light - lifted.mean()), 0, 1)
        rgb = from_lab(np.dstack([light, strength * values[:, :, 1:]]))
        out.append(Image.fromarray(np.dstack([rgb, layer[:, :, 3]])))
    return out, {"tone": measure(*out), "drawn_tone": before}


def shine(picture: Image.Image, glow: Glow | None) -> Image.Image | None:
    """What of this paint gives light of its own: the parts near the named color, black elsewhere."""
    if glow is None:
        return None
    rgb = np.asarray(picture.convert("RGB"))
    lab = to_lab(rgb)
    target = to_lab(np.array([[int(glow.paint[i:i + 2], 16) for i in (1, 3, 5)]]))[0]
    # Compare the hue and its strength. The hot middle of a flame is lighter than its rim and shines at least as much.
    size, wanted = np.hypot(lab[:, :, 1], lab[:, :, 2]), np.hypot(*target[1:])
    along = (lab[:, :, 1:] @ target[1:]) / max(wanted, 1e-6)
    across = np.sqrt(np.maximum(size ** 2 - along ** 2, 0))
    near = np.clip((along / max(wanted, 1e-6) - (1 - glow.reach)) / 0.2, 0, 1) * np.clip((0.55 * along - across) / 0.03 + 1, 0, 1)
    bright = np.clip((lab[:, :, 0] - 0.55 * target[0]) / (0.25 * target[0]), 0, 1)
    return Image.fromarray(np.rint(rgb * (near * bright)[:, :, None]).astype(np.uint8))


# Comparing finished sprites

LIMITS = {"light": 0.22, "contrast": 0.30, "color": 0.45, "detail": 0.45, "head": 0.30, "shoulders": 0.35}
FLOOR = {"light": 0.05, "contrast": 0.03, "color": 0.03, "detail": 0.02, "head": 0.1, "shoulders": 0.1}


def _detail(picture: Image.Image) -> float:
    """Share of the lightness that lives in single pixels. More than its neighbours' reads as noise, less as plastic."""
    from scipy.ndimage import gaussian_filter

    rgba = np.asarray(picture.convert("RGBA"))
    inside = (rgba[:, :, 3] >= 200).astype(float)
    light = to_lab(rgba[:, :, :3])[:, :, 0] * inside
    weight = np.maximum(gaussian_filter(inside, 1.5), 1e-6)
    fine = (light - gaussian_filter(light, 1.5) / weight) * inside
    return float(np.sqrt((fine ** 2).sum() / max(1, inside.sum())))


def _first(folder: Path, sheet: dict) -> tuple[Image.Image, list[float]]:
    """The first frame of a sheet, and where its feet are."""
    cell = sheet["cells"][0]
    x, y, width, height = (cell[name] for name in ("x", "y", "width", "height"))
    with Image.open(folder / sheet["file"]) as image:
        return image.convert("RGBA").crop((x, y, x + width, y + height)), [cell["foot_x"], cell["foot_y"]]


def compare(folders: list[Path], out: Path) -> dict:
    """Put finished sprite sets side by side at one scale and name the ones that do not belong. Pictures decide; this points."""
    if len(folders) < 3:
        raise ValueError("compare needs at least three sprite sets")
    rows, frames, scales = {}, [], set()
    for folder in folders:
        manifest = json.loads((folder / "sprites.json").read_text(encoding="utf-8"))
        # A sheet with a camera of its own, such as a large view for a menu, is at another scale than the sets beside it.
        first = next((sheet for sheet in manifest["sheets"] if "pixels_per_metre" not in sheet), manifest["sheets"][0])
        picture, feet = _first(folder, first)
        name = folder.name
        if name in rows:
            raise ValueError(f"two sprite sets are called {name}")
        rows[name] = {**measure(picture), "detail": _detail(picture), **manifest.get("proportions", {}), "height_px": round(first["above_ground"])}
        scales.add((first.get("pixels_per_metre", manifest["pixels_per_metre"]), manifest["elevation"]))
        frames.append((name, picture, feet))
    # Scenery has no head. A measure counts where a set has one.
    typical = {k: float(np.median(seen)) for k in LIMITS if (seen := [r[k] for r in rows.values() if k in r])}
    for row in rows.values():
        # Next to nothing divided by next to nothing says little, so small values are compared with a floor.
        off = {k: (row[k] - typical[k]) / max(typical[k], FLOOR[k]) for k in typical if k in row}
        row["outside"] = {k: round(v, 2) for k, v in off.items() if abs(v) > LIMITS[k]}
        row.update({k: round(row[k], 4) for k in off})
    out.mkdir(parents=True, exist_ok=True)
    tall = max(round(p[1]) for _, _, p in frames) + 24
    deep = max(f.height - round(p[1]) for _, f, p in frames) + 8
    width = sum(f.width + 12 for _, f, _ in frames)
    board = Image.new("RGB", (width, 2 * (tall + deep)), (84, 80, 70))
    pen, x = ImageDraw.Draw(board), 6
    for name, frame, pivot in frames:
        y = tall - round(pivot[1])
        board.paste(frame, (x, y), frame)
        # Without color a figure has to stand out by its lightness and its outline alone.
        grey = frame.convert("LA").convert("RGBA")
        board.paste(grey, (x, y + tall + deep), frame)
        flag = ", ".join(f"{k} {v:+.0%}" for k, v in rows[name]["outside"].items())
        pen.text((x, 4), name, fill="white")
        pen.text((x, 14), flag, fill=(255, 170, 90))
        x += frame.width + 12
    board.save(out / "compare.png")
    report = {"schema_version": 1, "status": "needs_review", "one_scale": len(scales) == 1, "typical": {k: round(v, 4) for k, v in typical.items()},
              "limits": LIMITS, "sets": rows, "outside": sorted(k for k, r in rows.items() if r["outside"])}
    (out / "compare.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
