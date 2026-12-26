"""How pictures leave the forge: the size a game shows them at, and what stands around them.

A `finish` line says it for one picture, for the still picture of a set or for all pictures of a program. A `portrait`
line cuts the head and shoulders of a figure out of its drawing. Without these lines a picture leaves as it was drawn,
so no game needs a script of its own between the forge and its engine.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .program import Finish

OUTLINE = (26, 18, 16)
SHADE = (28, 22, 30)
VISIBLE = 8
# Clear pixels around a picture that a game puts beside others on one texture.
RIM = 2


def outlined(image: Image.Image, pixels: int) -> Image.Image:
    """A dark rim around the silhouette, the same on a sprite and on an icon."""
    rim = Image.new("RGBA", image.size, (*OUTLINE, 255))
    rim.putalpha(image.getchannel("A").filter(ImageFilter.MaxFilter(2 * pixels + 1)).filter(ImageFilter.GaussianBlur(0.5)))
    return Image.alpha_composite(rim, image)


def shadowed(image: Image.Image, darkness: float) -> Image.Image:
    """A soft shadow on the ground under a thing that stands: its own outline laid flat, a little towards the side the key light does not reach."""
    alpha = image.getchannel("A")
    box = alpha.getbbox()
    if not box:
        return image
    width, height = image.size
    flat = alpha.resize((width, max(1, height // 5)), Image.Resampling.BOX)
    band = Image.new("L", image.size, 0)
    band.paste(flat, (round(0.02 * width), box[3] - round(0.75 * flat.height)))
    band = band.filter(ImageFilter.GaussianBlur(width / 90)).point(lambda value: round(value * darkness))
    shadow = Image.new("RGBA", image.size, (*SHADE, 255))
    shadow.putalpha(band)
    return Image.alpha_composite(shadow, image)


def standing(image: Image.Image, above: int) -> Image.Image:
    """A thing on the ground, moved so that the lowest thing painted is `above` pixels from the bottom edge. A game that puts
    a picture down by its bottom edge then puts the thing down, whatever margins it was drawn with."""
    box = image.getchannel("A").point(lambda value: 255 * (value > VISIBLE)).getbbox()
    if not box:
        return image
    made = Image.new("RGBA", image.size)
    # A thing as tall as its picture stays where its top still shows.
    made.paste(image, (0, max(image.height - above - box[3], -box[1])))
    return made


def rounded(image: Image.Image, share: float) -> Image.Image:
    """Round the corners of a picture that fills its frame."""
    grow = 4
    width, height = (side * grow for side in image.size)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), share * width, fill=255)
    image.putalpha(ImageChops.darker(image.getchannel("A"), mask.resize(image.size, Image.Resampling.LANCZOS)))
    return image


def centred(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """An effect fills its picture from the middle outwards, up to a clear rim. Its drawing comes with wide dark margins."""
    box = image.getchannel("A").point(lambda value: 255 * (value > VISIBLE)).getbbox()
    if not box:
        return Image.new("RGBA", size)
    middle = image.width / 2, image.height / 2
    half = max(abs(edge - middle[i % 2]) for i, edge in enumerate(box)) + 2 * RIM
    inner = tuple(side - 2 * RIM for side in size)
    shown = image.crop(tuple(round(v) for v in (middle[0] - half, middle[1] - half, middle[0] + half, middle[1] + half))).resize(inner, Image.Resampling.LANCZOS)
    made = Image.new("RGBA", size)
    made.paste(shown, (RIM, RIM))
    return made


def tinted(image: Image.Image, light: float) -> Image.Image:
    """An effect without its color, for a game that gives each one its own.

    Red is the shade, green how much of the effect is light and not smoke, blue how white-hot a place is, alpha the shape.
    Fire and lightning have this in common: the hotter, the less color."""
    red, green, blue, alpha = image.split()
    shade = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    heat = ImageChops.darker(ImageChops.darker(red, green), blue).point(lambda value: round(value * light))
    share = alpha.point(lambda value: round(255 * light) if value else 0)
    return Image.merge("RGBA", (shade, share, heat, alpha))


def finished(picture: Image.Image, how: Finish | None, *, effect: bool = False) -> Image.Image:
    """One picture as a game shows it. A picture with nothing see-through in it leaves without an alpha channel."""
    if how is None:
        return picture
    image = picture.convert("RGBA")
    size = (how.width, how.height) if how.width else image.size
    if effect:
        if how.width:
            image = centred(image, size)
        return tinted(image, how.tint) if how.tint is not None else image
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    if how.round:
        image = rounded(image, how.round)
    if how.foot is not None:
        # The rim around it lies below its foot and has to fit on the picture too.
        image = standing(image, how.outline + round(how.foot * image.height))
    if how.outline:
        image = outlined(image, how.outline)
    if how.shadow:
        image = shadowed(image, how.shadow)
    return image.convert("RGB") if image.getchannel("A").getextrema()[0] == 255 else image


def encoded(image: Image.Image, ending: str, quality: int) -> bytes:
    """A finished picture as a file. The ending of its name says how: a JPEG has no see-through pixels and stands on black."""
    data = io.BytesIO()
    if ending.lower() in (".jpg", ".jpeg"):
        flat = Image.new("RGB", image.size)
        flat.paste(image, mask=image.getchannel("A") if image.mode == "RGBA" else None)
        flat.save(data, "JPEG", quality=quality)
    else:
        image.save(data, "PNG", optimize=True)
    return data.getvalue()


def portrait(drawing: Path, joints: dict, pixels: int) -> Image.Image:
    """Head and shoulders of a figure, cut from the drawing that looks it in the face: a square from the top of the figure to
    the measured chest. A muzzle that hangs in front of the chest is shown whole, with as much room below it as it hangs
    below the head. The body leaves the picture at the sides and below, and fades there so that no straight cut shows."""
    with Image.open(drawing) as image:
        front = image.convert("RGBA")
    box = front.getchannel("A").point(lambda value: 255 * (value > VISIBLE)).getbbox()
    if not box:
        raise ValueError(f"{drawing} shows nothing to cut a portrait from")
    left, top, right, bottom = box
    low = min(joints["chest"], 2 * joints["nose"][0] - joints["head"][0]) if "nose" in joints else joints["chest"]
    side = round((bottom - top) * (1 - low / joints["height"]))
    left, top = (left + right - side) // 2, top - side // 20
    shown = front.crop((left, top, left + side, top + side)).resize((pixels, pixels), Image.Resampling.LANCZOS)
    across = np.linspace(0, 1, pixels)
    fade = np.clip(np.minimum(across, 1 - across) / 0.08, 0, 1)[None, :] * np.clip((1 - across) / 0.16, 0, 1)[:, None]
    shown.putalpha(Image.fromarray((np.asarray(shown.getchannel("A")) * fade).round().astype(np.uint8)))
    return shown
