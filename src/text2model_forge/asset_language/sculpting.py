"""Turn the words of a sculpted part into drawings and an unrigged mesh with local models.

A body is drawn from the front and the back in one picture, so the outfit, scale and light agree. The
front goes to the image-to-3D worker and both views are paint for `embody`. Every step is cached under
the words, seed and settings that made it. Nothing here approves a result.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image, ImageChops

from ..config import load_local_config, worker_binding
from ..external_worker import SubprocessWorkerAdapter
from ..gpu import GpuMemoryAdmissionError, admit_gpu_memory, wait_for_free_vram
from ..hashing import sha256_file, sha256_json
from ..lineage import evaluate_research
from ..manifests import load_manifests
from ..model_installer import catalog_model
from ..registry import load_registry
from ..requirements import names_carried, thing_nouns, without_carried
from ..schemas import ArtifactLineage, ArtifactRecord, AssetStage, ExternalWorkerRequest, ReleaseEligibility
from ..settings import resolve_settings
from ..studio_comfy import (
    BACKDROPS,
    StudioComfyClient,
    StudioComfyError,
    _components,
    backdrop_for,
    make_chroma_alpha,
    names_backdrop,
    z_image_turbo_workflow,
)
from ..workers import WorkerManager
from . import reviewing
from .local_construction import _loopback, _NoRedirect
from .program import FACING, Picture, Piece, Program
from .projected_paint import FITS, look, outline_fit, plain, turned, viewpoint

SIDES = 1  # raise it when the sides of a body would come out differently
Task = tuple[Program, Piece, Path]  # a part to be modelled, and the folder it lies in
CUTTING = 11  # raise it when a drawing would be cut out differently, so kept drawings are cut again
STILL_GOOD = (10,)  # unless they were cut by one of these. A better edge is not worth another model of every figure in a finished set
STYLE = "Hand-painted game art with large simple shapes and a strong silhouette."
# What each kind of drawing is called, by the look of the program. A word such as "painting" beats every style line that asks for something real.
LOOKS = {
    "painted": {"style": STYLE, "surface": "Hand-painted game texture of one material", "picture": "fantasy painting", "effect": "painted magic effect", "set": "game set piece"},
    "real": {"style": "Photograph of something real, with natural materials, natural wear and fine detail.", "surface": "Photograph of one real material",
             "picture": "photograph of a real place", "effect": "photographed magic effect", "set": "real object"},
}
# The views a body sheet can show, in the words of its prompt.
SHEETS = {
    ("front", "back"): "on the left the straight front view, on the right the straight back view",
    ("left", "right"): "on the left the exact side view facing left, on the right the exact side view facing right",
    ("front",): "seen from its side and a little from the front, so that all four legs show",
    ("ahead", "behind"): "on the left seen from straight ahead, face on, on the right seen from behind, tail on",
}
# How a body is drawn, by the legs it stands on: the views its model is made from, and the pose that lets its joints be measured.
# The model is made from the first view, so that view shows the most of the body. An upright body is widest from the front and
# is drawn again from the back. One on four legs is longest from its side. Its other side is the mirror image, so one view is
# enough, and the image model draws that view from wherever it likes: the place is found afterwards, as for a set piece.
BODIES = {
    None: (("front", "back"), "Standing upright in a symmetrical relaxed A-pose, straight arms held well away from the body, both hands closed in tight fists "
                              "holding nothing, legs apart. No weapon, no shield, no cape. Full body from head to feet"),
    4: (("front",), "Standing still and square on all four legs, the legs straight and apart, every leg clear of the others and of the tail from the "
                    "body down to the ground. Head held up and forward, mouth closed. Whole animal from nose to tail"),
}

# Whoever carries a shield sees the side that its drawing does not show, and so does everyone behind them.
# The word "shield" itself brings a boss and an emblem with it, so this says what is there instead.
INSIDE = ("Plain flat back of a wooden board: old bare brown planks side by side, held together by two horizontal wooden battens with iron nails, "
          "one wide brown leather strap across the upper half and a short leather-wrapped handle below it")


def behind(piece: Piece) -> str | None:
    """What a held thing looks like from the back, or nothing where that is its front again, as on a sword."""
    if role(piece) != "held" or not piece.sculpt:
        return None
    return piece.sculpt.back or (INSIDE if piece.id == "shield" else None)


def drawn(program: Program, piece: Piece) -> tuple[str, ...]:
    """The views that the first drawing of a part shows."""
    return BODIES[program.stands][0] if role(piece) == "body" else ("front",)


def placed(program: Program, piece: Piece) -> bool:
    """Whether the place a drawing was made from has to be found. Words fix it for upright bodies and for equipment."""
    return role(piece) == "set" or (role(piece) == "body" and len(drawn(program, piece)) == 1)


def role(piece: Piece) -> str:
    """What the pictures have to show: a body from two sides, something held, something that stands on the ground, or a picture as asked."""
    if piece.picture:
        return piece.picture.use
    return "body" if piece.kind == "skin" else "set" if piece.kind == "static" else "held"


def unarmed(program: Program) -> str:
    """Who the program is about, without the things that are parts of their own.

    The name of a figure says what it carries, and an image model draws what it reads: the body of a "deserter with a
    longbow" came back with a bow leaning on it, and the finished figure had two."""
    carried = thing_nouns((part.id, part.sculpt.looks) for part in program.parts if part.sculpt and role(part) == "held")
    brief = program.subject.strip()
    return without_carried(brief, carried) if names_carried(brief, carried) else brief


def prompt(program: Program, piece: Piece, key: str | None = None, views: tuple[str, ...] = ("front", "back")) -> tuple[str, str]:
    words = piece.sculpt or piece.picture
    called = LOOKS[program.look or "painted"]
    looks, style = words.looks.strip().rstrip("."), (program.manner(piece) or called["style"]).strip().rstrip(".")
    if program.dress and piece.kind == "skin":
        # Said about a sword, words for cloth and leather hang rags on the blade.
        looks = f"{looks}. {program.dress.strip().rstrip('.')}"
    # A drawing and the one it starts from need the same backdrop. A picture that fills its frame has none, and neither has its base.
    key = key if key in BACKDROPS else backdrop_for(f"{program.subject} {looks} {piece.base.looks if piece.base else ''}")
    ground = f"flat pure chroma-key {key} ({BACKDROPS[key][0]}) background, no cast shadow, no text."
    kind = role(piece)
    if kind == "body":
        who = unarmed(program).rstrip(".")
        who, pose = who[0].lower() + who[1:], BODIES[program.stands][1]
        if len(views) == 1:
            return (f"One single {who} alone, {SHEETS[views]}. {style}. {looks}. {pose} visible, centered with a generous margin on every side. "
                    f"Soft even light, {ground}", key)
        return (
            f"Character turnaround sheet of the same {who} shown twice at identical scale: {SHEETS[views]}. {style}. {looks}. "
            f"{pose} visible in both views, generous margin. Soft even light, {ground}", key)
    if kind == "surface":
        return (
            f"{called['surface']}, seen from directly above. {looks}. {style}. It fills the whole picture edge to edge with an even "
            "spread and the same scale everywhere. Flat even light, no horizon, no perspective, no border, no text.", "none")
    if kind == "icon":
        # The word "icon" itself brings a rounded card on a white page with it.
        return (f"Full-bleed square {called['picture']} whose scene continues past all four edges of the picture. {looks}. {style}. "
                "Close view, the subject is large and centered, dramatic light, no text.", "none")
    if kind == "scene":
        shape = "wide landscape" if piece.picture.view == "wide" else "tall upright"
        return (f"Full-page {called['picture']} in a {shape} format whose scene continues past all four edges of the picture. {looks}. {style}. "
                "Deep space with a clear foreground, middle and far distance, dramatic light, no frame, no text.", "none")
    if kind == "effect":
        # Fire and light come with the ground they stand on. Said at the end, "no ground" did not keep it away. That the thing floats, said first, does.
        return (f"One single {called['effect']} floating alone in empty darkness: {looks}. All of it is visible in the middle of the picture, and the same "
                f"pure black emptiness goes on below it, above it and past all four edges of the picture. {style}. "
                "It is lit only by itself. No ground, no wall, no people, no weapons, no frame, no text.", "none")
    if piece.shape == "recurve":
        # Every drawing of a bow has a string, whatever the words say. Ask for a plain one and take it off afterwards.
        return (
            f"{looks}. One single bow alone, seen exactly from the side, standing perfectly upright, its curved limbs on the left and one thin "
            f"straight string on the right, centered with a margin on every side. {style}. Soft even light, no arrow, no hand, {ground}", key)
    if views == ("back",):
        return (
            f"{behind(piece).strip().rstrip('.')}. One single object alone, seen from straight behind, standing perfectly vertical, centered with a margin "
            f"on every side. {style}. Soft even light, no hand, {ground}", key)
    if kind in ("held", "object"):
        # Something flat cannot stand upright. Asked for both, the model plants a pole in the middle of it. A word for the ground gets it painted.
        lies = kind == "object" and piece.picture.view == "above"
        angle = "lying flat, seen from in front and a little above, so it is wider than it is high" if lies else "straight front view, standing perfectly vertical"
        return (
            f"{looks}. One single object alone, {angle}, centered with a margin on every side. "
            f"{style}. Soft even light, no hand, {ground}", key)
    angle = "straight front view, symmetrical perspective" if "front" in views else "seen from high above so that its upper surfaces show"
    return (
        f"{looks}. One single isolated {called['set']}, {angle}, complete, centered with a margin on every side. "
        f"{style}. Soft even light, no people, no ground, {ground}", key)


def figures(rgba: Image.Image, count: int) -> list[Image.Image]:
    """The largest separate shapes from left to right, each with its own loose pieces, trimmed to its outline."""
    pixels = np.asarray(rgba.convert("RGBA"))
    labels = _components(pixels[:, :, 3] >= 128)
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    if len(ids) < count:
        raise ValueError(f"expected {count} separate figures, found {len(ids)}. Try another seed")
    main = ids[np.argsort(-sizes)][:count]
    if sizes.max() > 4 * sizes[ids == main[-1]][0]:
        raise ValueError(f"fewer than {count} separate figures were drawn. Try another seed")

    def box(mark):
        rows, cols = np.nonzero(labels == mark)
        return cols.min(), rows.min(), cols.max() + 1, rows.max() + 1

    boxes = {i: box(i) for i in main}
    owner = {i: i for i in main}
    for i, size in zip(ids, sizes):
        if i in owner or size < 40:
            continue
        left, _, right, _ = box(i)
        middle = (left + right) / 2
        gap = {m: max(boxes[m][0] - middle, middle - boxes[m][2], 0) for m in main}
        near = min(gap, key=gap.get)
        if gap[near] < 0.02 * pixels.shape[1]:
            owner[i] = near
    result = []
    for i in sorted(main, key=lambda m: boxes[m][0]):
        keep = np.isin(labels, [k for k, v in owner.items() if v == i])
        soft = keep.copy()
        for _ in range(2):
            grown = soft.copy()
            grown[1:] |= soft[:-1]
            grown[:-1] |= soft[1:]
            grown[:, 1:] |= soft[:, :-1]
            grown[:, :-1] |= soft[:, 1:]
            soft = grown
        out = pixels.copy()
        out[~soft, 3] = 0
        out[out[:, :, 3] == 0, :3] = 255
        rows, cols = np.nonzero(keep)
        result.append(Image.fromarray(out[rows.min():rows.max() + 1, cols.min():cols.max() + 1]))
    return result


def _tinted(pixels, key, light, strength, off=0.45):
    """Solid pixels of the backdrop's hue that are at least this light and this strong."""
    rgb = pixels[:, :, :3].astype(int)
    spread = np.ptp(rgb, axis=2)
    screen = np.array([int(BACKDROPS[key][0][i:i + 2], 16) for i in (1, 3, 5)])
    tint = (rgb - rgb.min(axis=2, keepdims=True)) / np.maximum(spread, 1)[:, :, None]
    return (pixels[:, :, 3] >= 128) & (rgb.max(axis=2) >= light) & (spread >= strength) & (np.abs(tint - screen / 255).max(axis=2) < off)


def clear_floor(view: Image.Image, key: str, band: float = 0.14) -> Image.Image:
    """Take away the ground a model likes to paint under a figure. It would become a slab that walks along with the feet.

    Such ground is the backdrop in shadow, or splashes beside the soles that touch nothing."""
    from scipy.ndimage import binary_dilation, label

    pixels = np.asarray(view.convert("RGBA")).copy()
    solid = pixels[:, :, 3] >= 128
    low = np.zeros_like(solid)
    low[round((1 - band) * len(low)):] = True
    # A green screen turns into grass, so this hue may stray further from the backdrop's.
    marks, count = label(_tinted(pixels, key, 24, 12, 0.7) & low)
    outside = binary_dilation(np.pad(~solid, 1, constant_values=True), iterations=2)[1:-1, 1:-1]
    loose = np.bincount(marks[outside], minlength=count + 1) > 0
    loose[0] = False
    solid &= ~loose[marks]
    marks, count = label(solid)
    if not count:
        raise ValueError("the drawing is empty")
    size = np.bincount(marks.ravel(), minlength=count + 1)
    size[0] = 0
    keep = np.ones(count + 1, bool)
    keep[np.unique(marks[low])] = False
    keep[size.argmax()] = True
    away = ~binary_dilation(solid & keep[marks], iterations=1)
    pixels[away, 3] = 0
    pixels[away, :3] = 255
    return _trim(Image.fromarray(pixels))


def close_gaps(view: Image.Image, key: str, limit: float = 0.002) -> Image.Image:
    """Paint over specks of backdrop seen through a fist or a buckle, and cut away a glow painted onto the backdrop.

    A geometry model reads such a speck as an object. One gap inside a closed fist came back as a dagger.
    Larger openings, such as the space between arm and body, are real and stay open.
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt, label

    pixels = np.asarray(view).copy()
    solid = pixels[:, :, 3] >= 128
    height, width = solid.shape
    # Light bleeding through a gap is washed out, so compare its hue with the backdrop and ignore its strength.
    # Dark cloth of a similar hue has little colour strength of its own and stays.
    tinted = _tinted(pixels, key, 110, 40)
    marks, count = label(tinted)
    sizes = np.bincount(marks.ravel(), minlength=count + 1)
    small = (sizes >= 6) & (sizes < limit * height * width)
    small[0] = False
    # Around a flame or a gem the backdrop is drawn lighter or darker, too far from its own colour for the key.
    outside = binary_dilation(np.pad(~solid, 1, constant_values=True), iterations=2)[1:-1, 1:-1]
    halo = np.bincount(marks[outside], minlength=count + 1) > 0
    halo &= ~small
    halo[0] = False
    glow = halo[marks]
    if glow.any() and glow.sum() < 0.35 * solid.sum():
        solid = solid & ~glow
        away = ~binary_dilation(solid, iterations=2)
        pixels[glow | away, 3] = 0
        pixels[glow | away, :3] = 255
    fill = binary_dilation(small[marks], iterations=2) & solid
    if fill.any() and not fill.all():
        nearest = distance_transform_edt(fill | ~solid, return_distances=False, return_indices=True)
        pixels[fill, :3] = pixels[:, :, :3][nearest[0][fill], nearest[1][fill]]
    return Image.fromarray(pixels)


def without_glow(cutout: Image.Image, drawing: Image.Image, step: float = 3.0) -> Image.Image:
    """Take away light and shade painted onto the backdrop, whatever its color. Fire turns a green screen into olive, far from every key.

    Such light fades into the backdrop without an edge, and a painted object has one. So the backdrop goes on for as long
    as the color changes by less than `step` from one pixel to the next. An even patch of dark cloth can touch the cut as well,
    where the key took a pixel of it, but most of that patch was kept."""
    from scipy.ndimage import binary_dilation, gaussian_filter, label

    pixels = np.asarray(cutout.convert("RGBA")).copy()
    calm = gaussian_filter(np.asarray(drawing.convert("RGB"), np.float32), (1.2, 1.2, 0))
    change = np.maximum(*(np.abs(np.diff(calm, axis=axis, prepend=calm.take([0], axis))).max(axis=2) for axis in (0, 1)))
    marks, count = label(change < step)
    away = pixels[:, :, 3] < 128
    backdrop = np.bincount(marks[away], minlength=count + 1) > np.bincount(marks[~away], minlength=count + 1)
    backdrop[0] = False
    glow = backdrop[marks] & ~away
    # Its last pixels lie on the edge of the object, where the color already changes.
    glow = binary_dilation(glow, iterations=3, mask=glow | (change >= step))
    pixels[glow, 3] = 0
    pixels[glow, :3] = 255
    return Image.fromarray(pixels)


def without_shadow(cutout: Image.Image, drawing: Image.Image) -> Image.Image:
    """Take away what the cutter leaves of a cast shadow. Right under a spear it is almost black, so no key finds it, and it became
    a hook in the air beside the shaft.

    A shadow is the backdrop times something less than one, whatever that comes to. How closely it follows this is measured on the
    backdrop of the same drawing. Black steel follows it too, but such a patch borders the object more than the backdrop."""
    from scipy.ndimage import binary_dilation, gaussian_filter, label

    pixels = np.asarray(cutout.convert("RGBA")).copy()
    away = pixels[:, :, 3] < 128
    if not away.any():
        return cutout
    calm = gaussian_filter(np.asarray(drawing.convert("RGB"), np.float32), (1.2, 1.2, 0))
    screen = np.median(calm[away], axis=0)
    light = calm @ screen / (screen @ screen)
    off = np.linalg.norm(calm - light[:, :, None] * screen, axis=2)
    shade = (light <= 1) & (off <= np.quantile(off[away], 0.995)) & ~away
    marks, count = label(shade, np.ones((3, 3)))
    # Every pixel side where a patch ends: which patch, and where the pixel beyond it is.
    where = np.arange(marks.size).reshape(marks.shape)
    sides = [(marks[here][rim], where[there][rim]) for one, two in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1]))
             for here, there in ((one, two), (two, one)) for rim in [shade[here] & ~shade[there]]]
    patch, beyond = (np.concatenate(ends) for ends in zip(*sides))
    shadow = np.bincount(patch, np.where(away.ravel()[beyond], 1, -1), minlength=count + 1) > 0
    # A black band around a haft faces the backdrop on both sides as well, but it holds two larger pieces together.
    rest, _ = label(~away & ~shadow[marks], np.ones((3, 3)))
    larger = np.bincount(rest.ravel())[rest.ravel()[beyond]] > np.bincount(marks.ravel())[patch]
    ends = np.unique(np.column_stack([patch, rest.ravel()[beyond]])[larger & (rest.ravel()[beyond] > 0)], axis=0)
    shadow &= np.bincount(ends[:, 0], minlength=count + 1) < 2
    gone = shadow[marks]
    # The soft rim of the shadow goes with it, the object's own edge stays.
    gone |= binary_dilation(gone, iterations=2) & away
    pixels[gone] = (255, 255, 255, 0)
    return Image.fromarray(pixels)


def without_spill(view: Image.Image, key: str) -> Image.Image:
    """Take the light of the backdrop off the subject. A tree on a magenta screen comes back with magenta leaves deep in its crown.

    Only the backdrop's own channels go down, to the level of the others, so every other color stays as it was painted.
    Where the backdrop itself shows, as between the spokes of a wheel, the picture opens."""
    from scipy.ndimage import binary_dilation, label

    pixels = np.asarray(view.convert("RGBA")).copy()
    rgb = pixels[:, :, :3].astype(np.int16)
    lit = np.array([BACKDROPS[key][0][i:i + 2] == "ff" for i in (1, 3, 5)])
    over = np.maximum(rgb[:, :, lit].min(axis=2) - rgb[:, :, ~lit].max(axis=2), 0)
    pixels[:, :, :3] = np.where(lit, rgb - over[:, :, None], rgb)
    marks, count = label((over >= 90) & (pixels[:, :, 3] >= 128))
    screen = np.bincount(marks.ravel(), minlength=count + 1) >= 0.0002 * over.size
    screen[0] = False
    if screen.any():
        pixels[binary_dilation(screen[marks], iterations=1)] = (255, 255, 255, 0)
    return Image.fromarray(pixels)


def without_dust(view: Image.Image) -> Image.Image:
    """Take away loose specks that are further from the thing than they are long. A glow leaves such dust on the backdrop.

    The paint is fitted to the model by the outline of the drawing, so dust beside a lamp squeezes all of its paint."""
    from scipy.ndimage import distance_transform_edt, find_objects, label

    pixels = np.asarray(view.convert("RGBA")).copy()
    marks, count = label(pixels[:, :, 3] >= 128, np.ones((3, 3)))
    if count < 2:
        return view
    sizes, boxes = np.bincount(marks.ravel(), minlength=count + 1), find_objects(marks)
    order = 1 + np.argsort(-sizes[1:])
    away = distance_transform_edt(marks != order[0])
    kept = [order[0]]
    for mark in order[1:]:
        box = boxes[mark - 1]
        if away[box][marks[box] == mark].min() < np.hypot(*(s.stop - s.start for s in box)):
            kept.append(mark)
    # Soft edges belong to what they surround.
    gone = ~np.isin(marks, kept) & (distance_transform_edt(~np.isin(marks, kept)) > 3)
    pixels[gone] = (255, 255, 255, 0)
    return _trim(Image.fromarray(pixels))


def without_lines(view: Image.Image, thin: float = 0.012) -> Image.Image:
    """The solid part of a drawing without anything thinner than `thin` of its height.

    A bow gets its string and arrow from the kit, which moves them. Drawn ones would become rods that never move.
    """
    from scipy.ndimage import binary_propagation, distance_transform_edt, label

    pixels = np.asarray(view).copy()
    solid = np.pad(pixels[:, :, 3] >= 128, 1)
    radius = max(thin * view.height / 2, 1.5)
    core = distance_transform_edt(solid) > radius
    # An arrow leaves its head and feathers behind, so keep the largest shape only.
    marks, count = label(core)
    if not count:
        raise ValueError("nothing in the drawing is thicker than a string. Try another seed")
    core = marks == np.bincount(marks.ravel())[1:].argmax() + 1
    # Grow back by a little more than was taken, which returns pointed tips but only stubs of a string.
    near = distance_transform_edt(~core) <= 1.7 * radius
    keep = binary_propagation(core, mask=near & solid)[1:-1, 1:-1]
    pixels[~keep, 3] = 0
    pixels[~keep, :3] = 255
    return _trim(Image.fromarray(pixels))


BLADES, HAFTED = {"sword", "flamberge", "dagger"}, {"axe", "mace", "maul", "club"}


def _widths(view: Image.Image) -> np.ndarray:
    return (np.asarray(view)[:, :, 3] >= 128).sum(axis=1).astype(float)


def _crossguard(wide: np.ndarray) -> float | None:
    """How far down the picture a blade's crossguard is, from 0 to 1, if it has one."""
    peak = int(wide.argmax())
    narrow = (wide > 0.7 * wide[peak]).sum() < 0.12 * len(wide)
    return (peak + 0.5) / len(wide) if narrow and wide[peak] > 1.6 * np.median(wide) else None


def upright(view: Image.Image, shape: str) -> Image.Image:
    """Turn a weapon that was drawn with its handle up. Words like "pointing up" are often ignored for swords."""
    if shape not in BLADES | HAFTED:
        return view
    wide = _widths(view)
    head = float(((np.arange(len(wide)) + 0.5) * wide).sum() / wide.sum() / len(wide))
    if shape in BLADES and (guard := _crossguard(wide)) is not None:
        # A crossguard says more than the mass of the blade. It sits next to the handle.
        head = 1 - guard
    return view if head <= 0.5 else view.transpose(Image.Transpose.ROTATE_180)


def fault(view: Image.Image, shape: str) -> str | None:
    """What makes a drawing useless for the slot it was drawn for, or nothing."""
    if shape in BLADES and (guard := _crossguard(_widths(view))) is not None and guard < 0.66:
        return "the crossguard is in the middle, so the blade has two ends"
    if shape == "recurve" and view.width < 0.12 * view.height:
        # Drawn from its edge it is a stick, and the model of a stick was a board as wide as the archer.
        return "the bow shows no curve"
    return None


def square(view: Image.Image, margin: float = 0.08) -> Image.Image:
    side = round(max(view.size) * (1 + 2 * margin))
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    canvas.paste(view, ((side - view.width) // 2, (side - view.height) // 2))
    return canvas


def _trim(view: Image.Image) -> Image.Image:
    return view.crop(view.getchannel("A").point(lambda a: 255 * (a >= 128)).getbbox())


def cut(source: Path, out: Path, key: str, views: tuple[str, ...], shape: str = "", own: bool = False, picture: Picture | None = None, stands: bool = False, as_drawn: bool = False) -> dict:
    """One trimmed cutout per view, and the square geometry input made from the first. `shape` is the kit's name for held equipment.
    `own` says that the subject itself has the backdrop's color. A `picture` is shown as it is cut, so it leaves its glow and its shadow behind and leans as asked.
    A body `stands` on the ground, which is drawn under its feet. A weapon is turned right way up unless its program says that it is `as_drawn`."""
    metrics = make_chroma_alpha(source, out / "cutout.png", key=key)
    with Image.open(out / "cutout.png") as image:
        # Bodies lose their shadow with the ground under their feet, and scenery has black twigs and arrows that a shadow looks like.
        if picture or shape:
            with Image.open(source) as drawing:
                image = (without_glow if picture else without_shadow)(image, drawing)
        parts = [_trim(close_gaps(p, key)) for p in figures(image, len(views))]
    if len(views) > 1 or picture or stands:
        parts = [clear_floor(p, key) for p in parts]
    if not own:
        parts = [without_spill(p, key) for p in parts]
    parts = [without_dust(p) for p in parts]
    if shape == "recurve":
        parts = [without_lines(p) for p in parts]
    if not as_drawn:
        parts = [upright(p, shape) for p in parts]
    if picture and picture.turn:
        parts = [_trim(p.rotate(-picture.turn, Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255, 0))) for p in parts]
    for name, part in zip(views, parts):
        part.save(out / f"{name}.png")
    square(parts[0]).save(out / "geometry.png")
    if reason := fault(parts[0], shape):
        metrics = {**metrics, "fault": reason}
    return {**metrics, "views": {name: list(part.size) for name, part in zip(views, parts)}}


def by_its_light(picture: Image.Image, turn: float | None = None) -> tuple[Image.Image, str | None]:
    """An effect drawn on black, with its brightness as its opacity. A screen of any color would shine through fire and leave a rim around a glow.

    It has wide dark margins, so it leans as asked inside its picture."""
    rgb = np.asarray(picture.convert("RGB"), np.float64) / 255
    bright = rgb.max(axis=2)
    rim = np.concatenate([bright[0], bright[-1], bright[:, 0], bright[:, -1]])
    # The model's black is not quite black.
    dark = float(np.median(rim))
    alpha = np.clip((bright - dark) / max(1e-6, 1 - dark), 0, 1)
    # Undo the black that was mixed in, so laying the effect over anything gives the drawn brightness again.
    color = np.where(alpha[:, :, None] > 0, np.clip(rgb / np.maximum(bright, 1e-6)[:, :, None], 0, 1), 0)
    ends = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    reason = "the effect is cut off at the edge of the picture" if (ends > 0.25).mean() > 0.02 else None
    effect = Image.fromarray(np.rint(255 * np.dstack([color, alpha])).astype(np.uint8))
    return effect.rotate(-turn, Image.Resampling.BICUBIC) if turn else effect, reason


def _receipt(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _made(out: Path, name: str, workflow: str) -> Path | None:
    """Where a program of the same work folder already has this very drawing. `out` is the folder of the part that needs it."""
    for receipt in sorted(out.parent.parent.glob(f"*/{name}/drawing.json")):
        before = _receipt(receipt)
        if before.get("workflow_sha256") == workflow and "refuted" not in before and (receipt.parent / "front.png").is_file():
            return receipt.parent
    return None


def _from(program: Program, piece: Piece, key: str, out: Path, settings, *, comfy_url: str | None, dry_run: bool) -> Path | None:
    """The drawing this one starts from. Programs of one set share it, so it is only made once."""
    field = "sculpt" if piece.sculpt else "picture"
    words = getattr(piece, field).model_copy(update={"looks": piece.base.looks, "seed": piece.base.seed})
    plain = piece.model_copy(update={field: words, "base": None, "facts": []})
    folder = out / "base"
    # Its words say what it shows. The name of one figure of the set would make a different base for each,
    # unless the base is the body of one figure. Then it has to be asked for as it was the first time.
    group = program.model_copy(update={"called": None, **({"brief": piece.base.figure, "dress": piece.base.dress} if piece.base.figure else {"brief": "figure"})})
    wanted = draw(group, plain, folder, settings, comfy_url=comfy_url, dry_run=True, key=key)
    if not dry_run and not wanted.get("reused"):
        same = next(filter(None, (_made(out, name, wanted["workflow_sha256"]) for name in (piece.id, f"{piece.id}/base"))), None)
        if same:
            shutil.copytree(same, folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("base", "tries", "jobs", "worker", "*.glb", "geometry.json"))
        wanted = draw(group, plain, folder, settings, comfy_url=comfy_url, dry_run=dry_run, key=key)
    return next((p for p in (folder / "raw").glob("*") if p.is_file() and sha256_file(p) == wanted.get("raw_sha256")), None)


def draw(program: Program, piece: Piece, out: Path, settings, *, comfy_url: str | None, dry_run: bool, key: str | None = None) -> dict:
    kind = role(piece)
    width, height = {
        "body": ("sheet_width", "sheet_height"), "held": ("object_width", "object_height"), "scene": ("scene_width", "scene_height"),
    }.get(kind, ("set_piece_side",) * 2)
    if kind == "scene" and piece.picture.view == "wide":
        width, height = height, width
    words, key = prompt(program, piece, key, drawn(program, piece))
    seed = (piece.sculpt or piece.picture).seed
    base = _from(program, piece, key, out, settings, comfy_url=comfy_url, dry_run=dry_run) if piece.base else None
    start = {"start": f"text2model_forge/{sha256_file(base)[:32]}.png", "keep": piece.base.keep} if base else {}

    def workflow(seed):
        return z_image_turbo_workflow(
            prompt=words, negative_prompt="", seed=seed, prefix=f"Text2ModelForge/{program.asset}_{piece.id}",
            width=settings.get(f"sculpt.{width}"), height=settings.get(f"sculpt.{height}"),
            tiled_vae=settings.get("quality.standard")["vae_tiling"], **start,
        )

    graph = workflow(seed)
    record = {"model": catalog_model("concept-z-image-turbo").model_id, "prompt": words, "seed": seed, "backdrop": key,
              "workflow_sha256": sha256_json({k: v for k, v in graph.items() if v["class_type"] != "SaveImage"})}
    receipt = out / "drawing.json"
    if not dry_run and _receipt(receipt).get("workflow_sha256") != record["workflow_sha256"] and (same := _made(out, piece.id, record["workflow_sha256"])):
        # Its model and its paint come along: a fir is drawn and shaped once for all the sets it stands in.
        shutil.copytree(same, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("base", "tries", "jobs", "worker"))
    before = _receipt(receipt)
    turn = piece.picture.turn if piece.picture else None
    way = piece.sculpt.way if piece.sculpt else None

    def finish(raw: Path) -> dict:
        record.pop("fault", None)
        if kind == "effect":
            with Image.open(raw) as image:
                effect, reason = by_its_light(image, turn)
            effect.save(out / "front.png")
            record.update(cutting=CUTTING, **({"turn": turn} if turn else {}), **({"fault": reason} if reason else {}))
        elif key == "none":
            with Image.open(raw) as image:
                image.convert("RGB").save(out / "front.png")
        else:
            own = names_backdrop(key, f"{program.subject} {(piece.sculpt or piece.picture).looks} {program.dress or ''}")
            record.update(cut(raw, out, key, drawn(program, piece), piece.shape if kind in ("held", "object") else "", own, piece.picture, kind == "body", way == "drawn"))
            record.update(cutting=CUTTING, **({"turn": turn} if turn else {}), **({"way": way} if way else {}), geometry_input_sha256=sha256_file(out / "geometry.png"))
        receipt.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    whole = (out / "front.png").is_file()
    kept = [p for p in (out / "raw").glob("*") if p.is_file() and sha256_file(p) == before.get("raw_sha256")]
    if before.get("workflow_sha256") == record["workflow_sha256"] and (whole or kept and not dry_run):
        if dry_run or "refuted" not in before:
            as_cut = whole and before.get("cutting") in (CUTTING, *STILL_GOOD) and (before.get("turn"), before.get("way")) == (turn or None, way)
            # A painting that fills its picture has nothing to cut. An effect has: it is taken by its light and leans as asked.
            if dry_run or (whole and key == "none" and kind != "effect") or as_cut or not kept:
                return {**before, "reused": True}
            record.update({k: before[k] for k in ("seconds", "raw_sha256", "drawn_seed", "refused", "review") if k in before})
            if "fault" not in finish(kept[0]):
                return {**record, "reused": True, "cut_again": True}
        else:
            # The reviewer said no. Go on with the next seed, as for a fault that was measured.
            record.update({k: before[k] for k in ("drawn_seed", "refused") if k in before})
            record["fault"] = before["refuted"]
    if dry_run:
        return {**record, "status": "dry_run"}
    out.mkdir(parents=True, exist_ok=True)
    url = _loopback(comfy_url or settings.get("studio.comfy_url"))
    client = StudioComfyClient(url, timeout=15, opener=build_opener(ProxyHandler({}), _NoRedirect()))
    if base:
        folder, _, name = start["start"].partition("/")
        client.upload_image(name, base.read_bytes(), folder)
    refused = list(record.get("refused", []))
    if "fault" in record:
        refused.append({"seed": record.get("drawn_seed", seed), "reason": record["fault"]})
    # A drawing that cannot be used is drawn again from the next seed, a few times at most.
    record.pop("review", None)
    for attempt in range(len(refused), settings.get("sculpt.redraws") + 1):
        record["drawn_seed"] = seed + 101 * attempt
        started = monotonic()
        paths = client.generate(workflow=workflow(record["drawn_seed"]), destination=out / "raw", timeout_seconds=settings.get("sculpt.image_timeout_seconds"))
        if len(paths) != 1:
            raise ValueError("expected one drawing")
        record["seconds"] = round(monotonic() - started, 1)
        record["raw_sha256"] = sha256_file(paths[0])
        if refused:
            record["refused"] = refused
        if "fault" not in finish(paths[0]):
            break
        refused.append({"seed": record["drawn_seed"], "reason": record["fault"]})
    return record


def _review(program: Program, chosen: list[Piece], out: Path, settings, *, comfy_url: str | None) -> dict[str, dict]:
    """Ask the local reviewer about every drawing and draw those it refuses again, a few times at most."""
    url, answers = _loopback(comfy_url or settings.get("studio.comfy_url")), {}
    for last in (*[False] * settings.get("sculpt.redraws"), True):
        waiting = []
        for piece in chosen:
            receipt = _receipt(out / piece.id / "drawing.json")
            wanted = reviewing.facts(program, piece, role(piece))
            seen = receipt.get("review", {})
            if wanted and not (seen.get("raw_sha256") == receipt["raw_sha256"] and list(seen["facts"]) == wanted):
                waiting.append((piece, wanted))
            elif wanted:
                answers[piece.id] = seen
        if waiting:
            _unload(url)
            judge = reviewing.reviewer(settings)
        failed = []
        for piece, wanted in waiting:
            path = out / piece.id / "drawing.json"
            receipt = _receipt(path)
            raw = next(p for p in (out / piece.id / "raw").glob("*") if p.is_file() and sha256_file(p) == receipt["raw_sha256"])
            found = reviewing.ask(judge, wanted, raw)
            receipt["review"] = answers[piece.id] = {"model": judge.model, "raw_sha256": receipt["raw_sha256"], "facts": found}
            no = [fact for fact, answer in found.items() if answer["answer"] == "fail"]
            if no and not last and len(receipt.get("refused", [])) < settings.get("sculpt.redraws"):
                receipt["refuted"] = "not so: " + "; ".join(no)
                failed.append(piece)
            path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        if waiting:
            reviewing.release(judge, settings)
        if not failed:
            break
        for piece in failed:
            draw(program, piece, out / piece.id, settings, comfy_url=comfy_url, dry_run=False)
    return answers


def model(program: Program, pieces: list[Piece], out: Path, settings, *, comfy_url: str | None, dry_run: bool) -> dict[str, dict]:
    """A model of every part, from its front drawing. One that shows something else is made again from the next seed, a few times
    at most, as a drawing is. One that shows the right thing from its edge is turned, see `_upright`. A model that was kept is
    judged as well when nobody has yet."""
    reports, broken = _models([(program, piece, out / piece.id) for piece in pieces], out, settings, comfy_url=comfy_url, dry_run=dry_run)
    if broken:
        raise ValueError("; ".join(f"{folder.name}: {reason}" for folder, reason in broken.items()))
    return {folder.name: report for folder, report in reports.items()}


def _models(tasks: list[Task], root: Path, settings, *, comfy_url: str | None, dry_run: bool) -> tuple[dict[Path, dict], dict[Path, str]]:
    """What `model` says, for parts of any number of programs. Returns the reports and what went wrong, by the folder of the part."""
    reports, broken, waiting = {}, {}, tasks
    while waiting:
        made, failed = _model(waiting, root, settings, comfy_url=comfy_url, dry_run=dry_run)
        reports, broken = reports | made, broken | failed
        waiting = [] if dry_run else [
            (program, piece, folder) for program, piece, folder in waiting
            if folder in made and "outline_fit" not in made[folder] and _misses(program, piece, folder, settings.get("sculpt.redraws"))
        ]
    return reports, broken


def _misses(program: Program, piece: Piece, out: Path, most: int) -> bool:
    """Note how well a new model fits its drawing, and whether it should be made again."""
    from .embody import _load

    # The camera of these may have stood anywhere, see `_aim`.
    if placed(program, piece):
        return False
    receipt = out / "geometry.json"
    report = _receipt(receipt)
    with Image.open(out / "front.png") as image:
        report["outline_fit"] = round(outline_fit(*_load(out / "mesh.glb"), image), 4)
        if report["outline_fit"] < FITS and role(piece) == "held":
            report.update(_upright(out / "mesh.glb", image))
    again = report["outline_fit"] < FITS and len(report.get("misfits", ())) < most
    if again:
        report["misfits"] = [*report.get("misfits", ()), {key: report[key] for key in ("recipe", "outline_fit")} | {"seed": report["parameters"]["seed"]}]
    receipt.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return again


def _upright(path: Path, image: Image.Image) -> dict:
    """Turn something held so that its broad side is its front, when it is what the drawing shows and only stands another way.

    A bow with a shallow curve reads as a deep one that is seen from beside. So the model is a good bow, but edge on, and every
    seed makes the same one. The drawing stays where it was made from, see `viewpoint`."""
    import trimesh

    from .embody import _load

    vertices, faces = _load(path)
    (turn, tilt), fit = viewpoint(vertices, faces, image, wide=True)
    if fit < FITS:
        return {}
    wide, _, deep = np.ptp(vertices, axis=0)
    quarter = 0 if wide >= deep else 90 if turn > 0 else -90
    if quarter:
        mesh = trimesh.load(path, force="mesh", process=False)
        mesh.vertices = turned(np.asarray(mesh.vertices, float), quarter)
        mesh.export(path)
    return {"outline_fit": fit, "drawn_from": [turn - quarter, tilt], "turned": quarter, "mesh_sha256": sha256_file(path)}


def _model(tasks: list[Task], root: Path, settings, *, comfy_url: str | None, dry_run: bool) -> tuple[dict[Path, dict], dict[Path, str]]:
    """Reconstruct the front drawing of every part with the configured worker, which loads its model once for all of them.
    `root` holds the folders of all parts and keeps the jobs."""
    reports, jobs = {}, []
    for program, piece, folder in tasks:
        kept = _modelled(piece, folder, settings, dry_run=dry_run)
        if "job" in kept:
            jobs.append((program, piece, folder, kept["job"]))
        else:
            reports[folder] = kept
    if not jobs:
        return reports, {}
    worker = settings.get("sculpt.geometry")
    manifest, registry = load_manifests()[worker], load_registry()
    candidate = next((c for c in registry.candidates if c.candidate_id == manifest.capability.candidate_id), None)
    if manifest.lifecycle not in {"available", "research_ready"} or manifest.license_gate == ReleaseEligibility.blocked or candidate is None:
        raise ValueError(f"{worker} is not ready or its licence is blocked")
    binding = worker_binding(load_local_config(), worker)
    if binding is None:
        raise ValueError(f"configure {worker} in config.local.toml, see docs/asset-language.md")
    concept = catalog_model("concept-z-image-turbo")
    revisions = sorted({program.revision for program, *_ in jobs})
    run = revisions[0] if len(revisions) == 1 else sha256_json(revisions)
    asked = []
    for program, piece, folder, job in jobs:
        image, digest = folder / "geometry.png", job["digest"]
        source = f"drawing.{digest[:24]}"
        lineage = ArtifactLineage(artifact_id=source, artifact_sha256=digest, stage=AssetStage.concept.value,
                                  source_license_ids=[concept.license_name], source_license_status="review_required")
        record = ArtifactRecord(artifact_id=source, sha256=digest, size_bytes=image.stat().st_size, media_type="image/png",
                                stage=AssetStage.concept, blob_path=image.name, created_at=datetime.now(timezone.utc), lineage=lineage)
        asked.append((lineage, ExternalWorkerRequest(
            job_id=f"sculpt.{program.asset}.{piece.id}.{job['recipe'][:12]}", run_id=f"program.{run[:24]}", stage=AssetStage.geometry,
            operation_id="geometry.generate_from_rgba", inputs=[record], input_paths={source: str(image)},
            output_directory=str(folder / "worker"), parameters=job["parameters"], device_policy=settings.get("studio.device_policy"),
            gpu_safety_margin_gb=settings.get("studio.gpu_safety_margin_gb"),
        )))
    adapter = SubprocessWorkerAdapter(WorkerManager(root, allowed_roots=[root]), manifest, binding.command_prefix, environment=binding.environment)
    _make_room(_loopback(comfy_url or settings.get("studio.comfy_url")), manifest, settings)
    answers = adapter.execute_all([request for _, request in asked], timeout_seconds=settings.get("sculpt.geometry_timeout_seconds"))
    broken = {}
    for (_, piece, folder, job), (lineage, _), answer in zip(jobs, asked, answers):
        if isinstance(answer, Exception):
            broken[folder] = str(answer)
            continue
        reports[folder] = _keep(piece, folder, job, answer, lineage, concept, candidate, registry)
    return reports, broken


def _asked(worker: str, kind: str, settings) -> dict:
    """What a geometry worker is asked for. One that paints its own surface has a table of its own in the settings, under its name."""
    own = settings.get("sculpt.surface").get(worker.replace(".", "_"))
    if own:
        return {"decimation_target": own[f"{kind}_faces"], "texture_size": own["texture"], "pipeline_type": own["detail"]}
    return {
        "num_inference_steps": settings.get("sculpt.steps"), "guidance_scale": settings.get("sculpt.guidance"),
        "dense_octree_depth": settings.get("sculpt.dense_octree_depth"), "hierarchical_octree_depth": settings.get("sculpt.octree_depth"),
        "decimation_target": settings.get(f"sculpt.{kind}_faces"),
    }


def _modelled(piece: Piece, out: Path, settings, *, dry_run: bool) -> dict:
    """The report of a model that is still right, or the job that makes it."""
    worker = settings.get("sculpt.geometry")
    parameters = {"seed": piece.sculpt.seed, **_asked(worker, role(piece), settings)}
    image = out / "geometry.png"
    if dry_run and not image.is_file():
        return {"worker": worker, "parameters": parameters, "status": "dry_run"}
    digest = sha256_file(image)
    receipt = out / "geometry.json"
    before = _receipt(receipt)
    recipe = sha256_json([worker, digest, parameters])
    misfits = []
    for misfit in before.get("misfits", ()):
        if misfit["recipe"] == recipe:
            misfits.append(misfit)
            parameters = {**parameters, "seed": parameters["seed"] + 101}
            recipe = sha256_json([worker, digest, parameters])
    if before.get("recipe") == recipe and (out / "mesh.glb").is_file() and sha256_file(out / "mesh.glb") == before["mesh_sha256"]:
        return {**before, "reused": True}
    if dry_run:
        return {"worker": worker, "parameters": parameters, "recipe": recipe, "status": "dry_run"}
    return {"job": {"worker": worker, "parameters": parameters, "recipe": recipe, "digest": digest, "misfits": misfits}}


def _paints(mesh: Path) -> bool:
    """Whether a model came with a painted surface."""
    from .timing import _unpack_glb

    doc, _ = _unpack_glb(mesh.read_bytes())
    return any("baseColorTexture" in material.get("pbrMetallicRoughness", {}) for material in doc.get("materials", ()))


def _keep(piece: Piece, out: Path, job: dict, response, lineage, concept, candidate, registry) -> dict:
    """Store one mesh with its licences and the recipe that made it."""
    found = [Path(o.path) for o in response.outputs if o.role == "geometry_candidate" and o.media_type == "model/gltf-binary"]
    if len(found) != 1:
        raise ValueError("expected one mesh from the geometry worker")
    if response.diagnostics.get("seed") != job["parameters"]["seed"]:
        raise ValueError("the worker did not confirm the requested seed")
    (out / "mesh.glb").write_bytes(found[0].read_bytes())
    mesh = sha256_file(out / "mesh.glb")
    status = "cleared" if candidate.release_eligibility is ReleaseEligibility.permitted else "review_required"
    made = ArtifactLineage(artifact_id=f"mesh.{mesh[:24]}", artifact_sha256=mesh, stage=AssetStage.geometry.value, parent_artifact_ids=[lineage.artifact_id],
                           producer_candidate_ids=[candidate.candidate_id], source_license_ids=[candidate.license_id], source_license_status=status)
    decision = evaluate_research(made.artifact_id, {lineage.artifact_id: lineage, made.artifact_id: made}, registry)
    if not decision.allowed:
        raise ValueError(" ".join(decision.reasons))
    report = {
        "worker": job["worker"], "recipe": job["recipe"], "parameters": job["parameters"], "mesh_sha256": mesh, "diagnostics": response.diagnostics,
        "licences": {"drawing": concept.license_name, "geometry": candidate.license_id}, "status": "needs_review",
    }
    if job["misfits"]:
        report["misfits"] = job["misfits"]
    if _paints(out / "mesh.glb"):
        report["own_surface"] = True
    (out / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _aim(out: Path, piece: Piece | None = None, stands: int | None = None) -> dict:
    """Note where the drawing of a part was made from. The words of a set piece ask for no side, so many are drawn from a corner
    or from a little above, while the model stands straight. Upright bodies and equipment are drawn straight.

    A body on four legs is drawn from somewhere beside it. It is measured here, so a body that cannot be measured is refused
    before anything is painted on it, and the way it faces is kept: its other side is the mirror image in the plane that halves it."""
    from .embody import _load

    receipt = out / "geometry.json"
    report = _receipt(receipt)
    if "drawn_from" not in report:
        model = _load(out / "mesh.glb")
        with Image.open(out / "front.png") as image:
            place, fit = viewpoint(*model, image, wide=bool(stands))
        report.update(drawn_from=list(place), outline_fit=fit)
        if stands:
            from .bodies import measure

            report["faces"] = round(measure(*model, piece.sculpt.size, stands, piece.landmarks)[2])
        receipt.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def views(program: Program, piece: Piece, step: int) -> dict[str, tuple[int, float]]:
    """The views of a part that its drawings do not show and a player sees: how far the camera went around it, and how far it rose.

    An upright body turns around on the spot. The back of one on four legs lies flat, and a drawing from the side does not show
    it, so it is seen from behind at the height of the program's camera. Not from ahead: with the head and the back in one
    picture a second face is painted on the forehead. A set piece is seen from the height of the program's camera, once for each
    way it is turned.

    Something held has a back of its own only where the words say so, see `behind`."""
    if behind(piece):
        return {"back": (180, 0.0)}
    if role(piece) == "body":
        if not placed(program, piece):
            return {"left": (90, 0.0), "right": (-90, 0.0)}
        return {"ahead": (0, 0.0), "behind": (180, program.camera.elevation if program.camera else 0.0)}
    if role(piece) != "set" or program.camera is None:
        return {}
    turns = [p.turn for p in program.places if p.part == piece.id] or [0.0]
    # A set that turns one way shows what a camera sees that went around it the other way.
    seen = {round((-turn - piece.sculpt.roll - FACING[side]) / step) * step % 360 for turn in turns for side in program.camera.sides}
    return {f"above_{turn}": (turn, program.camera.elevation) for turn in sorted(seen) if turn or program.camera.elevation}


def facing(program: Program, piece: Piece) -> str:
    """The drawing that looks a body in the face: the view from ahead where the model was made from another side, else the first."""
    return next((name for name, (turn, _) in views(program, piece, 1).items() if turn == 0), "front")


def finish(program: Program, piece: Piece, out: Path, settings, *, comfy_url: str | None, dry_run: bool) -> dict:
    """Paint what the drawings of a part leave out: the sides of a body, the upper surfaces of a set piece, the inside of a shield.

    A side drawn from words alone would never fit the model. So the picture to start from is the model itself, seen
    from there with the paint it has. The image model keeps its shape and works out what is missing."""
    wanted, body, held = views(program, piece, settings.get("sculpt.view_step")), role(piece) == "body", role(piece) == "held"
    keep, receipt = settings.get("sculpt.back_keep" if held else "sculpt.side_keep"), out / "sides.json"
    before = _receipt(receipt)

    def clear():
        for path in (receipt, *(out / f"{name}.png" for name in {*wanted, *before.get("views", {}), *(("back",) if held else ())})):
            path.unlink(missing_ok=True)

    if not keep or not wanted:
        clear()
        return {"status": "off"}
    if _receipt(out / "geometry.json").get("own_surface"):
        clear()
        return {"status": "the model has its own surface"}
    if dry_run and not (out / "mesh.glb").is_file():
        return {"status": "dry_run"}
    from .embody import depth, painted, sized

    drawing = _receipt(out / "drawing.json")
    if placed(program, piece) and body:
        # The two ends of a body on four legs, as it faces.
        faces = _receipt(out / "geometry.json").get("faces", 0)
        wanted = {name: (turn + faces, tilt) for name, (turn, tilt) in wanted.items()}
    words, key = prompt(program, piece, drawing["backdrop"], tuple(wanted))
    # The sides of a body share one picture, so they agree.
    sheets = [tuple(wanted)] if body else [(name,) for name in wanted]
    width, height = (settings.get(f"sculpt.{side}") for side in (("sheet_width", "sheet_height") if body else ("object_width", "object_height") if held else ("set_piece_side",) * 2))
    record = {"prompt": words, "seed": piece.sculpt.seed, "keep": keep, "backdrop": key, "size": [width, height],
              "drawing_sha256": drawing["raw_sha256"], "mesh_sha256": sha256_file(out / "mesh.glb")}
    if placed(program, piece):
        record["views"] = {name: list(place) for name, place in wanted.items()}
        if any(place := _receipt(out / "geometry.json").get("drawn_from", ())):
            record["drawn_from"] = place  # the paint these views start from
    if (deep := depth(sized(piece, out).sculpt)) is not None:
        record["deep"] = deep
    record["recipe"] = sha256_json([SIDES, record])
    if before.get("recipe") == record["recipe"] and all((out / f"{name}.png").is_file() for name in wanted):
        return {**before, "reused": True}
    if dry_run:
        return {**record, "status": "dry_run"}
    clear()
    model = painted(out, deep)
    if held:
        # Its front must not show through on the back: no emblem, no boss. What stays is the shape in the colour of the material.
        model = *model[:2], plain(model[2])
    client = StudioComfyClient(_loopback(comfy_url or settings.get("studio.comfy_url")), timeout=15, opener=build_opener(ProxyHandler({}), _NoRedirect()))
    own = names_backdrop(key, f"{program.subject} {piece.sculpt.looks} {program.dress or ''}")
    started, made = monotonic(), []
    for names in sheets:
        made.append(_repaint(model, {name: wanted[name] for name in names}, out, (width, height), key, own, client, settings, dict(
            prompt=words, negative_prompt="", seed=piece.sculpt.seed, prefix=f"Text2ModelForge/{program.asset}_{piece.id}_sides",
            width=width, height=height, tiled_vae=settings.get("quality.standard")["vae_tiling"], keep=keep)))
    record.update(seconds=round(monotonic() - started, 1), raw_sha256=made[0] if body else made)
    receipt.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _repaint(model, places: dict[str, tuple[int, float]], out: Path, size, key: str, own: bool, client, settings, workflow: dict) -> str:
    """One picture of the model from these places, side by side, painted again and cut into `out/<name>.png`."""
    (width, height), share = size, 0.88 / len(places)
    tall = round(0.86 * height)
    seen = [look(*model, turn, tall, tilt) for turn, tilt in places.values()]
    if (wide := max(p.width for p in seen)) > share * width:
        seen = [look(*model, turn, round(tall * share * width / wide), tilt) for turn, tilt in places.values()]
    sheet, corners = Image.new("RGB", size, BACKDROPS[key][0]), []
    for middle, picture in zip((0.27, 0.73) if len(places) == 2 else (0.5,), seen):
        corners.append((round(middle * width - picture.width / 2), (height - picture.height) // 2))
        sheet.paste(picture, corners[-1], picture)
    folder = out / "sides"
    folder.mkdir(exist_ok=True)
    sheet.save(folder / "start.png")
    name = f"{sha256_file(folder / 'start.png')[:32]}.png"
    client.upload_image(name, (folder / "start.png").read_bytes(), "text2model_forge")
    paths = client.generate(workflow=z_image_turbo_workflow(**workflow, start=f"text2model_forge/{name}"),
                            destination=folder, timeout_seconds=settings.get("sculpt.image_timeout_seconds"))
    if len(paths) != 1:
        raise ValueError("expected one drawing")
    make_chroma_alpha(paths[0], folder / "cutout.png", key=key)
    with Image.open(folder / "cutout.png") as cutout:
        for name, picture, (x, y) in zip(places, seen, corners):
            view = cutout.convert("RGBA").crop((x, y, x + picture.width, y + picture.height))
            view = view if own else without_spill(view, key)
            # Paint outside the model's own outline has nowhere to go.
            view.putalpha(ImageChops.darker(view.getchannel("A"), picture.getchannel("A")))
            view.save(out / f"{name}.png")
    return sha256_file(paths[0])


def _unload(url: str) -> None:
    StudioComfyClient(url, timeout=15, opener=build_opener(ProxyHandler({}), _NoRedirect())).free_memory()


def _make_room(url: str, manifest, settings) -> None:
    """Ask the image server to give its memory back, also when an earlier run made the drawings, and wait until it has."""
    if not manifest.capability.gpu_memory:
        return
    needed = manifest.capability.gpu_memory.peak_vram_gb
    margin = settings.get("studio.gpu_safety_margin_gb")
    try:
        admit_gpu_memory(needed, safety_margin_gb=margin)
        return
    except GpuMemoryAdmissionError:
        pass
    try:
        _unload(url)
        # A worker that can run in less is not kept waiting for memory this card does not have.
        wait_for_free_vram(manifest.capability.gpu_memory.least_bound_gb or needed, safety_margin_gb=margin,
                           timeout_seconds=settings.get("studio.gpu_unload_timeout_seconds"))
    except (StudioComfyError, GpuMemoryAdmissionError):
        pass  # the worker's own admission says what is still holding the card


def sculpt(program: Program, out: Path, *, parts: list[str] | None = None, stop_after: str = "geometry",
           comfy_url: str | None = None, dry_run: bool = False, tries: int = 0, review: bool = False) -> dict:
    """Draw and model every sculpted part into `out/<part>`, and bring what the program takes from a library. All drawings
    come before all models, so each model loads once.

    `review` asks the local vision model about every drawing and draws the refused ones again.

    `tries` only draws, once per seed counting up from the program's, into `out/<part>/tries/<seed>`. Write the seed
    you like into the program."""
    chosen = [p for p in program.parts if p.made and (not parts or p.id in parts)]
    if unknown := set(parts or ()) - {p.id for p in chosen}:
        raise ValueError(f"no sculpt, picture or scan line for {', '.join(sorted(unknown))}")
    if not chosen:
        raise ValueError('add a line such as: sculpt body 1.8 "what it looks like"')
    if tries and review:
        raise ValueError("--tries only draws, for you to choose from. Leave it out to have the drawing reviewed and modelled")
    settings = resolve_settings()
    out = out.resolve()
    report = {"schema_version": 1, "revision": program.revision, "asset": program.asset, "review_required": True, "parts": {}}
    scans, chosen = [p for p in chosen if p.scan], [p for p in chosen if not p.scan]
    if tries:
        for piece in chosen:
            field = "sculpt" if piece.sculpt else "picture"
            words = getattr(piece, field)
            report["parts"][piece.id] = {"tries": {}}
            for seed in range(words.seed, words.seed + tries):
                other = piece.model_copy(update={field: words.model_copy(update={"seed": seed})})
                try:
                    drawn = draw(program, other, out / piece.id / "tries" / str(seed), settings, comfy_url=comfy_url, dry_run=dry_run)
                except (ValueError, StudioComfyError) as reason:
                    # One seed that merges the two views is no reason to lose the others.
                    drawn = {"seed": seed, "error": str(reason)}
                report["parts"][piece.id]["tries"][str(seed)] = drawn
        return report
    if scans:
        from .library import bring

        # They come first. A name that no library knows should be told before an hour of drawing.
        for piece in scans:
            report["parts"][piece.id] = {"scan": bring(piece, out / piece.id, settings, dry_run=dry_run)}
    for piece in chosen:
        report["parts"][piece.id] = {"drawing": draw(program, piece, out / piece.id, settings, comfy_url=comfy_url, dry_run=dry_run)}
    if review and chosen and not dry_run:
        for name, answer in _review(program, chosen, out, settings, comfy_url=comfy_url).items():
            report["parts"][name] = {"drawing": _receipt(out / name / "drawing.json") | {"review": answer}}
    if stop_after == "drawing":
        return report
    solid = [piece for piece in chosen if piece.sculpt]
    for name, made in model(program, solid, out, settings, comfy_url=comfy_url, dry_run=dry_run).items():
        report["parts"][name]["geometry"] = made
    for piece in solid:
        if placed(program, piece) and not dry_run:
            report["parts"][piece.id]["geometry"] = {**report["parts"][piece.id]["geometry"], **_aim(out / piece.id, piece, program.stands if role(piece) == "body" else None)}
        report["parts"][piece.id]["sides"] = finish(program, piece, out / piece.id, settings, comfy_url=comfy_url, dry_run=dry_run)
    return report


def as_kept(program: Program, out: Path) -> dict:
    """What `sculpt` reports, read from the parts that lie in `out` already. Nothing is drawn, modelled or compared with the words.

    A drawing counts as out of date when anything it was started from is another picture now, also when the same words painted
    it anew on another computer. Whoever only wants new sheets of a figure they like must not get another figure for that."""
    from .library import brought

    settings, report, missing = resolve_settings(), {"parts": {}}, []
    for piece in program.parts:
        if not piece.made:
            continue
        folder = out / piece.id
        if piece.scan:
            report["parts"][piece.id] = {"scan": brought(folder)}
            continue
        drawing, geometry = _receipt(folder / "drawing.json"), _receipt(folder / "geometry.json")
        lacks = [] if drawing and (folder / "front.png").is_file() else ["drawing"]
        if piece.sculpt:
            mesh = folder / "mesh.glb"
            if not mesh.is_file() or sha256_file(mesh) != geometry.get("mesh_sha256"):
                lacks.append("model")
            elif settings.get("sculpt.back_keep" if role(piece) == "held" else "sculpt.side_keep") and not geometry.get("own_surface"):
                if not all((folder / f"{name}.png").is_file() for name in views(program, piece, settings.get("sculpt.view_step"))):
                    lacks.append("sides")
        missing += [f"{piece.id}: no {what}" for what in lacks]
        report["parts"][piece.id] = {"drawing": drawing, **({"geometry": geometry} if piece.sculpt else {})}
    if missing:
        raise ValueError(f"nothing is kept for {', '.join(missing)}. Leave out --kept to make it")
    return report


def sculpt_together(programs: list[tuple[Program, Path]], root: Path, *, comfy_url: str | None = None, stop_after: str = "geometry") -> dict[str, str]:
    """What `sculpt` does, for several programs whose folders lie under `root`: all drawings, then all models, then all sides.
    Each model loads once for all of them instead of once for every program, which on a fast card takes longer than the work itself.

    A program that fails holds up no other. Returns what went wrong by the name of its folder; `sculpt` of that program alone
    goes on where it stopped and says the same again."""
    settings, root, failed = resolve_settings(), root.resolve(), {}
    programs = [(program, out.resolve()) for program, out in programs if any(p.made for p in program.parts)]

    def everyone(stage: str) -> None:
        for program, out in programs:
            if out.name not in failed:
                try:
                    sculpt(program, out, stop_after=stage, comfy_url=comfy_url)
                except (ValueError, OSError, StudioComfyError) as reason:
                    failed[out.name] = str(reason)

    everyone("drawing")
    if stop_after == "drawing":
        return failed
    tasks = [(program, piece, out / piece.id) for program, out in programs if out.name not in failed for piece in program.parts if piece.sculpt and not piece.scan]
    if tasks:
        _, broken = _models(tasks, root, settings, comfy_url=comfy_url, dry_run=False)
        for folder, reason in broken.items():
            failed.setdefault(folder.parent.name, f"{folder.name}: {reason}")
    everyone("geometry")
    return failed
