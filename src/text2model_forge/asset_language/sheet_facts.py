"""What finished sheets show, measured on the pictures themselves, and what of it a person should look at.

Everything here reads sheets that are already packed. So a new measure or another limit is asked of a figure without
rendering it again, and what makes the pictures, see `sheet_making`, does not change with it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageStat

from ..paths import as_written

LIMITS = ("hidden", "sunk", "jump", "same", "painted", "loose", "alone")  # of [sprites] in the profile: from when on a measure is a sentence
OFF = {"loose": "a part of the figure touches the rest of it nowhere in {}", "alone": "the figure is elsewhere in {} only"}
SOLID = 128  # from this opacity on a pixel belongs to the figure. The soft rim around it does not join two pieces


def steps(frames: Sequence[Image.Image], loop: bool) -> list[float]:
    """The share of the figure that changes from each frame to the next, and in a loop from the last to the first.

    The frames have one size and the feet at one place. A pixel that the figure enters or leaves counts whole, one
    that only changes its shade counts by how much."""
    seen = [frame.convert("RGBa").split() for frame in frames]
    solid = [ImageStat.Stat(bands[3]).sum[0] for bands in seen]
    found = []
    for i in range(len(frames) - (not loop)):
        j = (i + 1) % len(frames)
        change = None
        for a, b in zip(seen[i], seen[j]):
            band = ImageChops.difference(a, b)
            change = band if change is None else ImageChops.lighter(change, band)
        found.append(round(2 * ImageStat.Stat(change).sum[0] / max(1.0, solid[i] + solid[j]), 4))
    return found


def _usual(moved: Sequence[float]) -> float:
    """The usual step of a sheet: the middle one of those in which anything moves."""
    real = [step for step in moved if step > 0]
    return float(np.median(real)) if real else 0.0


def _equal(moved: Sequence[float], frames: int, same: float) -> list[int]:
    """The longest row of frames that hardly differ: each step in it is at most `same` of the usual one. A loop goes
    on from its last frame to its first."""
    least, best, row = same * _usual(moved), [], []
    # Twice round a loop, so a row that runs over its end is found whole.
    for i in range(len(moved) * (2 if len(moved) == frames else 1)):
        row = [*(row or [i % frames]), (i + 1) % frames] if moved[i % len(moved)] <= least else []
        best = row[:frames] if len(row) > len(best) else best
    return best


def measured(frames: Sequence[Image.Image], loop: bool, same: float) -> dict:
    """What a sheet shows of its motion: every step, the largest one beside the usual one, and how many frames in a
    row are equal."""
    moved = steps(frames, loop)
    usual, most = _usual(moved), int(np.argmax(moved)) if moved else 0
    return {
        "steps": moved, "largest_step": round(moved[most] / usual, 2) if usual else 0.0, "largest_step_at": (most + 1) % len(frames),
        "equal_frames": max(1, len(_equal(moved, len(frames), same))),
    }


def loose(frames: Sequence[Image.Image]) -> list[float]:
    """The share of the figure in each frame that touches the rest of it nowhere. A weapon beside the hand, a piece of a
    cloak in the air and a lost foot are such a piece. What the body stands behind of may be loose for a moment too."""
    from scipy.ndimage import label

    found = []
    for frame in frames:
        sizes = np.bincount(label(np.asarray(frame.getchannel("A")) >= SOLID, np.ones((3, 3)))[0].ravel())[1:]
        found.append(round(1 - float(sizes.max() / sizes.sum()), 4) if len(sizes) else 0.0)
    return found


def alone(frames: Sequence[Image.Image], loop: bool) -> list[float]:
    """How much of each frame agrees with neither the frame before nor the one after, although those two agree: the figure
    is elsewhere for one picture. The ends of a sheet that plays once have one neighbor and are not asked."""
    shapes, count = [np.asarray(frame.getchannel("A")) >= SOLID for frame in frames], len(frames)

    def apart(one: int, other: int) -> float:
        either = np.count_nonzero(shapes[one] | shapes[other])
        return np.count_nonzero(shapes[one] ^ shapes[other]) / either if either else 0.0

    found = []
    for i in range(count):
        before, after = (i - 1) % count, (i + 1) % count
        asked = count > 2 and (loop or 0 < i < count - 1)
        found.append(round(max(0.0, min(apart(before, i), apart(i, after)) - apart(before, after)), 4) if asked else 0.0)
    return found


def painted(folder: Path, sheet: dict) -> float:
    """The share of the figure whose mask is no mark. A mark is one color, none, or where two parts meet a mixture of both, so
    its three shares add up to one or to nothing. The paint of the figure itself, for one, does not."""
    with Image.open(folder / sheet["mask"]) as image:
        mask = image.convert("RGB")
    with Image.open(folder / sheet["file"]) as image:
        inside = np.asarray(image.convert("RGBA").getchannel("A").resize(mask.size)) > 250
    whole = np.asarray(mask, np.float32).sum(-1)[inside] / 255
    return round(float(np.mean((whole > 1.15) | (whole > 0.15) & (whole < 0.85))), 4) if len(whole) else 0.0


def frames_of(folder: Path, sheet: dict) -> list[Image.Image]:
    """The frames of a finished sheet, each on a picture of the same size with the feet at the same place."""
    cells = sheet["cells"]
    left, above = (max(cell[name] for cell in cells) for name in ("foot_x", "foot_y"))
    at = [(round(left - cell["foot_x"]), round(above - cell["foot_y"])) for cell in cells]
    size = tuple(max(place[i] + cell[side] for place, cell in zip(at, cells)) for i, side in enumerate(("width", "height")))
    out = []
    with Image.open(folder / sheet["file"]) as image:
        whole = image.convert("RGBA")
    for place, cell in zip(at, cells):
        frame = Image.new("RGBA", size)
        frame.paste(whole.crop((cell["x"], cell["y"], cell["x"] + cell["width"], cell["y"] + cell["height"])), place)
        out.append(frame)
    return out


def measure(folder: Path, sheets: Sequence[dict], settings) -> list[dict]:
    """These sheets with what their pictures show. How much of a held part is covered was asked in Blender and stays as it is."""
    same = settings.get("sprites.same")

    def one(sheet: dict) -> dict:
        frames = frames_of(folder, sheet)
        return {**{key: value for key, value in sheet.items() if key != "seen"}, **measured(frames, sheet["loop"], same),
                "loose": loose(frames), "alone": alone(frames, sheet["loop"]), **({"painted": painted(folder, sheet)} if "mask" in sheet else {}), **({"seen": sheet["seen"]} if "seen" in sheet else {})}

    # Pillow and SciPy let go of the interpreter while they work.
    with ThreadPoolExecutor() as pool:
        return list(pool.map(one, sheets))


def measured_from(settings) -> str:
    """What the measures and the sentences follow from: this code and its limits."""
    limits = [settings.get(f"sprites.{name}") for name in LIMITS]
    return hashlib.sha256(as_written(Path(__file__)) + repr(limits).encode()).hexdigest()


def shares(counts: Sequence[int], asked: int) -> dict:
    """How much of a held part each frame shows, beside the frame of this sheet and direction that shows most of it.
    `most` is that frame's share of the points that were asked about."""
    most = max(counts, default=0)
    return {"most": round(most / max(1, asked), 3), "share": [round(count / most, 3) if most else 0.0 for count in counts]}


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _rows(frames: Sequence[int]) -> str:
    """Frames as a reader says them: frame 4, frames 6 to 10, frames 2 and 3 and 6 to 10."""
    rows = []
    for frame in frames:
        if rows and rows[-1][1] == frame - 1:
            rows[-1][1] = frame
        else:
            rows.append([frame, frame])
    said = [str(first) if first == last else f"{first} {'and' if last == first + 1 else 'to'} {last}" for first, last in rows]
    return f"frame{'' if len(frames) == 1 else 's'} {_listed(said)}"


def found(sheets: Sequence[dict], settings) -> list[tuple[str, dict, int]]:
    """What a person should look at before a figure goes into a game: a plain sentence, and the sheet and the frame that show
    it worst. One sentence names every direction that shows the same fault of a sheet."""
    hidden, sunk, jump, same, unmarked, *off = (settings.get(f"sprites.{name}") for name in LIMITS)
    told: dict[tuple, list[tuple]] = {}
    for sheet in sheets:
        said = []  # a sentence, the frame it is about and how bad that is
        for part in sheet.get("seen", ()):
            release = sheet.get("release", {})
            held = release.get("detach") and release["part"] == part["part"]
            expected = part["share"][:sheet["contact"]] if held else part["share"]
            gone = [i for i, share in enumerate(expected) if share < hidden]
            if len(gone) == len(expected):
                said.append((f"the {part['part']} is never seen", 0, 0.0))
            elif gone:
                # One frame can be most of an action: the pose after a blow is held, and it is one picture now.
                held = f", for {sum(sheet['seconds'][i] for i in gone):.2f} of {sum(sheet['seconds']):.2f} seconds" if sheet.get("seconds") else ""
                said.append((f"the {part['part']} is hidden in {_rows(gone)}{held}", gone[len(gone) // 2], 0.0))
            # It is in the body from wherever one looks, so every direction says the same.
            if under := [i for i, share in enumerate(part.get("inside", ())) if share > sunk]:
                worst = max(under, key=part["inside"].__getitem__)
                said.append((f"the {part['part']} is in the body in {_rows(under)}, up to {100 * part['inside'][worst]:.0f} of 100 of its points", worst, 0.0))
        if sheet.get("streak") == 0:
            said.append(("no frame shows the streak of the blade", sheet.get("contact") or 0, 0.0))
        if sheet.get("painted", 0.0) > unmarked:
            said.append(("the mask shows paint and no marks", 0, 0.0))
        if sheet["largest_step"] > jump:
            said.append((f"the figure jumps into frame {sheet['largest_step_at']}", sheet["largest_step_at"], sheet["largest_step"]))
        if sheet["equal_frames"] > 1:
            row = _equal(sheet["steps"], sheet["frames"], same)
            said.append((f"{_rows(sorted(row))} are equal", row[0], 0.0))
        for (key, sentence), limit in zip(OFF.items(), off):
            if (worst := max(sheet.get(key, ()), default=0.0)) > limit:
                said.append((sentence, sheet[key].index(worst), worst))
        for sentence, frame, worst in said:
            told.setdefault((sheet["sheet"], sentence), []).append((worst, sheet, frame))
    out = []
    for (name, sentence), where in told.items():
        turns = [sheet["direction"] for _, sheet, _ in where]
        everywhere = len(turns) > 1 and len(turns) == sum(sheet["sheet"] == name for sheet in sheets)
        worst, sheet, frame = max(where, key=lambda one: one[0])
        how = f", {'up to ' if len(where) > 1 else ''}{worst:g} times its usual step" if "jumps" in sentence else ""
        for (key, about), limit in zip(OFF.items(), off):
            if sentence == about:
                # Each direction loses it from view in other frames. It is one fault.
                sentence = about.format(_rows(sorted({i for _, one, _ in where for i, share in enumerate(one[key]) if share > limit})))
                how = f", up to {100 * worst:.0f} of 100 pixels"
        out.append((f"{name}, {'all directions' if everywhere else _listed(turns)}: {sentence}{how}", sheet, frame))
    return out


def faults(sheets: Sequence[dict], settings) -> list[str]:
    """The sentences of `found`, for the manifest."""
    return [sentence for sentence, _, _ in found(sheets, settings)]
