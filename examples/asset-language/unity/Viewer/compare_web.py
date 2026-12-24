"""Present matched Unity recordings from check_web.py --handling ... --fps 20."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import subprocess

from PIL import Image, ImageDraw, ImageFont

BG, INK, MUTED, ACCENT, HIGHLIGHT = "#111a24", "#eef4f9", "#adbecc", "#81dfce", "#ffd79c"


@lru_cache(maxsize=20)
def font(size, bold):
    for family in ("segoeuib.ttf" if bold else "segoeui.ttf",
                   "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def label(image, x, y, text, size, color=INK, bold=True, right=False):
    draw = ImageDraw.Draw(image)
    face = font(size, bold)
    if right:
        x -= draw.textlength(text, font=face)
    draw.text((x, y), text, font=face, fill=color)


class Recording:
    def __init__(self, directory):
        self.directory = directory
        self.report = json.loads((directory / "web.json").read_bytes())
        self.frames = self.report["frames"]
        if not self.frames or not self.report["fps"]:
            raise ValueError("Record a handling take with --fps")

    def image(self, frame):
        path = self.directory / frame["file"]
        if sha256(path.read_bytes()).hexdigest() != frame["sha256"]:
            raise ValueError(f"Frame changed since capture: {path}")
        with Image.open(path) as image:
            frame = image.convert("RGB")
            if not any(low != high for low, high in frame.getextrema()):
                raise ValueError(f"Blank Unity frame: {path}")
            return frame

    def chapter(self, chapter):
        selected = [f for f in self.frames if f["chapter"] == chapter]
        if not selected:
            raise ValueError(f"Missing {chapter}")
        return selected


def validate(a, b):
    for key in ("unity", "fps"):
        if a.report[key] != b.report[key]:
            raise ValueError(f"Recordings disagree on {key}")
    for x, y in zip(a.frames, b.frames, strict=True):
        if (x["chapter"] != y["chapter"] or x["camera"] != y["camera"]
                or abs(x["time"] - y["time"]) > .0001 or abs(x["duration"] - y["duration"]) > .0001
                or abs(x["opening"] - y["opening"]) > .001):
            raise ValueError("Use the same score, cameras and sample times for both actors.")
    if len(a.chapter("continuous")) != round(a.frames[0]["duration"] * a.report["fps"]):
        raise ValueError("Incomplete continuous take")


def compose(args):
    pair = [Recording(folder) for folder in args.recording]
    if len(pair) not in (1, 2) or len(pair) != len(args.labels):
        raise ValueError("Use one or two recordings and a label for each")
    a = pair[0]
    validate(a, pair[-1])
    fps = a.report["fps"]
    width, height = a.image(a.frames[0]).size
    canvas = (width + 24) * len(pair) + 48, height + 244
    if any(d % 2 for d in canvas):
        raise ValueError("Supply an even frame size.")
    if args.movie.exists():
        raise ValueError("Choose a new output movie.")
    def screen(items, title, caption, replay):
        board = Image.new("RGB", canvas, BG)
        label(board, 36, 12, title, 38)
        label(board, canvas[0] - 36, 23, "Unity WebGL    /    " + replay, 23, ACCENT, False, True)
        for j, (take, frame) in enumerate(zip(pair, items, strict=True)):
            x = 36 + j * (width + 24)
            pic = take.image(frame)
            if pic.size != (width, height):
                raise ValueError("Use the same viewport dimensions for both recordings.")
            label(board, x, 77, args.labels[j], 24, MUTED)
            board.paste(pic, (x, 122))
        y = 122 + height + 24
        progress = items[0]["time"] / items[0]["duration"]
        draw = ImageDraw.Draw(board)
        draw.rectangle((36, y, canvas[0] - 37, y + 5), fill="#334554")
        draw.rectangle((36, y, 36 + int((canvas[0]-73) * progress), y + 5), fill=ACCENT)
        label(board, 36, y + 26, caption, 25, HIGHLIGHT)
        label(board, canvas[0]-36, y + 27,
              f'{items[0]["time"]:.2f} s    /    {items[0]["duration"]:.2f} s', 23, MUTED, False, True)
        return board.tobytes()

    def frames():
        for label_text, camera in (("Face", "face"), ("Rear", "rear")):
            shots = [next(f for f in take.chapter("still") if f["camera"] == camera) for take in pair]
            yield screen(shots, "Character inspection", label_text, "Still"), round(1.25 * fps)
        for chapter, title in (("continuous", "Full performance"), ("grip", "Closing the hand"),
                               ("release", "Letting go")):
            replay = chapter != "continuous"
            for i, shots in enumerate(zip(*(take.chapter(chapter) for take in pair), strict=True)):
                aperture = min(1, max(0, shots[0]["opening"]))
                caption = f'Finger opening    {aperture:.0%}'
                pixels = screen(shots, title, caption, "Half speed" if replay else "Normal speed")
                if replay and i == 0:
                    yield pixels, round(.4 * fps)
                yield pixels, 2 if replay else 1
            yield pixels, round(.8 * fps)
            if chapter == "grip" and any(f["camera"] == "palm" for f in a.chapter("still")):
                shots = [min((f for f in take.chapter("still") if f["camera"] == "palm"),
                             key=lambda f: f["opening"]) for take in pair]
                bends = [sum(angle > .1 for angle in f.get("flexion", [])) for f in shots]
                text = f"{bends[0]} finger joints bent per hand" if bends[0] and len(set(bends)) == 1 else "Closed grip"
                yield screen(shots, "Palm view", text, "Still"), round(1.55 * fps)

    command = [str(args.ffmpeg), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
               "-s", f"{canvas[0]}x{canvas[1]}", "-pix_fmt", "rgb24", "-framerate", str(fps), "-i", "-",
               "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.movie)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for pixels, repeat in frames():
            for _ in range(repeat):
                process.stdin.write(pixels)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="+")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--movie", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    compose(parser.parse_args())
