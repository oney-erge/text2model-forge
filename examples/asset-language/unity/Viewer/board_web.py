"""Build a comparison sheet from the two local cutouts and captured Unity takes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
from compare_web import ACCENT, BG, HIGHLIGHT, MUTED, Recording, label, validate


def cell(frame, w, h, bg):
    panel = Image.new("RGB", (w, h), bg)
    frame = frame.convert("RGBA")
    frame.thumbnail((w, h), Image.Resampling.LANCZOS)
    panel.paste(frame, ((w-frame.width)//2, (h-frame.height)//2), frame)
    return panel


def select(recording, strike, include_palm, departure_time):
    stills = recording.chapter("still")
    front = next(f for f in stills if f["camera"] == "face")
    grip = recording.chapter("grip")
    release = recording.chapter("release")
    body = recording.chapter("continuous")
    departure = min(release, key=lambda frame: abs(frame["time"] - departure_time))
    palm = [min((f for f in stills if f["camera"] == "palm"), key=lambda f: f["opening"])] if include_palm else []
    return (
        front, grip[0], min(grip, key=lambda f: f["opening"]), *palm, min(body, key=lambda f: abs(f["time"] - strike)),
        departure, body[-1],
    )


def compare(args):
    takes = [Recording(directory) for directory in args.recordings]
    validate(*takes)
    # Only compare frames at the same time, once both handles have separated.
    release = list(zip(*(take.chapter("release") for take in takes), strict=True))
    closed = [take.chapter("grip")[-1]["distance"] for take in takes]
    departure_time = next((pair[0]["time"] for pair in release if all(
        shot["distance"] >= 3 * resting for shot, resting in zip(pair, closed, strict=True)
    )), release[-1][0]["time"])
    if args.output.exists():
        raise ValueError("Choose a new sheet name.")
    h, gap, pad = 294, 10, 29
    palm = any(f["camera"] == "palm" for f in takes[0].chapter("still"))
    titles = ["Local source", "Face", "Open", "Grip"] + (["Palm"] if palm else []) + ["Strike", "Release", "Drop"]
    sizes = [230] + [382] * (len(titles) - 1)
    width = sum(sizes) + gap * (len(sizes) - 1) + pad * 2
    board = Image.new("RGB", (width, 985), BG)
    label(board, pad, 14, "Sword handling in Unity", 46)
    label(board, width-pad, 33, "One score    /    Two independent character builds", 27, ACCENT, False, True)
    x = pad
    for w, title in zip(sizes, titles, strict=True):
        label(board, x, 98, title, 30, MUTED if x == pad else ACCENT)
        x += w + gap
    for i, take in enumerate(takes):
        source = args.inputs[i]
        receipt = json.loads(args.receipts[i].read_bytes())
        report = json.loads(args.imports[i].read_bytes())
        if sha256(source.read_bytes()).hexdigest() != receipt["image_sha256"]:
            raise ValueError("Mismatched construction image")
        if report["sourceSha256"] != take.report["source"] or report["bundleSha256"] != take.report["bundle"]:
            raise ValueError("Mismatched Unity export")
        y = 156 + i * 388
        x = pad
        for j, shot in enumerate([None, *select(take, args.strike, palm, departure_time)]):
            picture = take.image(shot) if shot else Image.open(source)
            plate = cell(picture, sizes[j], h, "#1c2938" if not shot else picture.getpixel((0, 0)))
            board.paste(plate, (x, y))
            x += sizes[j] + gap
        label(board, pad, y + h + 12, args.labels[i], 30, HIGHLIGHT)
        joints = f'{len(report["fingerBones"])} driven joints    •    ' if report.get("articulated") else ""
        label(board, width-pad, y + h + 16,
              joints + f'{report["samples"]:,} Unity samples    •    {report["maxFingerTravel"]*1000:.1f} mm open-to-closed movement'
              f'    •    {report["peakGripOffsetVariation"]*1000:.4f} mm grip drift',
              24, MUTED, False, True)
    label(board, pad, 928, "The first column shows the input images. The remaining columns show the running Unity WebGL player.", 24, MUTED, False)
    board.save(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs=2, type=Path)
    parser.add_argument("--inputs", nargs=2, type=Path, required=True)
    parser.add_argument("--receipts", nargs=2, type=Path, required=True)
    parser.add_argument("--imports", nargs=2, type=Path, required=True)
    parser.add_argument("--labels", nargs=2, required=True)
    parser.add_argument("--strike", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    compare(parser.parse_args())
