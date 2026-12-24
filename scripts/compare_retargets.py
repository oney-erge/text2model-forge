"""Show two verified recordings of one score, then replay the strike at half speed.

python -m scripts.compare_retargets BUILD_A FRAMES_A BUILD_B FRAMES_B OUTPUT.mp4
    --labels "First actor" "Second actor" [--strike PHASE_ID] [--ffmpeg PATH]

Use complete check_reference_playback.py --movie captures at matching frame rates
and scales. Panels retain the original camera directions and a shared pixel scale.
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from text2model_forge.asset_language.program import Program
from text2model_forge.asset_language.retarget import fingerprint, roles

if __package__:
    from .playback_report import digest, read
else:
    from playback_report import digest, read


@dataclass(frozen=True)
class Capture:
    folder: Path
    label: str
    hand: str
    score: str
    fps: float
    count: int
    size: tuple[int, int]
    report: dict
    phases: list
    duration: float

    def frame(self, index):
        return self.folder / f"pose-{index:03d}.png"


def load(build, frames, label):
    program = Program.model_validate_json((build / "program.json").read_bytes())
    receipt = read(build / "build.json")
    report = read(frames / "playback.json")
    asset = digest(build / "asset.glb")
    if (asset != receipt["asset_sha256"] or asset != report["source_sha256"]
            or receipt["revision"] != program.revision or report.get("clip") != program.asset):
        raise ValueError(f"mixed asset, score or capture revisions in {frames}")
    score = fingerprint(program)
    if receipt.get("movement_sha256") != score:
        raise ValueError(f"stale movement score in {build}")
    equipment = roles(program)
    weapon = next(p for p in program.parts if p.id == equipment["weapon"])
    if (report.get("socket") != weapon.socket or report.get("prop") != weapon.id
            or report.get("cloth") != equipment.get("cloth") or report.get("blockers") != []):
        raise ValueError(f"blocked or inconsistent equipment playback in {frames}")
    hand = {"hand_l": "Left hand", "hand_r": "Right hand"}[weapon.socket]
    phases, duration = program.motion_phases()
    fps = report.get("render_fps", 0)
    if (not 0 < fps <= 240 or not report.get("view") or not report.get("ortho_scale")
            or not math.isclose(receipt["seconds"], duration, abs_tol=1e-5)
            or not math.isclose(report["duration_s"], duration, abs_tol=1e-5)
            or not np.allclose(report.get("movie_range", []), [0., duration], rtol=0, atol=1e-5)):
        raise ValueError(f"expected a complete --movie recording of {build}")
    count = round(duration * fps)
    if (count < 1 or abs(count - duration * fps) > 1e-4
            or len(list(frames.glob("pose-*.png"))) != count
            or any(not (frames / f"pose-{i:03d}.png").is_file() for i in range(count))):
        raise ValueError(f"expected {count} continuous frames in {frames}")
    with Image.open(frames / "pose-000.png") as image:
        size = image.size
    tips = np.asarray(report.get("tip_pixels", []))
    if (tips.shape != (count, 2) or not np.isfinite(tips).all()
            or np.any(tips < 0) or np.any(tips >= size)):
        raise ValueError(f"missing or clipped weapon tip in {frames}")
    if not label.strip() or not label.isprintable():
        raise ValueError("use a non-empty, single-line actor label")
    return Capture(frames, label, hand, score, fps, count, size, report, phases, duration)


def sequence(a, b, strike=None):
    if a.score != b.score:
        raise ValueError("actors have different movement scores")
    if (a.size != b.size or a.count != b.count or not math.isclose(a.fps, b.fps)
            or a.report["view"] != b.report["view"]
            or not math.isclose(a.report["ortho_scale"], b.report["ortho_scale"], rel_tol=1e-5)):
        raise ValueError("use matching frame clocks, resolution, view and camera scale")
    swings = [p for p in a.phases if p.intent.action == "swing" and (strike is None or p.name == strike)]
    if len(swings) != 1:
        raise ValueError("choose a unique swing phase with --strike PHASE_ID")
    phase = swings[0]
    # Blender captures sample i / fps. A fractional end belongs to the next phase.
    start = math.ceil(phase.start_fraction * a.count - 1e-6)
    stop = math.ceil(phase.end_fraction * a.count - 1e-6)
    if start >= stop:
        raise ValueError("no strike frames at this capture rate")
    return range(a.count), range(start, stop)


def _limits(capture):
    """Find conservative side margins on the neutral studio backdrop across the full take."""
    width, height = capture.size
    tips = np.asarray(capture.report["tip_pixels"])
    left, top = tips.min(axis=0)
    right = tips[:, 0].max()
    for i in range(capture.count):
        with Image.open(capture.frame(i)) as im:
            if im.size != capture.size:
                raise ValueError(f"resolution changed at {capture.frame(i)}")
            small = im.convert("RGB").resize((width // 4, height // 4), Image.Resampling.BOX)
        rgb = np.asarray(small, dtype=np.int16)
        margin = max(1, small.width // 24)
        edges = np.concatenate((rgb[:, :margin], rgb[:, -margin:]), axis=1)
        delta = rgb - np.median(edges, axis=1, keepdims=True)
        y, x = np.where((np.abs(delta).max(axis=2) > 45) | (np.ptp(delta, axis=2) > 28))
        if len(x):
            left, right = min(left, 4 * x.min()), max(right, 4 * x.max() + 4)
            top = min(top, 4 * y.min())
    pad = round(.05 * height)
    return max(0, math.floor(left) - pad), min(width, math.ceil(right) + pad), max(0, math.floor(top) - pad)


def framing(a, b):
    """One fixed crop per actor, with unchanged floor, aspect and scale throughout."""
    w, h = a.size
    limits = [_limits(a), _limits(b)]
    top = min(*(v[2] for v in limits), h // 10) // 2 * 2
    header, footer = round(h * .09), round(h * .11)
    footer += (header + h - top + footer) % 2
    target = round((header + h - top + footer) * 8 / 9)
    width = min(w, max(target, *(right - left for left, right, _ in limits)))
    crops = []
    for left, right, _ in limits:
        x = min(left, max(right - width, (w - width) // 2))
        crops.append((x, top, x + width, h))
    return crops, (width * 2, header + h - top + footer), header, footer


def _font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def compose(a, b, runs):
    crops, size, header, footer = framing(a, b)
    w, h = size
    unit = header / 48
    pad = round(20 * unit)
    title = _font(round(22 * unit), True)
    small = _font(round(16 * unit))
    phase_font = _font(round(16 * unit), True)
    base = Image.new("RGB", size, "#101822")
    white, muted, gold = "#f0f5f9", "#acbecf", "#f4c47d"
    draw = ImageDraw.Draw(base)
    for index, actor in enumerate((a, b)):
        x = index * w // 2
        if draw.textlength(actor.label, title) + draw.textlength(actor.hand, small) > w // 2 - 3 * pad:
            raise ValueError("shorten the actor labels")
        draw.text((x + pad, header / 2), actor.label, white, font=title, anchor="lm")
        draw.text((x + w // 2 - pad, header / 2), actor.hand, muted, font=small, anchor="rm")
    line = h - round(footer * .30)
    center = h - round(footer * .67)
    span = w - 3 * pad - round(144 * unit)
    for replay, frames in enumerate(runs):
        for i in frames:
            canvas = base.copy()
            for index, actor in enumerate((a, b)):
                with Image.open(actor.frame(i)) as im:
                    canvas.paste(im.crop(crops[index]), (index * w // 2, header))
            draw = ImageDraw.Draw(canvas)
            draw.line((w // 2, 0, w // 2, h - footer), fill="#253543", width=max(1, round(2 * unit)))
            progress = i / a.count
            for phase in a.phases:
                start, end = phase.start_fraction, phase.end_fraction
                active = start <= progress + 1e-9 < end
                left, right = pad + round(span * start), pad + round(span * end) - round(5 * unit)
                label = "Strike" if phase.intent.action == "swing" else phase.intent.action.title()
                if draw.textlength(label, phase_font) <= right - left:
                    draw.text((left, center), label, white if active else muted, font=phase_font, anchor="lm")
                if right <= left:
                    continue
                bottom = line + round(4 * unit)
                draw.rectangle((left, line, right, bottom), "#384959")
                if progress >= start:
                    filled = min(right, pad + round(span * progress))
                    draw.rectangle((left, line, filled, bottom), gold if active else "#7791a7")
            x = pad + round(span * progress)
            radius = round(4 * unit)
            dot = line + round(2 * unit)
            draw.ellipse((x-radius, dot-radius, x+radius, dot+radius), gold)
            mode = "Replay   0.5×" if replay else "Full speed   1×"
            draw.text((w-pad, center), mode, gold if replay else white, font=phase_font, anchor="rm")
            draw.text((w-pad, dot), f"{i/a.fps:.2f} / {a.duration:.2f} s", muted, font=small, anchor="rm")
            yield canvas
            if replay:
                yield canvas


def export(a, b, output, *, ffmpeg="ffmpeg", strike=None):
    if output.exists():
        raise FileExistsError(output)
    runs = sequence(a, b, strike)
    frames = compose(a, b, runs)
    first = next(frames)
    with TemporaryDirectory(dir=output.parent) as folder:
        movie = Path(folder) / "motion.mp4"
        command = [
            str(ffmpeg), "-v", "error", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{first.width}x{first.height}", "-framerate", str(a.fps), "-i", "pipe:0",
            "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            with process.stdin:
                process.stdin.write(first.tobytes())
                for frame in frames:
                    process.stdin.write(frame.tobytes())
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        movie.rename(output)
    return len(runs[0]) + 2 * len(runs[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("build_a", "frames_a", "build_b", "frames_b", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--labels", nargs=2, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--strike", help="phase ID for the slow replay when there are multiple swings")
    args = parser.parse_args()
    a = load(args.build_a, args.frames_a, args.labels[0])
    b = load(args.build_b, args.frames_b, args.labels[1])
    count = export(a, b, args.output, ffmpeg=args.ffmpeg, strike=args.strike)
    print(f"{args.output}   {count} frames at {a.fps:g} fps   {count / a.fps:.3f} s   {a.score}")


if __name__ == "__main__":
    main()
