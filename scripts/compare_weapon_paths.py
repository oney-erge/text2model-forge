"""Compare two CPU Blender --movie captures without resampling the motion.

python -m scripts.compare_weapon_paths OLD_FRAMES NEW_FRAMES OLD_BUILD NEW_BUILD out.mp4
    [--phase strike --before .24 --after .24 --slow 2] [--ffmpeg PATH]

The clock shows source seconds. A trail joins recent measured tip projections
in the moving camera's image plane. It is not a world-space path or a fit.
When available, weapon-path.json supplies the surrounding named beats on
each side. The phase clock t goes from 0 to 1 over the current action.
Requires ffmpeg with libass and libx264. Never changes a build or its review.
"""

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .playback_report import digest, read
else:
    from playback_report import digest, read


@dataclass(frozen=True)
class Movie:
    folder: Path
    fps: int
    duration: float
    size: tuple[int, int]
    view: str | None
    clips: list[dict]
    tips: list
    scale: float | None = None
    beats: dict[str, list] = field(default_factory=dict)

    @property
    def count(self):
        return round(self.fps * self.duration)


def read_beats(build, source, clips):
    path = build / "weapon-path.json"
    if not path.exists():
        return {}
    report = read(path)
    if report.get("source_sha256", source) != source:
        raise ValueError("weapon path and capture refer to different assets")
    phases = {c["clip"].split(".")[-1]: c for c in clips}
    beats = {}
    for beat in report["beats"]:
        clip = phases[beat["phase"]]
        expected = clip["start"] + beat["t"] * (clip["end"] - clip["start"])
        if not 0 <= beat["t"] <= 1 or not math.isclose(beat["time_s"], expected, abs_tol=1e-4):
            raise ValueError("weapon beat does not match the action timeline")
        beats.setdefault(clip["clip"], []).append((beat["t"], beat["name"]))
    return {key: sorted(values) for key, values in beats.items()}


def load_movie(folder, build):
    report = read(folder / "playback.json")
    actions = read(build / "actions.json")
    source = digest(build / "asset.glb")
    if report["source_sha256"] != source or actions["source_sha256"] != source:
        raise ValueError(f"mixed asset revisions in {folder} and {build}")
    with (folder / "pose-000.png").open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"expected a PNG capture in {folder}")
    fps = report.get("render_fps", report["sample_fps"])
    if not (0 < fps <= 100 and math.isclose(fps, round(fps))):
        raise ValueError("expected an integer movie fps in 1..100 for subtitle timing")
    movie = Movie(folder.resolve(), round(fps), report["duration_s"], struct.unpack(">II", header[16:]),
                  report.get("view"), actions["clips"], report.get("tip_pixels") or [],
                  report.get("ortho_scale"), read_beats(build, source, actions["clips"]))
    cursor = 0
    for clip in movie.clips:
        if abs(clip["start"] - cursor) > 1e-5 or clip["end"] <= cursor:
            raise ValueError("expected one continuous action sequence")
        cursor = clip["end"]
    if not movie.clips or abs(cursor - movie.duration) > 1e-5:
        raise ValueError("rendered duration differs from the action sequence")
    if (abs(movie.count - movie.duration * fps) > 1e-4
            or len(list(folder.glob("pose-*.png"))) != movie.count
            or any(not (folder / f"pose-{i:03d}.png").is_file() for i in range(movie.count))):
        raise ValueError(f"expected {movie.count} continuous --movie frames in {folder}")
    if movie.tips and (len(movie.tips) != movie.count or any(
        len(point) != 2 or not all(math.isfinite(v) for v in point) for point in movie.tips
    )):
        raise ValueError(f"expected one measured tip per frame in {folder}")
    return movie


def window(a, b, phase=None, before=0, after=0):
    def timing(movie):
        return [(c["clip"], c["action"], c["start"], c["end"]) for c in movie.clips]

    if (a.fps, a.size, timing(a)) != (b.fps, b.size, timing(b)):
        raise ValueError("captures must have matching dimensions, fps and action schedules")
    if a.view and b.view and a.view != b.view:
        raise ValueError("capture views differ")
    if a.scale and b.scale and not math.isclose(a.scale, b.scale, rel_tol=1e-5):
        raise ValueError("capture scales differ, render both using --lock-camera and the same --camera-scale")
    if min(before, after) < 0 or (not phase and (before or after)):
        raise ValueError("use nonnegative padding with --phase")
    if not phase:
        return range(a.count)
    matches = [c for c in a.clips if phase in (c["clip"], c["clip"].split(".")[-1], c["action"])]
    if len(matches) != 1:
        raise ValueError("choose a unique clip or action from actions.json")
    clip = matches[0]
    # Movie frames are sampled at i/fps, with the final endpoint excluded.
    first = math.ceil((clip["start"] - before) * a.fps - 1e-6)
    stop = math.ceil((clip["end"] + after) * a.fps - 1e-6)
    return range(max(0, first), min(a.count, stop))


def timestamp(i, fps):
    seconds, cs = divmod(i * 100 // fps, 100)
    return f"{seconds // 3600}:{seconds // 60 % 60:02}:{seconds % 60:02}.{cs:02}"


def overlay(a, b, frames, view, slow, trails=True):
    """Generate a libass overlay in native render pixels, with one clock per pair."""
    width, height = a.size
    top = 62
    bottom = top + height
    right = width * 2
    lines = [f"""[Script Info]
ScriptType: v4.00+
PlayResX: {right}
PlayResY: {bottom + 78}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Segoe UI,25,&H00FFFFFF,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]

    def add(tags, content):
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{{{tags}}}{content}")

    def text(x, y, label, size, color, align=4, bold=0):
        safe = "".join(c for c in label if c.isprintable() and c not in "{}\\")
        add(fr"\pos({x},{y})\an{align}\fs{size}\b{bold}\c&H{color}&", safe)

    def shape(points, color, fade=0):
        path = " l ".join(f"{round(x)} {round(y)}" for x, y in points)
        add(fr"\an7\pos(0,0)\p1\c&H{color}&\alpha&H{fade:02X}&", "m " + path)

    def bar(x, y, w, h, color):
        shape([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color)

    # ASS encodes colours in BGR order.
    white, muted, amber, blue = "FFF9F5", "CBBFB0", "67C9FF", "FFDC86"
    start, end = timestamp(0, a.fps), timestamp(len(frames), a.fps)
    sides = [(0, blue, "A", "Previous", a), (width, amber, "B", "New language", b)]
    trail = round(.32 * a.fps) if trails and a.tips and b.tips else 0
    for offset, color, tag, label, _ in sides:
        bar(offset + 24, 16, 30, 30, color)
        text(offset + 39, 30, tag, 24, "21180F", 5, 1)
        text(offset + 68, 30, label, 30, white, bold=1)
    if view:
        text(width - 22, 31, view.upper(), 19, muted, 6)
    if trail:
        text(right - 22, 31, f"TIP TRAIL   {trail / a.fps:.2f} s", 19, muted, 6)
    text(right - 24, bottom + 29, f"{a.fps} fps    /    {1 / slow:.2g}×", 23, muted, 6)
    span = right - 48
    for c in a.clips:
        x = 24 + span * c["start"] / a.duration
        w = span * (c["end"] - c["start"]) / a.duration
        bar(x, bottom + 53, w - 3, 5, "503E30")
    for k, i in enumerate(frames):
        start, end = timestamp(k, a.fps), timestamp(k + 1, a.fps)
        now = i / a.fps
        clip = next(c for c in a.clips if now < c["end"] - 1e-7)
        t = (now - clip["start"]) / (clip["end"] - clip["start"])
        label = clip["action"].replace("_", " ").title()
        text(24, bottom + 28, f"{label}     /     t = {t:.2f}", 26, amber, bold=1)
        text(width, bottom + 28, f"{now:05.2f} s   /   {a.duration:05.2f} s", 24, white, 5)
        bar(24, bottom + 53, span * now / a.duration, 5, amber)
        for offset, color, _, _, movie in sides:
            beats = movie.beats.get(clip["clip"], [])
            if len(beats) > 2:
                for (u, left), (v, right_name) in zip(beats, beats[1:]):
                    if u <= t < v:
                        segment = f"{left[:11]}   →   {right_name[:11]}".replace("_", " ").title()
                        text(offset + round(width * .55), 30, segment, 22, color, 5)
                        break
            if not trail:
                continue
            for j in range(max(1, i - trail + 1), i + 1):
                (x, y), (u, v) = movie.tips[j - 1:j + 1]
                if not (2 < min(x, u) <= max(x, u) < width - 2 and
                        2 < min(y, v) <= max(y, v) < height - 2):
                    continue
                length = math.hypot(u - x, v - y)
                if length < 1:
                    continue
                dx, dy = 1.5 * (v - y) / length, 1.5 * (x - u) / length
                shape([(offset + px + s * dx, top + py + s * dy)
                       for px, py, s in [(x, y, 1), (u, v, 1), (u, v, -1), (x, y, -1)]],
                      color, 20 + round(216 * (i - j) / trail))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("old_frames", "new_frames", "old_build", "new_build", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--view", choices=["side", "oblique", "front", "back"])
    parser.add_argument("--phase", help="unique clip id or action from actions.json")
    parser.add_argument("--before", type=float, default=0, help="seconds before the phase")
    parser.add_argument("--after", type=float, default=0, help="seconds after the phase")
    parser.add_argument("--slow", type=int, default=1, help="repeat each source frame this many times")
    parser.add_argument("--no-trail", action="store_true")
    args = parser.parse_args()
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg or args.slow < 1:
        parser.error("provide an ffmpeg executable and a positive integer --slow")
    a = load_movie(args.old_frames, args.old_build)
    b = load_movie(args.new_frames, args.new_build)
    frames = window(a, b, args.phase, args.before, args.after)
    views = {v for v in [a.view, b.view, args.view] if v}
    if len(views) > 1 or not frames:
        parser.error("choose matching camera views and a nonempty frame window")
    command = [str(Path(ffmpeg).resolve()), "-v", "error", "-n", "-filter_complex_threads", "1"]
    for movie in (a, b):
        command += ["-threads", "1", "-framerate", str(a.fps), "-start_number", str(frames.start),
                    "-i", str(movie.folder / "pose-%03d.png")]
    filters = "[0:v][1:v]hstack,pad=iw:ih+140:0:62:0x101924,ass=overlay.ass"
    if args.slow > 1:
        filters += f",tpad=stop_mode=clone:stop=1,setpts={args.slow}*PTS,fps={a.fps}"
    command += ["-filter_complex", filters, "-frames:v", str(len(frames) * args.slow),
                "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output.resolve())]
    with TemporaryDirectory() as folder:
        data = overlay(a, b, frames, next(iter(views), None), args.slow, not args.no_trail)
        (Path(folder) / "overlay.ass").write_text(data, encoding="utf-8")
        subprocess.run(command, cwd=folder, check=True)


if __name__ == "__main__":
    main()
