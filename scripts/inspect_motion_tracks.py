"""Make a self-contained, synchronized view of a scored build and its Blender movie."""

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from text2model_forge.asset_language.controls import evaluate
from text2model_forge.asset_language.motion_score import sample_program
from text2model_forge.asset_language.syntax import read
from text2model_forge.asset_language.weapon_trace import read_path

if __package__:
    from .compare_weapon_paths import load_movie
else:
    from compare_weapon_paths import load_movie


def measurements(build, movie):
    """Compute coordinates from the exported transforms and phase clock, never from pixels."""
    program = read(build / "program.json")
    actual = read_path(program, (build / "asset.glb").read_bytes(), dense=True)
    rows = actual["samples"]
    clock = [r["sample_s"] for r in rows]
    goal = sample_program(program, clock)
    phases, duration = program.motion_phases()
    if [c["clip"] for c in movie.clips] != [f"{program.asset}.{p.name}" for p in phases]:
        raise ValueError("clip names differ from source")
    segments = []
    for phase in phases:
        start, end = duration * phase.start_fraction, duration * phase.end_fraction
        tracks = [t for t in program.tracks if t.phase == phase.name]
        controls = []
        for track in tracks:
            values = evaluate(track, [(t-start)/(end-start) for t in clock])
            controls.append({"name": track.channel, "unit": track.unit, "line": track.line(),
                             "values": values.round(6).tolist()})
        segments.append({"name": phase.name, "action": phase.intent.action, "start": start, "end": end,
                         "controls": controls})
    return {
        "asset": program.asset, "phases": segments, "duration": duration, "clock": clock,
        "part": program.motion.part, "fps": movie.fps, "tips": movie.tips,
        "revision": program.revision,
        "wanted": {key: goal[key].round(6).tolist() for key in ("grip", "aim")},
        "actual": {key: [r[key] for r in rows] for key in ("grip", "aim")},
        "error": [1000*r["grip_error_m"] for r in rows],
        "angle": [r["aim_error_deg"] for r in rows],
        "speed": [r["tip_speed_relative_to_root_m_s"] for r in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html" or args.output.exists():
        parser.error("choose a new HTML output")
    movie = load_movie(args.frames, args.build)
    data = measurements(args.build, movie)
    with TemporaryDirectory() as tmp:
        clip = Path(tmp)/"motion.mp4"
        subprocess.run([args.ffmpeg, "-v", "error", "-threads", "2", "-framerate", str(movie.fps),
                        "-i", str(movie.folder/"pose-%03d.png"), "-frames:v", str(movie.count),
                        "-c:v", "libx264", "-threads", "2", "-crf", "16", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(clip)], check=True)
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        html = html.replace("@TITLE@", escape(data["asset"])).replace("@DATA@", payload)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(html.replace("@VIDEO@", b64encode(clip.read_bytes()).decode("ascii")))


if __name__ == "__main__":
    main()
