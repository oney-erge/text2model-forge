"""Run the staged Unity player on loopback and inspect the actual WebGL frames.

python check_web.py <viewer>/Web name --out <new directory> [--frame hand 1.5 ...]
Requires Pillow and Playwright with Chromium. The renderer is SwiftShader on the CPU.
"""
import argparse
import base64
import functools
import hashlib
import http.server
import io
import json
import math
from pathlib import Path
import re
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright


class LocalFiles(http.server.SimpleHTTPRequestHandler):
    extensions_map = dict(http.server.SimpleHTTPRequestHandler.extensions_map, **{
        ".wasm": "application/wasm", ".js": "text/javascript", ".data": "application/octet-stream",
        ".bundle": "application/octet-stream",
    })


def timeline(path, source, fps, palm=False):
    handling = json.loads(path.read_text(encoding="utf-8-sig"))
    if handling["asset_sha256"] != source["sourceSha256"] or abs(source["seconds"] - handling["seconds"]) > 1.e-4:
        raise ValueError("The handling timeline does not match the Unity import")
    events = {event["phase"]: event for event in handling["events"]}
    def sample(phase, fraction):
        action = events[phase]
        return action["start"] + fraction * (action["end"] - action["start"])

    shots = [
        ("face", 0.), ("body", 0.), ("rear", 0.),
        ("hand", sample("open", .5)), ("hand", sample("grip", .5)), ("hand", sample("grip", 1)),
        ("side", sample("open", .5)), ("side", sample("grip", .5)), ("side", sample("grip", 1)),
        ("hand", sample("release", .5)), ("hand", sample("release", 1)),
        ("hand", sample("drop", .05)), ("body", sample("drop", .1)), ("body", sample("drop", .95)),
    ]
    shots = [(camera, seconds, "still") for camera, seconds in shots]
    if palm:
        for phase, fraction in (("open", .5), ("grip", .5), ("grip", 1), ("release", .5), ("release", 1)):
            shots.append(("palm", sample(phase, fraction), "still"))
    if fps:
        if source["sampleHz"] % fps or fps < 1:
            raise ValueError("The movie frame rate must divide the Editor sample rate")
        for camera, start, stop, chapter in (
            ("body", 0, handling["seconds"], "continuous"),
            ("hand", sample("open", 0), sample("grip", 1), "grip"),
            ("hand", sample("release", 0), min(sample("drop", .25), sample("drop", 0) + .3), "release"),
        ):
            shots.extend((camera, i / fps, chapter) for i in range(round(start * fps), round(stop * fps)))
    return shots


def compare_playback(source, state):
    # Compare exact time samples in WebGL against the imported clip in the Editor.
    index = state["time"] * source["sampleHz"]
    if abs(index - round(index)) > .001:
        return
    i = round(index)
    errors = {}
    for key, tolerance in (("opening", .001), ("distance", .0001)):
        errors[key] = abs(source[key][i] - state[key])
        if not math.isfinite(errors[key]) or errors[key] > tolerance:
            raise ValueError(f"WebGL {key} differs from Unity Editor at frame {i}")
    if source.get("articulated"):
        bones = source["fingerBones"]
        if state.get("fingerBones") != bones or len(state.get("flexion", [])) != len(bones):
            raise ValueError("The player is missing the imported finger rig")
        for k, angle in enumerate(state["flexion"]):
            reference = source["flexion"][i * len(bones) + k]
            delta = abs(reference - angle)
            if not math.isfinite(delta) or delta > .02:
                raise ValueError(f"WebGL {bones[k]} differs from Unity Editor at frame {i}")
            errors["degrees"] = max(errors.get("degrees", 0.), delta)
    return errors


def read_frame(page):
    # A paused WebGL player can have valid animation telemetry before the
    # framebuffer has been presented. Retry the same pose, never a nearby time.
    for attempt in range(4):
        data = page.evaluate("""() => new Promise(resolve => requestAnimationFrame(() =>
            requestAnimationFrame(() => resolve(canvas.toDataURL("image/png").split(',')[1]))))""")
        pixels = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(pixels)) as picture:
            if any(low != high for low, high in picture.convert("RGB").getextrema()):
                return pixels, attempt
    raise RuntimeError("Unity WebGL returned four blank frames at the same pose")


def run(args):
    web = args.web.resolve(strict=True)
    name = args.name
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError("Expected a local model name")
    source = json.loads((web/"models"/(name+".json")).read_text(encoding="utf-8-sig"))
    with (web/"models"/(name+".bundle")).open("rb") as stream:
        if not source["passed"] or hashlib.file_digest(stream, "sha256").hexdigest() != source["bundleSha256"]:
            raise ValueError("Missing or stale Editor evidence")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    handler = functools.partial(LocalFiles, directory=web)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as api:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        browser = api.chromium.launch(headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        try:
            page = browser.new_page(viewport={"width": args.width, "height": args.height})
            page.on("console", lambda msg: print(msg.type, msg.text[:500], flush=True))
            page.on("pageerror", lambda msg: print("PAGE ERROR", str(msg)[:500], flush=True))
            page.on("dialog", lambda d: (print("DIALOG", d.message[:500], flush=True), d.dismiss()))
            url = f"http://127.0.0.1:{server.server_port}/index.html?asset=models/{name}.bundle&embed=1&capture=1"
            page.goto(url)
            page.wait_for_function("typeof reading !== 'undefined' && ['ready','error'].includes(reading.status)", timeout=120000)
            state = page.evaluate("reading")
            if state["status"] != "ready":
                raise RuntimeError(state["error"])
            page.evaluate("send('pause')")
            frames = timeline(args.handling, source, args.fps, args.palm) if args.handling else []
            frames.extend((camera, float(t), "still") for camera, t in args.frame or [])
            if not frames and not args.view:
                frames = [(camera, 0., "still") for camera in ("body", "hand", "side", "face", "rear")]
            views = [None] * len(frames)
            for camera, t, yaw, pitch, zoom in args.view or []:
                view = dict(yaw=float(yaw), pitch=float(pitch), zoom=float(zoom))
                if not all(math.isfinite(v) for v in view.values()) or not .18 <= view["zoom"] <= 5.:
                    raise ValueError("Expected finite angles and zoom between 0.18 and 5")
                views.append(view)
                frames.append((camera, float(t), "inspection"))
            report = dict(unity=source["unity"], source=source["sourceSha256"], bundle=source["bundleSha256"],
                          fps=args.fps, frames=[], exact_samples=0, peak_errors={}, visual_approval=False)
            current = None
            for i, (camera, t, chapter) in enumerate(frames):
                seconds = float(t)
                if camera not in {"body", "face", "rear", "hand", "palm", "side"} or not 0 <= seconds <= state["duration"] + .0001:
                    raise ValueError("Invalid camera or time")
                if camera != current or views[i]:
                    page.evaluate("camera => send('camera',camera)", camera)
                    current = camera
                if views[i]:
                    page.evaluate("""v => { send('orbit',0,v.yaw,v.pitch); send('zoom',v.zoom) }""", views[i])
                page.evaluate("t => send('seek',t)", seconds)
                page.wait_for_function("""([camera,t]) => reading.status === 'ready' && !reading.playing &&
                    reading.camera === camera && Math.abs(reading.time - t) < 1e-4""", arg=[camera, seconds])
                file = out/f"{i:03d}-{camera}.png"
                pixels, retries = read_frame(page)
                file.write_bytes(pixels)
                entry = page.evaluate("reading")
                if entry["playing"] or entry["camera"] != camera or abs(entry["time"] - seconds) > .0001:
                    raise RuntimeError("Player pose changed during capture")
                errors = compare_playback(source, entry)
                if errors is not None:
                    report["exact_samples"] += 1
                    for key, diff in errors.items():
                        report["peak_errors"][key] = max(report["peak_errors"].get(key, 0.), diff)
                print(file.name, entry, flush=True)
                report["frames"].append(dict(file=file.name, chapter=chapter, view=views[i],
                    retries=retries, sha256=hashlib.sha256(pixels).hexdigest(), **entry))
                if i + 1 == len(frames) or chapter != frames[i + 1][2]:
                    (out/(chapter+".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
            (out/"web.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        finally:
            browser.close()
            server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("name")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--frame", nargs=2, action="append", metavar=("CAMERA", "SECONDS"))
    parser.add_argument("--view", nargs=5, action="append", metavar=("CAMERA", "SECONDS", "YAW", "PITCH", "ZOOM"),
                        help="Add an inspection relative to this camera preset, with orbit in degrees")
    parser.add_argument("--handling", type=Path, help="Capture a handling score using its matching handling.json")
    parser.add_argument("--palm", action="store_true", help="Also capture the wrist-relative view with a handling score")
    parser.add_argument("--fps", type=int, default=0, help="Also capture motion with the handling score")
    run(parser.parse_args())
