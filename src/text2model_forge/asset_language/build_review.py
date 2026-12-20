"""Inspect the actual exported character in an independent CPU Blender import."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from .hand_fit import audit_grip
from .program import Program


def _blender():
    from ..config import load_local_config, worker_binding

    config = load_local_config()
    binding = worker_binding(config, "blender") if config else None
    command = binding.command_prefix[0] if binding and binding.command_prefix else "blender"
    executable = shutil.which(command)
    if not executable:
        raise ValueError("configure the Blender worker or provide --blender")
    return Path(executable)


def _json(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def _board(views, folder, frames, reasons):
    with Image.open(views) as comparison:
        comparison.thumbnail((1500, 1100), Image.Resampling.LANCZOS)
        board = Image.new("RGB", (1500, comparison.height + 486), "#161b22")
        board.paste(comparison, ((1500 - comparison.width) // 2, 0))
        y = comparison.height
    draw = ImageDraw.Draw(board)
    label = "BLOCKED   " + ", ".join(reasons) if reasons else "UNREVIEWED   Blender playback of exported GLB"
    draw.text((12, y + 6), label, fill="#ffe190", font=ImageFont.load_default(20))
    cell = board.width // len(frames)
    for index, frame in enumerate(frames):
        x = index * cell
        name = f"{frame['view'].capitalize()}   {frame['seconds']:.2f} s"
        if index == 3:
            name += "   peak sampled strain"
        draw.text((x + 10, y + 46), name, fill="white", font=ImageFont.load_default(17))
        with Image.open(folder / frame["file"]) as image:
            image.thumbnail((cell - 6, 400), Image.Resampling.LANCZOS)
            board.paste(image, (x + (cell - image.width) // 2, y + 74))
    board.save(folder / "review.png", compress_level=2)


def review_build(build: Path, output: Path, *, blender=None):
    """Validate the lineage, remeasure a grip and import the actual continuous clip."""
    started = perf_counter()
    receipt = _json(build / "build.json")
    program = Program.model_validate_json((build / "program.json").read_bytes())
    source = build / "asset.glb"
    asset = source.read_bytes()
    digest = hashlib.sha256(asset).hexdigest()
    if digest != receipt["asset_sha256"] or program.revision != receipt["revision"]:
        raise ValueError("the exported asset or program has changed since the build")
    review = _json(build / "review" / "review.json")
    board = build / "review" / "comparison.png"
    if (review["raw"]["sha256"] != receipt["source_sha256"]
            or review["image_sha256"] != receipt["image_sha256"]
            or hashlib.sha256(board.read_bytes()).hexdigest() != review.get("comparison_sha256")):
        raise ValueError("mismatched construction evidence")
    if output.exists():
        raise ValueError("use a new review folder")
    script = Path(__file__).resolve().parents[3] / "scripts" / "check_reference_playback.py"
    if not script.is_file():
        raise ValueError("run review-build from the source checkout with scripts/check_reference_playback.py")
    command = [
        str(blender or _blender()), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "12",
        "-P", str(script), "--", str(source.resolve()), "--clip", program.asset,
        "--duration", str(receipt["seconds"]), "--out", str(output.resolve()), "--quick-review",
    ]
    blockers = list(review["blockers"])
    grip = None
    for part in program.parts:
        if part.kind == "rigid_held":
            command.extend(["--prop", part.id, "--socket", part.socket])
            grip = audit_grip(program, asset, part)
            blockers.extend(grip["reasons"])
        if part.kind == "cloth":
            command.extend(["--cloth", part.id])
    try:
        process = subprocess.run(command, capture_output=True, timeout=180)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Blender review exceeded three minutes") from exc
    if process.returncode:
        raise ValueError("Blender review failed. " + (process.stdout + process.stderr)[-1200:].decode(errors="replace"))
    playback = _json(output / "playback.json")
    if playback["source_sha256"] != digest:
        raise ValueError("Blender sampled a different export")
    if playback["worst_body_edge_stretch_p99"] > receipt["deformation"]["limit"]:
        blockers.append("excessive body strain")
    if playback["max_body_floor_penetration_m"] > 0.002:
        blockers.append("floor penetration")
    _board(board, output, playback["frames"], blockers)
    result = {
        "status": "blocked" if blockers else "unreviewed", "blockers": blockers,
        "visual_approval": False, "asset_sha256": digest, "grip": grip, "playback": playback,
        "board": str(output / "review.png"), "elapsed_seconds": round(perf_counter() - started, 3),
    }
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
