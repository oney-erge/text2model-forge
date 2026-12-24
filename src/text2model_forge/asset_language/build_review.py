"""Inspect the actual exported character in an independent CPU Blender import."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from ..paths import resource_root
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


def _cloth_verified(records, part, digest):
    """A successful simulation alone does not verify the assembled morph mesh."""
    if len(records) != 1:
        return False
    record = records[0]
    surface = record.get("surface_collision") or {}
    final = surface.get("post_export") or {}
    return (
        record.get("part") == part and record.get("sha256") == digest
        and surface.get("accepted_for_preview") is True
        and final.get("accepted_for_preview") is True
        and final.get("fps", 0) >= 240
        and final.get("samples", 0) >= record.get("frames", 0) > 0
        and final.get("frames_with_triangle_overlap") == 0
        and final.get("frames_with_self_contact") == 0
    )


def _board(views, folder, frames, reasons):
    with Image.open(views) as comparison:
        comparison.thumbnail((1500, 1100), Image.Resampling.LANCZOS)
        columns = min(4, len(frames))
        rows = (len(frames) + columns - 1) // columns
        board = Image.new("RGB", (1500, comparison.height + 50 + rows * 454), "#161b22")
        board.paste(comparison, ((1500 - comparison.width) // 2, 0))
        y = comparison.height
    draw = ImageDraw.Draw(board)
    label = "BLOCKED   " + ", ".join(reasons) if reasons else "UNREVIEWED   Blender playback of exported GLB"
    draw.text((12, y + 6), label, fill="#ffe190", font=ImageFont.load_default(20))
    cell = board.width // columns
    for index, frame in enumerate(frames):
        x = (index % columns) * cell
        top = y + 46 + (index // columns) * 454
        name = f"{frame['event']}   {frame['view']}   {frame['seconds']:.2f} s"
        draw.text((x + 10, top), name, fill="white", font=ImageFont.load_default(17))
        with Image.open(folder / frame["file"]) as image:
            image.thumbnail((cell - 6, 412), Image.Resampling.LANCZOS)
            board.paste(image, (x + (cell - image.width) // 2, top + 28))
    board.save(folder / "review.png", compress_level=2)


def review_build(build: Path, output: Path, *, blender=None, dense=False):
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
    if (review.get("input_kind") == "rigged-glb"
            and review.get("bound_sha256") != hashlib.sha256((build / "skinned.glb").read_bytes()).hexdigest()):
        raise ValueError("bind comparison belongs to a different imported skin")
    if output.exists():
        raise ValueError("use a new review folder")
    script = resource_root().parent / "scripts" / "check_reference_playback.py"
    if not script.is_file():
        raise ValueError("run review-build from the source checkout with scripts/check_reference_playback.py")
    command = [
        str(blender or _blender()), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "12",
        "-P", str(script), "--", str(source.resolve()), "--clip", program.asset,
        "--duration", str(receipt["seconds"]), "--out", str(output.resolve()), "--quick-review",
    ]
    phases, duration = program.motion_phases()
    if abs(duration - receipt["seconds"]) > 1e-5:
        raise ValueError("mismatched motion duration")
    peaks = {p["phase"]: p["peak_time_s"] for p in receipt["deformation"].get("phases", [])}
    schedule = [
        {"id": p.name, "action": p.intent.action, "rate": p.intent.rate, "start": p.start_fraction * duration,
         "end": p.end_fraction * duration, "peak": peaks.get(p.name, p.end_fraction * duration)}
        for p in phases
    ]
    if dense:
        command.extend(["--dense", "--sample-fps", "240"])
    requested = (receipt.get("walk_contacts") or {}).get("windows", [])
    if requested:
        contacts = build / "walk-contacts.json"
        if _json(contacts) != receipt["walk_contacts"]:
            raise ValueError("contact report changed after build")
        command.extend(["--contacts", str(contacts.resolve())])
    blockers = list(review["blockers"])
    from .timing import _unpack_glb

    hands = None
    doc = _unpack_glb(asset)[0]
    if any("fitted_hand" in primitive.get("extras", {})
           for mesh in doc["meshes"] for primitive in mesh["primitives"]):
        from .hand_contact import verify

        hands = verify(program, asset)
        if set(hands["hands"]) != {"hand_l", "hand_r"}:
            blockers.append("incomplete fitted hands")
        blockers.extend(hands["blockers"])
    if set(peaks) != {p.name for p in phases} or receipt["deformation"].get("status") != "all motion keys":
        blockers.append("missing full motion deformation evidence, rebuild this performance")
    if ({w["foot"] for w in requested} != {"foot_l", "foot_r"}
            and any(p.intent.action in {"walk", "swing", "jump"} for p in phases)):
        blockers.append("missing verified foot support")
    grip = None
    prop = socket = cape = None
    for part in program.parts:
        if part.kind == "rigid_held":
            prop, socket = part.id, part.socket
            command.extend(["--prop", part.id, "--socket", part.socket])
            grip = audit_grip(program, asset, part)
            blockers.extend(grip["reasons"])
            swings = {item["phase"]: item for item in grip.get("swings", [])}
            for phase in schedule:
                if phase["action"] == "swing":
                    phase["reach"] = swings[phase["id"]]["reach_time_s"]
        if part.kind == "cloth":
            cape = part.id
            command.extend(["--cloth", part.id])
            cloth = receipt.get("cloth") or []
            if not _cloth_verified(cloth, part.id, digest):
                blockers.append("missing verified cloth surface correction on the exported GLB")
    command.extend(["--schedule", json.dumps(schedule, separators=(",", ":"))])
    try:
        timeout = 120 + len(schedule) * 25 + (int(duration * 60) if dense else 0)
        process = subprocess.run(command, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Blender review exceeded {timeout} seconds") from exc
    if process.returncode:
        raise ValueError("Blender review failed. " + (process.stdout + process.stderr)[-1200:].decode(errors="replace"))
    playback = _json(output / "playback.json")
    if (playback["source_sha256"] != digest or playback.get("clip") != program.asset
            or (playback.get("prop"), playback.get("socket"), playback.get("cloth")) != (prop, socket, cape)):
        raise ValueError("Blender sampled a different export, clip or attachment")
    if [(p["phase"], p["action"]) for p in playback["phases"]] != [(p.name, p.intent.action) for p in phases]:
        raise ValueError("incomplete playback coverage")
    blockers.extend(playback["blockers"])
    if grip and (playback["max_grip_drift_m"] > .001 or playback["max_grip_angle_deg"] > .1):
        blockers.append("weapon detached during playback")
    if requested:
        windows = playback.get("walk_contacts") or {}
        covered = [{k: w[k] for k in ("foot", "start_s", "end_s")} for w in windows.get("windows", []) if w["samples"]]
        if covered != requested:
            raise ValueError("incomplete foot contact playback")
        if windows["max_slip_m"] > .003 or windows["max_clearance_error_m"] > .003:
            blockers.append("sliding or airborne planted foot")
    if playback["worst_body_edge_stretch_p99"] > receipt["deformation"]["limit"]:
        blockers.append("excessive body strain")
    if playback["max_body_floor_penetration_m"] > 0.002:
        blockers.append("floor penetration")
    _board(board, output, playback["frames"], blockers)
    result = {
        "status": "blocked" if blockers else "unreviewed", "blockers": blockers,
        "visual_approval": False, "asset_sha256": digest, "grip": grip, "playback": playback,
        "back_evidence": review.get("back_evidence", "unknown"),
        "shell": receipt.get("shell"), "hand_contact": hands,
        "post_export_cloth_collision": (
            (receipt["cloth"][0].get("surface_collision") or {}).get("post_export")
            if receipt.get("cloth") else None
        ),
        "independent_cloth_collision": "not sampled" if receipt.get("cloth") else "not applicable",
        "board": str(output / "review.png"), "elapsed_seconds": round(perf_counter() - started, 3),
    }
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
