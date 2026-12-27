"""Count local cache hits without starting workers or changing their receipts."""

from __future__ import annotations

from pathlib import Path

from ..settings import resolve_settings
from . import packing, sculpting


def _counts():
    return {stage: dict(reuse=0, new=0, unknown=0) for stage in ("drawings", "models", "sheets")}


def _part(program, part, folder, settings, geometry):
    before = sculpting._receipt(folder / "drawing.json")
    draw = sculpting.draw(program, part, folder, settings, comfy_url=None, dry_run=True)
    if draw.get("reused") and "refuted" not in draw:
        state, reason = "reuse", ""
    elif part.base and not (folder / "base" / "front.png").exists():
        state, reason = "unknown", "base drawing unavailable"
    elif not before:
        state, reason = "new", "no local drawing receipt"
    else:
        changed = next((k for k in ("seed", "prompt", "backdrop", "workflow_sha256") if before.get(k) != draw.get(k)), None)
        state, reason = ("new", f"drawing {changed} changed") if changed else ("unknown", "drawing needs checking")
    yield "drawings", state, reason
    if geometry and part.sculpt:
        if state != "reuse":
            yield "models", state, "depends on drawing"
        elif sculpting._modelled(part, folder, settings, dry_run=True).get("reused"):
            yield "models", "reuse", ""
        else:
            yield "models", "new", "geometry input, recipe or mesh missing or changed"


def _sheets(program, folder, art, previous, unchanged):
    manifest = packing._whole(folder / "sprites.json", packing._sheet_files)
    if not manifest:
        return "new", "missing sprite manifest or images"
    if manifest.get("revision") != program.revision:
        return "unknown", "program revision changed"
    if not unchanged or not previous or not manifest.get("made_from") or manifest["made_from"] != previous.get("sheets_of"):
        return "unknown", "inputs or sprite receipt need checking"
    if previous.get("made_of") != packing.made_of(program, art):
        return "unknown", "art, settings or Forge changed"
    return "reuse", ""


def estimate(programs, work: Path, stop_after: str):
    """Local jobs by part, before cross-program sharing, retries or a fresh cut of a drawing."""
    totals, details = _counts(), {}
    settings = resolve_settings()
    try:
        index = sculpting._receipt(work / "pack.json")
        previous = {m["name"]: m for m in index.get("members", [])}
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        previous = {}
    for name, program in programs.items():
        counts, reasons = _counts(), []
        art = work / "art" / name
        pieces = [p for p in program.parts if p.made]
        for part in pieces:
            if part.scan:
                continue
            geometry = stop_after != "drawings"
            try:
                jobs = list(_part(program, part, art / part.id, settings, geometry))
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
                jobs = [("drawings", "unknown", str(error))]
                if geometry and part.sculpt:
                    jobs.append(("models", "unknown", "depends on drawing"))
            for stage, state, reason in jobs:
                counts[stage][state] += 1
                if reason:
                    reasons.append(f"{part.id}: {reason}")
        if stop_after == "files" and set(packing.kinds(program)) & {"sprites", "still"}:
            count = sum(len((s.view or program.camera).sides) for s in program.sheets) or len(program.camera.sides)
            try:
                state, reason = _sheets(program, work / "sprites" / name, art if pieces else None,
                                        previous.get(name), not reasons and not any(p.scan for p in pieces))
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
                state, reason = "unknown", str(error)
            counts["sheets"][state] += count
            if reason:
                reasons.append(reason)
        details[name] = {**counts, "reasons": reasons}
        for stage, jobs in counts.items():
            for state, count in jobs.items():
                totals[stage][state] += count
    return totals, details
