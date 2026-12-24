"""Portable delivery bundle for a run: the asset, its approved concept, a run report and a hash manifest.

Everything inside refers to everything else by relative path, so the folder can be moved, zipped, committed or
opened on another machine. (The runtime manifests the pipeline writes while a run is in flight record absolute
machine-local paths; this is the form meant to leave the machine.)
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .action_labels import caption
from .autonomy import release_status, unverified_equipment_motion
from .requirements import summarize
from .run_policy import budget_report
from .run_report import build_run_report
from .studio_models import StudioEvidence, StudioRun
from .studio_store import StudioStore
from .studio_autonomy import evidence_iteration

BUNDLE_KIND = "text2model-forge.bundle"

# Absolute paths in worker error messages (some truncated mid-path) must not travel with a shared bundle.
_LOCAL_PATH = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:[\\/](?!/)[^\s\"'<>&;]*"
    r"|(?<![\w.:/])/(?:home|Users|root|mnt|tmp|var|opt|private)/[^\s\"'<>&;]*"
)


def _without_local_paths(text: str, workspace: Path) -> str:
    for form in sorted({str(workspace), workspace.as_posix()}, key=len, reverse=True):
        text = text.replace(form, "[workspace]")
    return _LOCAL_PATH.sub("[local path]", text)


# Where a deliverable GLB lives, best first. The first two are the validated, reimported delivery candidates; the
# last two are earlier-stage geometry and are only used (and labelled) when nothing was delivered.
_GLB_SOURCES = (
    ("D10", "final_runtime_glb", "delivered"),
    ("D9", "candidate_runtime_glb", "delivered"),
    ("D3", "candidate_geometry", "geometry_only"),
    ("D2", None, "geometry_only"),
)


class NothingToExport(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_deliverable(run: StudioRun) -> tuple[StudioEvidence, str, str]:
    """(evidence, stage id, "delivered" | "candidate" | "geometry_only") for the best GLB the run has produced. A D9 GLB
    whose stage did not pass (an animated character whose sprites failed) is a candidate, not a delivery."""
    for stage_id, role, quality in _GLB_SOURCES:
        for item in reversed(run.stage(stage_id).evidence):
            if item.media_type != "model/gltf-binary":
                continue
            if role is not None and item.metrics.get("role") != role:
                continue
            if (stage_id == "D9" and run.stage("D9").state != "approved") or (
                quality == "delivered" and unverified_equipment_motion(run)
            ):
                quality = "candidate"
            return item, stage_id, quality
    raise NothingToExport(f"{run.run_id} has not produced a GLB yet (stage {run.current_stage}, {run.state})")


def approved_concept(run: StudioRun) -> StudioEvidence | None:
    concept = run.stage("D1")
    picks = [item for item in concept.human_decisions if item.decision == "approve" and item.selected_evidence_id]
    if not picks:
        return None
    return next((item for item in concept.evidence if item.evidence_id == picks[-1].selected_evidence_id), None)


def _count_triangles(path: Path) -> int | None:
    try:
        import trimesh

        scene = trimesh.load(path, force="scene")
        return int(sum(len(mesh.faces) for mesh in scene.geometry.values() if hasattr(mesh, "faces")))
    except Exception:
        return None


def _generator_surface_receipt(store: StudioStore, run: StudioRun, glb: StudioEvidence) -> dict[str, Any] | None:
    """Identify the generator's body surface on this GLB, independent of any attached prop materials."""
    candidate = next((e for e in reversed(run.stage("D9").evidence)
                      if e.metrics.get("role") == "candidate_runtime_glb" and e.relative_path == glb.relative_path
                      and e.sha256 == glb.sha256), None)
    metrics = (candidate or glb).metrics
    surface = metrics.get("surface")
    if not surface and candidate and run.spec and run.spec.behavior == "deformable_animated":
        # Before the candidate recorded its surface, only a D9 event said which route succeeded. A basename
        # in that event may be shared by many D2 attempts. It cannot identify a specific input.
        iteration = evidence_iteration(candidate.evidence_id)
        for event in store.read_events(run.run_id):
            payload = event["payload"]
            if payload.get("stage_id") != "D9":
                continue
            if event["event_type"] == "stage_started":
                surface = "pending" if iteration is not None and payload.get("iteration") == iteration else None
            elif surface == "pending" and event["event_type"] == "generator_surface_used":
                surface = "generator"
    if surface != "generator":
        return None
    source_id = metrics.get("surface_source_evidence_id")
    digest = metrics.get("surface_source_sha256")
    details = {}
    if source_id or digest:
        source = next((e for e in run.stage("D2").evidence
                       if e.evidence_id == source_id and e.media_type == "model/gltf-binary"), None)
        if source is None or source.sha256 != digest or _sha256(store.artifact_path(run.run_id, source.relative_path)) != digest:
            raise ValueError("D2 surface no longer matches the generator input hash recorded at delivery")
        details = source.metrics
    # A worker may report a local model cache directory instead of a public model ID. Never export that path.
    diagnostics = {}
    for key in ("backend", "source_revision", "weights", "model_revision", "seed", "texture_size", "decimation_target", "remesh"):
        value = details.get(key)
        public_id = isinstance(value, str) and re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", value)
        diagnostics[key] = value if public_id or isinstance(value, (int, float)) else "unknown"
    return {"source_stage": "D2", "source_evidence_id": source_id, "source_sha256": digest,
            "selected_iteration": evidence_iteration(source_id) if source_id else None,
            "license_status": "not_evaluated", "scope": "character_body", "diagnostics": diagnostics}


def _requirement_record(run: StudioRun) -> dict[str, Any]:
    """How many of the user's requirements the last check confirmed, and which not: a delivery says so."""
    asked = summarize(run.requirements, run.stages)
    unmet = [row["requirement"] for row in asked if row["latest"] != "pass"]
    return {"asked": len(asked), "confirmed": len(asked) - len(unmet), "not_confirmed": unmet}


def _with_animations(store: StudioStore, run: StudioRun, destination: Path, files: list[dict[str, Any]], report: str) -> str:
    """A delivered character's animations, moving and labelled, copied beside the report and shown in it."""
    item = next((e for e in reversed(run.stage("D9").evidence) if e.metrics.get("role") == "delivery_manifest"), None)
    if item is None:
        return report
    manifest_path = store.artifact_path(run.run_id, item.relative_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return report
    named = {entry["name"]: entry for entry in manifest.get("action_labels") or []}
    figures = []
    for name, filename in sorted((manifest.get("animation_files") or {}).items(), key=lambda pair: (pair[0] != "request_1", pair[0])):
        source = manifest_path.parent / "animations" / Path(filename).name
        if not source.is_file():
            continue
        target = destination / "animations" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append({"path": f"animations/{source.name}", "sha256": _sha256(target), "bytes": target.stat().st_size})
        lines = "<br>".join(html.escape(line) for line in caption(named.get(name) or {"title": name}))
        figures.append(f'<figure style="margin:0;max-width:300px"><img src="animations/{source.name}" '
                       f'alt="{html.escape(name)}" width="288" height="288"><figcaption>{lines}</figcaption></figure>')
    if not figures:
        return report
    section = ('<section><h2>Animations</h2><div style="display:flex;flex-wrap:wrap;gap:16px">'
               + "".join(figures) + "</div></section>")
    return report.replace("</body>", section + "</body>", 1) if "</body>" in report else report + section


def export_bundle(store: StudioStore, run_id: str, destination: Path, *, glb_name: str = "asset.glb") -> dict[str, Any]:
    """Write the bundle to ``destination`` (created, or replaced if it holds a previous bundle) and return its manifest."""
    run = store.load(run_id)
    deliverable, source_stage, quality = find_deliverable(run)
    generated = _generator_surface_receipt(store, run, deliverable) if source_stage in ("D9", "D10") else None
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        if not (destination / "manifest.json").is_file():
            raise FileExistsError(f"{destination} is not empty and is not a previous bundle; choose another folder")
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    files: list[dict[str, Any]] = []

    def add(source: Path, relative: str) -> dict[str, Any]:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        entry = {"path": relative, "sha256": _sha256(target), "bytes": target.stat().st_size}
        files.append(entry)
        return entry

    glb_entry = add(store.artifact_path(run_id, deliverable.relative_path), glb_name)
    if glb_entry["sha256"] != deliverable.sha256:
        raise ValueError("Exported GLB no longer matches its recorded hash")
    triangles = _count_triangles(destination / glb_name)
    concept_entry = None
    concept = approved_concept(run)
    if concept is not None and concept.media_type.startswith("image/"):
        suffix = Path(concept.relative_path).suffix or ".png"
        concept_entry = add(store.artifact_path(run_id, concept.relative_path), f"concept{suffix}")

    def receipt_file(name: str, receipt: dict[str, Any]) -> str:
        portable = _without_local_paths(json.dumps(receipt, indent=2, sort_keys=True), store.workspace)
        path = destination / name
        path.write_text(portable, encoding="utf-8")
        files.append({"path": name, "sha256": _sha256(path), "bytes": path.stat().st_size})
        return name

    # D8 still supplied the rigged carrier when D9 replaced its paint. Keep that receipt separately.
    surface_provenance = None
    intermediate_repaint = None
    surface = run.stage("D8")
    selected = next((decision.selected_evidence_id for decision in reversed(surface.human_decisions)
                     if decision.decision == "approve" and decision.selected_evidence_id), None)
    selected_iteration = evidence_iteration(selected) if selected else None
    if quality in ("delivered", "candidate"):        # a painted model, reviewed or not, keeps its paint provenance
        receipts = [item for item in surface.evidence if item.metrics.get("role") == "texture_worker_receipt"]
        if selected_iteration is not None:
            receipts = [item for item in receipts if evidence_iteration(item.evidence_id) == selected_iteration]
        if receipts:
            item = receipts[-1]
            source = store.artifact_path(run_id, item.relative_path)
            if _sha256(source) != item.sha256:
                raise ValueError("Selected surface model provenance no longer matches its recorded hash")
            # A third-party worker may include local paths: retain the original
            # receipt's identity while removing local paths from the portable copy.
            receipt = json.loads(source.read_text(encoding="utf-8"))
            name = "intermediate-repaint.json" if generated else "surface-provenance.json"
            surface_provenance = {"file": receipt_file(name, receipt), "source_stage": "D8", "source_sha256": item.sha256,
                                  "selected_iteration": selected_iteration or evidence_iteration(item.evidence_id),
                                  "license_status": "not_evaluated"}
    if generated:
        intermediate_repaint = surface_provenance
        surface_provenance = {k: v for k, v in generated.items() if k != "diagnostics"}
        surface_provenance["file"] = receipt_file("surface-provenance.json", generated)

    # Evidence images the report shows, copied beside it so the report works offline.
    copied: dict[str, str] = {}
    for stage in run.stages:
        for item in [e for e in stage.evidence if e.media_type.startswith("image/")][-8:]:
            relative = f"evidence/{stage.stage_id.lower()}/{Path(item.relative_path).name}"
            if relative in copied.values():
                relative = f"evidence/{stage.stage_id.lower()}/{item.evidence_id}{Path(item.relative_path).suffix}"
            try:
                add(store.artifact_path(run_id, item.relative_path), relative)
            except FileNotFoundError:
                continue
            copied[item.relative_path] = relative
    report = build_run_report(run, lambda relative: copied.get(relative, ""))
    report = _with_animations(store, run, destination, files, report)
    (destination / "report.html").write_text(_without_local_paths(report, store.workspace), encoding="utf-8")
    report_entry = {"path": "report.html", "sha256": _sha256(destination / "report.html"), "bytes": (destination / "report.html").stat().st_size}
    files.append(report_entry)

    status = release_status(run)
    budget = budget_report(run.budgets, run.intended_use, triangles=triangles, glb_bytes=glb_entry["bytes"])
    spec = run.spec
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": BUNDLE_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run.run_id,
        "asset_id": spec.asset_id if spec else None,
        "title": run.title,
        "description": run.description,
        "asset_kind": spec.asset_kind if spec else None,
        "behavior": spec.behavior if spec else None,
        "intended_use": run.intended_use,
        "model": {
            "file": glb_name,
            "sha256": glb_entry["sha256"],
            "bytes": glb_entry["bytes"],
            "triangles": triangles,
            "source_stage": source_stage,
            "source_evidence_id": deliverable.evidence_id,
            "quality": quality,
        },
        "concept": {"file": concept_entry["path"], "sha256": concept_entry["sha256"]} if concept_entry else None,
        "report": "report.html",
        "requirements": _requirement_record(run),
        "approval": {
            "run_state": run.state,
            "final_approved": status["final_approved"],
            "final_approved_by": status["final_approved_by"],
            "ai_approved_stages": status["ai_approved_stages"],
            "needs_attention_stages": status["needs_attention_stages"],
            "release_eligible": status["release_eligible"],
            "release_confirmed_by": run.release_confirmed_by,
            "reason": status["reason"],
        },
        "budget": budget,
        "generator": {
            "source_revision": run.source_revision,
            "reviewer_model": run.model,
            "autonomy_level": run.autonomy.level,
            "optimizer_enabled": run.optimizer.enabled,
            "surface_provenance": surface_provenance,
            **({"intermediate_repaint": intermediate_repaint} if intermediate_repaint else {}),
        },
        "files": sorted(files, key=lambda item: item["path"]),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def verify_bundle(destination: Path) -> list[str]:
    """Problems found when re-hashing a bundle against its manifest (empty means intact)."""
    destination = Path(destination)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    for entry in manifest["files"]:
        path = destination / entry["path"]
        if Path(entry["path"]).is_absolute() or ".." in Path(entry["path"]).parts:
            problems.append(f"{entry['path']}: not a relative path inside the bundle")
        elif not path.is_file():
            problems.append(f"{entry['path']}: missing")
        elif _sha256(path) != entry["sha256"]:
            problems.append(f"{entry['path']}: hash does not match the manifest")
    return problems
