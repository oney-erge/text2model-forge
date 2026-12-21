"""Run one review-only TRELLIS reconstruction from a measured local construction."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from ..config import load_local_config, worker_binding
from ..external_worker import SubprocessWorkerAdapter
from ..hashing import sha256_bytes, sha256_file, sha256_json
from ..lineage import evaluate_research
from ..manifests import load_manifests
from ..model_installer import catalog_model
from ..registry import load_registry
from ..schemas import ArtifactLineage, ArtifactRecord, AssetStage, ExternalWorkerRequest, ReleaseEligibility
from ..settings import resolve_settings
from ..studio_comfy import z_image_turbo_workflow
from ..workers import WorkerManager
from .appearance_audit import _load as load_static_surface
from .construction_pose import inspect_construction
from .local_construction import _loopback, _prompt
from .program import Program
from .texture_regions import inspect as inspect_surface


WORKER = "trellis2.4b"
PIPELINE_TYPES = ("512", "1024", "1024_cascade", "1536_cascade")


def _seed(program: Program, record: dict, size: list[int]) -> int:
    """Check the reported seed against the actual sampler and the local D1 graph."""
    seed = record.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid construction seed")
    _loopback(str(record.get("comfy_url", "")))
    prompt, key = _prompt(program)
    # The image resolution and VAE tiling can change between machines.
    expected = {
        sha256_json(z_image_turbo_workflow(
            prompt=prompt, negative_prompt="", seed=seed, prefix="Text2ModelForge/construction",
            width=size[0], height=size[1], tiled_vae=tiled,
        ))
        for tiled in (False, True)
    }
    if (record.get("workflow_sha256") not in expected or record.get("prompt") != prompt
            or record.get("backdrop") != key):
        raise ValueError("construction workflow does not match program, image size or seed")
    return seed


def _environment(binding) -> dict[str, str]:
    # WorkerManager forwards an allowlist. Carry the guard into the launcher
    # explicitly so the installed hook attaches before the worker imports torch.
    env = dict(binding.environment)
    guard = Path(os.environ.get("GPU_GUARD_DIR", Path.home() / ".gpu_guard"))
    if (guard / "STOP").exists():
        raise RuntimeError("GPU guard STOP is active. Human review required before restarting GPU work.")
    if guard.is_dir() or "GPU_GUARD_DIR" in os.environ:
        env.update(GPU_SAFETY="1", GPU_GUARD_DIR=str(guard.resolve()))
    elif os.environ.get("GPU_SAFETY") == "1":
        env["GPU_SAFETY"] = "1"
    return env


def _submit(out: Path, request: ExternalWorkerRequest, manifest, timeout: float, report: dict):
    binding = worker_binding(load_local_config(), WORKER)
    if binding is None:
        raise ValueError(f"configure {WORKER} in config.local.toml before live reconstruction")
    adapter = SubprocessWorkerAdapter(
        WorkerManager(out, allowed_roots=[out]), manifest, binding.command_prefix,
        environment=_environment(binding),
    )
    response = adapter.execute(request, timeout_seconds=timeout)
    diagnostics = response.diagnostics
    report.update(worker_diagnostics=diagnostics, warnings=response.warnings)
    # Refuse an older binding which ignored the requested seed or safety options.
    for key, value in request.parameters.items():
        if key == "reserve_gib":
            if diagnostics.get(key, -1) >= value:
                continue
        elif diagnostics.get(key) == value:
            continue
        raise ValueError(f"worker did not confirm the requested {key}")
    if diagnostics.get("per_call_seed") is not True or diagnostics.get("low_vram") is not True:
        raise ValueError("worker did not confirm per-call seeding and low VRAM transfers")
    candidates = [
        Path(item.path).resolve(strict=True) for item in response.outputs
        if item.media_type == "model/gltf-binary" and item.role == "geometry_candidate"
    ]
    if len(candidates) != 1:
        raise ValueError("expected exactly one TRELLIS geometry candidate")
    path = candidates[0]
    data = path.read_bytes()
    # A texture alone says nothing about the presence of an old skin,
    # animation tracks, hidden nodes, or invalid triangle coordinates.
    texture, _ = inspect_surface(data, 0, 0)
    _, faces, materials, _ = load_static_surface(data)
    if any(material[-1] is None for material in materials):
        raise ValueError("expected embedded base color on all TRELLIS surfaces")
    return path, sha256_bytes(data), texture, len(faces)


def read_reconstruction(folder: Path, program: Program | None = None):
    """Read only a completed worker snapshot. Ignore absolute paths after a move."""
    root = folder.resolve(strict=True)
    report = json.loads((root / "reconstruction.json").read_bytes())
    if (report.get("schema_version") != 1 or report.get("geometry_backend") != WORKER
            or report.get("status") != "needs_review" or report.get("blockers") != []
            or report.get("visual_approval") is not False):
        raise ValueError("need a completed, unapproved reconstruction")
    image, pose, receipt = (root / "inputs" / name for name in
                            ("construction.png", "landmarks.json", "construction.json"))
    surface = root / WORKER / Path(report["source_path"]).name
    for item, key in ((image, "image"), (pose, "landmarks"), (receipt, "construction"), (surface, "source")):
        if not item.resolve(strict=True).is_relative_to(root):
            raise ValueError("reconstruction input outside its snapshot")
        if sha256_file(item) != report[f"{key}_sha256"]:
            raise ValueError(f"changed reconstruction {key}")
    construction = json.loads(receipt.read_bytes())
    if (report["source_lineage"]["artifact_sha256"] != report["source_sha256"]
            or report["input_artifact"]["sha256"] != report["image_sha256"]
            or construction["program_revision"] != report["program_revision"]):
        raise ValueError("inconsistent reconstruction lineage")
    if program:
        # A new swing, weapon or cloth part can reuse a body. Require the
        # same D1 prompt, backdrop and sampler for the edited program.
        _seed(program, construction, report["inspection"]["size_px"])
        report["build_revision"] = program.revision
    report.update(source_path=str(surface), image_path=str(image), landmarks_path=str(pose))
    return surface.read_bytes(), image, pose, report


def reconstruct(
    program: Program, construction: Path, landmarks: Path, out: Path, *,
    pipeline_type: str, faces: int, texture_size: int, cap_gib: float, reserve_gib: float,
    dry_run: bool = False,
) -> dict:
    """Validate a frozen D1 input before GPU work. A dry run needs no worker binding."""
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be a boolean")
    if pipeline_type not in PIPELINE_TYPES:
        raise ValueError(f"pipeline_type must be one of {PIPELINE_TYPES}")
    if any(type(n) is not int or n <= 0 for n in (faces, texture_size)):
        raise ValueError("faces and texture_size must be positive integers")
    if any(type(n) not in (float, int) or not math.isfinite(n) or n <= 0 for n in (cap_gib, reserve_gib)):
        raise ValueError("cap_gib and reserve_gib must be positive finite numbers")

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "inputs"
    snapshot.mkdir()
    image, pose, receipt = (snapshot / name for name in ("construction.png", "landmarks.json", "construction.json"))
    report = {
        "schema_version": 1, "status": "blocked", "geometry_backend": WORKER,
        "program_revision": program.revision, "review_required": True, "visual_approval": False,
        "image_path": str(image), "landmarks_path": str(pose), "image_sha256": None,
        "landmarks_sha256": None, "source_path": None, "source_sha256": None, "blockers": [],
    }

    def save():
        (out / "reconstruction.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        return report

    try:
        # Read only caller-selected files, never a path from the D1 receipt.
        for source, target in ((construction / image.name, image), (construction / receipt.name, receipt),
                               (landmarks, pose)):
            target.write_bytes(source.read_bytes())
        screen = inspect_construction(snapshot, pose, program=program)
        report.update(inspection=screen, blockers=list(screen["blockers"]))
        files = {"image_sha256": image, "landmarks_sha256": pose, "construction_sha256": receipt}
        hashes = {name: screen[name] for name in files}
        report.update(hashes)
        if report["blockers"]:
            return save()

        record = json.loads(receipt.read_bytes())
        seed = _seed(program, record, screen["size_px"])
        manifest = load_manifests()[WORKER]
        registry = load_registry()
        candidate = next((c for c in registry.candidates if c.candidate_id == manifest.capability.candidate_id), None)
        if (manifest.lifecycle not in {"available", "research_ready"}
                or manifest.license_gate == ReleaseEligibility.blocked
                or candidate is None or not candidate.research_allowed):
            raise ValueError("TRELLIS worker or research license is unavailable")
        concept = catalog_model("concept-z-image-turbo")
        # A catalog entry describes the expected files. It cannot attest to
        # the local model weights or assign ownership to the generated image.
        digest = hashes["image_sha256"]
        item_id = f"construction.{digest}"
        lineage = ArtifactLineage(
            artifact_id=item_id, artifact_sha256=digest, stage=AssetStage.concept.value,
            source_license_ids=[concept.license_name], source_license_status="review_required",
        )
        item = ArtifactRecord(
            artifact_id=item_id, sha256=digest, size_bytes=image.stat().st_size,
            media_type="image/png", stage=AssetStage.concept, blob_path=image.relative_to(out).as_posix(),
            created_at=datetime.now(timezone.utc), lineage=lineage,
            metadata={**hashes, "program_revision": program.revision, "workflow_sha256": record["workflow_sha256"],
                      "catalog_model": concept.model_id, "license_url": concept.license_url,
                      "reported_raw_sha256": record.get("raw_sha256")},
        )
        settings = resolve_settings()
        request = ExternalWorkerRequest(
            job_id=f"reconstruct.{digest}", run_id=f"program.{program.revision}",
            stage=AssetStage.geometry, operation_id="geometry.generate_from_rgba",
            inputs=[item], input_paths={item_id: str(image)}, output_directory=str(out / WORKER),
            device_policy=settings.get("studio.device_policy"),
            gpu_safety_margin_gb=settings.get("studio.gpu_safety_margin_gb"),
            parameters={"seed": seed, "pipeline_type": pipeline_type, "texture_size": texture_size,
                        "decimation_target": faces, "staged": True, "remesh": True,
                        "torch_cap_gib": cap_gib, "reserve_gib": reserve_gib},
        )
        report.update(
            status="dry_run" if dry_run else "requested", seed=seed, parameters=request.parameters,
            input_artifact=item.model_dump(mode="json"), candidate_id=candidate.candidate_id,
            candidate_license=candidate.license_id, candidate_license_url=candidate.license_url,
            worker_revision=manifest.pinned_revision, worker_license_gate=manifest.license_gate.value,
        )
        if dry_run:
            return save()
        save()
        path, sha, texture, triangles = _submit(
            out, request, manifest, settings.get("stages.D2.timeout_seconds"), report,
        )
        if any(sha256_file(p) != hashes[name] for name, p in files.items()):
            raise ValueError("reconstruction inputs changed during worker execution")
        geometry = ArtifactLineage(
            artifact_id=f"geometry.{sha}", artifact_sha256=sha, stage=AssetStage.geometry.value,
            parent_artifact_ids=[item_id], producer_candidate_ids=[candidate.candidate_id],
            source_license_ids=[candidate.license_id], source_license_status="review_required",
        )
        decision = evaluate_research(geometry.artifact_id, {item_id: lineage, geometry.artifact_id: geometry}, registry)
        if not decision.allowed:
            raise ValueError(" ".join(decision.reasons))
        report.update(
            status="needs_review", source_path=str(path), source_sha256=sha,
            base_color_sha256=texture, triangles=triangles, source_lineage=geometry.model_dump(mode="json"),
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
        report.update(status="blocked", blockers=[str(exc)])
    return save()
