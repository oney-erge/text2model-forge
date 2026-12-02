"""Run an existing-mesh texture worker and preserve the master via exact UV transfer."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import time

from bake_surface import _config, _render_front_albedo, _review_board, _run_blender, _sha256, _write_json, MINIMUM_PAINT_DELTA
from text2model_forge import trace
from text2model_forge.sprites.bake import _run_blender as render_views
from trellis2_texture_worker import PINNED_MODEL_REVISION, PINNED_SOURCE_REVISION


def run_reference_surface(args, *, master: Path, baseline: Path, baked: Path, output: Path,
                          config_path: Path, repo: Path, blender: Path, prior_board_hash: str | None):
    if args.reference_image is None:
        raise ValueError("TRELLIS.2 texturing requires the approved concept cutout")
    try:
        worker_command = json.loads(args.texture_command)
    except json.JSONDecodeError as exc:
        raise ValueError("TRELLIS.2 texture command must be a JSON array of executable arguments") from exc
    if not isinstance(worker_command, list) or not worker_command or not all(isinstance(x, str) and x for x in worker_command):
        raise ValueError("Set stages.D8.trellis2_command to a nonempty array of executable arguments")
    spec = json.loads(args.asset_spec.read_text(encoding="utf-8")) if args.asset_spec else {}
    if spec.get("behavior") != "static":
        raise ValueError("TRELLIS.2 surface transfer is qualified for static masters only; choose the view painter")
    config_path.write_text(json.dumps(_config(args, output, baseline, baked, spec), indent=2) + "\n", encoding="utf-8")
    work = output / "work"
    render_views(str(blender), baseline, "render-views", config_path, work, repo, extra=("--beauty-only",))
    metadata = json.loads((work / "views.json").read_text(encoding="utf-8"))
    mesh = output / "trellis_input.glb"
    textured = output / "trellis_textured.glb"
    worker_report = output / "trellis_texture_worker.json"
    transfer_report = output / "texture_uv_transfer.json"
    _run_blender([str(blender), "--background", str(baseline), "--python-exit-code", "1", "--python",
                  str(repo / "adapters/export_texture_source.py"), "--", "--output", str(mesh)], work=output)
    command = [*worker_command, "--mesh", str(mesh), "--reference", str(args.reference_image.resolve()),
               "--output", str(textured), "--report", str(worker_report), "--seed", str(args.seed),
               "--resolution", str(args.trellis2_resolution), "--texture-size", str(args.trellis2_texture_size)]
    started = time.perf_counter()
    stdout_path, stderr_path = output / "texture_worker.stdout.log", output / "texture_worker.stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(command, stdout=stdout, stderr=stderr, text=True,
                                   timeout=args.timeout_seconds, check=False)
    trace.record("surface", "trellis2_existing_mesh", time.perf_counter() - started)
    if completed.returncode != 0:
        raise RuntimeError(f"TRELLIS.2 texturing failed ({completed.returncode}): "
                           + stderr_path.read_text(encoding="utf-8", errors="replace")[-3000:])
    report = json.loads(worker_report.read_text(encoding="utf-8"))
    hashes = report.get("model_hashes", {})
    required = ["texturing_pipeline.json"] + [f"ckpts/{name}.{extension}" for name in (
        "shape_enc_next_dc_f16c32_fp16", "tex_dec_next_dc_f16c32_fp16",
        "slat_flow_imgshape2tex_dit_1_3B_512_bf16", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
    ) for extension in ("json", "safetensors")]
    if (report.get("source_revision") != PINNED_SOURCE_REVISION or report.get("model_revision") != PINNED_MODEL_REVISION
            or report.get("input_sha256") != _sha256(mesh) or report.get("reference_sha256") != _sha256(args.reference_image)
            or not textured.is_file() or report.get("output_sha256") != _sha256(textured)
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(report.get("image_encoder_hashes", {}).get(key, "")))
                   for key in ("config.json", "model.safetensors"))
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(hashes.get(key, ""))) for key in required)):
        raise RuntimeError("TRELLIS.2 texture worker did not provide valid, hash-bound model and input provenance")
    _run_blender([str(blender), "--background", str(baseline), "--python-exit-code", "1", "--python",
                  str(repo / "adapters/transfer_textured_uv.py"), "--", "--textured-glb", str(textured),
                  "--output", str(baked), "--report", str(transfer_report)], work=output)
    transfer = json.loads(transfer_report.read_text(encoding="utf-8"))
    if transfer.get("automatic_gate_passed") is not True or transfer.get("output_sha256") != _sha256(baked):
        raise RuntimeError("The texture could not be transferred to the original mesh safely")
    verification = output / "verification"
    render_views(str(blender), baked, "render-views", config_path, verification, repo, extra=("--beauty-only",))
    board, metrics = _review_board(output, list(metadata["views"]), before_folder=work / "views",
                                   after_folder=verification / "views")
    albedo_front = _render_front_albedo(blender, baked, config_path, output, repo, list(metadata["views"]))
    failures = []
    if metrics["mean_absolute_paint_delta"] < MINIMUM_PAINT_DELTA:
        failures.append("paint_did_not_materially_change_surface")
    if metrics["maximum_alpha_mismatch_pixels"] != 0:
        failures.append("paint_changed_geometry_silhouette")
    result = {"schema_version": 1, "stage": "text2model_surface_master", "surface_backend": "trellis2_existing_mesh",
              "source_master": str(master), "source_master_sha256": _sha256(master),
              "semantic_baseline": str(baseline), "semantic_baseline_sha256": _sha256(baseline),
              "surface_master": str(baked), "surface_master_sha256": _sha256(baked),
              "review_board": str(board), "review_board_sha256": _sha256(board), "views": len(metadata["views"]),
              "atlases": [], "rejected_black_projection_atlases": [], "surface_storage": "uv_pbr_on_original_mesh",
              "projection_method": transfer["method"], "projection_metrics": transfer["objects"],
              "checkpoint": "microsoft/TRELLIS.2-4B", "checkpoint_sha256": hashes["ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors" if args.trellis2_resolution == 512 else "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors"],
              "controlnet": None, "controlnet_sha256": None, "model_provenance": report, "seed": args.seed,
              "workflow_run_signature": _sha256(worker_report), "image_metrics": metrics,
              "front_color_fidelity": {"status": "unavailable", "reason": "part-aware registration not yet qualified"},
              "albedo_front": str(albedo_front),
              "hard_failures": failures, "automatic_gate_passed": not failures,
              "human_approval_required": True, "human_approved": False}
    _write_json(output / "surface_validation.json", result)
    if prior_board_hash != result["review_board_sha256"]:
        for filename in ("qwen_surface_review.json", "qwen_surface_mediator.json", "human_review.md", "surface_appearance_review.json"):
            (output / filename).unlink(missing_ok=True)
    if failures:
        raise RuntimeError("surface gate failed: " + ", ".join(failures))
    return result
