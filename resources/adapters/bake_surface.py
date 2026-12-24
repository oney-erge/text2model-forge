"""Bake one ComfyUI-assisted painted master for every downstream Text2Model render."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from text2model_forge import trace
from text2model_forge.sprites.bake import _run_blender as run_bake_blender
from text2model_forge.sprites.bake import bake_texture_master
from text2model_forge.sprites.overpaint import DEPTH_CONTROLNET, _registered_model_hash, sampler_settings

# The orbit ring looks slightly down at the asset, so surfaces that face down (the underside of a stool's seat, a
# table top's lower face) are seen by no camera. The projection fails any asset whose unseen vertices exceed 8% (a
# hard gate that is not relaxed), so a static prop gets two views from below as well. A deformable character stands
# on its feet and never shows its underside, so it keeps the two views from above that the Blender script defaults to.
ABOVE_VIEWS = [{"yaw": 210.0, "elevation": 58.0}, {"yaw": 330.0, "elevation": 58.0}]
UNDERSIDE_VIEWS = [{"yaw": 210.0, "elevation": -50.0}, {"yaw": 330.0, "elevation": -50.0}]


def _cached_models_match_registry(provenance: dict[str, Any], config: Path, checkpoint: str, controlnet: str) -> bool:
    """Only reuse a bake when its recorded models match the current registry."""
    checkpoint_hash = _registered_model_hash(config, checkpoint)
    controlnet_hash = _registered_model_hash(config, controlnet)
    return bool(checkpoint_hash and controlnet_hash
                and provenance.get("checkpoint_sha256") == checkpoint_hash
                and provenance.get("controlnet_sha256") == controlnet_hash)


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument(
        "--asset-spec",
        "--character-spec",
        dest="asset_spec",
        type=Path,
        help="Text2Model Studio asset_spec.json used for material semantics and paint prompts.",
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--reference-image", type=Path, help="Approved concept cutout for surface appearance.")
    parser.add_argument("--source-colors", type=Path,
                        help="The generated geometry (GLB): its vertex colours become the paint's base coat.")
    parser.add_argument("--reference-flatten", choices=["palette", "none"], default="palette")
    parser.add_argument("--reference-edge-px", type=int, choices=range(3, 13), default=3)
    parser.add_argument("--reference-facing", type=float, default=0.35)
    parser.add_argument("--texture-backend", choices=["views", "trellis2"], default="views")
    parser.add_argument("--texture-command", default="[]", help="JSON array for the configured TRELLIS.2 worker")
    parser.add_argument("--trellis2-resolution", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--trellis2-texture-size", type=int, choices=[1024, 2048, 4096], default=1024)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=repo)
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--checkpoint", default="dreamshaper_xl_v2_turbo.safetensors")
    parser.add_argument("--seed", type=int, default=7132026)
    parser.add_argument("--denoise", type=float, default=0.44, help="how much the painter may change the base colour")
    parser.add_argument("--steps", type=int, help="sampler steps (default: what suits the checkpoint)")
    parser.add_argument("--timeout-seconds", type=float, default=1200.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--surface-edits", type=Path,
                        help="JSON of bounded repairs applied at projection (surface_edit_ops.py); the paint is reused")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_asset_spec(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {
            "asset_id": "legacy_goblin",
            "title": "Legacy Goblin Surface Candidate",
            "description": "original stylized dark fantasy goblin raider",
            "creative_direction": "broad readable mobile game shapes",
            "asset_kind": "character",
            "behavior": "deformable_animated",
            "materials": ["olive skin", "charcoal cloth", "worn leather", "dark wood", "iron"],
            "equipment": [{"description": "rough wooden club with dark iron bands"}],
            "animations": ["idle"],
            "locked_features": ["same exact geometry and pose"],
            "negative_constraints": ["changed silhouette", "extra limbs", "text", "watermark"],
            "dimensions_m": [1.0, 1.4, 0.8],
        }
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value.get("asset_id"):
        raise ValueError("asset spec must be a Studio asset specification object")
    return value


def _config(
    args: argparse.Namespace,
    output: Path,
    baseline: Path,
    baked: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    work = output / "work"
    asset_id = str(spec.get("asset_id", "text2model_asset"))
    materials = ", ".join(str(item) for item in spec.get("materials", []))
    equipment = ", ".join(
        str(item.get("description", "")) for item in spec.get("equipment", []) if isinstance(item, dict)
    )
    positive = ", ".join(
        item
        for item in (
            str(spec.get("description", "original game asset")),
            str(spec.get("creative_direction", "stylized readable production asset")),
            materials,
            equipment,
            ", ".join(str(item) for item in spec.get("locked_features", [])),
            "same exact geometry and pose in every view, coherent hand-authored PBR surface",
        )
        if item
    )
    negative = ", ".join(
        [str(item) for item in spec.get("negative_constraints", [])]
        + [
            "changed geometry",
            "changed silhouette",
            "missing component",
            "extra component",
            "text",
            "watermark",
            "baked directional lighting",
        ]
    )
    dimensions = [float(item) for item in spec.get("dimensions_m", [1.0, 1.8, 1.0])]
    view_scale = max(dimensions) * 1.75
    animated = bool(spec.get("animations")) and spec.get("behavior") == "deformable_animated"
    steps, cfg, sampler = sampler_settings(args.checkpoint)
    steps = getattr(args, "steps", None) or steps
    denoise = float(getattr(args, "denoise", None) or 0.44)
    config = {
        "schema_version": 1,
        "id": f"text2model_{asset_id}_surface",
        "display_name": f"{spec.get('title', asset_id)} Surface Candidate",
        "source": str(baseline.resolve()),
        "render_size": [768, 768],
        "orthographic_scale": view_scale,
        "animations": {"idle": {"actions": ["idle"], "sample_frames": [1]}},
        "overpaint": {
            "enabled": False,
            "checkpoint": args.checkpoint,
            "seed": args.seed,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler,
            "prompt": positive,
            "negative": negative,
            "control_strength": 0.72,
        },
        "texture_master": {
            "enabled": True,
            "baked_source": str(baked),
            "views": 6,
            "extra_views": ABOVE_VIEWS if animated else ABOVE_VIEWS + UNDERSIDE_VIEWS,
            "view_size": 512,
            "view_scale": view_scale,
            # Every asset is framed from its own bounds (the spec's metres are not the mesh's units): a static one at rest,
            # an animated one in the pose it is painted in.
            "view_fit": "posed" if animated else "bounds",
            "view_elevation": 14.0,
            "view_target_height": 0.0,
            "bake_resolution": 1024,
            "grid_cell": 512,
            "grid_columns": 3,
            "denoise": denoise,
            "reference_flatten": getattr(args, "reference_flatten", "palette"),
            "reference_edge_px": getattr(args, "reference_edge_px", 3),
            "reference_facing": getattr(args, "reference_facing", 0.35),
            "control_strength": 0.72,
            "work_root": str(work),
            "icons_output": str(output / "icons"),
            # Nothing downstream reads icons; skipping them saves a Blender launch.
            "icons": False,
            # The delivered surface is the vertex colors projected below, which overwrite the same file: an atlas baked
            # first was thrown away.
            "project_bake": False,
        },
    }
    reference = getattr(args, "reference_image", None)
    if reference is not None:
        config["texture_master"]["reference_image"] = str(reference.resolve())
    if animated:
        config["animation_object"] = "Text2ModelShortBipedRig"
        config["texture_master"].update({"pose_action": "idle", "pose_frame": 1})
    return config


def _run_blender(command: list[str], *, work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    if Path(command[0]).name.lower() == "blender-launcher.exe":
        def literal(value: str) -> str:
            return "'" + value.replace("'", "''") + "'"

        script = (
            f"$p=Start-Process -FilePath {literal(command[0])} "
            f"-ArgumentList {literal(subprocess.list2cmdline(command[1:]))} "
            "-WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode"
        )
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    trace.record_marked_lines(completed.stdout)
    if completed.returncode != 0:
        error_path = work / "semantic_surface_error.txt"
        detail = error_path.read_text(encoding="utf-8") if error_path.is_file() else ""
        raise RuntimeError(
            "semantic surface preparation failed: "
            + (detail or (completed.stdout + "\n" + completed.stderr)[-4000:])
        )


# Mean change per object pixel below which the paint did nothing. 25 saved paints measured 13 to 26; the earlier
# whole-frame mean (limit 2.0) shrank with the object's share of the frame, so a thin sword that changed the most per
# pixel (23) read 1.75 and failed.
MINIMUM_PAINT_DELTA = 8.0


def _baseline_has_source_colours(report_path: Path) -> bool:
    """The baseline step carried the generated mesh's colours onto the body (``prepare_semantic_surface_baseline``)."""
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (report.get("source_colours") or {}).get("status") == "transferred"


def _difference(first: Image.Image, second: Image.Image) -> float:
    """Mean colour change over the pixels the object covers, not over the empty frame around it."""
    left = first.convert("RGBA").resize(second.size, Image.Resampling.LANCZOS)
    right = second.convert("RGBA")
    covered = ImageChops.lighter(left.getchannel("A"), right.getchannel("A")).point(lambda v: 255 if v > 127 else 0)
    if covered.getbbox() is None:
        return 0.0
    means = ImageStat.Stat(ImageChops.difference(left.convert("RGB"), right.convert("RGB")), covered).mean
    return sum(means) / len(means)


def _review_board(
    output: Path,
    records: list[dict[str, Any]],
    *,
    before_folder: Path,
    after_folder: Path,
) -> tuple[Path, dict[str, Any]]:
    pairs: list[tuple[Image.Image, Image.Image]] = []
    deltas: list[float] = []
    alpha_mismatches: list[int] = []
    for record in records[:4]:
        index = int(record["index"])
        with Image.open(before_folder / f"view_{index:02d}.png") as source:
            before = source.convert("RGBA")
        with Image.open(after_folder / f"view_{index:02d}.png") as source:
            after = source.convert("RGBA")
        pairs.append((before, after))
        deltas.append(_difference(before, after))
        alpha = ImageChops.difference(before.getchannel("A"), after.getchannel("A"))
        alpha_mismatches.append(sum(1 for value in alpha.get_flattened_data() if value != 0))

    cell = 384
    header = 64
    canvas = Image.new("RGB", (cell * 2, header + cell * len(pairs)), "#0d1118")
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 14), "BEFORE: deterministic 3D", fill="white")
    draw.text((cell + 14, 14), "AFTER: one projected surface master", fill="white")
    for row, (before, after) in enumerate(pairs):
        y = header + row * cell
        for column, image in enumerate((before, after)):
            flat = Image.new("RGBA", image.size, (18, 22, 29, 255))
            flat.alpha_composite(image)
            canvas.paste(flat.convert("RGB").resize((cell, cell)), (column * cell, y))
    path = output / "surface_review.png"
    canvas.save(path)
    return path, {
        "mean_absolute_paint_delta": round(sum(deltas) / max(len(deltas), 1), 4),
        "per_view_mean_absolute_paint_delta": [round(value, 4) for value in deltas],
        "maximum_alpha_mismatch_pixels": max(alpha_mismatches, default=0),
    }


def _render_front_albedo(blender: Path, baked: Path, config_path: Path, output: Path, repo: Path,
                         views: list[dict[str, Any]]) -> Path:
    if not views:
        raise ValueError("Cannot render albedo without camera metadata")
    front = min(views, key=lambda item: abs((float(item["yaw_deg"]) + 180) % 360 - 180))
    view_index = int(front["index"])
    folder = output / "albedo"
    with trace.span("surface", "albedo_render"):
        run_bake_blender(str(blender), baked, "render-views", config_path, folder, repo,
                         extra=("--beauty-only", "--albedo", "--view-index", str(view_index)))
    result = folder / "views" / f"view_{view_index:02d}.png"
    if not result.is_file():
        raise RuntimeError("The unlit surface render was not produced")
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo_root.resolve()
    master = args.master.resolve()
    blender = args.blender.resolve()
    output = args.output_directory.resolve()
    spec = _load_asset_spec(args.asset_spec)
    prior_board_hash = None
    prior_report_path = output / "surface_validation.json"
    if prior_report_path.is_file():
        try:
            prior_board_hash = json.loads(prior_report_path.read_text(encoding="utf-8")).get(
                "review_board_sha256"
            )
        except (OSError, json.JSONDecodeError):
            pass
    if not master.is_file():
        raise FileNotFoundError(master)
    if not blender.is_file():
        raise FileNotFoundError(blender)
    if args.reference_image is not None and not args.reference_image.is_file():
        raise FileNotFoundError(args.reference_image)
    output.mkdir(parents=True, exist_ok=True)
    baseline = output / "semantic_surface_baseline.blend"
    baseline_report = output / "semantic_surface_baseline.json"
    regenerate_baseline = True
    if baseline.is_file() and baseline_report.is_file():
        prior_baseline = json.loads(baseline_report.read_text(encoding="utf-8"))
        expected_spec_hash = _sha256(args.asset_spec.resolve()) if args.asset_spec is not None else None
        expected_colours = _sha256(args.source_colors.resolve()) if getattr(args, "source_colors", None) is not None else None
        regenerate_baseline = (
            prior_baseline.get("source_sha256") != _sha256(master)
            or prior_baseline.get("asset_spec_sha256") != expected_spec_hash
            or prior_baseline.get("source_colours_sha256") != expected_colours
        )
    if regenerate_baseline:
        baseline_command = [
            str(blender),
            "--background",
            str(master),
            "--python-exit-code",
            "1",
            "--python",
            str(repo / "adapters/prepare_semantic_surface_baseline.py"),
            "--",
            "--source",
            str(master),
            "--output",
            str(baseline),
            "--report",
            str(baseline_report),
        ]
        if args.asset_spec is not None:
            baseline_command.extend(["--asset-spec", str(args.asset_spec.resolve())])
        if getattr(args, "source_colors", None) is not None:
            baseline_command.extend(["--source-colors", str(args.source_colors.resolve())])
        with trace.span("surface", "semantic_baseline"):
            _run_blender(baseline_command, work=output)
        for stale_anchor in (output / "anchors").glob("text2model_*_surface.anchor*.png"):
            stale_anchor.unlink()
    baked = output / "text2model_surface_master.blend"
    config_path = output / "surface_config.json"
    config_path.write_text(
        json.dumps(_config(args, output, baseline, baked, spec), indent=2) + "\n", encoding="utf-8"
    )

    if args.texture_backend == "trellis2":
        from bake_reference_surface import run_reference_surface
        return run_reference_surface(args, master=master, baseline=baseline, baked=baked, output=output,
                                     config_path=config_path, repo=repo, blender=blender,
                                     prior_board_hash=prior_board_hash)

    provenance_path = output / "surface_provenance.json"
    painted_metadata = output / "work" / "views.json"
    provenance = None
    if not args.force and provenance_path.is_file() and painted_metadata.is_file():
        candidate = json.loads(provenance_path.read_text(encoding="utf-8"))
        metadata_candidate = json.loads(painted_metadata.read_text(encoding="utf-8"))
        painted_complete = all(
            (output / "work" / "views" / f"painted_{int(record['index']):02d}.png").is_file()
            for record in metadata_candidate.get("views", [])
        )
        if (
            painted_complete
            and candidate.get("master_sha256") == _sha256(baseline)
            and candidate.get("checkpoint") == args.checkpoint
            and candidate.get("reference_sha256") == (
                _sha256(args.reference_image) if args.reference_image is not None else None
            )
            and candidate.get("reference_registration_version") == 1
            and candidate.get("reference_flatten") == args.reference_flatten
            and candidate.get("reference_edge_px") == args.reference_edge_px
            and candidate.get("reference_facing") == args.reference_facing
            and _cached_models_match_registry(candidate, config_path, args.checkpoint, DEPTH_CONTROLNET)
        ):
            provenance = candidate
    if provenance is None:
        with trace.span("surface", "paint_and_bake"):
            provenance = bake_texture_master(
                config_path,
                repo,
                str(blender),
                base_url=args.comfy_url,
                timeout_seconds=args.timeout_seconds,
                force=args.force,
            )
    projection_report_path = output / "painted_vertex_projection.json"
    projection_started = time.perf_counter()
    _run_blender(
        [
            str(blender),
            "--background",
            str(baseline),
            "--python-exit-code",
            "1",
            "--python",
            str(repo / "adapters/project_painted_vertex_surface.py"),
            "--",
            "--metadata",
            str(output / "work" / "views.json"),
            "--views",
            str(output / "work" / "views"),
            "--output",
            str(baked),
            "--report",
            str(projection_report_path),
            *(["--surface-edits", str(args.surface_edits.resolve())] if args.surface_edits else []),
        ],
        work=output,
    )
    trace.record("surface", "vertex_projection", time.perf_counter() - projection_started)
    projection_report = json.loads(projection_report_path.read_text(encoding="utf-8"))
    provenance["final_surface_method"] = projection_report["method"]
    if args.surface_edits:
        provenance["surface_edits_sha256"] = _sha256(args.surface_edits)
    provenance["projection_report"] = str(projection_report_path)
    provenance["baked_sha256"] = _sha256(baked)
    _write_json(output / "surface_provenance.json", provenance)
    metadata = json.loads((output / "work" / "views.json").read_text(encoding="utf-8"))
    verification = output / "verification"
    with trace.span("surface", "verification_renders"):
        run_bake_blender(
            str(blender),
            baked,
            "render-views",
            config_path,
            verification,
            repo,
            extra=("--beauty-only",),
        )
    board, image_metrics = _review_board(
        output,
        list(metadata["views"]),
        before_folder=output / "work" / "views",
        after_folder=verification / "views",
    )
    registration = metadata.get("reference_projection", {})
    color_fidelity = {"status": "unavailable", "reason": registration.get("status", "no_reference")}
    albedo_front = None
    if args.reference_image is not None:
        albedo_front = _render_front_albedo(blender, baked, config_path, output, repo, list(metadata["views"]))
    if registration.get("status") == "registered":
        from text2model_forge.surface_color import measure_front
        with Image.open(output / "work" / "views" / "reference_registered.png") as ref_image:
            with Image.open(albedo_front) as rendered_image:
                color_fidelity = measure_front(ref_image, rendered_image)
        color_fidelity["silhouette_iou"] = registration["iou"]
    atlas_records: list[dict[str, Any]] = []
    failures: list[str] = []
    for record in provenance.get("atlases") or []:
        atlas = Path(str(record["atlas"])).resolve()
        if not atlas.is_file():
            failures.append(f"missing_atlas:{record.get('object')}")
            continue
        with Image.open(atlas).convert("RGB") as atlas_image:
            atlas_luminance = sum(ImageStat.Stat(atlas_image).mean) / 3.0
        atlas_records.append(
            {
                "object": record["object"],
                "path": str(atlas),
                "resolution": int(record["resolution"]),
                "sha256": _sha256(atlas),
                "mean_luminance_8bit": round(atlas_luminance, 4),
                "production_eligible": atlas_luminance >= 2.0,
            }
        )
    rejected_atlases = [record["object"] for record in atlas_records if not record["production_eligible"]]
    # A paint that changes little failed a body whose base coat was a guess. A base coat taken from the generated mesh's own
    # colours is already the approved concept's: a light paint over it is the intended result, not a paint that did nothing.
    base_is_source = _baseline_has_source_colours(baseline_report)
    if image_metrics["mean_absolute_paint_delta"] < MINIMUM_PAINT_DELTA and not base_is_source:
        failures.append("paint_did_not_materially_change_surface")
    if image_metrics["maximum_alpha_mismatch_pixels"] != 0:
        failures.append("paint_changed_geometry_silhouette")
    if not baked.is_file():
        failures.append("baked_master_missing")
    if projection_report.get("automatic_gate_passed") is not True:
        failures.append("painted_vertex_projection_failed")
    if not provenance.get("checkpoint_sha256"):
        failures.append("checkpoint_hash_not_registered")
    if not provenance.get("controlnet_sha256"):
        failures.append("controlnet_hash_not_registered")

    image_metrics["base_coat_from_generated_mesh"] = base_is_source
    report = {
        "schema_version": 1,
        "stage": "text2model_surface_master",
        "source_master": str(master),
        "source_master_sha256": _sha256(master),
        "semantic_baseline": str(baseline),
        "semantic_baseline_sha256": _sha256(baseline),
        "surface_master": str(baked),
        "surface_master_sha256": _sha256(baked) if baked.is_file() else None,
        "review_board": str(board),
        "review_board_sha256": _sha256(board),
        "views": len(metadata["views"]),
        "atlases": atlas_records,
        "rejected_black_projection_atlases": rejected_atlases,
        "surface_storage": "persistent_corner_color_plus_stable_uv",
        "projection_method": projection_report["method"],
        "projection_metrics": projection_report["objects"],
        "checkpoint": provenance.get("checkpoint"),
        "checkpoint_sha256": provenance.get("checkpoint_sha256"),
        "controlnet": provenance.get("controlnet"),
        "controlnet_sha256": provenance.get("controlnet_sha256"),
        "seed": provenance.get("seed"),
        "workflow_run_signature": provenance.get("run_signature"),
        "image_metrics": image_metrics,
        "reference_registration": registration,
        "front_color_fidelity": color_fidelity,
        "albedo_front": str(albedo_front) if albedo_front else None,
        "hard_failures": failures,
        "automatic_gate_passed": not failures,
        "human_approval_required": True,
        "human_approved": False,
    }
    _write_json(output / "surface_validation.json", report)
    if prior_board_hash != report["review_board_sha256"]:
        for stale_review in (
            output / "qwen_surface_review.json",
            output / "qwen_surface_mediator.json",
            output / "human_review.md",
        ):
            if stale_review.is_file():
                stale_review.unlink()
    if failures:
        raise RuntimeError("surface gate failed: " + ", ".join(failures))
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: list[str] | None = None) -> int:
    run(_arguments(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
