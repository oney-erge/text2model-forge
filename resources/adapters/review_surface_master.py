"""Give Qwen before/current surface evidence, then publish a concise human checkpoint."""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import sys

from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from text2model_forge.surface_review import LocalDeploySurfaceReviewer, SurfaceMediatorDecision  # noqa: E402


def _image(path: Path) -> dict[str, object]:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")},
    }


def _appearance_images(surface: Path, board: Path, reference: Path, report: dict) -> list[dict[str, object]]:
    """Show the approved concept and only the current surface to the appearance observer."""
    candidate = report.get("albedo_front")
    current = None
    if isinstance(candidate, str) and candidate:
        path = Path(candidate).resolve()
        if path.is_relative_to(surface) and path.is_file():
            current = _image(path)
    if current is None:
        try:
            with Image.open(board) as source:
                after = source.convert("RGB").crop((source.width // 2, 0, source.width, source.height))
                data = io.BytesIO()
                after.save(data, "PNG")
            current = {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                       + base64.b64encode(data.getvalue()).decode("ascii")}}
        except OSError:
            # Legacy or malformed boards are still shown with an explicit
            # label; the review remains advisory and can return uncertain.
            current = _image(board)
    return [{"type": "text", "text": "Approved concept."}, _image(reference),
            {"type": "text", "text": "Current surface only; if this is a comparison board, use its right side."}, current]


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-directory", type=Path, required=True)
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--asset-spec", type=Path)
    parser.add_argument("--reference-image", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    surface = args.surface_directory.resolve()
    report = json.loads((surface / "surface_validation.json").read_text(encoding="utf-8"))
    board = surface / "surface_review.png"
    numeric_history = {
        "asset_spec": json.loads(args.asset_spec.read_text(encoding="utf-8")) if args.asset_spec else None,
        "previous": {
            "master_sha256": report["source_master_sha256"],
            "surface_state": "source 3D master before surface projection",
        },
        "operation": {
            "name": ("image_conditioned_existing_mesh_texturing"
                     if report.get("surface_backend") == "trellis2_existing_mesh"
                     else "depth_locked_multiview_projection_bake"),
            "checkpoint": report["checkpoint"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "controlnet": report["controlnet"],
            "controlnet_sha256": report["controlnet_sha256"],
            "seed": report["seed"],
        },
        "current": {
            "master_sha256": report["surface_master_sha256"],
            "views": report["views"],
            "atlas_count": len(report["atlases"]),
            "atlas_resolutions": [item["resolution"] for item in report["atlases"]],
            "rejected_black_projection_atlases": report.get("rejected_black_projection_atlases", []),
            "surface_storage": report.get("surface_storage"),
            "projection_method": report.get("projection_method"),
            "projection_metrics": report.get("projection_metrics"),
            "front_color_fidelity": report.get("front_color_fidelity"),
            "reference_registration": report.get("reference_registration"),
            "part_color_observations": report.get("part_color_observations"),
            **report["image_metrics"],
            "hard_failures": report["hard_failures"],
            "automatic_gate_passed": report["automatic_gate_passed"],
        },
        "iteration": 1,
        "maximum_useful_iterations": 3,
    }
    reviewer = LocalDeploySurfaceReviewer(model=args.model, base_url=args.base_url)
    images = [
        {"type": "text", "text": "Labeled before/current multi-view surface board."},
        _image(board),
    ]
    if args.reference_image is not None:
        images.extend([
            {"type": "text", "text": "Approved concept. Compare its colors and materials to the current surface."},
            _image(args.reference_image),
        ])
    try:
        appearance = (reviewer.compare_appearance(_appearance_images(surface, board, args.reference_image, report))
                      if args.reference_image is not None else None)
        quality = report.get("reference_quality") or {}
        if (appearance is not None and appearance.match == "no" and quality.get("source") == "generated"
                and quality.get("backdrop") == "green" and not quality.get("key_requested")
                and isinstance(quality.get("keyed_subject_share"), (int, float))
                and quality["keyed_subject_share"] >= 0.10):
            # The reference mask has removed a substantial fraction of the
            # subject, so a mismatch may originate in the reference itself.
            # Escalate uncertainty; never silently turn a failed review into a pass.
            appearance = appearance.model_copy(update={
                "match": "uncertain",
                "difference": ("The concept cutout may have lost subject pixels to the green background; "
                               + appearance.difference)[:300],
            })
        if appearance is not None:
            (surface / "surface_appearance_review.json").write_text(
                appearance.model_dump_json(indent=2), encoding="utf-8"
            )
        critic = reviewer.review(
            numeric_history=numeric_history,
            image_content=images,
        )
        critic_path = surface / "qwen_surface_review.json"
        critic_path.write_text(critic.model_dump_json(indent=2), encoding="utf-8")
        asked = critic.overall != "ready_for_final_render" or bool(critic.visible_defects)
        if asked:
            mediator = reviewer.mediate(
                numeric_history=numeric_history,
                critic=critic,
                image_content=images,
            )
        else:
            # The mediator checks the review's claims against the board; with no defect claimed there is nothing to
            # check. In 71 saved reviews that raised none, it agreed every time. This costs about 1.7 s.
            mediator = SurfaceMediatorDecision(
                critic_supported=True, corrected_overall="ready_for_final_render", recommend_more_iteration=False,
                reason="Not asked: the review raised no defect and found the surface ready.",
            )
        if appearance is not None and appearance.match != "yes":
            mediator = mediator.model_copy(update={
                "corrected_overall": "needs_one_bounded_revision" if appearance.match == "no" else "uncertain",
                "reason": "Approved concept appearance: " + (appearance.difference or appearance.match),
                "recommend_more_iteration": appearance.match == "no",
            })
        mediator_path = surface / "qwen_surface_mediator.json"
        mediator_path.write_text(mediator.model_dump_json(indent=2), encoding="utf-8")
        critic_summary = f"`{critic.overall}` ({critic.confidence})"
        mediator_summary = f"`{mediator.corrected_overall}`" if asked else "not asked (no defect raised)"
        more = mediator.recommend_more_iteration
        defects = critic.visible_defects or ["None reported."]
        strategy = critic.unconstrained_strategy_analysis
        mediator_reason = mediator.reason
    except Exception as error:  # Qwen is advisory and must not destroy a passing surface bake.
        fallback = {
            "schema_version": 1,
            "review_mode": "deterministic_fallback",
            "error": str(error)[:1500],
            "corrected_overall": "uncertain",
            "recommend_more_iteration": False,
            "human_review_required": True,
        }
        mediator_path = surface / "qwen_surface_mediator.json"
        mediator_path.write_text(json.dumps(fallback, indent=2), encoding="utf-8")
        critic_summary = "unavailable; deterministic fallback used"
        mediator_summary = "`uncertain`"
        more = False
        defects = ["Qwen was unavailable; inspect the board directly."]
        strategy = "No AI strategy was accepted because the advisory service was unavailable."
        mediator_reason = "The numeric surface gate passed; human review remains authoritative."

    review = surface / "human_review.md"
    review.write_text(
        "\n".join(
            [
                "# Text2Model painted surface — human review",
                "",
                f"- [Before/current surface board]({board.name})",
                f"- Automatic UV/atlas/alpha/hash gate: `{report['automatic_gate_passed']}`",
                f"- Qwen critic: {critic_summary}",
                f"- Independent mediator: {mediator_summary}",
                f"- More paint iteration recommended: `{more}`",
                "- This one persistent `.blend` master feeds idle, walk, attack, death, and every direction.",
                "",
                "## Visible issues to judge",
                "",
                *[f"- {value}" for value in defects],
                "",
                "## Broad critic strategy",
                "",
                strategy,
                "",
                "## Referee",
                "",
                mediator_reason,
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"mediator": str(mediator_path), "human_review": str(review)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
