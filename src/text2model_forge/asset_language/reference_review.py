"""Cheap visual rejection before pose, skin, motion, corrective shapes or cloth."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from .appearance_audit import audit_appearance
from .native_surface import surface_axes


# Conservative rejection heuristics for detailed upright characters at 640 px.
# No combination of these values establishes identity, art quality or approval.
LIMITS = {
    "min_silhouette_iou": 0.80,
    "min_reference_coverage": 0.90,
    "max_front_rgb_mae": 55,
    "min_front_detail_ratio": 0.40,
    "min_back_detail_ratio": 0.30,
}
REMEDY = {
    "vertex_color_only": "Use native textured D2 geometry. Keep front projection as a diagnostic draft.",
    "registration": "Check axes, camera, silhouette and whether the body includes equipment.",
    "front_color": "Check color space, front direction and construction image provenance.",
    "front_detail": "Inspect the face and clothing on the raw surface before any animation.",
    "back_detail": "Inspect rear reconstruction. Supply a registered rear view or replace the mesh.",
    "protected_eyes": "Check eye landmarks, orientation and whether a visor hides the face.",
    "missing_landmark": "A face point does not land on the visible surface. Recheck alignment.",
    "rear_registration": "Use an aligned rear image of the same unarmed body, facing away.",
    "rear_mismatch": "The actual rear texture differs substantially from the registered rear view.",
}


def _reasons(stage):
    reasons = []
    if (stage["silhouette_iou"] < LIMITS["min_silhouette_iou"]
            or stage["reference_coverage"] < LIMITS["min_reference_coverage"]):
        reasons.append("registration")
    if stage["front_rgb_mae"] is None or stage["front_rgb_mae"] > LIMITS["max_front_rgb_mae"]:
        reasons.append("front_color")
    for side in ("front", "back"):
        detail = stage[f"{side}_detail_ratio"]
        if detail is not None and detail < LIMITS[f"min_{side}_detail_ratio"]:
            reasons.append(f"{side}_detail")
    if stage["observed_landmarks"] < stage["total_landmarks"]:
        reasons.append("missing_landmark")
    if not stage["back_visible_pixels"]:
        reasons.append("back_detail")
    return reasons


def _board(images, rows, reasons):
    """All views come from decoded GLBs. Keep the same projected scale per row."""
    width, height = images["reference"].size
    header = 45
    gap = 5
    board = Image.new("RGB", (4 * (width + gap) + gap, header + len(rows) * (height + 34)), "#161b22")
    draw = ImageDraw.Draw(board)
    title = "BLOCKED   " + ", ".join(reasons) if reasons else "UNREVIEWED   Check face, hands, silhouette and back"
    draw.text((10, 10), title, fill="#ffb7a1" if reasons else "#ffe190", font=ImageFont.load_default(18))
    for i, row in enumerate(rows):
        y = header + i * (height + 34)
        for col, (name, label) in enumerate(row):
            x = gap + col * (width + gap)
            draw.text((x + 5, y), label, fill="white", font=ImageFont.load_default(16))
            view = images[name].copy()
            view.thumbnail((width, height))
            board.paste(view, (x + (width - view.width) // 2, y + 25))
    return board


def inspect_reference(source: bytes, image_path: Path, output: Path, *, projected=None,
                      front_axis=None, up_axis=None, points=None, provenance=None,
                      protected=(), back_image=None, refine=None):
    """Never mutate a source or treat an old visual report as authority for a new build."""
    started = perf_counter()
    if output.exists():
        raise FileExistsError("use a new review folder")
    native, front, up = surface_axes(source, front_axis, up_axis)
    image_bytes = image_path.read_bytes()
    image_sha = hashlib.sha256(image_bytes).hexdigest()
    if provenance and (provenance["image_sha256"] != image_sha
                       or provenance["source_sha256"] != hashlib.sha256(source).hexdigest()):
        raise ValueError("Studio sources changed after verification")
    if points and points.get("image_sha256") != image_sha:
        raise ValueError("pose observations must identify the exact construction image")
    rear_bytes = back_image.read_bytes() if back_image else None
    if rear_bytes is not None:
        with Image.open(io.BytesIO(image_bytes)) as front_view, Image.open(io.BytesIO(rear_bytes)) as rear_view:
            if (front_view.size == rear_view.size and
                    front_view.convert("RGBA").tobytes() == rear_view.convert("RGBA").tobytes()):
                raise ValueError("a copy of the front is not a rear reference")
    eyes = (points or {}).get("eye_pixels", {})
    repairs = []
    if refine:
        from .registered_paint import refine_view

        if projected or not native or (front, up) != ("+z", "+y"):
            raise ValueError("refine needs a native +Z-front Y-up source without --projected")
        if refine in {"back", "both"} and not back_image:
            raise ValueError("rear repair needs a separate --back-image")
        if refine not in {"front", "back", "both"}:
            raise ValueError("unknown detail view")
        for view in (("front", "back") if refine == "both" else (refine,)):
            reference = image_bytes if view == "front" else rear_bytes
            with Image.open(io.BytesIO(reference)) as image:
                projected, repair = refine_view(projected or source, image, view=view)
            repairs.append(repair)
    with Image.open(io.BytesIO(image_bytes)) as image:
        report, images = audit_appearance(
            source, image, projected, front_axis=front, up_axis=up, landmarks=eyes
        )
    rows = []
    blockers = [] if native else ["vertex_color_only"]
    for part, label in (("raw", "Reconstruction"), ("projected", "Exported paint")):
        if part not in report:
            continue
        rows.append([("reference", "Construction image")] + [
            (f"{part}_{side}", f"{label}   /   {side}") for side in ("front", "side", "back")
        ])
        stage = report[part]
        stage["warnings"] = _reasons(stage)
        # A real, registered rear observation outranks a front/back contrast
        # proxy. Retain every warning on its own stage for comparison.
        if part != "raw" or not repairs:
            blockers.extend(
                reason for reason in stage["warnings"]
                if not (reason == "back_detail" and back_image and stage["back_visible_pixels"])
            )
        for side in ("left", "right"):
            if f"{side}_eye" in protected and not stage["landmarks"].get(f"{side}_iris", {}).get("visible"):
                blockers.append("protected_eyes")

    if rear_bytes is not None:
        opposite = ("-" if front[0] == "+" else "+") + front[1]
        with Image.open(io.BytesIO(rear_bytes)) as rear:
            comparison, rear_views = audit_appearance(
                projected or source, rear, front_axis="-z" if projected else opposite,
                up_axis="+y" if projected else up,
            )
        report["rear"] = comparison["raw"]
        report["rear_image_sha256"] = hashlib.sha256(rear_bytes).hexdigest()
        for key, value in rear_views.items():
            images["rear_" + key] = value
        rows.append([("rear_reference", "Rear reference"), ("rear_raw_front", "Reconstruction   /   rear")])
        warnings = _reasons(report["rear"])
        if "registration" in warnings:
            blockers.append("rear_registration")
        if "front_color" in warnings or "front_detail" in warnings:
            blockers.append("rear_mismatch")
        report["reference_views"].append("back")

    blockers = list(dict.fromkeys(blockers))
    output.mkdir(parents=True, exist_ok=False)
    if repairs:
        (output / "refined.glb").write_bytes(projected)
    _board(images, rows, blockers).save(output / "comparison.png", compress_level=1)
    # Save magnified registered eye patches without using input labels as filenames.
    if eyes:
        for i, name in enumerate(eyes):
            labels = ["reference", "raw"] + (["projected"] if projected else [])
            strip = Image.new("RGB", (160 * len(labels), 160))
            for j, label in enumerate(labels):
                strip.paste(images[f"{label}_{name}"].resize((160, 160)), (160 * j, 0))
            strip.save(output / f"landmark-{i:02}.png")
    report.update(
        status="blocked" if blockers else "unreviewed",
        blockers=blockers, next_steps=[REMEDY[key] for key in blockers],
        thresholds=LIMITS, front_axis=front, up_axis=up, image_sha256=image_sha, repairs=repairs,
        surface_method="native_pbr" if native else "vertex_color",
        back_evidence="registered rear comparison" if back_image else "inferred, no rear reference",
        provenance=provenance or {"status": "external files, origin unverified"},
        visual_approval=False, elapsed_seconds=round(perf_counter() - started, 3),
        comparison_sha256=hashlib.sha256((output / "comparison.png").read_bytes()).hexdigest(),
        comparison=str(output / "comparison.png"),
    )
    (output / "review.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    return report
