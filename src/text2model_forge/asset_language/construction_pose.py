"""Reject cropped, crossed or occluded front construction poses before reconstruction."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..hashing import sha256_bytes, sha256_json
from .program import Program


def _supported(mask, x, y, tolerance):
    height, width = mask.shape
    return bool(mask[max(0, y - tolerance):min(height, y + tolerance + 1),
                     max(0, x - tolerance):min(width, x + tolerance + 1)].any())


def _coverage(mask, a, b, tolerance):
    """Fraction of a projected bone supported by nearby foreground pixels."""
    samples = np.rint(np.linspace(a, b, 33)).astype(int)
    hits = sum(_supported(mask, x, y, tolerance) for x, y in samples)
    return float(hits / len(samples))


def _clearance(mask, wrist, hand, hip, knee):
    """Measure a continuous transparent gap between the hand and the same-side hip or thigh."""
    gaps = []
    # An elbow can leave a large transparent hole above a hand resting on the
    # belt. Probe the wrist-to-fingers span itself, not the elbow-to-torso gap.
    for x, y in np.rint(np.linspace(wrist, hand, 13)).astype(int):
        fraction = np.clip((y - hip[1]) / max(1., knee[1] - hip[1]), 0., 1.)
        inner = round(hip[0] + fraction * (knee[0] - hip[0]))
        start, end = sorted((x, inner))
        background = ~mask[y, start:end + 1]
        edges = np.flatnonzero(np.diff(np.r_[False, background, False]))
        gaps.append(int((edges[1::2] - edges[::2]).max(initial=0)))
    return float(np.quantile(gaps, .2))


def _hand_silhouette(mask, wrist, distal):
    """Count visible strips across the hand. Overlapping digits can project as one strip."""
    axis = distal - wrist
    length = np.linalg.norm(axis)
    if length < 2:
        return {"samples": 0, "max_lobes": 0, "three_lobe_samples": 0}
    # The pose model's pinky and index points are proximal to the fingertips.
    # Look past them, sampling perpendicular to the projected hand direction.
    units = min(length, 96.)
    across = np.array([-axis[1], axis[0]])
    u = np.arange(round(.65 * units), round(2.7 * units)) / units
    v = np.arange(-round(1.15 * units), round(1.15 * units)) / units
    xy = wrist + u[:, None, None] * axis + v[None, :, None] * across
    x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    samples = np.zeros_like(valid)
    samples[valid] = mask[y[valid], x[valid]]
    counts = []
    for row in samples:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        widths = edges[1::2] - edges[::2]
        counts.append(np.count_nonzero(widths >= max(2, .06 * units)))
    return {
        "samples": len(counts),
        "max_lobes": int(max(counts)),
        "three_lobe_samples": int(np.count_nonzero(np.asarray(counts) >= 3)),
    }


def assess_pose(image_path, points, *, protected=()):
    """Check measured MediaPipe image landmarks against their exact RGBA cutout.

    This screen is for unarmed upright humanoids facing the camera. A pass
    establishes neither 3D separation nor a verified finger grasp.
    """
    data = Path(image_path).read_bytes()
    digest = sha256_bytes(data)
    blockers = []
    report = {"image_sha256": digest, "blockers": blockers, "sides": {}, "visual_approval": False}
    if not isinstance(points, dict) or points.get("image_sha256") != digest:
        blockers.append("image_mismatch")
        return report
    with Image.open(io.BytesIO(data)) as image:
        mask = np.asarray(image.convert("RGBA"))[:, :, 3] >= 128
    height, width = mask.shape
    report["size_px"] = [width, height]
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) < 2 or mask.all():
        blockers.append("invalid_cutout")
        return report
    extent = int(rows[-1] - rows[0] + 1)
    report["body_height_px"] = extent
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        blockers.append("cropped_body")

    for side in ("left", "right"):
        if f"{side}_eye" not in protected:
            continue
        try:
            x, y = points["eye_pixels"][f"{side}_iris"]
            if 0 <= x < width and 0 <= y < height and mask[int(y), int(x)]:
                continue
        except (KeyError, TypeError, ValueError):
            pass
        blockers.append("protected_eyes")
        break

    try:
        pose = np.array([
            (p["x"], p["y"], p["visibility"], p.get("presence", 1.))
            for p in points["pose"]
        ], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        blockers.append("invalid_pose")
        return report
    if (pose.shape != (33, 4) or not np.isfinite(pose).all()
            or (pose[:, 2:] > 1.).any() or (pose[:, 2:] < 0.).any()):
        blockers.append("invalid_pose")
        return report
    required = [7, 8, *range(11, 33)]
    uncertain = [i for i in required if min(pose[i, 2:]) < .5]
    outside = [i for i in required if not (0 <= pose[i, 0] < 1 - .5 / width
                                          and 0 <= pose[i, 1] < 1 - .5 / height)]
    report.update(uncertain_landmarks=uncertain, outside_landmarks=outside,
                  min_required_visibility=float(pose[required, 2].min()))
    if uncertain:
        blockers.append("uncertain_pose")
    if outside:
        blockers.append("cropped_landmarks")
        return report
    xy = pose[:, :2].clip(0., 1.) * [width, height]
    if any(xy[i, 0] <= xy[i + 1, 0] for i in (11, 15, 23, 27)):
        blockers.append("crossed_or_reversed_sides")

    # Allow a small detector offset at cuffs and feet. Long missing sections
    # are still rejected, even when every joint has a confident detection.
    tolerance = max(1, round(extent * .006))
    for offset, side in enumerate(("left", "right")):
        shoulder, elbow, wrist, pinky, index, thumb, hip, knee, ankle, heel, toe = xy[11 + offset::2]
        hand = (pinky + index + thumb) / 3
        upper, lower = shoulder - elbow, wrist - elbow
        denom = np.linalg.norm(upper) * np.linalg.norm(lower)
        angle = float(np.degrees(np.arccos(np.clip(upper @ lower / denom, -1., 1.)))) if denom else 0.
        chains = {
            "upper_arm": (shoulder, elbow), "forearm": (elbow, wrist),
            "hand": (wrist, hand), "thigh": (hip, knee), "shin": (knee, ankle),
            "heel": (ankle, heel), "foot": (ankle, toe),
        }
        coverage = {name: _coverage(mask, a, b, tolerance) for name, (a, b) in chains.items()}
        lengths = {name: float(np.linalg.norm(a - b) / extent) for name, (a, b) in chains.items()}
        gap = _clearance(mask, wrist, hand, hip, knee)
        issues = []
        if not (shoulder[1] < hip[1] < knee[1] < ankle[1]):
            issues.append("non_upright_pose")
        if min(coverage.values()) < .90:
            issues.append("occluded_chain")
        # A short gap at the socket itself can disappear into the mean
        # coverage of both adjacent bones.
        if not _supported(mask, *np.rint(wrist).astype(int), tolerance):
            issues.append("unsupported_wrist")
        # A foreshortened limb may project entirely onto the mask even
        # though the next joint cannot be localized along its length.
        if (min(lengths[k] for k in ("upper_arm", "forearm", "thigh", "shin")) < .03
                or lengths["hand"] < .015):
            issues.append("foreshortened_chain")
        if angle < 130.:
            issues.append("folded_arm")
        if gap < .01 * extent:
            issues.append("hand_torso_contact")
        report["sides"][side] = {
            "wrist_xy_px": wrist.tolist(),
            "wrist_visibility": float(pose[15 + offset, 2]),
            "elbow_angle_deg": angle,
            "chain_coverage": coverage,
            "projected_length_fraction": lengths,
            "silhouette": _hand_silhouette(mask, wrist, .5 * (pinky + index)),
            "hand_clearance_px": gap,
            "hand_clearance_fraction": gap / extent,
            "blockers": issues,
        }
        blockers.extend(issue for issue in issues if issue not in blockers)
    return report


def inspect_construction(directory: Path, landmarks: Path, *, program: Program | None = None,
                         landmarks_sha256: str | None = None) -> dict:
    """Screen one unarmed construct output before paying for 3D.

    Read the cutout from the caller's directory, never a path embedded in a
    receipt. The first screen records observation bytes. A replay can pin
    that digest to detect edits even when the underlying image is unchanged.
    """
    manifest_data = (directory / "construction.json").read_bytes()
    landmark_data = landmarks.read_bytes()
    manifest, points = json.loads(manifest_data), json.loads(landmark_data)
    if not isinstance(manifest, dict) or not isinstance(points, dict):
        raise ValueError("expected a construction record and pose_landmarks.py JSON object")
    protected = {name for part in program.parts for name in part.protect} if program else set()
    report = assess_pose(directory / "construction.png", points, protected=protected)
    report.update(schema_version=1, review_required=True, construction_sha256=sha256_bytes(manifest_data),
                  landmarks_sha256=sha256_bytes(landmark_data),
                  program_revision=program.revision if program else None)
    blockers = report["blockers"]
    assessment = manifest.get("assessment")
    workflow = manifest.get("workflow")
    if (manifest.get("schema_version") != 1 or manifest.get("backend") != "z_image_turbo"
            or manifest.get("status") != "needs_review"
            or not isinstance(assessment, dict) or assessment.get("hard_requirements_satisfied") is not True
            or not isinstance(workflow, dict) or not workflow or manifest.get("workflow_sha256") != sha256_json(workflow)):
        blockers.append("invalid_construction")
    if manifest.get("image_sha256") != report["image_sha256"]:
        blockers.append("construction_image_mismatch")
    if program and manifest.get("program_revision") != program.revision:
        blockers.append("program_mismatch")
    if landmarks_sha256 is not None and report["landmarks_sha256"] != landmarks_sha256:
        blockers.append("landmarks_mismatch")
    # The later depth fit needs a world-space prior for every pose landmark.
    try:
        world = np.asarray([(p["x"], p["y"], p["z"]) for p in points["pose_world"]], dtype=float)
        if world.shape != (33, 3) or not np.isfinite(world).all() or not np.ptp(world[:, 1]):
            blockers.append("invalid_pose_world")
    except (KeyError, TypeError, ValueError, OverflowError):
        blockers.append("invalid_pose_world")
    report["status"] = "blocked" if blockers else "needs_review"
    return report
