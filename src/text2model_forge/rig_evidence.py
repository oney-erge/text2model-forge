"""Explain the limits of a proposed rig without treating a heuristic as a measurement of accuracy."""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field

from .schemas import StrictModel


class SurfaceAnchorEvidence(StrictModel):
    name: str
    distance: float = Field(ge=0, allow_inf_nan=False)
    distance_over_height: float = Field(ge=0, allow_inf_nan=False)


class RigEvidence(StrictModel):
    schema_version: Literal[1] = 1
    method: str
    height: float = Field(gt=0, allow_inf_nan=False)
    landmark_names: list[str]
    surface_anchors: list[SurfaceAnchorEvidence]
    finger_landmarks_present: bool
    limitations: list[str]
    assessment: Literal["needs_review"] = "needs_review"


def summarize_rig_evidence(contract: dict[str, Any], *, has_equipment: bool) -> RigEvidence:
    """Normalize recorded anchor distances and disclose what the contract does not establish.

    Distances describe the existing worker's proposals, not verified anatomical error. No
    uncalibrated numerical threshold here can pass or fail a rig.
    """
    height = float(contract["bounds"]["extents"][2])
    if not math.isfinite(height) or height <= 0:
        raise ValueError("rig evidence requires a finite positive height")
    names = sorted(str(name) for name in contract.get("landmarks", {}))
    fingers = any(any(digit in name.lower() for digit in ("finger", "thumb", "index", "pinky")) for name in names)
    anchors = []
    for name, item in sorted(contract.get("surface_landmarks", {}).items()):
        distance = float(item["proposal_distance"])
        anchors.append(SurfaceAnchorEvidence(name=name, distance=distance, distance_over_height=distance / height))
    method = str(contract.get("method", "unknown"))
    limitations = [
        "Surface proposal distances are not verified joint-location errors.",
        "This evidence does not establish skinning quality or motion correctness.",
    ]
    if "short_biped" in method:
        limitations.append("The landmark proposal uses short-biped proportions; other body families are not established.")
    if has_equipment:
        limitations.append("The bounds and surface proposals may include held equipment; ownership is not established.")
    if not fingers:
        limitations.append("No individual finger landmarks are recorded; finger-level placement is unverified.")
    return RigEvidence(method=method, height=height, landmark_names=names, surface_anchors=anchors,
                       finger_landmarks_present=fingers, limitations=limitations)
