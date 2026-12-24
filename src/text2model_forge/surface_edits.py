"""D8's bounded surface repairs as overrides, resolved against the D1 anchors (docs/plan.md N.4 item 5).

The optimizer's operations set only bounded numbers and the requirement they target:

* ``surface_recolor``: ``[{"requirement_id", "strength" 0.3-1.0, "tolerance" 5-40}]`` (``surface.recolor_part``);
* ``surface_exclude``: ``[{"requirement_id"}]`` (``surface.exclude_region``);
* ``surface_fill_hidden``: ``"symmetry"`` or ``"growth"`` (``surface.fill_hidden``).

``build_surface_edits`` turns them into the projection adapter's edits (``resources/adapters/surface_edit_ops.py``).
Each requirement's box and colour come from the hash-checked anchors of the selected concept, never from model
text. A requirement without a located anchor cannot be recoloured or excluded, and the edit is refused.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .anchors import ConceptAnchors
from .schemas import StrictModel

FILL_MODES = ("symmetry", "growth")
EDIT_KEYS = ("surface_recolor", "surface_exclude", "surface_fill_hidden")


class RecolorRequest(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=120)
    strength: float = Field(0.8, ge=0.3, le=1.0)
    tolerance: float = Field(18.0, ge=5.0, le=40.0)


class ExcludeRequest(StrictModel):
    requirement_id: str = Field(min_length=1, max_length=120)


class EditOverrides(StrictModel):
    surface_recolor: list[RecolorRequest] = Field(default_factory=list, max_length=3)
    surface_exclude: list[ExcludeRequest] = Field(default_factory=list, max_length=3)
    surface_fill_hidden: Literal["symmetry", "growth"] | None = None


def requested(overrides: dict[str, Any] | None) -> EditOverrides | None:
    """The edit overrides in ``overrides``, validated; None when there are none. Raises on a malformed one."""
    present = {key: overrides[key] for key in EDIT_KEYS if overrides and overrides.get(key) not in (None, [])}
    return EditOverrides.model_validate(present) if present else None


def build_surface_edits(edits: EditOverrides, anchors: ConceptAnchors | None) -> dict[str, Any]:
    """The adapter's edits: each targeted requirement's located anchor box and dominant colour."""
    located = {}
    for part in (anchors.parts if anchors else []):
        if part.status == "located" and part.box is not None:
            for requirement_id in part.requirement_ids:
                located.setdefault(requirement_id, part)
    out: dict[str, Any] = {"fill_hidden": edits.surface_fill_hidden or "mean", "recolor": [], "exclude": []}
    for item in edits.surface_recolor:
        part = located.get(item.requirement_id)
        if part is None or part.dominant_rgb is None:
            raise ValueError(f"{item.requirement_id} has no located anchor with a colour; it cannot be recoloured")
        out["recolor"].append({"requirement_id": item.requirement_id, "box": list(part.box), "rgb": list(part.dominant_rgb),
                               "strength": item.strength, "tolerance": item.tolerance})
    for item in edits.surface_exclude:
        part = located.get(item.requirement_id)
        if part is None:
            raise ValueError(f"{item.requirement_id} has no located anchor; its region cannot be excluded")
        out["exclude"].append({"requirement_id": item.requirement_id, "box": list(part.box)})
    return out


def anchored_requirements(anchors: ConceptAnchors | None, *, with_colour: bool = False) -> set[str]:
    """Requirement ids with a located anchor (and a colour, for recolouring): what the repairs can target."""
    return {requirement_id for part in (anchors.parts if anchors else [])
            if part.status == "located" and part.box is not None and (part.dominant_rgb is not None or not with_colour)
            for requirement_id in part.requirement_ids}
