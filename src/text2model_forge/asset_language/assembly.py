"""Derive an editable draft from D0 without inventing a new interpretation or a generated part."""

from __future__ import annotations

from ..articulation.sides import PROP_BONES
from ..studio_models import StudioAssetSpec
from .program import Piece, Program


def from_spec(spec: StudioAssetSpec) -> Program:
    """Project body and rigid equipment. The original spec remains authoritative for every other field."""
    if spec.behavior not in {"deformable_animated", "static"}:
        raise ValueError("articulated objects need explicit pivots and joints")
    pieces = [
        Piece(
            id="body",
            kind="skin" if spec.behavior == "deformable_animated" else "static",
            shape=spec.title,
            paint=", ".join(spec.materials),
        )
    ]
    for e in spec.equipment:
        if not e.rigid:
            raise ValueError(f"specify the simulation for {e.equipment_id}")
        pieces.append(
            Piece(
                id=e.equipment_id,
                kind="rigid_held" if e.category == "weapon" else "rigid_mounted",
                parent="body",
                socket=e.socket,
                shape=e.description,
                paint=", ".join(e.visual_requirements) or "inherit",
            )
        )
    return Program(version=1, asset=spec.asset_id, brief=spec.description, parts=pieces)


def inventory(spec: StudioAssetSpec, generated: list[dict], attached: list[dict]) -> list[dict]:
    """Rows describe what the builder produced. Attachment still needs a motion and contact test."""

    def index(rows):
        out = {}
        for row in rows:
            name = row.get("equipment_id")
            if name:
                if name in out:
                    raise ValueError("duplicate equipment ID")
                out[name] = row
        return out

    made, joined = index(generated), index(attached)
    rows = []
    for e in spec.equipment:
        if e.category not in {"weapon", "shield"}:
            continue
        expected = PROP_BONES.get((e.category, e.side))
        item = made.get(e.equipment_id, {})
        actual = joined.get(e.equipment_id, {})
        status = "missing"
        if expected is None:
            status = "unresolved_socket"
        elif item:
            status = "unattached"
            if (
                (actual.get("bone"), actual.get("mode")) == expected
                and item.get("sha256")
                and actual.get("sha256") == item["sha256"]
            ):
                status = "joined_unmeasured"
        rows.append(
            {
                "id": e.equipment_id,
                "socket": e.socket,
                "joint": expected[0] if expected else None,
                "description": e.description,
                "source_sha256": item.get("sha256"),
                "status": status,
            }
        )
    return rows
