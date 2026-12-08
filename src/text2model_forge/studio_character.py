"""The Character Card in the Studio's first stage (docs/plan.md "Characters from words").

For a character or creature, D0 records who the brief describes: body plan, size, build, how it moves, what it holds,
the words that only change looks, and a motion sentence in the training vocabulary. The 9B writes the card
(``QwenStudioSupervisor.describe_character``); a keyword reader stands in when it cannot. The card is evidence, checked
against the compiled specification. It never adds a requirement: the user's checklist stays exactly what they said.
Its measured motion checks (``character_card.motion_checks``) wait for a motion model in D7, which today plays donor
clips.
"""
from __future__ import annotations

import json
from typing import Any

from .character_card import CharacterCard, fallback_card

CHARACTER_KINDS = ("character", "creature")


def spec_mismatches(card: CharacterCard, spec: Any) -> list[str]:
    """Where the card and the compiled specification disagree: a body plan the spec reads differently, or a held item
    the spec's equipment does not list."""
    out = []
    family = getattr(spec, "anatomy_family", None)
    humanlike = {"humanoid", "short_biped"}
    if family and not (card.family == family or (card.family == "humanoid" and family in humanlike)):
        out.append(f"the card reads a {card.family} body and the specification {family!r}")
    listed = " ".join(f"{getattr(e, 'equipment_id', '')} {getattr(e, 'category', '')} {getattr(e, 'description', '')}".lower()
                      for e in getattr(spec, "equipment", []) or [])
    for item in card.held_items:
        if item.category.lower() not in listed:
            out.append(f"the card holds a {item.category} ({item.hand}) that the specification does not list")
    return out


def build_card(qwen: Any, brief: str) -> tuple[CharacterCard, str, str]:
    """``(card, who wrote it, why the model did not)``: the 9B's card, else the keyword reader's."""
    describe = getattr(qwen, "describe_character", None)
    error = ""
    if callable(describe):
        try:
            return describe(brief), "model", ""
        except Exception as exc:  # the keyword reader never fails on a brief
            error = f"{type(exc).__name__}: {exc}"[:300]
    return fallback_card(brief), "keywords", error


class CharacterCardMixin:
    """D0's card, kept as evidence beside the requirements."""

    def _character_card(self, run: Any, qwen: Any, brief: str) -> None:
        if run.spec is None or run.spec.asset_kind not in CHARACTER_KINDS:
            return
        card, source, error = build_card(qwen, brief)
        mismatches = spec_mismatches(card, run.spec)
        path = self.store.run_root(run.run_id) / "D0_brief" / "character_card.json"  # type: ignore[attr-defined]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"card": card.model_dump(mode="json"), "written_by": source,
                                    "model_error": error or None, "mismatches": mismatches}, indent=2), encoding="utf-8")
        self.store.evidence(  # type: ignore[attr-defined]
            run, "D0", path, evidence_id="d0-character-card", label="The character, as read from your words",
            media_type="application/json",
            metrics={"selectable": False, "role": "character_card", "written_by": source, "mismatches": len(mismatches)},
        )
        self.store.event(run, "character_described", {  # type: ignore[attr-defined]
            "stage_id": "D0", "family": card.family, "archetype": card.archetype, "held_items": len(card.held_items),
            "written_by": source, "mismatches": mismatches[:6]})
