"""Compact, role-specific model context built from recorded run facts."""
from __future__ import annotations

import json
from typing import Any


def _small(value: Any, *, depth: int = 0) -> Any:
    if isinstance(value, str):
        return value[:160]
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if depth >= 5:
        return str(value)[:80]
    if isinstance(value, dict):
        return {str(key)[:60]: _small(item, depth=depth + 1) for key, item in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_small(item, depth=depth + 1) for item in value[:8]]
    return str(value)[:80]


def supervisor_context(options: list[dict[str, Any]], context: dict[str, Any], *, max_chars: int = 4000) -> str:
    """Serialize complete choices and a bounded digest; never truncate JSON or invent facts."""
    choices = [{"for_check": str(item["for_check"])[:80], "operation": str(item["operation"])[:80]}
               for item in options]
    # Skills come by name and one-line description only (the body is loaded once one is chosen, N.4 item 5).
    facts = {key: _small(context[key]) for key in ("skills", "findings", "anchors", "part_color_observations",
                                                    "checklist", "repairs", "budget") if context.get(key)}
    payload = {"options": choices, "context": facts}

    def encode() -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)

    for removable in ("checklist", "repairs", "part_color_observations", "anchors"):
        if len(encode()) <= max_chars:
            return encode()
        facts.pop(removable, None)
    if len(encode()) > max_chars and "findings" in facts:
        facts["findings"] = [{key: item.get(key) for key in ("requirement_id", "kind", "owner", "earlier_stage")
                              if key in item} for item in facts["findings"] if isinstance(item, dict)]
    result = encode()
    if len(result) > max_chars:
        raise ValueError("Supervisor choices exceed the context budget")
    return result


# --------------------------------------------------------------------------- roles (plan N.4 item 7)
# One builder per role, each within a character budget. The observer never sees the brief (§5.2: it judges better
# without it); the planner sees the brief, the requirements and the anchors; the supervisor is above. The model
# call sites move onto these one at a time, each with a replay (plan N.7); until then they build their own text.

def observer_context(object_type: str, requirement: dict[str, Any], evidence: list[dict[str, Any]], *,
                     max_chars: int = 1500) -> str:
    """One requirement and the evidence chosen for it, for a look at the pictures: never the brief."""
    keep = ("id", "kind", "text", "subject", "value", "count", "side")
    payload = {"object": str(object_type)[:60], "requirement": {k: _small(requirement[k]) for k in keep if k in requirement},
               "evidence": [_small(item) for item in evidence]}
    for drop in range(len(payload["evidence"]), -1, -1):
        payload["evidence"] = payload["evidence"][:drop]
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) <= max_chars:
            return text
    raise ValueError("Observer context exceeds the budget even without evidence")


def planner_context(brief: str, requirements: list[dict[str, Any]], anchors: list[dict[str, Any]] | None = None, *,
                    max_chars: int = 4000) -> str:
    """The brief, every requirement (compact) and the concept anchors, for planning a correction."""
    rows = [{k: _small(item[k]) for k in ("id", "kind", "text", "subject", "value", "count", "side", "severity")
             if k in item} for item in requirements]
    marks = [{k: _small(item[k]) for k in ("subject", "requirement_ids", "status", "box", "dominant_rgb", "material")
              if k in item} for item in (anchors or [])]
    payload = {"brief": str(brief)[:1000], "requirements": rows, "anchors": marks}

    def encode() -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)

    while len(encode()) > max_chars and payload["anchors"]:
        payload["anchors"] = payload["anchors"][:-1]          # anchors go first; every requirement must stay
    if len(encode()) > max_chars:
        payload["brief"] = payload["brief"][:300]
    if len(encode()) > max_chars:
        raise ValueError("Planner context exceeds the budget with every requirement kept")
    return encode()
