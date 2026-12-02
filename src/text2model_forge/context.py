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
    facts = {key: _small(context[key]) for key in ("findings", "anchors", "part_color_observations", "checklist",
                                                    "repairs", "budget") if context.get(key)}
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
