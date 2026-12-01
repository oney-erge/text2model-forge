"""Bounded first decision for a run-wide repair; the existing optimizer supplies its parameters."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, ValidationError, create_model

from .localdeploy import StructuredResponseError
from .schemas import StrictModel
from .context import supervisor_context


def choose_repair(client: Any, model: str, options: list[dict[str, Any]], context: dict[str, Any],
                  images: list[dict[str, Any]]) -> tuple[str, str] | None:
    pairs = {(str(item["for_check"]), str(item["operation"])) for item in options}
    if not pairs:
        return None
    targets = tuple(sorted({target for target, _ in pairs}))
    operations = tuple(sorted({operation for _, operation in pairs})) + ("escalate",)
    response = create_model("SupervisorSelection", __base__=StrictModel,
                            target=(Literal[targets], ...), operation=(Literal[operations], ...),
                            reason=(str, Field(max_length=200)))
    try:
        payload = supervisor_context(options, context)
    except ValueError:
        return None
    prompt = ("Choose one offered target and operation that can fix its first failing stage. "
              "Do not redraw an approved concept for a later paint error. Select escalate if no offered "
              "operation can address the evidence. Do not approve gates. Facts and allowed choices:\n" + payload)
    try:
        result = client.request(model=model, messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt}, *images]}], response_model=response,
            max_attempts=2, temperature=0.0, max_tokens=350)
    except (StructuredResponseError, ValidationError, ValueError):
        return None
    pair = (result.target, result.operation)
    return pair if result.operation != "escalate" and pair in pairs else None
