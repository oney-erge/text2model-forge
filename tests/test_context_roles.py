"""Role-specific model context (docs/plan.md N.4 item 7): the observer never sees the brief; budgets hold."""

import json

import pytest

from text2model_forge.context import observer_context, planner_context

REQUIREMENT = {"id": "req_color_shield_blue", "kind": "color", "text": "a blue shield", "subject": "shield",
               "value": "blue", "source": "a knight with a blue shield and a red cape"}


def test_the_observer_sees_one_requirement_and_its_evidence_but_never_the_brief() -> None:
    text = observer_context("character", REQUIREMENT, [{"crop": "shield.png", "lab": [40, 10, -50]}] * 3)
    payload = json.loads(text)
    assert payload["requirement"]["id"] == "req_color_shield_blue" and "source" not in payload["requirement"]
    assert "red cape" not in text and "brief" not in payload
    tight = json.loads(observer_context("character", REQUIREMENT, [{"note": "x" * 150}] * 30, max_chars=600))
    assert len(tight["evidence"]) < 30 and len(json.dumps(tight, separators=(",", ":"))) <= 600


def test_the_planner_keeps_every_requirement_and_drops_anchors_first() -> None:
    requirements = [dict(REQUIREMENT, id=f"req_color_part_{n}") for n in range(12)]
    anchors = [{"subject": f"part {n}", "requirement_ids": [f"req_color_part_{n}"], "status": "located",
                "box": [0, 0, 10, 10], "dominant_rgb": [1, 2, 3]} for n in range(12)]
    text = planner_context("a knight " * 200, requirements, anchors, max_chars=2600)
    payload = json.loads(text)
    assert len(payload["requirements"]) == 12 and len(payload["anchors"]) < 12 and len(text) <= 2600
    with pytest.raises(ValueError, match="every requirement kept"):
        planner_context("brief", requirements * 10, [], max_chars=500)
