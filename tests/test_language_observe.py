"""Director records can look smooth even when the requested actions were changed."""
from copy import deepcopy

import pytest

from text2model_forge.asset_language.observe import compare
from text2model_forge.asset_language.program import Program


def program():
    return Program.model_validate({
        "version": 1, "asset": "walker", "brief": "A person holding a wooden staff",
        "parts": [
            {"id": "body", "kind": "skin", "shape": "biped", "paint": "blue"},
            {"id": "staff", "kind": "rigid_held", "shape": "staff", "paint": "oak",
             "parent": "body", "socket": "hand_r"},
        ],
        "phases": [
            {"id": "lift", "action": "raise", "words": "Raise the staff", "seconds": 1, "target": "staff"},
            {"id": "approach", "action": "walk", "words": "then walk forward slowly", "target": "body",
             "seconds": 2, "rate": .75},
        ],
    })


def saved():
    read = [{"action": action, "times": 1, "style": "neutral"} for action in ("raise", "walk_forward")]
    steps = [dict(r, made=True, shows=r["action"], source="library", target=target, rate=rate)
             for r, target, rate in zip(read, ("staff", "body"), (1, .75))]
    return {"name": "request_1", "text": "Raise the staff, then walk forward slowly.", "read": read,
            "steps": steps, "complete": True, "checks": {"smooth": True, "no_glitch": True, "no_penetration": True}}


def test_matching_labels_still_need_measurements_and_leave_inputs_unchanged():
    intent, request = program(), saved()
    before = deepcopy((intent, request))
    report = compare(intent, request)
    assert report["status"] == "needs_motion_measurements"
    assert not report["performance_verified"] and report["findings"] == []
    assert report["inspect"][1]["seconds"] == pytest.approx(2 / .75)
    assert before == (intent, request)


def test_clean_motion_with_wrong_intent_and_no_binding():
    request = saved()
    request["read"][0]["action"] = "pick_up"
    request["steps"][0].update(action="pick_up", shows="pick_up")
    for step in request["steps"]:
        del step["target"], step["rate"]
    result = compare(program(), request)
    assert result["status"] == "mismatch"
    issues = {(f["phase"], f["code"]) for f in result["findings"]}
    assert {("lift", "reader_action"), ("lift", "action"), ("lift", "target_unverified"),
            ("approach", "rate_unverified")} <= issues


@pytest.mark.parametrize("fault,code", [
    ("order", "steps_order"), ("missing", "missing_step"), ("repeat", "steps_repeat"),
    ("extra", "steps_extra"), ("partial", "complete"), ("intent", "reader_action"),
    ("stand_in", "action"), ("target", "target"), ("style", "style"), ("failed", "made"),
    ("check", "check.no_glitch"), ("rate", "rate"),
])
def test_known_discrepancies(fault, code):
    request = saved()
    steps = request["steps"]
    if fault == "order":
        steps.reverse()
    elif fault == "missing":
        steps.pop()
    elif fault == "extra":
        steps.append(steps[-1])
    elif fault == "repeat":
        steps[-1]["times"] = 2
    elif fault == "partial":
        request["complete"] = False
    elif fault == "intent":
        request["read"][0]["action"] = "pick_up"
    elif fault == "stand_in":
        steps[0]["shows"] = "wave"
    elif fault == "target":
        steps[0]["target"] = "shield"
    elif fault == "style":
        request["read"][1]["style"] = "tired"
    elif fault == "failed":
        steps[0]["made"] = False
    elif fault == "check":
        request["checks"]["no_glitch"] = False
    elif fault == "rate":
        steps[-1]["rate"] = 1
    result = compare(program(), request)
    assert result["status"] == "mismatch"
    assert code in {f["code"] for f in result["findings"]}


@pytest.mark.parametrize("missing", [{}, {"steps": [{"times": True}]}, {"complete": "yes"}, {"read": None}])
def test_absent_and_malformed_evidence_is_unknown(missing):
    result = compare(program(), missing)
    assert result["status"] == "unknown" and not result["performance_verified"]
    assert {f["severity"] for f in result["findings"]} == {"unknown"}


def test_matching_manner_labels_are_insufficient_to_verify_a_style():
    request = saved()
    request["read"][1]["style"] = request["steps"][1]["style"] = "tired"
    result = compare(program(), request)
    assert result["status"] == "unknown"
    assert [f["code"] for f in result["findings"]] == ["style_unverified"]


def test_one_repeated_action_covers_two_matching_phases():
    intent = program()
    intent.phases.append(intent.phases[1].model_copy(update={"id": "second_walk"}))
    request = saved()
    request["read"][1]["times"] = request["steps"][1]["times"] = 2
    assert compare(intent, request)["findings"] == []
