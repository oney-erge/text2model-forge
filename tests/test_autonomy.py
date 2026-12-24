"""Pure-policy tests for who signs off at each gate (autonomy.py). No coordinator, no I/O."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from text2model_forge.autonomy import (
    DEFAULT_GATES,
    AutonomyPolicy,
    ai_rejection_count,
    evaluate_gate,
    gate_owner,
    needs_extra_gate,
    release_status,
)


def evidence(evidence_id: str, *, selectable: bool = True) -> SimpleNamespace:
    return SimpleNamespace(evidence_id=evidence_id, metrics={"selectable": selectable})


def review(**overrides) -> SimpleNamespace:
    base = dict(
        iteration=1,
        recommended_evidence_id="cand-1",
        candidate_ranking=["cand-1"],
        confidence=0.9,
        hard_requirements_satisfied=True,
        request_human_review=False,
        summary="Looks right.",
        issues=[],
        recommended_changes=[],
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def stage(stage_id: str = "D4", *, reviews=None, decisions=None, metrics=None, items=None) -> SimpleNamespace:
    return SimpleNamespace(
        stage_id=stage_id,
        iteration=1,
        evidence=items if items is not None else [evidence("cand-1")],
        qwen_reviews=reviews if reviews is not None else [review()],
        human_decisions=decisions or [],
        metrics=metrics or {},
    )


def ai_decision(kind: str = "reject") -> SimpleNamespace:
    return SimpleNamespace(actor="ai_judge", decision=kind, needs_attention=False)


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (1, {"D1": "human", "D2": "human", "D3": "human", "D4": "human", "D5": "none", "D7": "human", "D8": "human", "D9": "none", "D10": "human"}),
        (2, {"D1": "human", "D2": "none", "D3": "none", "D4": "ai", "D5": "none", "D7": "ai", "D8": "ai", "D9": "none", "D10": "human"}),
        (3, {"D1": "ai", "D2": "none", "D3": "none", "D4": "ai", "D5": "none", "D7": "ai", "D8": "ai", "D9": "none", "D10": "ai"}),
    ],
)
def test_each_level_assigns_every_gate_to_a_person_the_judge_or_nobody(level: int, expected: dict[str, str]) -> None:
    policy = AutonomyPolicy(level=level)
    assert {stage_id: gate_owner(policy, stage_id) for stage_id in expected} == expected


def test_human_and_ai_stage_lists_override_the_level() -> None:
    assert gate_owner(AutonomyPolicy(level=3, human_stages=["D1"]), "D1") == "human"
    assert gate_owner(AutonomyPolicy(level=1, ai_stages=["D4"]), "D4") == "ai"
    # human_stages wins when a stage is in both.
    assert gate_owner(AutonomyPolicy(level=2, human_stages=["D4"], ai_stages=["D4"]), "D4") == "human"


def test_a_stage_without_a_default_gate_only_gets_one_when_the_policy_asks() -> None:
    assert not needs_extra_gate(AutonomyPolicy(level=2), "D2")
    assert needs_extra_gate(AutonomyPolicy(level=1), "D2")
    assert needs_extra_gate(AutonomyPolicy(level=3, human_stages=["D9"]), "D9")
    assert not needs_extra_gate(AutonomyPolicy(level=1), "D4")  # it already has its own gate
    assert DEFAULT_GATES == {"D1", "D4", "D7", "D8", "D10"}


def test_policy_rejects_unknown_levels_and_fields() -> None:
    with pytest.raises(ValueError):
        AutonomyPolicy(level=4)
    with pytest.raises(ValueError):
        AutonomyPolicy(unexpected=True)


def test_a_person_owned_gate_always_asks() -> None:
    assert evaluate_gate(AutonomyPolicy(level=1), stage("D4")).kind == "ask_human"
    assert evaluate_gate(AutonomyPolicy(level=2), stage("D10")).kind == "ask_human"


def test_the_judge_approves_when_every_condition_holds() -> None:
    action = evaluate_gate(AutonomyPolicy(level=2), stage("D4"))
    assert action.kind == "approve"
    assert action.evidence_id == "cand-1"
    assert not action.needs_attention
    assert "AI judge approved" in action.comment


def test_level_two_needs_the_judge_to_be_confident_and_flags_what_it_was_unsure_about() -> None:
    policy = AutonomyPolicy(level=2, min_judge_confidence=0.7)
    unsure = evaluate_gate(policy, stage("D4", reviews=[review(confidence=0.5)]))
    assert unsure.kind != "approve"
    # Its own "please look" flag does not veto an otherwise sound approval; it marks the decision.
    flagged = evaluate_gate(policy, stage("D4", reviews=[review(request_human_review=True)]))
    assert flagged.kind == "approve" and flagged.needs_attention
    # Level 3 does not need a confidence threshold at all.
    assert evaluate_gate(AutonomyPolicy(level=3), stage("D4", reviews=[review(confidence=0.1)])).kind == "approve"


def test_the_judge_never_approves_a_stale_review_or_unselectable_evidence() -> None:
    fresh = stage("D4", reviews=[review(iteration=2)])  # stage.iteration is 1
    assert evaluate_gate(AutonomyPolicy(level=3), fresh).kind == "ask_human"
    unselectable = stage("D4", items=[evidence("cand-1", selectable=False)])
    action = evaluate_gate(AutonomyPolicy(level=3, max_ai_rejections=0, on_stuck="fail"), unselectable)
    assert action.kind == "halt"


def test_a_failed_goal_is_rejected_with_the_reviewers_correction_until_the_budget_is_spent() -> None:
    bad = review(hard_requirements_satisfied=False, issues=["shield missing"], recommended_changes=["add a shield"])
    first = evaluate_gate(AutonomyPolicy(level=3), stage("D4", reviews=[bad]))
    assert first.kind == "reject"
    assert "shield missing" in first.comment and "add a shield" in first.comment
    spent = stage("D4", reviews=[bad], decisions=[ai_decision(), ai_decision()])
    assert ai_rejection_count(spent) == 2
    assert evaluate_gate(AutonomyPolicy(level=3, max_ai_rejections=2), spent).kind == "approve"  # deliver_best


def test_level_three_ships_the_best_candidate_flagged_when_stuck() -> None:
    bad = review(hard_requirements_satisfied=False, recommended_evidence_id="cand-9")
    items = [evidence("cand-2"), evidence("cand-3")]
    spent = stage("D8", reviews=[bad], decisions=[ai_decision()] * 2, items=items)
    action = evaluate_gate(AutonomyPolicy(level=3, max_ai_rejections=2), spent)
    assert action.kind == "approve"
    assert action.needs_attention is True
    assert action.evidence_id == "cand-3"  # the judge's pick is unusable, so the newest selectable candidate


def test_level_three_can_be_told_to_stop_instead_of_shipping() -> None:
    bad = review(hard_requirements_satisfied=False)
    spent = stage("D4", reviews=[bad], decisions=[ai_decision()] * 2)
    assert evaluate_gate(AutonomyPolicy(level=3, on_stuck="fail"), spent).kind == "halt"
    # Level 3 never asks, even if configured to: "ask" falls back to shipping the best attempt, flagged.
    ignored_ask = evaluate_gate(AutonomyPolicy(level=3, on_stuck="ask"), spent)
    assert ignored_ask.kind == "approve" and ignored_ask.needs_attention


def test_lower_levels_hand_a_stuck_gate_to_a_person_instead_of_shipping_it() -> None:
    bad = review(hard_requirements_satisfied=False)
    spent = stage("D4", reviews=[bad], decisions=[ai_decision()] * 2)
    assert evaluate_gate(AutonomyPolicy(level=2, on_stuck="deliver_best"), spent).kind == "ask_human"
    assert evaluate_gate(AutonomyPolicy(level=2, on_stuck="fail"), spent).kind == "halt"


def test_d10_is_never_rejected_in_a_loop() -> None:
    """Rejecting D10 regenerates the same package, so the judge must be stuck at once rather than loop."""
    bad = review(hard_requirements_satisfied=False)
    action = evaluate_gate(AutonomyPolicy(level=3, max_ai_rejections=5), stage("D10", reviews=[bad]))
    assert action.kind != "reject"


def run_with_decisions(final_actor: str | None, *, confirmed: str | None = None, attention=False, release_requires_human=True):
    def decision(actor, needs_attention=False):
        return SimpleNamespace(actor=actor, decision="approve", needs_attention=needs_attention)

    final_decisions = [decision(final_actor, attention)] if final_actor else []
    stages = [
        SimpleNamespace(stage_id="D8", state="approved", human_decisions=[decision("ai_judge", attention)]),
        SimpleNamespace(stage_id="D10", state="approved" if final_actor else "awaiting_review", human_decisions=final_decisions),
    ]
    run = SimpleNamespace(
        stages=stages,
        release_confirmed_by=confirmed,
        autonomy=AutonomyPolicy(release_requires_human=release_requires_human),
    )
    run.stage = lambda stage_id: next(item for item in stages if item.stage_id == stage_id)
    return run


def test_an_ai_approved_final_asset_is_not_releasable_until_a_person_confirms() -> None:
    status = release_status(run_with_decisions("ai_judge"))
    assert status["final_approved"] and not status["release_eligible"]
    assert status["final_approved_by"] == "ai_judge"
    assert "confirm" in status["reason"]
    confirmed = release_status(run_with_decisions("ai_judge", confirmed="Ada"))
    assert confirmed["release_eligible"]
    assert release_status(run_with_decisions("human"))["release_eligible"]
    assert not release_status(run_with_decisions(None))["release_eligible"]


def test_the_release_rule_can_be_switched_off_and_attention_is_reported() -> None:
    assert release_status(run_with_decisions("ai_judge", release_requires_human=False))["release_eligible"]
    assert release_status(run_with_decisions("human", attention=True))["needs_attention_stages"] == ["D10", "D8"]
    assert release_status(run_with_decisions("human"))["needs_attention_stages"] == []


def test_an_agent_counts_as_an_ai_for_release_and_a_reopened_gate_approves_nothing() -> None:
    assert not release_status(run_with_decisions("agent"))["release_eligible"]
    assert release_status(run_with_decisions("agent", confirmed="Ada"))["release_eligible"]
    # History keeps the old approval after a rollback; the stage it approved no longer stands on it.
    reopened = run_with_decisions("human", attention=True)
    reopened.stage("D10").state = "pending"
    status = release_status(reopened)
    assert not status["final_approved"] and not status["release_eligible"]
    assert status["needs_attention_stages"] == ["D8"]


# ----------------------------------------------------------------------- an outage is not a verdict


def outage(**overrides) -> SimpleNamespace:
    base = dict(
        confidence=0.0, hard_requirements_satisfied=False, recommended_evidence_id=None, candidate_ranking=[],
        summary="The Qwen critic did not finish inside the bounded review window.",
        issues=["Qwen critic error: ReadTimeout"], recommended_changes=["Use the human decision as the next optimizer instruction."],
    )
    base.update(overrides)
    return review(**base)


def test_a_review_that_never_happened_is_recognised_and_a_bad_review_is_not() -> None:
    from text2model_forge.autonomy import review_unavailable

    assert review_unavailable(outage())
    assert review_unavailable(outage(summary="x", issues=["Qwen critic error: ValueError: ..."]))
    assert not review_unavailable(review(hard_requirements_satisfied=False, confidence=0.9, issues=["legs fused"]))
    assert not review_unavailable(outage(confidence=0.2))  # it said something with some confidence
    assert not review_unavailable(outage(recommended_evidence_id="cand-1"))


def test_an_outage_is_not_spent_as_a_rejection_and_the_best_scored_candidate_ships_at_level_three() -> None:
    items = [evidence("cand-1"), evidence("cand-2"), evidence("cand-3")]
    for item, score in zip(items, (0.41, 0.77, 0.52)):
        item.metrics["quality_score"] = score
    action = evaluate_gate(AutonomyPolicy(level=3), stage("D1", reviews=[outage()], items=items))
    assert action.kind == "approve" and action.needs_attention is True
    assert action.evidence_id == "cand-2"  # the deterministic score decides when there is no judgement
    assert "could not review" in action.comment and "without a visual judgement" in action.comment


def test_an_outage_below_level_three_goes_to_a_person_and_can_be_made_to_stop() -> None:
    items = [evidence("cand-1")]
    assert evaluate_gate(AutonomyPolicy(level=2, ai_stages=["D1"]), stage("D1", reviews=[outage()], items=items)).kind == "ask_human"
    assert evaluate_gate(AutonomyPolicy(level=3, on_stuck="fail"), stage("D1", reviews=[outage()], items=items)).kind == "halt"
    no_candidates = stage("D1", reviews=[outage()], items=[evidence("x", selectable=False)])
    assert evaluate_gate(AutonomyPolicy(level=3), no_candidates).kind == "halt"


def test_autopilot_owns_a_gate_a_stage_opened_by_running_out_of_attempts() -> None:
    """D2 has no gate of its own; one that is open there means it escalated. Autopilot must not wait for a person."""
    escalated = stage("D2", reviews=[review(hard_requirements_satisfied=False, issues=["four legs, concept has three"])])
    assert evaluate_gate(AutonomyPolicy(level=3), escalated).kind == "reject"  # the judge corrects it
    assert evaluate_gate(AutonomyPolicy(level=2), escalated).kind == "ask_human"
    assert evaluate_gate(AutonomyPolicy(level=1), escalated).kind == "ask_human"
    assert evaluate_gate(AutonomyPolicy(level=3, human_stages=["D2"]), escalated).kind == "ask_human"
    spent = stage("D2", reviews=[review(hard_requirements_satisfied=False)], decisions=[ai_decision()] * 2)
    assert evaluate_gate(AutonomyPolicy(level=3), spent).kind == "approve"  # best attempt so far, flagged


def test_a_gate_opened_by_running_out_of_attempts_gets_no_more_ai_attempts() -> None:
    """Run C's D2 had plateaued, yet the judge at the gate asked for two more attempts, about five minutes."""
    review = SimpleNamespace(
        hard_requirements_satisfied=False, request_human_review=True, confidence=0.9, recommended_evidence_id="a",
        issues=["four legs"], recommended_changes=["reseed"], summary="wrong", candidate_ranking=["a"], review_id="r1",
        iteration=1,
    )
    escalated = stage("D2", reviews=[review])
    escalated.metrics = {"escalated": True}
    assert evaluate_gate(AutonomyPolicy(level=3), escalated).kind != "reject"
    assert evaluate_gate(AutonomyPolicy(level=3, retry_escalated_gates=True), escalated).kind == "reject"


def test_a_judge_that_repeats_its_complaint_word_for_word_is_not_asked_to_try_again() -> None:
    """In nine makes of 18 and 19 December, 11 of 20 retries got the same complaint again, word for word (every one at
    D7); each cost a full attempt before the stage was shipped anyway. A changed complaint still earns its retry."""
    first = review(iteration=1, hard_requirements_satisfied=False, issues=["Finger-level placement is unverified"],
                   recommended_changes=["verify the fingers"])
    same = review(iteration=2, hard_requirements_satisfied=False, issues=["Finger-level placement is unverified"],
                  recommended_changes=["verify the fingers"])
    changed = review(iteration=2, hard_requirements_satisfied=False, issues=["the left knee bends backwards"],
                     recommended_changes=["flip the knee"])
    repeated = stage("D7", reviews=[first, same], decisions=[ai_decision()])
    repeated.iteration = 2
    action = evaluate_gate(AutonomyPolicy(level=3), repeated)
    assert action.kind == "approve" and action.needs_attention is True                  # shipped flagged, not retried
    moved = stage("D7", reviews=[first, changed], decisions=[ai_decision()])
    moved.iteration = 2
    assert evaluate_gate(AutonomyPolicy(level=3), moved).kind == "reject"
    assert evaluate_gate(AutonomyPolicy(level=3), stage("D7", reviews=[first])).kind == "reject"   # a first complaint is tried
