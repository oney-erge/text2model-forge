"""Judge-vs-human agreement: each person's decision is a labelled example of the judge's verdict."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from text2model_forge.agreement import MIN_EXAMPLES_FOR_ADVICE, agreement_report, examples, judge_verdict
from text2model_forge.studio_models import StudioHumanDecision, StudioQwenReview, new_studio_run
from text2model_forge.studio_models import StudioEvidence

T0 = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)


def evidence(evidence_id="cand", selectable=True) -> StudioEvidence:
    return StudioEvidence(
        evidence_id=evidence_id, label="c", relative_path="x.png", media_type="image/png",
        sha256="0" * 64, metrics={"selectable": selectable},
    )


def run_with(judge_approves: bool, human: str, *, confidence=0.8, actor="human", stage_id="D4", offset=0, run_id="r1"):
    run = new_studio_run(run_id, "An original oak chair with four legs and a slatted back.")
    stage = run.stage(stage_id)
    stage.evidence = [evidence()]
    stage.iteration = 1
    stage.qwen_reviews = [
        StudioQwenReview(
            review_id="rv", stage_id=stage_id, iteration=1, summary="s", confidence=confidence,
            hard_requirements_satisfied=judge_approves, recommended_evidence_id="cand",
            created_at=T0 + timedelta(seconds=offset),
        )
    ]
    stage.human_decisions = [
        StudioHumanDecision(
            decision_id="d1", decision=human, comment="c" if human != "approve" else "", actor=actor,
            created_at=T0 + timedelta(seconds=offset + 5),
        )
    ]
    return run


def test_the_judges_verdict_is_what_its_own_review_implies() -> None:
    run = run_with(True, "approve")
    stage, review = run.stage("D4"), run.stage("D4").qwen_reviews[0]
    assert judge_verdict(stage, review) == "approve"
    review.hard_requirements_satisfied = False
    assert judge_verdict(stage, review) == "reject"
    review.hard_requirements_satisfied = True
    stage.evidence[0].metrics["selectable"] = False  # a recommendation nobody could select is not an approval
    assert judge_verdict(stage, review) == "reject"
    stage.evidence[0].metrics["selectable"] = True
    stage.metrics["qwen_goal_satisfied"] = False
    assert judge_verdict(stage, review) == "reject"


def test_only_peoples_decisions_with_a_quality_verdict_count() -> None:
    runs = [
        run_with(True, "approve", run_id="a"),
        run_with(True, "edit", run_id="b"),  # an edit is a rejection with a correction attached
        run_with(True, "retry", run_id="c"),  # no verdict on the attempt
        run_with(True, "rollback", run_id="d"),
        run_with(True, "approve", actor="ai_judge", run_id="e"),  # the judge agreeing with itself proves nothing
    ]
    found = examples(runs)
    assert [(item["run_id"], item["human"]) for item in found] == [("a", "approve"), ("b", "reject")]


def test_tutorial_runs_are_never_evidence() -> None:
    run = run_with(True, "approve")
    run.run_mode = "tutorial"
    assert examples([run]) == []


def test_a_decision_is_matched_to_the_review_the_person_saw() -> None:
    run = run_with(False, "approve")
    stage = run.stage("D4")
    # A later review (after the decision) must not be mistaken for the one the person judged.
    stage.qwen_reviews.append(
        StudioQwenReview(review_id="later", stage_id="D4", iteration=2, summary="s", confidence=0.9,
                         hard_requirements_satisfied=True, recommended_evidence_id="cand",
                         created_at=T0 + timedelta(hours=1))
    )
    assert examples([run])[0]["judge"] == "reject"
    stage.human_decisions[0].assisted_by_review_id = "later"  # unless the person explicitly acted on it
    assert examples([run])[0]["judge"] == "approve"


def test_few_examples_give_no_advice_and_say_how_many_are_needed() -> None:
    report = agreement_report([run_with(True, "approve")])
    entry = report["stages"]["D4"]
    assert entry["examples"] == 1 and entry["agreement"] == 1.0 and entry["suggested_min_judge_confidence"] is None
    assert str(MIN_EXAMPLES_FOR_ADVICE) in entry["advice"]


def test_a_judge_that_waves_through_what_people_reject_gets_a_higher_confidence_threshold() -> None:
    runs = [run_with(True, "reject", confidence=0.7 + index * 0.02, run_id=f"x{index}") for index in range(4)]
    runs += [run_with(True, "approve", confidence=0.9, run_id="ok")]
    entry = agreement_report(runs)["stages"]["D4"]
    assert entry["judge_approved_but_person_rejected"] == 4 and entry["agreement"] == 0.2
    assert entry["suggested_min_judge_confidence"] == 0.78  # just above the most confident mistake (0.76)
    assert "keep a person at D4" in entry["advice"]


def test_a_judge_that_is_stricter_than_people_is_flagged_without_raising_its_threshold() -> None:
    runs = [run_with(False, "approve", run_id=f"s{index}") for index in range(3)]
    runs += [run_with(True, "approve", run_id=f"t{index}") for index in range(3)]
    entry = agreement_report(runs)["stages"]["D4"]
    assert entry["judge_rejected_but_person_approved"] == 3 and entry["suggested_min_judge_confidence"] is None
    assert "stricter" in entry["advice"]


def test_agreement_is_reported_per_stage_in_pipeline_order() -> None:
    runs = [run_with(True, "approve", stage_id="D10", run_id="a"), run_with(True, "approve", stage_id="D4", run_id="b"),
            run_with(True, "approve", stage_id="D2", run_id="c")]
    assert list(agreement_report(runs)["stages"]) == ["D2", "D4", "D10"]
    assert agreement_report(runs)["total_examples"] == 3
    assert agreement_report([]) == {"stages": {}, "total_examples": 0}


def test_the_api_and_cli_serve_the_same_report(tmp_path: Path, capsys) -> None:
    from text2model_forge.cli import main
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    store.create("empty", "An original oak chair with four legs and a slatted back.")
    assert main(["judge-agreement", "--workspace", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"stages": {}, "total_examples": 0}
