"""How often the AI judge and people agree, per stage.

Every gate a person decides carries the judge's review of the same attempt, so each is a free labelled example: what
the judge's own verdict implied (approve or reject) against what the person did. Aggregated, it answers the question
that decides how far autonomy can be trusted at a stage, and it never needs a separate labelling effort.

Only decisions made by people count; the judge's own decisions are, by construction, what it believed.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from .studio_models import StudioRun, StudioStageState

# A rejection and an edit are both "this attempt was not good enough". retry, skip and rollback carry no quality
# verdict on the attempt in front of the person, so they are not examples.
_HUMAN_VERDICT = {"approve": "approve", "reject": "reject", "edit": "reject"}
MIN_EXAMPLES_FOR_ADVICE = 5


def judge_verdict(stage: StudioStageState, review: Any) -> str:
    """What the judge's own review amounts to for this attempt: approve or reject."""
    goal_met = stage.metrics.get("qwen_goal_satisfied") is not False
    recommended = review.recommended_evidence_id
    selectable = any(
        item.evidence_id == recommended and item.metrics.get("selectable") is True for item in stage.evidence
    )
    return "approve" if review.hard_requirements_satisfied and goal_met and selectable else "reject"


def examples(runs: Iterable[StudioRun]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for run in runs:
        if run.run_mode != "production":
            continue
        for stage in run.stages:
            reviews = {review.iteration: review for review in stage.qwen_reviews}
            for decision in stage.human_decisions:
                if decision.actor != "human" or decision.decision not in _HUMAN_VERDICT:
                    continue
                review = _review_for(stage, reviews, decision)
                if review is None:
                    continue
                found.append(
                    {
                        "run_id": run.run_id,
                        "stage_id": stage.stage_id,
                        "judge": judge_verdict(stage, review),
                        "human": _HUMAN_VERDICT[decision.decision],
                        "confidence": review.confidence,
                    }
                )
    return found


def _review_for(stage: StudioStageState, reviews: dict[int, Any], decision: Any) -> Any | None:
    # The review a person saw is the one the decision's evidence hashes were taken against: the latest review at
    # or before the decision. Reviews are keyed by attempt, and a decision closes the attempt it was made on.
    if decision.assisted_by_review_id:
        for review in reviews.values():
            if review.review_id == decision.assisted_by_review_id:
                return review
    earlier = [review for review in reviews.values() if review.created_at <= decision.created_at]
    return max(earlier, key=lambda review: review.created_at) if earlier else None


def agreement_report(runs: Iterable[StudioRun]) -> dict[str, Any]:
    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in examples(runs):
        by_stage[item["stage_id"]].append(item)
    stages: dict[str, Any] = {}
    for stage_id in sorted(by_stage, key=lambda value: int(value[1:])):
        rows = by_stage[stage_id]
        agree = [row for row in rows if row["judge"] == row["human"]]
        false_accepts = [row for row in rows if row["judge"] == "approve" and row["human"] == "reject"]
        false_rejects = [row for row in rows if row["judge"] == "reject" and row["human"] == "approve"]
        entry: dict[str, Any] = {
            "examples": len(rows),
            "agreement": round(len(agree) / len(rows), 3),
            "judge_approved_but_person_rejected": len(false_accepts),
            "judge_rejected_but_person_approved": len(false_rejects),
            "suggested_min_judge_confidence": None,
            "advice": "",
        }
        if len(rows) < MIN_EXAMPLES_FOR_ADVICE:
            entry["advice"] = f"{len(rows)} example(s) so far; {MIN_EXAMPLES_FOR_ADVICE} are needed before this is meaningful."
        elif len(false_accepts) / len(rows) > 0.2:
            # The judge waved through things people rejected. Ask people unless it was more sure than it has ever
            # been when it was wrong.
            entry["suggested_min_judge_confidence"] = min(0.95, round(max(row["confidence"] for row in false_accepts) + 0.02, 2))
            entry["advice"] = (
                f"People rejected {len(false_accepts)} of {len(rows)} attempts the judge would have approved; "
                f"raise min_judge_confidence to {entry['suggested_min_judge_confidence']} or keep a person at {stage_id}."
            )
        elif len(false_rejects) / len(rows) > 0.3:
            entry["advice"] = f"The judge is stricter than people at {stage_id} ({len(false_rejects)} of {len(rows)} approved by people after it said no); its correction loop may be wasting attempts."
        else:
            entry["advice"] = f"The judge and people agree at {stage_id}; autonomy here is reasonable."
        stages[stage_id] = entry
    return {"stages": stages, "total_examples": sum(item["examples"] for item in stages.values())}
