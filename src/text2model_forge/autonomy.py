"""Autonomy policy: who signs off at each stage gate.

Every gate still runs the Qwen review. The autonomy level only decides whether a person or the AI judge
records the decision. An AI decision goes through the same append-only, hash-binding
``StudioStore.decide()`` path as a human one, tagged ``actor="ai_judge"`` with the review that justified it,
so invalidation, evidence hashing and audit history are shared rather than reimplemented.

This module is pure policy: it reads plain stage/review objects and returns a ``GateAction``. It performs no
I/O and imports nothing from the pipeline, so it can be unit-tested exhaustively.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .schemas import StrictModel

# Gates a stage has by default (mirrors studio_models.STAGE_DEFINITIONS; kept here so policy tests do not
# need a StudioRun). Stages absent from this set pass automatically when their own hard checks pass.
DEFAULT_GATES = frozenset({"D1", "D4", "D7", "D8", "D10"})

# Level 1 also asks a person to look at the mesh after generation and after cleanup, the two stages where a
# human eye catches what the numeric gates cannot. They normally approve themselves.
LEVEL1_EXTRA_GATES = frozenset({"D2", "D3"})

# Level 2 keeps a person at the two decisions that define the result: which concept to build, and whether
# the finished asset is acceptable.
LEVEL2_HUMAN_GATES = frozenset({"D1", "D10"})

LEVEL_NAMES = {1: "Guided", 2: "Checkpoints", 3: "Autopilot"}


class AutonomyPolicy(StrictModel):
    """How much a person wants to be asked. Stored on every run so a resume keeps the policy it started with."""

    level: Literal[1, 2, 3] = 2
    # Below this judge confidence, level 2 asks a person instead of approving.
    min_judge_confidence: float = Field(default=0.65, ge=0, le=1)
    # What to do when the judge cannot produce an acceptable candidate after ``max_ai_rejections`` tries.
    #   ask           -- hand the gate to a person (ignored at level 3, whose promise is never to ask)
    #   deliver_best  -- approve the best candidate so far and flag the run "needs attention"
    #   fail          -- stop the run and report why
    on_stuck: Literal["ask", "deliver_best", "fail"] = "deliver_best"
    max_ai_rejections: int = Field(default=2, ge=0, le=6)
    # May the judge ask for more attempts at a gate that opened because the stage's own attempts ran out or stopped
    # improving? Off by default: in the clean-machine run those extra attempts cost about five minutes and changed
    # nothing. The gate then ships the best attempt flagged (level 3) or asks you.
    retry_escalated_gates: bool = False
    # Force a person at these stages whatever the level, e.g. ["D1"] even at level 3.
    human_stages: list[str] = Field(default_factory=list)
    # Let the judge decide at these stages even when the level would ask a person.
    ai_stages: list[str] = Field(default_factory=list)
    # An asset whose final approval was made by the AI judge is marked personal/research until a person
    # confirms it with ``StudioStore.confirm_release``.
    release_requires_human: bool = True

    @property
    def level_name(self) -> str:
        return LEVEL_NAMES[self.level]


GateOwner = Literal["none", "human", "ai"]


def gate_owner(policy: AutonomyPolicy, stage_id: str) -> GateOwner:
    """Who decides at ``stage_id``: nobody (it passes on its own hard checks), a person, or the AI judge."""
    if stage_id in policy.human_stages:
        return "human"
    has_default_gate = stage_id in DEFAULT_GATES
    if stage_id in policy.ai_stages:
        return "ai"
    if policy.level == 1:
        return "human" if has_default_gate or stage_id in LEVEL1_EXTRA_GATES else "none"
    if policy.level == 2:
        if stage_id in LEVEL2_HUMAN_GATES:
            return "human"
        return "ai" if has_default_gate else "none"
    return "ai" if has_default_gate else "none"


def needs_extra_gate(policy: AutonomyPolicy, stage_id: str) -> bool:
    """True for a stage with no default gate that this policy nevertheless wants a decision at."""
    return stage_id not in DEFAULT_GATES and gate_owner(policy, stage_id) != "none"


GateKind = Literal["ask_human", "approve", "reject", "halt"]


class GateAction(StrictModel):
    kind: GateKind
    comment: str = ""
    evidence_id: str | None = None
    needs_attention: bool = False
    reason: str = ""


def _selectable(stage: Any, evidence_id: str | None) -> bool:
    if not evidence_id:
        return False
    return any(
        item.evidence_id == evidence_id and item.metrics.get("selectable") is True for item in stage.evidence
    )


def _best_selectable(stage: Any, review: Any | None) -> str | None:
    """The candidate to ship when the judge never fully approved anything.

    Prefer the judge's own recommendation, then its ranking order, then the newest selectable item.
    """
    candidates: list[str] = []
    if review is not None:
        if review.recommended_evidence_id:
            candidates.append(review.recommended_evidence_id)
        candidates.extend(review.candidate_ranking)
    # With no usable ranking, trust the deterministic score, then recency.
    scored = sorted(
        (item for item in reversed(stage.evidence) if item.metrics.get("selectable") is True),  # newest first, so ties go to it
        key=lambda item: float(item.metrics.get("quality_score", 0) or 0),
        reverse=True,
    )
    candidates.extend(item.evidence_id for item in scored)
    candidates.extend(item.evidence_id for item in reversed(stage.evidence))
    for evidence_id in candidates:
        if _selectable(stage, evidence_id):
            return evidence_id
    return None


def review_unavailable(review: Any) -> bool:
    """True when the judge never produced a judgement, as opposed to producing a bad one.

    The pipeline records a placeholder review when the critic call fails or times out (confidence 0, no
    recommendation, an error as its only issue). That says nothing about the asset, so it must not be spent as a
    rejection: asking the optimizer to "fix" an outage re-rolls a seed for no reason.
    """
    if review.confidence > 0 or review.recommended_evidence_id:
        return False
    text = " ".join([review.summary, *review.issues]).lower()
    return any(token in text for token in ("critic error", "did not finish", "did not complete", "unavailable"))


def ai_rejection_count(stage: Any) -> int:
    return sum(
        1
        for item in stage.human_decisions
        if getattr(item, "actor", "human") == "ai_judge" and item.decision in {"reject", "edit"}
    )


def _correction_text(review: Any) -> str:
    parts: list[str] = []
    if review.issues:
        parts.append("Issues: " + "; ".join(review.issues[:4]))
    if review.recommended_changes:
        parts.append("Change: " + "; ".join(review.recommended_changes[:4]))
    text = " ".join(parts).strip() or review.summary
    return text[:900]


def _repeats_itself(stage: Any, review: Any) -> bool:
    """The judge's complaint is word for word the one it made about the attempt before.

    A correction that changed nothing it could see will not change anything on the next try either: in nine makes of
    18 and 19 December, 11 of 20 retries got the same complaint again (every one at D7, four of six at D4), and each
    cost a full attempt before the judge shipped the stage anyway."""
    earlier = [item for item in stage.qwen_reviews if item.iteration < review.iteration]
    if not earlier:
        return False
    previous = max(earlier, key=lambda item: item.iteration)
    return _correction_text(previous) == _correction_text(review)


def evaluate_gate(policy: AutonomyPolicy, stage: Any) -> GateAction:
    """Decide what to do at a stage that is awaiting review.

    ``stage`` is a StudioStageState (duck-typed). The latest review must belong to the current iteration;
    otherwise the judge has not actually looked at this attempt and a person is asked.
    """
    owner = gate_owner(policy, stage.stage_id)
    # A stage with no gate of its own that is holding one anyway has escalated: it ran out of attempts. Autopilot's
    # promise is never to ask, so the judge owns that too (a person can still force it with human_stages).
    if owner == "none" and policy.level == 3 and stage.stage_id not in policy.human_stages:
        owner = "ai"
    if owner != "ai":
        return GateAction(kind="ask_human", reason=f"{policy.level_name} policy keeps a person at {stage.stage_id}")
    review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
    if review is None or review.iteration != stage.iteration:
        return GateAction(kind="ask_human", reason="the AI judge has not reviewed this attempt")

    goal_met = stage.metrics.get("qwen_goal_satisfied") is not False
    recommended = review.recommended_evidence_id
    confident = review.confidence >= policy.min_judge_confidence
    # The judge's own "please look at this" flag is a marker, not a veto: the reviewer's schema defaults it to
    # true, so honouring it would make level 2 ask nearly every time. Confidence is the threshold; the flag
    # surfaces as needs_attention on the decision so a person can still find what the judge was unsure about.
    acceptable = (
        review.hard_requirements_satisfied
        and goal_met
        and _selectable(stage, recommended)
        and (confident or policy.level == 3)
    )
    if acceptable:
        return GateAction(
            kind="approve",
            evidence_id=recommended,
            needs_attention=bool(review.request_human_review),
            comment=f"AI judge approved ({review.confidence:.2f} confidence): {review.summary}"[:900],
            reason="hard requirements met",
        )

    rejections = ai_rejection_count(stage)
    # D10 only assembles evidence: rejecting it regenerates the same package, so the judge cannot correct
    # anything here and must not loop. It is stuck at once; rolling back is a person's decision.
    unavailable = review_unavailable(review)
    # A stage that escalated already spent its attempts; see retry_escalated_gates.
    spent = bool((getattr(stage, "metrics", None) or {}).get("escalated")) and not policy.retry_escalated_gates
    can_correct = stage.stage_id != "D10" and not unavailable and not spent and not _repeats_itself(stage, review)
    if can_correct and rejections < policy.max_ai_rejections and (review.issues or review.recommended_changes or review.summary):
        return GateAction(
            kind="reject",
            comment=_correction_text(review),
            reason=f"attempt {rejections + 1} of {policy.max_ai_rejections}: judge asks for a correction",
        )

    # The judge is stuck. Level 3's promise is never to ask, so there "ask" is not available.
    if policy.level == 3:
        mode = "fail" if policy.on_stuck == "fail" else "deliver_best"
    else:
        # Shipping a candidate nobody approved is only acceptable for a user who chose autopilot.
        mode = "ask" if policy.on_stuck == "deliver_best" else policy.on_stuck
    if mode == "ask":
        return GateAction(kind="ask_human", reason="the AI judge could not clear this stage")
    if mode == "fail":
        return GateAction(
            kind="halt",
            reason=f"the AI judge could not clear {stage.stage_id} within {policy.max_ai_rejections} correction(s)",
        )
    best = _best_selectable(stage, review)
    if best is None:
        return GateAction(kind="halt", reason=f"no deliverable candidate exists at {stage.stage_id}")
    return GateAction(
        kind="approve",
        evidence_id=best,
        needs_attention=True,
        comment=(
            (
                f"The AI judge could not review {stage.stage_id} (its model did not answer), so the best candidate by "
                "deterministic score was chosen without a visual judgement."
                if unavailable
                else f"AI judge shipped the best available candidate at {stage.stage_id} after "
                f"{rejections} correction(s); it did not clear every check. {review.summary}"
            )
        )[:900],
        reason="on_stuck=deliver_best",
    )


def unverified_equipment_motion(run: Any) -> bool:
    """Older D9 records could approve bent or entirely unmeasured weapons."""
    spec = getattr(run, "spec", None)
    if getattr(spec, "behavior", None) != "deformable_animated":
        return False
    d9 = run.stage("D9")
    armed = any(item.category in {"weapon", "shield"} and item.rigid for item in spec.equipment)
    inventory = any(e.metrics.get("role") == "equipment_inventory" for e in d9.evidence)
    if not (armed or inventory):
        return False
    candidate = next((e for e in reversed(d9.evidence) if e.metrics.get("role") == "candidate_runtime_glb"), None)
    if candidate is None:
        return False
    return not any(
        e.metrics.get("role") == "delivery_measurement"
        and e.metrics.get("iteration") == d9.iteration
        and e.metrics.get("source_glb_sha256") == candidate.sha256
        and e.metrics.get("automatic_gate_passed") is True
        for e in d9.evidence
    )


def release_status(run: Any) -> dict[str, Any]:
    """Whether a finished run may be treated as releasable, and why not.

    A run is releasable only when its final approval came from a person, or a person later confirmed it. Only the
    approval a stage currently stands on counts: history keeps every earlier one, including approvals that a later
    rollback or retry threw away.
    """
    standing = {
        stage.stage_id: next((d for d in reversed(stage.human_decisions) if d.decision == "approve"), None)
        for stage in run.stages
        if stage.state == "approved"
    }
    last_approval = standing.get("D10")
    attention = [stage_id for stage_id, d in standing.items() if d is not None and getattr(d, "needs_attention", False)]
    ai_stages = sorted(
        stage_id for stage_id, d in standing.items() if d is not None and getattr(d, "actor", "human") != "human"
    )
    final_by_ai = bool(last_approval and getattr(last_approval, "actor", "human") != "human")
    confirmed = bool(getattr(run, "release_confirmed_by", None))
    eligible = bool(last_approval) and (not final_by_ai or confirmed or not run_policy_requires_human(run))
    unverified = unverified_equipment_motion(run)
    return {
        "final_approved": bool(last_approval),
        "final_approved_by": getattr(last_approval, "actor", None) if last_approval else None,
        "ai_approved_stages": ai_stages,
        "needs_attention_stages": sorted(set(attention)),
        "release_confirmed_by": getattr(run, "release_confirmed_by", None),
        "release_eligible": eligible and not unverified,
        "reason": (
            "Equipment motion is unverified. Rebuild D9 before releasing this character."
            if unverified
            else ""
            if eligible
            else "final approval was made by an AI (the judge or an agent); a person must confirm it before releasing"
            if final_by_ai
            else "the final gate has not been approved"
        ),
    }


def run_policy_requires_human(run: Any) -> bool:
    policy = getattr(run, "autonomy", None)
    return bool(policy.release_requires_human) if policy is not None else True
