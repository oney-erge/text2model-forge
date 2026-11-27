"""Coordinator behaviour for the autonomy policy and the per-stage optimizer loop.

``StudioCoordinator`` inherits this mixin. It owns three things:

* applying the AI judge's decision at a gate the autonomy policy assigns to it (``_apply_gate_policy``);
* deciding, after a stage attempt, whether to pass, retry with a typed correction, or escalate
  (``_judge_attempt``), keeping the best attempt so far;
* opening a review gate for a stage that has none by default (``_open_review_gate``).

All state lives on the run (stages, decisions) or in ``optimizer/episodes.jsonl`` beside it, so a restarted
Studio resumes mid-loop exactly where it was.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from .autonomy import evaluate_gate, needs_extra_gate
from .referee import RefereeOutcome, plateau_reached
from .stage_optimizer import (
    Proposal,
    StageOptimizer,
    overrides_signature,
    spec_summary,
)
from .studio_models import StudioEvidence, StudioRun, StudioStageState, utc_now

_ITERATION_IN_ID = re.compile(r"-i(\d+)-")


@dataclass
class AttemptVerdict:
    kind: Literal["pass", "retry", "escalate"]
    message: str
    incumbent: StudioEvidence | None
    proposal: Proposal | None = None


def evidence_iteration(evidence_id: str) -> int | None:
    match = _ITERATION_IN_ID.search(evidence_id)
    return int(match.group(1)) if match else None


def _scalar_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if isinstance(value, (int, float, bool, str))}


class AutonomyMixin:
    """Requires ``self.store``, ``self._qwen_factory``, ``self._stage_settings`` from StudioCoordinator."""

    _optimizer_factory: Callable[[StudioRun], StageOptimizer | None]

    def _init_optimizer(self, optimizer_factory: Callable[[StudioRun], StageOptimizer | None] | None, real_qwen: bool) -> None:
        if optimizer_factory is not None:
            self._optimizer_factory = optimizer_factory
            return

        def build(run: StudioRun) -> StageOptimizer | None:
            # Injected fake reviewers (tests) must never trigger real HTTP calls to a local model server.
            if not real_qwen or not run.optimizer.enabled:
                return None
            return StageOptimizer(
                policy=run.optimizer,
                episode_path=self.store.run_root(run.run_id) / "optimizer" / "episodes.jsonl",
                model=run.model,
                base_url=run.localdeploy_url,
                timeout_seconds=run.llm_timeout_seconds,
            )

        self._optimizer_factory = build

    def _make_room_for_reviewer(self, run: StudioRun) -> None:
        """On a card that cannot hold the reviewer and ComfyUI together, hand the GPU to the reviewer first.

        The optimizer and the referee call the reviewer directly, bypassing the wrapper that does this for every
        other reviewer call (see _VramHandoff), so without it a correction on an 8 GB card would thrash. Best effort:
        if ComfyUI is not running there is nothing to free.
        """
        if not (run.vram_handoff and self._real_qwen):
            return
        from .studio_pipeline import _VramHandoff

        try:
            _VramHandoff._free_comfy(run.comfy_url)
        except Exception:
            pass

    def _optimizer_for(self, run: StudioRun, stage_id: str) -> StageOptimizer | None:
        try:
            optimizer = self._optimizer_factory(run)
        except Exception:  # an unusable optimizer must never break the stage it was meant to help
            return None
        return optimizer if optimizer is not None and optimizer.active_for(stage_id) else None

    # ------------------------------------------------------------------------------------------------ budgets

    def _run_budget_exhausted(self, run: StudioRun) -> str | None:
        limit = run.budgets.max_run_minutes
        if limit is None:
            return None
        spent = self.store.active_seconds(run.run_id) / 60
        if spent > limit:
            return f"the run's {limit:g}-minute budget is spent ({spent:.1f} minutes of pipeline work)"
        return None

    # ------------------------------------------------------------------------------------------ gate policy

    def _apply_gate_policy(self, run_id: str) -> bool:
        """Record the AI judge's decision at a gate the policy assigns to it. True if a decision was recorded."""
        run = self.store.load(run_id)
        if run.run_mode != "production":
            return False
        stage = next((item for item in run.stages if item.state == "awaiting_review"), None)
        if stage is None or not stage.gate_required:
            return False
        action = evaluate_gate(run.autonomy, stage)
        if action.kind == "ask_human":
            return False
        if action.kind == "halt":
            if not stage.message.startswith("Autopilot halted"):
                stage.message = f"Autopilot halted at {stage.stage_id}: {action.reason}. You can still decide this gate."
                self.store.event(run, "autonomy_halted", {"stage_id": stage.stage_id, "reason": action.reason})
            return False
        review = stage.qwen_reviews[-1]
        judge = {
            "model": run.model,
            "review_id": review.review_id,
            "confidence": review.confidence,
            "needs_attention": action.needs_attention,
            "autonomy_level": run.autonomy.level,
        }
        try:
            if action.kind == "approve":
                self.store.decide(
                    run_id, stage.stage_id, "approve", action.comment, action.evidence_id,
                    actor="ai_judge", judge=judge,
                )
            else:
                overrides = self._correction_overrides(run, stage)
                self.store.decide(
                    run_id, stage.stage_id, "edit" if overrides else "reject", action.comment, None,
                    overrides=overrides or None, actor="ai_judge", judge=judge,
                )
        except ValueError as exc:
            # A decision the store refuses is a policy/evidence mismatch, not something to retry in a loop:
            # hand the gate to a person and say why.
            refreshed = self.store.load(run_id)
            self.store.event(
                refreshed, "autonomy_decision_refused", {"stage_id": stage.stage_id, "error": str(exc)[:400]}
            )
            return False
        return True

    def _correction_overrides(self, run: StudioRun, stage: StudioStageState) -> dict[str, Any]:
        """Typed overrides for the next attempt when the judge rejects at a gate; {} when there is no proposal."""
        optimizer = self._optimizer_for(run, stage.stage_id)
        if optimizer is None or run.optimizer.mode != "auto":
            return {}
        proposal = self._propose(run, stage, optimizer)
        if not optimizer.usable(proposal):
            return {}
        assert proposal is not None
        self._remember_proposal(stage, proposal, applied=True)
        return {**self._correction_base(optimizer, stage.stage_id), **proposal.overrides}

    # ----------------------------------------------------------------------------------------- the optimizer

    def _attempt_rows(self, optimizer: StageOptimizer, stage_id: str) -> list[dict[str, Any]]:
        return [row for row in optimizer.log.read(stage_id) if row.get("kind") == "attempt"]

    def _correction_base(self, optimizer: StageOptimizer, stage_id: str) -> dict[str, Any]:
        """The settings the next correction builds on, so fixes accumulate: the best attempt's, or with no best yet
        the last attempt that ran. Applied alone, each correction silently dropped the one before it, and a mesh that
        needed both a remesh and a fragment filter could never get both. A correction that could not run is never
        built on."""
        rows = [row for row in self._attempt_rows(optimizer, stage_id) if row.get("outcome") != "failed_to_run"]
        if not rows:
            return {}
        best_id = (optimizer.log.incumbent(stage_id) or {}).get("incumbent_evidence_id")
        for row in reversed(rows):
            if best_id and row.get("candidate_evidence_id") == best_id:
                return dict(row.get("applied_overrides") or {})
        return dict(rows[-1].get("applied_overrides") or {})

    def _evidence_path(self, run: StudioRun, evidence: StudioEvidence) -> Path:
        return self.store.artifact_path(run.run_id, evidence.relative_path)

    def _find_evidence(self, stage: StudioStageState, evidence_id: str | None) -> StudioEvidence | None:
        return next((item for item in stage.evidence if item.evidence_id == evidence_id), None)

    def _context_images(self, run: StudioRun, stage: StudioStageState, candidate: StudioEvidence | None) -> list[dict[str, Any]]:
        from .studio_qwen import _image_content

        images: list[dict[str, Any]] = []
        try:
            concept_stage = run.stage("D1")
            approved = [d for d in concept_stage.human_decisions if d.decision == "approve" and d.selected_evidence_id]
            if approved:
                concept = self._find_evidence(concept_stage, approved[-1].selected_evidence_id)
                if concept is not None and concept.media_type.startswith("image/"):
                    images.append(_image_content(self._evidence_path(run, concept)))
        except Exception:
            pass
        if candidate is not None and candidate.media_type.startswith("image/"):
            try:
                images.append(_image_content(self._evidence_path(run, candidate)))
            except Exception:
                pass
        return images

    def _available_backends(self, run: StudioRun) -> list[str]:
        """Image-to-3D backends the judge may switch between: the one in use, plus any that can really run here.

        The native Hunyuan3D route needs its checkpoint in the local ComfyUI; a worker needs a machine binding. Offering
        a backend that is not installed turns a correction into a crash (found on the first live run), so the model is
        only shown what exists.
        """
        settings = self._stage_settings(run, "D2")
        current = str(settings.get("backend", "hunyuan3d"))
        backends = [current]
        if current != "hunyuan3d" and self._real_comfy:
            try:
                wanted = str(settings.get("checkpoint", "hunyuan3d-dit-v2_fp16.safetensors"))
                if wanted in self._comfy_factory(run).checkpoints():
                    backends.append("hunyuan3d")
            except Exception:
                pass
        try:
            from .config import load_local_config

            config = load_local_config()
            if config is not None:
                for worker_id in ("trellis2.4b", "instantmesh.large", "triposg.1.5b"):
                    if worker_id in config.workers and worker_id not in backends:
                        backends.append(worker_id)
        except Exception:
            pass
        return backends

    def _propose(
        self,
        run: StudioRun,
        stage: StudioStageState,
        optimizer: StageOptimizer,
        *,
        candidate: StudioEvidence | None = None,
    ) -> Proposal | None:
        if run.spec is None:
            return None
        review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
        if candidate is None:
            candidate = next(
                (item for item in reversed(stage.evidence) if item.media_type.startswith("image/") and "diagnostic" in item.evidence_id),
                None,
            )
        history = self._attempt_rows(optimizer, stage.stage_id)
        self._make_room_for_reviewer(run)
        settings = dict(self._stage_settings(run, stage.stage_id))
        settings.update(self._correction_base(optimizer, stage.stage_id))
        try:
            proposal = optimizer.propose(
                stage_id=stage.stage_id,
                spec_summary=spec_summary(run.spec),
                current_settings=settings,
                numeric=_scalar_metrics(stage.metrics),
                review=(
                    {
                        "summary": review.summary,
                        "issues": review.issues[:5],
                        "recommended_changes": review.recommended_changes[:5],
                        "confidence": review.confidence,
                    }
                    if review is not None
                    else {}
                ),
                history=history,
                image_content=self._context_images(run, stage, candidate),
                available_backends=self._available_backends(run) if stage.stage_id == "D2" else None,
            )
        except Exception as exc:  # the loop is an enhancement: a failure here falls back to the old retry
            optimizer.log.append(
                {"kind": "proposal_error", "stage_id": stage.stage_id, "iteration": stage.iteration, "error": f"{type(exc).__name__}: {exc}"[:400]}
            )
            return None
        if proposal is not None:
            optimizer.log.append(
                {"kind": "proposal", "stage_id": stage.stage_id, "iteration": stage.iteration, "proposal": proposal.as_record(), "signature": proposal.signature}
            )
        return proposal

    def _remember_proposal(self, stage: StudioStageState, proposal: Proposal, *, applied: bool) -> None:
        stage.optimizer_proposals.append({**proposal.as_record(), "iteration": stage.iteration, "applied": applied})
        del stage.optimizer_proposals[:-6]

    def _judge_attempt(
        self,
        run: StudioRun,
        stage_id: str,
        *,
        candidate: StudioEvidence,
        passed: bool,
        attempt_overrides: dict[str, Any],
        max_iterations: int,
        legacy_retry_message: str,
        retry_scheduled_message: str,
    ) -> AttemptVerdict:
        """After one attempt: pass, retry (possibly with a typed correction), or escalate to a gate."""
        stage = run.stage(stage_id)
        optimizer = self._optimizer_for(run, stage_id)
        exhausted = self._run_budget_exhausted(run)
        if optimizer is None:
            if passed:
                return AttemptVerdict("pass", "", candidate)
            if stage.iteration < max_iterations and not exhausted:
                return AttemptVerdict("retry", legacy_retry_message, candidate)
            return self._escalate(stage, exhausted or "", candidate)

        rows = self._attempt_rows(optimizer, stage_id)
        incumbent_row = optimizer.log.incumbent(stage_id)
        outcome, incumbent_id = self._compare_with_incumbent(
            run, stage, optimizer, candidate=candidate, passed=passed, incumbent_row=incumbent_row
        )
        optimizer.log.append(
            {
                "kind": "attempt",
                "stage_id": stage_id,
                "iteration": stage.iteration,
                "applied_overrides": attempt_overrides,
                "signature": overrides_signature(attempt_overrides) if attempt_overrides else "",
                "passed": passed,
                "outcome": outcome,
                "candidate_evidence_id": candidate.evidence_id,
                "incumbent_evidence_id": incumbent_id,
                "metrics": _scalar_metrics(stage.metrics),
            }
        )
        incumbent = self._find_evidence(stage, incumbent_id) or candidate
        if passed:
            return AttemptVerdict("pass", "", candidate)
        if exhausted:
            return self._escalate(stage, exhausted, incumbent)
        if stage.iteration >= max_iterations:
            return self._escalate(stage, f"{max_iterations} attempts are preserved", incumbent)
        outcomes = optimizer.log.outcomes(stage_id)
        if plateau_reached(outcomes, non_improvement_limit=run.optimizer.plateau_limit):
            return self._escalate(
                stage,
                f"the last {run.optimizer.plateau_limit} corrections did not improve on the best attempt",
                incumbent,
            )
        proposal = self._propose(run, stage, optimizer, candidate=candidate)
        if proposal is not None and proposal.give_up:
            return self._escalate(stage, f"the optimizer found no allowed correction: {proposal.diagnosis[:160]}", incumbent, proposal)
        if not optimizer.usable(proposal):
            return AttemptVerdict("retry", legacy_retry_message, incumbent)
        assert proposal is not None
        if run.optimizer.mode == "auto":
            stage.pending_overrides = {**self._correction_base(optimizer, stage_id), **proposal.overrides}
            self._remember_proposal(stage, proposal, applied=True)
            return AttemptVerdict(
                "retry",
                retry_scheduled_message.format(operation=proposal.operation_id, diagnosis=proposal.diagnosis[:160]),
                incumbent,
                proposal,
            )
        self._remember_proposal(stage, proposal, applied=False)
        return AttemptVerdict("retry", legacy_retry_message + f" Optimizer advises {proposal.operation_id} (not applied).", incumbent, proposal)

    @staticmethod
    def _escalate(stage: StudioStageState, message: str, candidate: Any, proposal: Any = None) -> AttemptVerdict:
        """Hand the stage to its gate owner, recording that it opened because the stage could do no better."""
        stage.metrics = {**stage.metrics, "escalated": True}
        return AttemptVerdict("escalate", message, candidate, proposal)

    def _compare_with_incumbent(
        self,
        run: StudioRun,
        stage: StudioStageState,
        optimizer: StageOptimizer,
        *,
        candidate: StudioEvidence,
        passed: bool,
        incumbent_row: dict[str, Any] | None,
    ) -> tuple[str, str]:
        """(outcome, id of the best attempt after this one)."""
        if incumbent_row is None:
            return "baseline", candidate.evidence_id
        incumbent_id = incumbent_row["incumbent_evidence_id"]
        if passed and not incumbent_row.get("passed"):
            return RefereeOutcome.material_improvement.value, candidate.evidence_id  # hard gates outrank looks
        if incumbent_row.get("passed") and not passed:
            return RefereeOutcome.regression.value, incumbent_id
        # Measurements outrank the visual referee too. Live: a three-legged mesh that passed every check was judged
        # "no meaningful difference" from a four-legged one, and the four-legged one was kept and shipped.
        mine = stage.metrics.get("measured_failed")
        theirs = (incumbent_row.get("metrics") or {}).get("measured_failed")
        if mine is not None and theirs is not None and mine != theirs:
            if mine < theirs:
                return RefereeOutcome.material_improvement.value, candidate.evidence_id
            return RefereeOutcome.regression.value, incumbent_id
        incumbent = self._find_evidence(stage, incumbent_id)
        if not run.optimizer.blinded_comparison or incumbent is None or incumbent.evidence_id == candidate.evidence_id:
            return RefereeOutcome.uncertain.value, incumbent_id
        try:
            from .studio_qwen import _image_content

            self._make_room_for_reviewer(run)
            outcome, decisions = optimizer.compare(
                stage_id=stage.stage_id,
                pair_id=f"{run.run_id}.{stage.stage_id.lower()}.i{stage.iteration:02d}".replace("_", "-"),
                candidate_image=_image_content(self._evidence_path(run, candidate)),
                incumbent_image=_image_content(self._evidence_path(run, incumbent)),
                numeric=_scalar_metrics(stage.metrics),
                locked_invariants=list(run.spec.locked_features) if run.spec else [],
            )
        except Exception as exc:
            optimizer.log.append(
                {"kind": "referee_error", "stage_id": stage.stage_id, "iteration": stage.iteration, "error": f"{type(exc).__name__}: {exc}"[:400]}
            )
            return RefereeOutcome.uncertain.value, incumbent_id
        winner = candidate.evidence_id if outcome is RefereeOutcome.material_improvement else incumbent_id
        return outcome.value, winner

    # ---------------------------------------------------------------------------------------------- gates

    def _open_review_gate(
        self,
        run: StudioRun,
        stage: StudioStageState,
        evidence: StudioEvidence,
        review: Any,
        message: str,
    ) -> None:
        """Hold a stage that normally approves itself at a review gate, pointing the reviewer at ``evidence``."""
        stage.gate_required = True
        stage.state = "awaiting_review"
        stage.message = message
        # StudioStore.decide() refuses to approve evidence that is not marked selectable, so the candidate a
        # reviewer is asked to judge must be.
        evidence.metrics["selectable"] = True
        review.recommended_evidence_id = evidence.evidence_id
        run.state = "awaiting_review"
        self.store.event(run, "human_gate_ready", {"stage_id": stage.stage_id, "iteration": stage.iteration})

    def _gate_after_crash(self, run: StudioRun, stage: StudioStageState, incumbent: StudioEvidence, reason: str) -> None:
        """Open the stage's gate on its best attempt after the latest attempt crashed.

        The crashed attempt produced no review, and whoever owns the gate will not decide on a review of an earlier
        attempt. So the gate carries a review for this attempt that says what happened and points at the incumbent;
        the stage's goal is marked unmet so a judge treats it as a miss rather than a pass.
        """
        previous = stage.qwen_reviews[-1]
        stage.metrics = {**stage.metrics, "escalated": True}
        review = previous.model_copy(
            update={
                "review_id": f"{stage.stage_id.lower()}.crash-gate.{stage.iteration:02d}",
                "iteration": stage.iteration,
                "summary": f"Attempt {stage.iteration} crashed ({reason[:160]}). The best earlier attempt is offered instead. {previous.summary}"[:900],
                "issues": [f"attempt {stage.iteration} failed to run: {reason[:200]}", *previous.issues[:5]],
                "recommended_evidence_id": incumbent.evidence_id,
                "candidate_ranking": [incumbent.evidence_id],
                "created_at": utc_now(),
            }
        )
        stage.qwen_reviews.append(review)
        stage.metrics = {**stage.metrics, "qwen_goal_satisfied": False}
        self._open_review_gate(
            run, stage, incumbent, review,
            f"Attempt {stage.iteration} failed ({reason[:120]}); this is the best attempt so far.",
        )

    def _gate_wanted(self, run: StudioRun, stage_id: str) -> bool:
        return needs_extra_gate(run.autonomy, stage_id)

    # ------------------------------------------------------------------------------- selected-iteration helpers

    def _approved_iteration(self, run: StudioRun, stage_id: str) -> int | None:
        """The attempt a decision selected, or None when the stage approved its own latest attempt."""
        stage = run.stage(stage_id)
        approvals = [item for item in stage.human_decisions if item.decision == "approve" and item.selected_evidence_id]
        return evidence_iteration(approvals[-1].selected_evidence_id) if approvals else None

    # --------------------------------------------------------------------------- hard-gate failure recovery

    def _recover_stage_failure(
        self,
        run: StudioRun,
        stage_id: str,
        error: Exception,
        *,
        attempt_overrides: dict[str, Any],
        attempt_root: Path,
        max_iterations: int,
        context_stage: str | None = None,
    ) -> bool:
        """Turn a worker that failed its own hard gate into a typed correction and a scheduled retry.

        Returns True when a retry was scheduled (the caller returns), False when the caller should re-raise.
        Timeouts, cancellations and out-of-memory failures are not corrections of the stage's parameters and
        keep going through the existing automatic-retry path.
        """
        detail = f"{type(error).__name__}: {error}"
        lowered = detail.lower()
        if any(token in lowered for token in ("timed_out=true", "cancelled=true", "out of memory", "cuda oom", "admission denied")):
            return False
        stage = run.stage(stage_id)
        optimizer = self._optimizer_for(run, stage_id)
        if optimizer is None or run.optimizer.mode != "auto":
            return False
        if self._run_budget_exhausted(run):
            return False
        out_of_attempts = stage.iteration >= max_iterations
        attempt_root.mkdir(parents=True, exist_ok=True)
        failure = attempt_root / "failure.json"
        import json

        failure.write_text(
            json.dumps({"stage_id": stage_id, "iteration": stage.iteration, "error": detail[:1500], "overrides": attempt_overrides}, indent=2),
            encoding="utf-8",
        )
        self.store.evidence(
            run, stage_id, failure,
            evidence_id=f"{stage_id.lower()}-i{stage.iteration:02d}-failure",
            label=f"Failed attempt {stage.iteration}: hard gate",
            media_type="application/json",
            metrics={"iteration": stage.iteration, "selectable": False, "role": "failure"},
        )
        stage.metrics = {"worker_error": detail[:480], "hard_gate_failed": True}
        previous = optimizer.log.incumbent(stage_id)
        optimizer.log.append(
            {
                "kind": "attempt",
                "stage_id": stage_id,
                "iteration": stage.iteration,
                "applied_overrides": attempt_overrides,
                "signature": overrides_signature(attempt_overrides) if attempt_overrides else "",
                "passed": False,
                "outcome": "failed_hard_gate",
                "candidate_evidence_id": "",
                "incumbent_evidence_id": (previous or {}).get("incumbent_evidence_id", ""),
                "metrics": {"worker_error": detail[:300]},
            }
        )
        if out_of_attempts:
            # An attempt past the stage's own limit exists only because the judge asked for one more try at the
            # escalated gate. Its crash must not cost the run the best attempt it already has: hand that to whoever
            # owns the gate.
            incumbent = self._find_evidence(stage, (previous or {}).get("incumbent_evidence_id"))
            if incumbent is None or not stage.qwen_reviews:
                return False
            stage.pending_overrides = {}
            stage.progress = 1
            stage.finished_at = utc_now()
            self._gate_after_crash(run, stage, incumbent, f"a hard gate failed: {detail}")
            return True
        image_source = None
        if context_stage:
            image_source = next(
                (item for item in reversed(run.stage(context_stage).evidence) if item.media_type.startswith("image/") and "diagnostic" in item.evidence_id),
                None,
            )
        proposal = self._propose(run, stage, optimizer, candidate=image_source)
        if not optimizer.usable(proposal):
            return False
        assert proposal is not None
        stage.pending_overrides = {**self._correction_base(optimizer, stage_id), **proposal.overrides}
        self._remember_proposal(stage, proposal, applied=True)
        stage.state = "rejected"
        stage.progress = 1
        stage.finished_at = utc_now()
        stage.message = (
            f"The attempt failed a hard gate ({detail[:120]}); the optimizer will apply "
            f"{proposal.operation_id}: {proposal.diagnosis[:160]}"
        )
        self.store.event(
            run,
            "automatic_gate_rejected",
            {"stage_id": stage_id, "iteration": stage.iteration, "reason": "hard_gate_failure", "operation": proposal.operation_id},
        )
        return True

    # ------------------------------------------------------------------ a correction that cannot run

    def _recover_failed_correction(self, run_id: str, error: Exception) -> bool:
        """If the attempt that just crashed was running an optimizer correction, blame the correction, not the stage.

        The correction is recorded as tried (so it is never proposed again) and the stage retries without it. Returns
        True when a retry was scheduled. Anything else about the failure is left to the caller.
        """
        run = self.store.load(run_id)
        stage = run.stage(run.current_stage)
        optimizer = self._optimizer_for(run, stage.stage_id)
        if optimizer is None or not stage.optimizer_proposals:
            return False
        proposal = stage.optimizer_proposals[-1]
        if not proposal.get("applied") or int(proposal.get("iteration", -1)) + 1 != stage.iteration:
            return False
        # Any failure of an attempt that was running a correction is the correction's, memory included: shrinking a
        # memory plan the correction ignores (octree resolution for a worker backend) just reruns the old backend.
        detail = f"{type(error).__name__}: {error}"[:600]
        overrides = dict(proposal.get("overrides", {}))
        attempt_root = self.store.run_root(run.run_id) / f"{stage.stage_id}_correction_failures"
        attempt_root.mkdir(parents=True, exist_ok=True)
        failure = attempt_root / f"iteration-{stage.iteration:02d}.json"
        import json

        failure.write_text(
            json.dumps({"stage_id": stage.stage_id, "iteration": stage.iteration, "correction": proposal, "error": detail}, indent=2),
            encoding="utf-8",
        )
        self.store.evidence(
            run, stage.stage_id, failure,
            evidence_id=f"{stage.stage_id.lower()}-i{stage.iteration:02d}-correction-failed",
            label=f"Correction {proposal.get('operation_id')} could not run",
            media_type="application/json",
            metrics={"iteration": stage.iteration, "selectable": False, "role": "failure"},
        )
        previous = optimizer.log.incumbent(stage.stage_id)
        optimizer.log.append(
            {
                "kind": "attempt", "stage_id": stage.stage_id, "iteration": stage.iteration,
                "applied_overrides": overrides, "signature": overrides_signature(overrides), "passed": False,
                "outcome": "failed_to_run", "candidate_evidence_id": "",
                "incumbent_evidence_id": (previous or {}).get("incumbent_evidence_id", ""),
                "metrics": {"error": detail[:300]},
            }
        )
        stage.pending_overrides = self._correction_base(optimizer, stage.stage_id)
        stage.error = None
        stage.progress = 1
        stage.finished_at = utc_now()
        self.store.event(
            run, "optimizer_correction_failed",
            {"stage_id": stage.stage_id, "iteration": stage.iteration, "operation": proposal.get("operation_id"), "error": detail[:300]},
        )
        if stage.iteration >= 3:
            # No attempts are left to retry without it. Do not lose the work already done: hand the best attempt so
            # far to whoever owns the gate (a person, or the AI judge at autopilot).
            incumbent = self._find_evidence(stage, (previous or {}).get("incumbent_evidence_id"))
            if incumbent is None or not stage.qwen_reviews:
                stage.state, stage.error = "failed", detail
                return False
            self._gate_after_crash(run, stage, incumbent, f"its correction {proposal.get('operation_id')} could not run: {detail}")
            return True
        stage.state = "rejected"
        stage.message = (
            f"The optimizer's correction {proposal.get('operation_id')} could not run ({detail[:140]}); "
            "retrying without it."
        )
        run.state = "running"
        self.store.save(run)
        return True
