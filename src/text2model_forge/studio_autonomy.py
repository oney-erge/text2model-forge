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

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from . import repair
from .autonomy import evaluate_gate, gate_owner, needs_extra_gate, review_unavailable
from .referee import RefereeOutcome, plateau_reached
from .requirements import summarize
from .stage_optimizer import (
    Proposal,
    StageOptimizer,
    overrides_signature,
    spec_summary,
)
from .studio_models import StudioEvidence, StudioRun, StudioStageState, utc_now
from .studio_requirements import exhausted_targets, note_repair

_ITERATION_IN_ID = re.compile(r"-i(\d+)(?:-|$)")
_OUTCOMES = frozenset(item.value for item in RefereeOutcome)


@dataclass
class AttemptVerdict:
    kind: Literal["pass", "retry", "escalate"]
    message: str
    incumbent: StudioEvidence | None
    proposal: Proposal | None = None


def evidence_iteration(evidence_id: str) -> int | None:
    match = _ITERATION_IN_ID.search(evidence_id)
    return int(match.group(1)) if match else None


def _failed_count(metrics: dict[str, Any]) -> int | None:
    """Failed measured checks plus failed requirements, or None when neither was recorded."""
    counts = [metrics.get(key) for key in ("measured_failed", "requirements_failed")]
    if all(value is None for value in counts):
        return None
    return sum(int(value or 0) for value in counts)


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
        # D10 cannot be corrected in place, so a route is tried even where the policy would otherwise stop there.
        routable = action.kind != "ask_human" and (action.kind != "halt" or stage.stage_id == "D10")
        if routable and self._route_upstream(run, stage):
            return True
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
                if self._route_upstream(run, stage):  # the correction chose to go back instead
                    return True
                applied = stage.optimizer_proposals[-1] if overrides and stage.optimizer_proposals else None
                decided = self.store.decide(
                    run_id, stage.stage_id, "edit" if overrides else "reject", action.comment, None,
                    overrides=overrides or None, actor="ai_judge", judge=judge,
                )
                if applied is not None and applied.get("applied"):
                    kept = decided.stage(stage.stage_id)
                    kept.optimizer_proposals = [*kept.optimizer_proposals, applied][-6:]
                    note_repair(decided, target=str(applied.get("target_check", "")), stage_id=stage.stage_id,
                                operation=str(applied.get("operation_id", "")), iteration=stage.iteration)
                    self.store.save(decided)
        except ValueError as exc:
            # A decision the store refuses is a policy/evidence mismatch, not something to retry in a loop:
            # hand the gate to a person and say why.
            refreshed = self.store.load(run_id)
            self.store.event(
                refreshed, "autonomy_decision_refused", {"stage_id": stage.stage_id, "error": str(exc)[:400]}
            )
            return False
        return True

    def _route_upstream(self, run: StudioRun, stage: StudioStageState) -> bool:
        """Send a defect back to the stage that caused it (docs/plan.md §2.4). True if a rollback was recorded.

        Only when this stage asked for it, the reopened stage's gate also belongs to the AI (never past a person's
        approval), and no route has been taken in this run yet."""
        route = self._requested_route(stage)
        if route is None:
            return False
        target = str(route["overrides"].get("route_to", ""))
        if target not in {item.stage_id for item in run.stages}:
            return False
        # Never past a person: the concept and paint gates must be the AI's; other stages must not be a person's.
        owner = gate_owner(run.autonomy, target)
        if owner == "human" or (target in {"D1", "D8"} and owner != "ai"):
            return False
        # One route per run, and one more for a different requirement of yours.
        check = str(route["overrides"].get("route_check", ""))
        routed = [str(decision.overrides.get("route_check", "")) for item in run.stages
                  for decision in item.human_decisions if decision.decision == "rollback" and decision.actor == "ai_judge"]
        if len(routed) >= (2 if check else 1) or (check and check in routed):
            return False
        target_check = check or str(route.get("target_check", ""))
        # A weapon or shield made apart is not in the body's stages: redrawing the body cannot fix it, and did draw
        # the prop into the body (19 December).
        if any(item.id == target_check and item.made_apart for item in run.requirements):
            return False
        # The generator's own surface is what ships: a repaint would not change the delivered file.
        if target == "D8" and any(item.metrics.get("role") == "candidate_runtime_glb" and item.metrics.get("surface") == "generator"
                                  for item in run.stage("D9").evidence):
            return False
        if target_check in exhausted_targets(run):
            return False
        review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
        keys = ("concept_show", "concept_avoid", "surface_show", "surface_avoid", "seed", "route_check")
        overrides = {key: route["overrides"][key] for key in keys if route["overrides"].get(key)}
        shown = overrides.get("concept_show") or overrides.get("surface_show") or []
        comment = (f"The AI judge routed this back to {target}: {route.get('diagnosis', '')} "
                   f"Show: {'; '.join(shown)}.")[:900]
        judge = {
            "model": run.model,
            "review_id": review.review_id if review else None,
            "confidence": route.get("confidence"),
            "needs_attention": False,
            "autonomy_level": run.autonomy.level,
        }
        try:
            decided = self.store.decide(run.run_id, stage.stage_id, "rollback", comment, None,
                                        overrides=overrides or None, target_stage_id=target, actor="ai_judge",
                                        judge=judge)
        except ValueError as exc:
            self.store.event(self.store.load(run.run_id), "autonomy_decision_refused",
                             {"stage_id": stage.stage_id, "error": str(exc)[:400]})
            return False
        note_repair(decided, target=target_check, stage_id=stage.stage_id,
                    operation=str(route.get("operation_id", "")), iteration=stage.iteration, owner=target)
        self.store.save(decided)
        return True

    @staticmethod
    def _requested_route(stage: StudioStageState) -> dict[str, Any] | None:
        """The route the latest attempt's correction asked for, if any."""
        if not stage.optimizer_proposals:
            return None
        latest = stage.optimizer_proposals[-1]
        if latest.get("route") and int(latest.get("iteration", -1)) == stage.iteration:
            return latest
        return None

    @staticmethod
    def _routes_taken(run: StudioRun) -> int:
        return sum(1 for item in run.stages for decision in item.human_decisions
                   if decision.decision == "rollback" and decision.actor == "ai_judge")

    def _correction_overrides(self, run: StudioRun, stage: StudioStageState) -> dict[str, Any]:
        """Typed overrides for the next attempt when the judge rejects at a gate; {} when there is no proposal."""
        optimizer = self._optimizer_for(run, stage.stage_id)
        if optimizer is None or run.optimizer.mode != "auto":
            return {}
        proposal = self._propose(run, stage, optimizer)
        if not optimizer.usable(proposal):
            return {}
        assert proposal is not None
        if proposal.overrides.get("route_to"):
            # A route is taken at the gate itself (_route_upstream), never applied to this stage.
            self._record_route(stage, proposal)
            return {}
        self._remember_proposal(stage, proposal, applied=True)
        return {**self._correction_base(optimizer, stage.stage_id, stage), **proposal.overrides}

    @staticmethod
    def _record_route(stage: StudioStageState, proposal: Proposal) -> None:
        stage.optimizer_proposals.append({**proposal.as_record(), "iteration": stage.iteration, "applied": False,
                                          "route": True})
        del stage.optimizer_proposals[:-6]

    def _propose_final_repair(self, run: StudioRun, stage: StudioStageState) -> None:
        """A requirement the delivered asset misses goes to the optimizer, which picks the stage and change that can
        fix it. The gate owner then takes the route, or a person sees it as the recommendation."""
        optimizer = self._optimizer_for(run, stage.stage_id)
        if optimizer is None:
            return
        proposal = self._propose(run, stage, optimizer)
        if proposal is None or proposal.give_up:
            stage.message += " The optimizer found no change that would fix the missed requirement."
            return
        if optimizer.usable(proposal) and proposal.overrides.get("route_to") and run.optimizer.mode == "auto":
            self._record_route(stage, proposal)
        stage.message = (f"A requirement is not met. Recommended: go back to {proposal.overrides.get('route_to', 'an earlier stage')}: "
                         f"{proposal.diagnosis[:200]}")

    # ----------------------------------------------------------------------------------------- the optimizer

    def _attempt_rows(self, optimizer: StageOptimizer, stage_id: str) -> list[dict[str, Any]]:
        return [row for row in optimizer.log.read(stage_id) if row.get("kind") == "attempt"]

    def _correction_base(
        self, optimizer: StageOptimizer, stage_id: str, stage: StudioStageState | None = None,
    ) -> dict[str, Any]:
        """The settings the next correction builds on, so fixes accumulate: the best attempt's, or with no best yet
        the last attempt that ran. Applied alone, each correction silently dropped the one before it, and a mesh that
        needed both a remesh and a fragment filter could never get both. A correction that could not run is never
        built on, and neither is an attempt a rollback discarded."""
        live = self._live_iterations(stage) if stage is not None else None
        rows = [row for row in self._attempt_rows(optimizer, stage_id) if live is None or row.get("iteration") in live]
        parent = self._correction_parent(rows)
        return dict((parent or {}).get("applied_overrides") or {})

    @staticmethod
    def _correction_parent(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Use the same attempt for a correction's inherited settings and its before measurements."""
        eligible = [row for row in rows if row.get("outcome") != "failed_to_run"]
        if not eligible:
            return None
        best_id = next((row["incumbent_evidence_id"] for row in reversed(eligible) if row.get("incumbent_evidence_id")), None)
        return next((row for row in reversed(eligible) if best_id and row.get("candidate_evidence_id") == best_id), eligible[-1])

    def _evidence_path(self, run: StudioRun, evidence: StudioEvidence) -> Path:
        return self.store.artifact_path(run.run_id, evidence.relative_path)

    def _find_evidence(self, stage: StudioStageState, evidence_id: str | None) -> StudioEvidence | None:
        return next((item for item in stage.evidence if item.evidence_id == evidence_id), None)

    def _context_images(self, run: StudioRun, stage: StudioStageState, candidate: StudioEvidence | None,
                        card: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        from .studio_qwen import _image_content

        # Prefer a matched pair of hash-checked part crops when the failure
        # card can identify one. Older runs or uncertain locations use the
        # original concept and review board instead.
        if stage.stage_id in {"D8", "D10"} and card:
            try:
                from .hashing import sha256_file
                observations = card.get("part_color_observations") or []
                anchors = card.get("concept_anchors") or []
                d1 = run.stage("D1")
                selected = next((item.selected_evidence_id for item in reversed(d1.human_decisions)
                                 if item.decision == "approve" and item.selected_evidence_id), None)
                anchor_evidence = next((item for item in d1.evidence if item.metrics.get("role") == "concept_anchors"
                                        and item.metrics.get("source_evidence_id") == selected), None)
                observed_evidence = next((item for item in reversed(stage.evidence)
                                          if item.metrics.get("role") == "surface_part_observations"
                                          and item.metrics.get("iteration") == stage.iteration), None)
                if anchor_evidence and observed_evidence:
                    for observed in observations:
                        anchor = next((item for item in anchors if observed.get("requirement_id")
                                       in item.get("requirement_ids", [])), None)
                        if not anchor or not anchor.get("crop_sha256") or not observed.get("target_crop_sha256"):
                            continue
                        anchor_root = self._evidence_path(run, anchor_evidence).parent.resolve()
                        observed_root = self._evidence_path(run, observed_evidence).parent.resolve()
                        left = (anchor_root / str(anchor.get("crop", ""))).resolve()
                        right = (observed_root / str(observed.get("target_crop", ""))).resolve()
                        if (left.is_relative_to(anchor_root) and right.is_relative_to(observed_root)
                                and left.is_file() and right.is_file()
                                and sha256_file(left) == anchor["crop_sha256"]
                                and sha256_file(right) == observed["target_crop_sha256"]):
                            return [{"type": "text", "text": "Selected concept part"}, _image_content(left),
                                    {"type": "text", "text": "Same part on the current unlit surface"}, _image_content(right)]
            except (OSError, ValueError, KeyError):
                pass
        images: list[dict[str, Any]] = []
        try:
            concept_stage = run.stage("D1")
            approved = [d for d in concept_stage.human_decisions if d.decision == "approve" and d.selected_evidence_id]
            if approved:
                concept = self._find_evidence(concept_stage, approved[-1].selected_evidence_id)
                if concept is not None and concept.media_type.startswith("image/"):
                    image = _image_content(self._evidence_path(run, concept))
                    images.extend([{"type": "text", "text": f"Approved concept reference ({concept.evidence_id})"}, image])
        except Exception:
            pass
        if candidate is not None and candidate.media_type.startswith("image/"):
            try:
                image = _image_content(self._evidence_path(run, candidate))
                images.extend([{"type": "text", "text": f"{stage.stage_id} attempt evidence ({candidate.evidence_id})"}, image])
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

    def _surface_allowed_operations(self, run: StudioRun, stage: StudioStageState) -> set[str]:
        """Offer only repairs that can affect this backend and this attempt."""
        # Going back to the concept is for a concept that shows the wrong colour or material. When the concept passed what
        # fails here, the paint lost it: an elf's mesh, rig and motion were thrown away because its leather armour came out
        # "flat, reddish-brown" at D8, a requirement the concept had passed (17 December).
        route = set() if self._concept_passed_what_fails_here(run, stage) else {"route.concept"}
        if self._stage_settings(run, "D8").get("backend", "views") == "trellis2":
            return {"surface.retexture"} | route
        allowed = {"surface.repaint"} | route
        report = self._find_evidence(stage, f"d8-i{stage.iteration:02d}-validation")
        if report is None or report.metrics.get("role") != "surface_validation":
            return allowed
        try:
            raw = self._evidence_path(run, report).read_bytes()
            if hashlib.sha256(raw).hexdigest() == report.sha256:
                validation = json.loads(raw)
                registration = validation.get("reference_registration", {})
                if registration.get("status") == "registered":
                    allowed.add("surface.reproject")
                    # The projection-time repairs (plan N.4): they need the registration's crop box to place a
                    # concept anchor, and a located anchor for a failed requirement to act on.
                    if "crop_box" in registration:
                        allowed |= self._anchored_surface_repairs(run, stage)
                objects = (validation.get("projection_metrics") or {}).values()
                if any(isinstance(item, dict) and item.get("uncovered_vertices", 0) > 0 for item in objects):
                    allowed.add("surface.fill_hidden")
        except (OSError, ValueError, AttributeError):
            pass  # Missing, changed or malformed evidence cannot justify a retry.
        return allowed

    @staticmethod
    def _concept_passed_what_fails_here(run: StudioRun, stage: StudioStageState) -> bool:
        """Every requirement failing at this stage passed on the approved concept (and at least one fails here)."""
        from .requirements import current_results

        failed = {item.requirement_id for item in current_results(stage) if item.result == "fail"}
        if not failed:
            return False
        concept = {item.requirement_id: item.result for item in current_results(run.stage("D1"))}
        return all(concept.get(requirement) == "pass" for requirement in failed)

    def _anchored_surface_repairs(self, run: StudioRun, stage: StudioStageState) -> set[str]:
        """recolor_part and exclude_region, when a failed colour or material requirement has a located anchor."""
        from .requirements import current_results
        from .surface_edits import anchored_requirements

        try:
            anchors = self._selected_concept_anchors(run)
        except (ValueError, RuntimeError, OSError):
            return set()
        failed = {item.requirement_id for item in current_results(stage) if item.result == "fail"}
        kinds = {item.id: item.kind for item in run.requirements}
        surface_failures = {item for item in failed if kinds.get(item) in {"color", "material"}}
        offered = set()
        if surface_failures & anchored_requirements(anchors, with_colour=True):
            offered.add("surface.recolor_part")
        if surface_failures & anchored_requirements(anchors):
            offered.add("surface.exclude_region")
        return offered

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
                (item for item in reversed(stage.evidence) if item.media_type.startswith("image/") and any(
                    word in item.evidence_id for word in ("diagnostic", "comparison-board", "surface-board", "final-board"))),
                None,
            )
        live = self._live_iterations(stage)
        history = [row for row in self._attempt_rows(optimizer, stage.stage_id) if row.get("iteration") in live]
        if review is not None and review_unavailable(review):
            # The reviewer failed to answer; that is not a defect of the asset to correct (live, a parsing error was
            # diagnosed as image "artifacts" and answered with a reseed).
            return None
        card = self._failure_card(run, stage, optimizer, history)
        if card is not None and not card["options"]:
            proposal = self._owned_elsewhere(stage, card)
            optimizer.log.append({"kind": "proposal", "stage_id": stage.stage_id, "iteration": stage.iteration,
                                  "proposal": proposal.as_record(), "signature": "", "card": card})
            return proposal
        self._make_room_for_reviewer(run)
        settings = dict(self._stage_settings(run, stage.stage_id))
        settings.update(self._correction_base(optimizer, stage.stage_id, stage))
        if stage.stage_id == "D3":
            settings["voxel_face_cap"] = self._budgeted_voxel_faces(run, 0)
            # Proposals build on the incumbent. Its Blender receipt says whether if_needed actually remeshed.
            incumbent_id = next((row["incumbent_evidence_id"] for row in reversed(history)
                                 if row.get("incumbent_evidence_id")), None)
            incumbent = self._find_evidence(stage, incumbent_id)
            if incumbent is not None:
                for key in ("manifold_policy", "voxel_fraction", "voxel_target_faces", "voxel_remesh_applied"):
                    if key in incumbent.metrics:
                        settings[key] = incumbent.metrics[key]
        try:
            proposal = optimizer.propose(
                stage_id=stage.stage_id,
                spec_summary=spec_summary(run.spec, brief=run.description, must_have=run.must_have_features),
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
                image_content=self._context_images(run, stage, candidate, card),
                available_backends=self._available_backends(run) if stage.stage_id == "D2" else None,
                allowed_operations=self._surface_allowed_operations(run, stage) if stage.stage_id == "D8" else None,
                card=card,
            )
        except Exception as exc:  # the loop is an enhancement: a failure here falls back to the old retry
            optimizer.log.append(
                {"kind": "proposal_error", "stage_id": stage.stage_id, "iteration": stage.iteration, "error": f"{type(exc).__name__}: {exc}"[:400]}
            )
            return None
        if proposal is not None and run.source_image and proposal.overrides.get("route_to"):
            return None  # the free-diagnosis prompt offers every change; the same rule applies there
        if proposal is not None:
            record = {"kind": "proposal", "stage_id": stage.stage_id, "iteration": stage.iteration,
                      "proposal": proposal.as_record(), "signature": proposal.signature}
            if card is not None:
                record["card"] = card  # what the model was shown, so a replay can ask again
            optimizer.log.append(record)
        return proposal

    # ------------------------------------------------------------------------------------ the repair card

    def _attempt_check_records(self, run: StudioRun, stage: StudioStageState, iteration: int | None = None) -> list[dict[str, Any]]:
        """The checks of one attempt (default: the current one), from its checklist or measurements file."""
        iteration = stage.iteration if iteration is None else iteration
        prefix = f"{stage.stage_id.lower()}-i{iteration:02d}"
        records: list[dict[str, Any]] = []
        for suffix in ("checklist", "measurements"):
            item = self._find_evidence(stage, f"{prefix}-{suffix}")
            if item is not None:
                records = repair.read_check_results(self._evidence_path(run, item))
                if records:
                    break
        item = self._find_evidence(stage, f"{prefix}-requirements")
        if item is not None:
            judged = repair.read_check_results(self._evidence_path(run, item))
            # A requirement a measurement or check already answered is listed once, under that check.
            records += [entry for entry in judged if not records or entry.get("method") not in {"measured", "check"}]
        return records

    def _upstream_facts(self, run: StudioRun, stage_id: str) -> dict[str, Any]:
        """What the approved concept itself got right or wrong, for a failure found in the mesh."""
        if stage_id not in {"D2", "D3"}:
            return {}
        try:
            concept = self._latest_selected_metrics(run, "D1")  # type: ignore[attr-defined]
        except Exception:
            return {}
        facts: dict[str, Any] = {}
        if "requirements_ok" in concept:
            facts["concept_met_the_brief_checks"] = concept.get("requirements_ok")
        if concept.get("requirement_failed"):
            facts["concept_failed"] = concept["requirement_failed"]
        return facts

    def _failure_card(
        self, run: StudioRun, stage: StudioStageState, optimizer: StageOptimizer, history: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """The labelled context for a failed attempt, or None when its checks are not recorded (then the older free
        diagnosis runs)."""
        records = self._attempt_check_records(run, stage)
        failed = repair.failed_check_ids(records)
        if not failed:
            return None
        spent = exhausted_targets(run)
        open_failed = [item for item in failed if item not in spent]
        _, operations = optimizer.catalog_for(
            stage.stage_id, available_backends=self._available_backends(run) if stage.stage_id == "D2" else None)
        available = [operation.model_fields["op"].annotation.__args__[0] for operation in operations]
        if stage.stage_id == "D8":
            allowed = self._surface_allowed_operations(run, stage)
            available = [name for name in available if name in allowed]
        if "surface.reproject" in available:
            # A projection repair cannot fix missing geometry, and needs the
            # selected concept's cutout to exist on the current lineage.
            selected_id = next((decision.selected_evidence_id for decision in reversed(run.stage("D1").human_decisions)
                                if decision.decision == "approve" and decision.selected_evidence_id), None)
            has_cutout = any(item.metrics.get("role") == "geometry_ready_alpha"
                             and item.metrics.get("source_evidence_id") == selected_id
                             for item in run.stage("D1").evidence)
            color_failure = any(item.id in failed and item.kind in {"color", "material"}
                                for item in run.requirements)
            if not has_cutout or not color_failure:
                available.remove("surface.reproject")
        if run.source_image:
            # The concept is the user's own picture: going back to D1 would only take the same picture in again.
            available = [name for name in available if name != "route.concept"]
        if stage.stage_id == "D10":
            options = self._final_route_options(run, open_failed, available)
        else:
            options = repair.shortlist(stage.stage_id, open_failed, available, history)
        upstream = self._upstream_facts(run, stage.stage_id)
        seen = self._upstream_requirements(run, stage.stage_id, failed)
        if seen:
            upstream["requirement_verdicts_at_earlier_stages"] = seen
        card = repair.failure_card(
            stage.stage_id, records, metrics=stage.metrics, history=repair.history_digest(history),
            upstream=upstream, options=options,
        )
        card["owned_elsewhere"] = repair.owned_elsewhere(stage.stage_id, failed, available)
        card["wording"] = self._requirement_wording(run, failed)
        if run.requirements:
            card["your_requirements"] = [item.text for item in run.requirements]
            card["checklist"] = [{"id": row["id"], "want": row["requirement"], "verdicts": row["stages"]}
                                 for row in summarize(run.requirements, run.stages)]
        if run.repairs:
            card["repairs_tried"] = [f"{item.operation} for {item.target} at {item.stage_id}: {item.outcome}"
                                     for item in run.repairs[-6:]]
        card["repair_budget"] = {"configured_attempts": run.optimizer.max_attempts,
                                 "plateau_limit": run.optimizer.plateau_limit,
                                 "exhausted_targets": sorted(spent)}
        from .dossier import build_dossier
        continuity = build_dossier(run).findings
        if continuity:
            card["continuity_findings"] = [item.model_dump(mode="json") for item in continuity
                                           if item.requirement_id in failed][:8]
        d1 = run.stage("D1")
        selected = next((item.selected_evidence_id for item in reversed(d1.human_decisions)
                         if item.decision == "approve" and item.selected_evidence_id), None)
        concept = self._find_evidence(d1, selected)
        anchor = next((item for item in d1.evidence if item.metrics.get("role") == "concept_anchors"
                       and item.metrics.get("source_evidence_id") == selected), None)
        if concept and anchor:
            try:
                import hashlib
                from .anchors import ConceptAnchors
                content = self._evidence_path(run, anchor).read_bytes()
                if hashlib.sha256(content).hexdigest() == anchor.sha256:
                    anchors = ConceptAnchors.model_validate_json(content)
                    if anchors.image_sha256 == concept.sha256:
                        card["concept_anchors"] = [part.model_dump(mode="json") for part in anchors.parts
                                                   if set(part.requirement_ids) & set(failed)][:8]
            except (OSError, ValueError):
                pass  # Missing or invalid evidence is unknown, never trusted.
        if concept and stage.stage_id in {"D8", "D10"}:
            observation = next((item for item in reversed(stage.evidence)
                                if item.metrics.get("role") == "surface_part_observations"
                                and item.metrics.get("iteration") == stage.iteration), None)
            albedo = next((item for item in reversed(stage.evidence)
                           if item.metrics.get("role") == "surface_albedo"
                           and item.metrics.get("iteration") == stage.iteration), None)
            if observation and albedo:
                try:
                    import hashlib
                    from .surface_part_measurements import SurfacePartObservations
                    content = self._evidence_path(run, observation).read_bytes()
                    image = self._evidence_path(run, albedo).read_bytes()
                    facts = SurfacePartObservations.model_validate_json(content)
                    if (hashlib.sha256(content).hexdigest() == observation.sha256
                            and hashlib.sha256(image).hexdigest() == albedo.sha256
                            and facts.albedo_sha256 == albedo.sha256 and facts.reference_sha256 == concept.sha256):
                        card["part_color_observations"] = [part.model_dump(mode="json") for part in facts.parts
                                                           if part.requirement_id in failed][:8]
                except (OSError, ValueError):
                    pass
        if spent & set(failed):
            card["no_further_repairs"] = sorted(spent & set(failed))
        return card

    def _owned_elsewhere(self, stage: StudioStageState, card: dict[str, Any]) -> Proposal:
        """No change this stage can make addresses the failure; say so instead of trying an unrelated one. Live,
        cleanup proposed dropping fragments for an attached fourth leg, twice."""
        failed = ", ".join(item["id"] for item in card["failed_checks"])
        elsewhere = ", ".join(card.get("owned_elsewhere") or []) or "an earlier stage"
        spent = ", ".join(card.get("no_further_repairs") or [])
        diagnosis = (f"two changes did not fix {spent}; more of the same will not, so a person should look." if spent
                     else f"{failed} cannot be fixed at {stage.stage_id}; the playbook names {elsewhere}.")
        return Proposal(
            stage_id=stage.stage_id, operation_id="", action={}, overrides={},
            diagnosis=diagnosis[:400],
            root_cause="", expected_effect="", confidence=1.0, preserve=[], give_up=True, signature="",
            target_check=card["failed_checks"][0]["id"],
        )

    @staticmethod
    def _live_iterations(stage: StudioStageState) -> set[int]:
        """Attempts whose evidence still exists. A rollback discards a stage's evidence, and its earlier attempts must
        not be compared with, built on, or counted toward a plateau."""
        found = {evidence_iteration(item.evidence_id) for item in stage.evidence}
        found.add(stage.iteration)
        return {item for item in found if item is not None}

    @staticmethod
    def _outcomes(rows: list[dict[str, Any]]) -> list[RefereeOutcome]:
        return [RefereeOutcome(row["outcome"]) for row in rows if row.get("outcome") in _OUTCOMES]

    @staticmethod
    def _applied_correction(stage: StudioStageState) -> dict[str, Any] | None:
        """The correction the current attempt ran with, if the optimizer applied one after the previous attempt."""
        if not stage.optimizer_proposals:
            return None
        latest = stage.optimizer_proposals[-1]
        if latest.get("applied") and int(latest.get("iteration", -1)) + 1 == stage.iteration:
            return latest
        return None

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

        live = self._live_iterations(stage)
        rows = [row for row in self._attempt_rows(optimizer, stage_id) if row.get("iteration") in live]
        base_row = self._correction_parent(rows)
        incumbent_row = None
        if base_row and base_row.get("candidate_evidence_id") == base_row.get("incumbent_evidence_id"):
            if self._find_evidence(stage, base_row.get("candidate_evidence_id")) is not None:
                incumbent_row = base_row
        outcome, incumbent_id = self._compare_with_incumbent(
            run, stage, optimizer, candidate=candidate, passed=passed, incumbent_row=incumbent_row
        )
        records = self._attempt_check_records(run, stage)
        checks = repair.compact_checks(records)
        applied = self._applied_correction(stage)
        parent = base_row if applied else None
        previous_checks = (parent or {}).get("checks") or {}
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
                "checks": checks,
                "parent_iteration": (parent or {}).get("iteration"),
                "parent_evidence_id": (parent or {}).get("candidate_evidence_id") or None,
                "observations": {item["id"]: item["detail"][:120] for item in records if item["kind"] == "measured"},
                # What produced this attempt, and whether it fixed what it was aimed at (docs/plan.md §2.1, step 7).
                "operation": (applied or {}).get("operation_id", ""),
                "target_check": (applied or {}).get("target_check", ""),
                "verification": repair.verification((applied or {}).get("target_check"), previous_checks, checks)
                if applied else "",
            }
        )
        incumbent = self._find_evidence(stage, incumbent_id) or candidate
        if passed:
            self.store.event(run, "candidate_selected", {
                "stage_id": stage_id, "evidence_id": candidate.evidence_id, "iteration": stage.iteration})
            return AttemptVerdict("pass", "", candidate)
        if exhausted:
            return self._escalate(stage, exhausted, incumbent)
        if stage.iteration >= max_iterations:
            return self._escalate(stage, f"{max_iterations} attempts are preserved", incumbent)
        outcomes = [*self._outcomes(rows), RefereeOutcome(outcome)] if outcome in _OUTCOMES else self._outcomes(rows)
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
        if proposal.overrides.get("route_to"):
            if self._routes_taken(run) or run.optimizer.mode != "auto":
                # One route per run; after that the stage keeps its own attempts.
                self._remember_proposal(stage, proposal, applied=False)
                return AttemptVerdict("retry", legacy_retry_message, incumbent, proposal)
            # The fix belongs to an earlier stage: open this stage's gate with the route attached. Whoever owns the
            # gate decides; the AI judge takes the route only when it also owns the earlier stage (_route_upstream).
            stage.optimizer_proposals.append({**proposal.as_record(), "iteration": stage.iteration, "applied": False,
                                              "route": True})
            del stage.optimizer_proposals[:-6]
            return self._escalate(
                stage, f"the defect comes from {proposal.overrides['route_to']}; recommended: go back and "
                f"{'; '.join(proposal.overrides.get('concept_show', []))[:160]}", incumbent, proposal)
        if run.optimizer.mode == "auto":
            stage.pending_overrides = {**self._correction_base(optimizer, stage_id, stage), **proposal.overrides}
            self._remember_proposal(stage, proposal, applied=True)
            note_repair(run, target=proposal.target_check, stage_id=stage_id, operation=proposal.operation_id,
                        iteration=stage.iteration)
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
        mine = _failed_count(stage.metrics)
        theirs = _failed_count(incumbent_row.get("metrics") or {})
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
        if repair.is_software_error(detail):
            # The software or the machine failed, not the asset: no setting of the stage can fix that. Live, a
            # FileExistsError was answered with a manifold-policy change.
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
        if not optimizer.usable(proposal) or (proposal is not None and proposal.overrides.get("route_to")):
            return False
        assert proposal is not None
        stage.pending_overrides = {**self._correction_base(optimizer, stage_id, stage), **proposal.overrides}
        self._remember_proposal(stage, proposal, applied=True)
        note_repair(run, target=proposal.target_check, stage_id=stage_id, operation=proposal.operation_id,
                    iteration=stage.iteration)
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
        for record in run.repairs:
            if record.outcome == "pending" and record.stage_id == stage.stage_id \
                    and record.operation == proposal.get("operation_id"):
                record.outcome = "inconclusive"
        stage.pending_overrides = self._correction_base(optimizer, stage.stage_id, stage)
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
