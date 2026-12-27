"""The coordinator's side of the run checklist (docs/plan.md §2.8, §5): the user's requirements and the system rows are
compiled at D0, judged at every stage that can show them, recorded against the attempt and artifact they describe, and a
failure goes into the stage's review so it rejects, repairs, or routes back to the stage that can change it. Every repair
is written to the run's ledger and checked when the same stage looks again; a change that does nothing is not repeated.
"""
from __future__ import annotations

import json
import re
import secrets
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import trace
from .concept_quality import crop_to_subject
from .requirement_judge import JudgeContext, color_shares, mesh_facts, missing_paint
from .requirements import (
    Requirement,
    RequirementResult,
    body_words,
    worn,
    build_requirements,
    current_results,
    drawn_dressed,
    drawn_without,
    emphasis,
    has_hands,
    is_carried,
    object_noun,
    without_animation_words,
    without_carried,
)
from .studio_models import RepairRecord, StudioQwenReview, StudioRun, StudioStageState
from .studio_qwen import ConceptPlan, _is_figure

_TEXTURED = ("D1", "D8", "D10")
_COLOR_KINDS = {"color", "material"}
# A piece this large (share of all faces) floating apart is a part that is not attached, not a speck.
_DETACHED = 0.003
# Two changes that did not fix a check end the repairs for it: more of the same information changes nothing.
_MAX_FAILED_REPAIRS = 2


def concept_retry_emphasis(requirements: list[Requirement], results: list[RequirementResult], *, figure: bool) -> str:
    """Turn the last candidate's failed brief requirements into a bounded next prompt prefix."""
    failed = {item.requirement_id for item in results if item.result == "fail"}
    phrases = [emphasis(item, figure=figure)[0].strip().rstrip(". ") for item in requirements if item.id in failed]
    return " ".join(f"{phrase}." for phrase in phrases[:4] if phrase)


def composed_concept_plan(run: StudioRun, stage: StudioStageState) -> ConceptPlan:
    """The concept prompt written by code: what the last attempt missed and which side things are on (image models
    often mirror them), then the user's own words. Counted parts are put in front by the pipeline's measured count
    wording, and absences are stripped from the positive prompt later."""
    figure = bool(run.spec and _is_figure(run.spec)) or has_hands(f"{run.description} {run.must_have_features or ''}")
    missed = {item.requirement_id for item in current_results(stage) if item.result == "fail"}
    wanted = [item for item in run.requirements if item.id in missed]
    wanted += [item for item in run.requirements
               if item not in wanted and item.kind == "placement" and item.side in {"left", "right"} and not item.made_apart]
    shows = [emphasis(item, figure=figure) for item in wanted]
    style = next((item for item in run.requirements if item.kind == "style"), None)
    parts = [item.rstrip(". ") + "." for item, _ in shows if item][:4]
    # Weapons and shields made on their own (D0 recorded what they are called): the picture is of the body, so the
    # user's words go in without them. A model draws what it reads, whichever side of "holding" or "no" it is on.
    carried = [noun.strip() for noun in str(run.stage("D0").metrics.get("carried") or "").split(",") if noun.strip()]
    must_have = without_animation_words(run.must_have_features or "")
    if carried and without_carried(must_have, carried) != without_carried(must_have, []):
        must_have = ""                                              # it is about the prop, which has its own make
    body = run.description
    if carried:
        # The same words the body spec gets (``studio_pipeline.empty_handed``): this is what the image model reads, and a
        # body drawn from words that named no clothes came without any (19 December, twice).
        biped = bool(run.spec) and run.spec.anatomy_family in {"humanoid", "short_biped"}
        body = body_words(body, carried, wears=worn(body, list(run.spec.materials)) if biped else "")
    parts.append(body.strip().rstrip(".") + ".")
    if must_have:
        parts.append(f"Must have: {must_have.rstrip('.')}.")
    brief = f"{run.description} {run.must_have_features or ''}"
    if style:
        parts.append(emphasis(style)[0])
    elif not re.search(r"\b(?:photo[- ]?real(?:istic|ism)?|realistic|realism|lifelike|naturalistic)\b", brief, re.I):
        parts.append("Stylized hand-painted 3D game asset with readable shapes and details.")
    # Front landmark fitting requires an unforeshortened body. Avoid contradicting
    # the user's camera direction or asking a quadruped to take an A-pose.
    construction = (carried and figure) or re.search(r"\b[at][- ]pose\b|\bempty (?:open )?hands\b", brief, re.I)
    if re.search(r"\b(?:three[- ]quarter|3/4|profile|(?:side|rear|back|top|front) view)\b", brief, re.I):
        view = ""
    elif construction:
        view = "straight front view, level shoulders, both hands and feet visible, "
    else:
        view = "three-quarter front view, "
    parts.append(f"One single object, whole and centred in frame, {view}soft even studio light, "
                 "nothing cropped, no text.")
    negative = ["extra separate objects", "floating parts", "cropped", "blurry", "text", "watermark"]
    negative += [item for index, (_, item) in enumerate(shows) if item and wanted[index].id in missed]
    used = {int(item.metrics["seed"]) for item in stage.evidence if "seed" in item.metrics}
    seeds: list[int] = []
    while len(seeds) < 2:
        seed = secrets.randbelow(2**31 - 1)
        if seed not in used and seed not in seeds:
            seeds.append(seed)
    return ConceptPlan(positive_prompt=" ".join(parts)[:1400], negative_prompt=", ".join(negative)[:700], seeds=seeds,
                       rationale="Written by code from your requirements; the previous attempt's misses come first.")


def requirement_records(requirements: list[Requirement], results: list[RequirementResult]) -> list[dict[str, Any]]:
    """The verdicts in the same shape as the other check files, so the repair loop reads them."""
    by_id = {item.id: item for item in requirements}
    return [
        {
            "check": {"id": item.requirement_id, "description": by_id[item.requirement_id].text,
                      "severity": by_id[item.requirement_id].severity, "kind": "requirement"},
            "result": item.result, "detail": item.detail, "confidence": item.confidence, "method": item.method,
        }
        for item in results if item.requirement_id in by_id
    ]


def exhausted_targets(run: StudioRun) -> set[str]:
    """Checks whose repairs have failed often enough that no further one is tried."""
    failed: dict[str, int] = {}
    for record in run.repairs:
        if record.outcome in {"not_fixed", "inconclusive"}:
            failed[record.target] = failed.get(record.target, 0) + 1
    return {target for target, count in failed.items() if count >= _MAX_FAILED_REPAIRS}


def note_repair(run: StudioRun, *, target: str, stage_id: str, operation: str, iteration: int, owner: str = "") -> None:
    if not target or not operation or len(run.repairs) >= 200:
        return
    run.repairs.append(RepairRecord(target=target[:60], stage_id=stage_id, operation=operation[:60],
                                    iteration=iteration, owner=owner[:8]))


def verify_repairs(run: StudioRun, stage_id: str, verdicts: dict[str, str], iteration: int) -> list[RepairRecord]:
    """Settle the repairs waiting for this stage to look again: each is fixed, not fixed, or could not be told."""
    settled = []
    for record in run.repairs:
        if record.outcome != "pending" or record.stage_id != stage_id or record.target not in verdicts:
            continue
        if iteration <= record.iteration:  # the attempt that failed is not its own verification
            continue
        result = verdicts[record.target]
        record.outcome = "fixed" if result == "pass" else "not_fixed" if result == "fail" else "inconclusive"
        settled.append(record)
    return settled



def _with_carried(item: Requirement, requirements: list[Requirement]) -> Requirement:
    """The one-object check of the finished file, when weapons and shields were made on their own and joined to it: it
    failed a dwarf for "a second, detached axe" that was the one in the dwarf's hand (19 December)."""
    if item.kind != "single":
        return item
    things = list(dict.fromkeys(other.subject for other in requirements
                                if other.made_apart and other.kind in {"part", "count", "placement"}))
    if not things:
        return item
    named = " and ".join(things)[:40]
    # ``value`` is what the judge's question is written from; ``text`` is what a person reads.
    return item.model_copy(update={"value": named,
                                   "text": f"one character and no other object; the {named} it carries is part of it"[:160]})

class RequirementsMixin:
    """Used by StudioCoordinator."""

    @staticmethod
    def _requirement_brief(run: StudioRun) -> str:
        """The user's own words: the description and the must-have box, nothing a model added."""
        if run.must_have_features:
            return f"{run.description}\nMust have: {run.must_have_features}"
        return run.description

    def _is_posed(self, run: StudioRun) -> bool:
        """Whether sides mean the asset's own left and right hand rather than the viewer's."""
        return bool(run.spec and _is_figure(run.spec)) or has_hands(self._requirement_brief(run))

    def _noun(self, run: StudioRun) -> str:
        return object_noun(run.description) or (run.spec.title.split()[-1].lower() if run.spec else "object")

    def _verify(self, run: StudioRun, stage_id: str, verdicts: dict[str, str]) -> None:
        for record in verify_repairs(run, stage_id, verdicts, run.stage(stage_id).iteration):
            self.store.event(run, "repair_verified", {  # type: ignore[attr-defined]
                "stage_id": stage_id, "target": record.target, "operation": record.operation, "outcome": record.outcome})

    def _equipment_apart(self, run: StudioRun) -> bool:
        """Whether this character's weapons and shields are made on their own and joined at delivery (D1 setting
        ``equipment = "apart"``; ``make --props apart`` sets it): the concept is drawn empty-handed."""
        settings = self._stage_settings(run, "D1")  # type: ignore[attr-defined]
        return str(settings.get("equipment", "drawn")).strip().lower() == "apart"

    def _extract_requirements(self, run: StudioRun, qwen: Any) -> None:
        """D0: the run's checklist, kept as evidence with what was dropped or corrected and why."""
        run.requirements = []
        run.repairs = []
        extract = getattr(qwen, "extract_requirements", None)
        if not callable(extract) or run.spec is None:
            return
        error = ""
        try:
            with trace.span("judge", "extract_requirements"):
                extracted = list(extract(self._requirement_brief(run), asset_kind=run.spec.asset_kind))
        except Exception as exc:  # counts, positions and sided equipment still come from code
            extracted, error = [], f"{type(exc).__name__}: {exc}"[:300]
        requirements, dropped = build_requirements(
            run.description, extracted, must_have=run.must_have_features, equipment=list(run.spec.equipment),
            figure=self._is_posed(run), title=run.spec.title,
        )
        if self._equipment_apart(run):
            requirements = [item.model_copy(update={"made_apart": True}) if is_carried(item, run.spec) else item
                            for item in requirements]
            known = {item.id for item in requirements}
            requirements += [item for item in drawn_without(run.spec) + drawn_dressed(run.description, run.spec)
                             if item.id not in known]
        run.requirements = requirements
        corrections = [item for item in dropped if item.startswith("corrected:")]
        unverifiable = [item.text for item in requirements if item.verifier == "none"]
        path = self.store.run_root(run.run_id) / "D0_brief" / "requirements.json"  # type: ignore[attr-defined]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "requirements": [item.model_dump(mode="json") for item in requirements],
            "dropped": [item for item in dropped if item not in corrections], "corrections": corrections,
            "unverifiable": unverifiable, "extraction_error": error or None,
        }, indent=2), encoding="utf-8")
        self.store.evidence(  # type: ignore[attr-defined]
            run, "D0", path, evidence_id="d0-requirements", label="Your requirements, as the judge will check them",
            media_type="application/json",
            metrics={"selectable": False, "role": "requirements", "count": len(requirements),
                     "dropped": len(dropped) - len(corrections), "corrections": len(corrections)},
        )
        self.store.event(run, "intent_compiled", {  # type: ignore[attr-defined]
            "stage_id": "D0", "requirements": len(requirements), "corrections": corrections[:6],
            "unverifiable": unverifiable[:6]})

    def _judge_requirements(
        self, run: StudioRun, qwen: Any, stage_id: str, views: dict[str, Path], folder: Path, *,
        known: dict[str, RequirementResult] | None = None, facts: Iterable[str] = (), untextured: bool = False,
        cutout: Path | None = None, values: Any = None, surface_views: dict[str, Path] | None = None,
    ) -> list[RequirementResult]:
        """This attempt's verdict on every requirement the stage can show. What a measurement or an earlier check
        already answered is reused; the rest go to the visual judge with the numbers and the pictures. Use views
        of the actual delivered surface for colors and materials when D9 changes the character."""
        applicable = [item for item in run.requirements if item.applies_to(stage_id)]
        if stage_id == "D10":
            applicable = [_with_carried(item, run.requirements) for item in applicable]
        judge = getattr(qwen, "judge_requirements", None)
        if not applicable or not callable(judge) or run.spec is None:
            return []
        known = {**self._known_from_measures(run, stage_id, values), **(known or {})}
        if stage_id in _TEXTURED:
            painted_by = {"concept": views.get("concept"), **(surface_views or {}), **views}
            ids = {item.id for item in applicable}
            for key, (result, detail) in missing_paint(
                    run.requirements, {name: Path(path) for name, path in painted_by.items() if path}, cutout=cutout).items():
                if key in ids and key not in known:
                    known[key] = RequirementResult(requirement_id=key, stage_id=stage_id, result=result,
                                                   detail=detail, confidence=0.9 if result == "fail" else 0.0,
                                                   method="measured")
        pending = [item for item in applicable if item.id not in known]
        judged: list[RequirementResult] = []
        if pending:
            facts = list(facts) or (mesh_facts(values) if values is not None else [])
            views = {name: path for name, path in views.items() if path is not None and Path(path).is_file()}
            if "concept" in views and "concept_close" not in views:
                try:
                    views["concept_close"] = crop_to_subject(views["concept"], folder / "concept_close.png")
                except Exception:
                    pass
            groups = [(pending, views)]
            if surface_views:
                colored = [item for item in pending if item.kind in _COLOR_KINDS]
                painted = {name: path for name, path in surface_views.items() if Path(path).is_file()}
                if colored and painted:
                    groups = [(colored, painted), ([item for item in pending if item not in colored], views)]
            for items, pictures in groups:
                if not items:
                    continue
                shown = list(facts)
                first = next((pictures[name] for name in ("concept", "front", "quarter") if name in pictures), None)
                if stage_id in _TEXTURED and first is not None and any(item.kind in _COLOR_KINDS for item in items):
                    try:
                        shares = color_shares(first, cutout=cutout)
                    except Exception:
                        shares = ""
                    if shares:
                        shown.append(f"the object's main colors in the first picture: {shares}")
                context = JudgeContext(
                    stage_id=stage_id, noun=self._noun(run), asset_kind=run.spec.asset_kind, figure=self._is_posed(run),
                    untextured=untextured, facts=tuple(shown),
                )
                try:
                    with trace.span("judge", f"requirements_{stage_id}"):
                        judged += list(judge(items, pictures, context))
                except Exception as exc:  # unanswered is unknown, never a pass
                    judged += [RequirementResult(requirement_id=item.id, stage_id=stage_id, result="unknown",
                                                 detail=f"the reviewer did not answer: {exc}"[:600], method="none")
                               for item in items]
        merged = {item.requirement_id: item for item in judged}
        merged.update(known)
        return [merged[item.id] for item in applicable if item.id in merged]

    @staticmethod
    def _known_from_checks(run: StudioRun, stage_id: str, checks: Iterable[Any]) -> dict[str, RequirementResult]:
        """Requirements a measured or earlier visual check of the same attempt already answered."""
        by_check = {item.check.id: item for item in checks}
        known: dict[str, RequirementResult] = {}
        for requirement in run.requirements:
            if not requirement.applies_to(stage_id):
                continue
            names: list[str] = []
            if requirement.kind == "count":
                names.append(f"count_{requirement.subject}")
                if requirement.subject in {"leg", "foot", "support"}:
                    names.insert(0, "supports")
            elif requirement.kind == "shape" and requirement.subject in {"seat", "top", "tabletop"} and \
                    requirement.value in {"round", "square"}:
                names.append("seat_shape")
            elif requirement.kind == "single":
                names.append("single_object")
            for name in names:
                item = by_check.get(name)
                if item is None or item.result == "unknown":
                    continue
                expected = item.check.expected
                if name == "supports" and expected != requirement.count:
                    continue
                if name == "seat_shape" and expected not in (None, requirement.value):
                    continue
                if name == "seat_shape" and expected is None and requirement.value != "round":
                    continue
                known[requirement.id] = RequirementResult(
                    requirement_id=requirement.id, stage_id=stage_id, result=item.result, detail=item.detail[:600],
                    confidence=item.confidence, method="measured" if item.check.kind == "measured" else "check",
                )
                break
        return known

    def _known_from_measures(self, run: StudioRun, stage_id: str, values: Any) -> dict[str, RequirementResult]:
        """What the mesh answers better than a picture: whether anything floats or sits apart, whether a held item is
        joined to the hand, and whether a footprint is round or square."""
        if values is None:
            return {}
        share = float(getattr(values, "largest_floating_share", 0.0) or 0.0)
        known: dict[str, RequirementResult] = {}

        def measured(requirement: Requirement, passed: bool, detail: str) -> None:
            known[requirement.id] = RequirementResult(
                requirement_id=requirement.id, stage_id=stage_id, result="pass" if passed else "fail",
                detail=detail, confidence=0.95, method="measured")

        for requirement in run.requirements:
            if not requirement.applies_to(stage_id):
                continue
            if requirement.kind == "attached" and stage_id in {"D3", "D10"}:
                measured(requirement, share < _DETACHED, f"largest detached piece is {share:.1%} of the surface")
            elif requirement.kind == "single" and stage_id in {"D3", "D10"}:
                apart = int(getattr(values, "separate_objects", 0) or 0)
                measured(requirement, apart == 0, f"{apart} large separate pieces away from the main body")
            elif requirement.kind == "placement" and requirement.side in {"left", "right"} and share >= _DETACHED \
                    and stage_id in {"D3", "D10"} and (self._is_posed(run) or re.search(
                        r"\b(hand|arm|forearm|hold|held|carry|carries|wield)", requirement.source + " " + run.description, re.I)):
                # The front faces +Z, so a figure's right hand is at -X. A piece floating on the other side says nothing
                # about this item: one loose lantern once failed the shield held in the other hand.
                toward = -1 if (requirement.side == "right") == self._is_posed(run) else 1
                if toward * float(getattr(values, "floating_offset", 0.0) or 0.0) > 0.1:
                    measured(requirement, False,
                             f"a piece ({share:.1%} of the surface) floats apart on that side, so it is not held")
            elif requirement.kind == "shape" and requirement.subject.split()[-1] in {"plinth", "base", "stump"} \
                    and requirement.value in {"round", "square"} and getattr(values, "base_roundness", None) is not None:
                round_ = values.base_roundness < 0.9
                measured(requirement, round_ == (requirement.value == "round"),
                         f"the bottom outline fills {values.base_roundness} of its rectangle (circle 0.79, square 1.0)")
        return known

    def _selected(self, run: StudioRun, stage_id: str, evidence_id: str) -> None:
        """The candidate later stages build on, so a run can be read back along the one lineage that was kept."""
        self.store.event(run, "candidate_selected", {  # type: ignore[attr-defined]
            "stage_id": stage_id, "evidence_id": evidence_id, "iteration": run.stage(stage_id).iteration})

    def _record_requirements(
        self, run: StudioRun, stage_id: str, results: list[RequirementResult], folder: Path, *, artifact: str = "",
        others: dict[str, list[RequirementResult]] | None = None,
    ) -> None:
        """Keep this attempt's verdicts (and, for concepts, the other candidates') without discarding earlier ones, and
        settle the repairs that were waiting on them."""
        stage = run.stage(stage_id)
        marked = [item.model_copy(update={"iteration": stage.iteration, "artifact": artifact}) for item in results]
        extra = [item.model_copy(update={"iteration": stage.iteration, "artifact": candidate})
                 for candidate, values in (others or {}).items() if candidate != artifact for item in values]
        stage.requirement_results = [
            item for item in stage.requirement_results if item.iteration != stage.iteration] + extra + marked
        if not results:
            return
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"requirements_{stage_id}.json"
        path.write_text(json.dumps({"results": requirement_records(run.requirements, marked), "artifact": artifact},
                                   indent=2), encoding="utf-8")
        self.store.evidence(  # type: ignore[attr-defined]
            run, stage_id, path, evidence_id=f"{stage_id.lower()}-i{stage.iteration:02d}-requirements",
            label="Your requirements, judged", media_type="application/json",
            metrics={"selectable": False, "role": "requirements",
                     "failed": len(self._failed_requirements(run, results)),
                     "unknown": sum(item.result == "unknown" for item in results)},
        )
        self._verify(run, stage_id, {item.requirement_id: item.result for item in results})

    def _checklist_decides(self, run: StudioRun, qwen: Any) -> bool:
        """With requirements and a judge that answers them one by one, code writes each stage's review from the
        verdicts and the broad critics are not asked: they approved three of 17 broken stools and cost a call each."""
        return bool(run.requirements) and callable(getattr(qwen, "judge_requirements", None))

    @staticmethod
    def _verdict_review(
        run: StudioRun, stage: StudioStageState, stage_id: str, results: list[RequirementResult], evidence_id: str,
        *, ranking: Iterable[str] = (), note: str = "",
    ) -> StudioQwenReview:
        """The review of an attempt the run checklist decides. Failures are added by ``_apply_requirements``;
        confidence is the share of the checkable rows that got an answer, so poor coverage asks a person."""
        by_id = {item.id: item for item in run.requirements}
        asked = [item for item in results if item.requirement_id in by_id
                 and by_id[item.requirement_id].verifier != "none" and by_id[item.requirement_id].severity != "minor"]
        silent = [item for item in asked
                  if item.result == "unknown" and item.detail.startswith("the reviewer did not answer")]
        order = list(ranking) or [evidence_id]
        if asked and len(silent) == len(asked):
            return StudioQwenReview(
                review_id=f"{stage_id.lower()}.checklist.unavailable-{stage.iteration:02d}",
                stage_id=stage_id, iteration=max(1, stage.iteration),
                summary="The reviewer did not complete: it is unavailable, so none of your requirements is checked.",
                issues=[f"reviewer error: {silent[0].detail[:240]}"], candidate_ranking=order,
                recommended_evidence_id=None, recommended_changes=["Look at the evidence yourself before approving."],
                confidence=0.0, hard_requirements_satisfied=False, request_human_review=True,
            )
        coverage = sum(item.result != "unknown" for item in asked) / len(asked) if asked else 1.0
        counted = f"{sum(item.result == 'pass' for item in results)} of {len(results)} requirements passed."
        return StudioQwenReview(
            review_id=f"{stage_id.lower()}.checklist.iteration-{stage.iteration:02d}",
            stage_id=stage_id, iteration=max(1, stage.iteration),
            summary=" ".join(part for part in (note, counted if results else "") if part) or "Checked by measurement.",
            candidate_ranking=order, recommended_evidence_id=evidence_id,
            confidence=round(0.5 + 0.45 * coverage, 2), hard_requirements_satisfied=True,
            request_human_review=coverage < 1.0,
        )

    @staticmethod
    def _failed_requirements(run: StudioRun, results: list[RequirementResult]) -> list[RequirementResult]:
        severity = {item.id: item.severity for item in run.requirements}
        return [item for item in results if item.result == "fail" and severity.get(item.requirement_id) != "minor"]

    def _apply_requirements(
        self, run: StudioRun, review: StudioQwenReview, results: list[RequirementResult], *, final: bool = False,
    ) -> StudioQwenReview:
        """A requirement the judge failed fails the review. An unconfirmed critical one asks for a person's look, and
        on the delivered asset (``final``) is not a pass either."""
        by_id = {item.id: item for item in run.requirements}
        failed = self._failed_requirements(run, results)
        unsure = [item for item in results if item.result == "unknown" and item.requirement_id in by_id and
                  by_id[item.requirement_id].verifier != "none" and
                  (by_id[item.requirement_id].severity == "critical" or
                   (final and by_id[item.requirement_id].severity != "minor"))]
        if not failed and not unsure:
            return review
        lines = [f"Requirement not met: {by_id[item.requirement_id].text} ({item.detail[:160]})" for item in failed]
        lines += [f"Requirement not confirmed: {by_id[item.requirement_id].text}" for item in unsure]
        wanted = [emphasis(by_id[item.requirement_id], figure=self._is_posed(run))[0] for item in failed]
        update: dict[str, Any] = {
            "issues": [*lines, *review.issues][:6],
            "recommended_changes": [*(item for item in wanted if item), *review.recommended_changes][:6],
            "request_human_review": True,
        }
        if failed or (final and unsure):
            update["hard_requirements_satisfied"] = False
            update["summary"] = ("; ".join(lines) + ". " + review.summary)[:900]
        return review.model_copy(update=update)

    # -------------------------------------------------------------------------------------------- evidence pictures

    @staticmethod
    def _shape_views(folder: Path) -> dict[str, Path]:
        """The single views render_glb_diagnostic.py writes with --views-dir."""
        return {name: folder / f"{name}.png" for name in ("front", "quarter", "side", "back", "top")
                if (folder / f"{name}.png").is_file()}

    @staticmethod
    def _surface_views(surface: Path) -> dict[str, Path]:
        """Painted views from D8's verification renders, picked by camera angle: yaw 0 is the front."""
        try:
            data = json.loads((surface / "verification" / "views.json").read_text(encoding="utf-8"))["views"]
        except (OSError, ValueError, KeyError):
            return {}
        level = [item for item in data if abs(float(item["forward"][2])) < 0.5]
        views: dict[str, Path] = {}

        def add(name: str, candidates: list[dict[str, Any]], yaw: float) -> None:
            if not candidates:
                return
            best = min(candidates, key=lambda item: abs((float(item["yaw_deg"]) - yaw + 180) % 360 - 180))
            path = surface / "verification" / "views" / f"view_{int(best['index']):02d}.png"
            if path.is_file():
                views[name] = path

        add("front", level, 0)
        add("quarter", level, 60)
        add("side", level, 300)
        add("back", level, 180)
        add("top", [item for item in data if float(item["forward"][2]) < -0.5], 0)
        add("bottom", [item for item in data if float(item["forward"][2]) > 0.5], 0)
        return views

    def _painted_views(self, run: StudioRun) -> dict[str, Path]:
        try:
            master = self._latest_evidence_path(run, "D8", role="surface_master")  # type: ignore[attr-defined]
        except RuntimeError:
            return {}
        return self._surface_views(master.parent)

    def _delivery_views(self, run: StudioRun) -> dict[str, Path]:
        """Textured views of the delivered asset: D9's judge renders, or for animated assets D8's painted views (the
        sprites are rendered from the same surface master)."""
        views: dict[str, Path] = {}
        for name, role in (("front", "judge_view_front"), ("quarter", "judge_view_quarter"),
                           ("back", "judge_view_back"), ("side", "judge_view_right"), ("top", "judge_view_top"),
                           ("bottom", "judge_view_bottom")):
            try:
                views[name] = self._latest_evidence_path(run, "D9", role=role)  # type: ignore[attr-defined]
            except RuntimeError:
                pass
        return views or self._painted_views(run)

    # ------------------------------------------------------------------------------------------------- the repairs

    def _requirement_wording(self, run: StudioRun, failed: list[str]) -> dict[str, dict[str, list[str]]]:
        """What a redraw or repaint must show and avoid, per failed check: the targeted requirement's words first,
        then the other failed ones'. A concept count check shares its requirement's words."""
        figure = self._is_posed(run)
        by_id = {item.id: item for item in run.requirements}
        by_check = {f"count_{item.subject}": item for item in run.requirements if item.kind == "count"}
        resolved = [by_id.get(check) or by_check.get(check) for check in failed]
        words: dict[str, dict[str, list[str]]] = {}
        known = [item for item in resolved if item is not None and not item.made_apart]
        for check, requirement in zip(failed, resolved):
            # Keep a prop failure out of the repair of a different, body-owned failure too.
            if requirement is not None and requirement.made_apart:
                continue
            if requirement is None and not known:
                continue
            # A check that is not a requirement ("parts match the concept") is repaired with the failed requirements'
            # words: the generic wording says nothing about what was wrong.
            requirement = requirement or known[0]
            ordered = [requirement, *(item for item in known if item is not requirement)]
            # Gate overrides take short phrases (studio_models.validate_stage_overrides).
            show = [emphasis(item, figure=figure)[0][:120].strip() for item in ordered]
            avoid = [emphasis(item, figure=figure)[1][:120].strip() for item in ordered]
            words[check] = {"show": list(dict.fromkeys(item for item in show if item))[:3],
                            "avoid": list(dict.fromkeys(item for item in avoid if item))[:3]}
        return words

    @staticmethod
    def _upstream_requirements(run: StudioRun, stage_id: str, failed: list[str]) -> dict[str, dict[str, str]]:
        """What earlier stages said about each failed requirement, for their selected artifact."""
        table: dict[str, dict[str, str]] = {}
        for stage in run.stages:
            if stage.stage_id == stage_id:
                break
            for item in current_results(stage):
                if item.requirement_id in failed:
                    table.setdefault(item.requirement_id, {})[stage.stage_id] = item.result
        return table

    def _final_route_options(self, run: StudioRun, failed: list[str], available: list[str]) -> list[dict[str, str]]:
        """Where a defect of the delivered asset can be fixed, from what each earlier stage saw. The model chooses
        among these; it cannot send a defect somewhere that cannot change it."""
        upstream = self._upstream_requirements(run, "D10", failed)
        by_id = {item.id: item for item in run.requirements}
        by_id.update({f"count_{item.subject}": item for item in run.requirements if item.kind == "count"})
        delivered = next((item for item in reversed(run.stage("D9").evidence)
                          if item.metrics.get("role") == "candidate_runtime_glb"), None)
        if delivered is not None and delivered.metrics.get("surface") == "generator":
            available = [op for op in available if op != "route.surface"]
        concept = ("route.concept", "redraw the concept")
        options: list[dict[str, str]] = []
        for check in failed:
            requirement, seen = by_id.get(check), upstream.get(check, {})
            if requirement is not None and requirement.made_apart:
                continue
            if requirement is None and check in {"material", "palette", "texture"}:
                choices = [("route.surface", "the paint did not carry it"), concept]
            elif requirement is None:
                choices = [("route.concept", "a defect the concept caused"), ("route.geometry", "lost in 3D")]
            elif requirement.kind in {"attached", "single"}:
                choices = [("route.geometry", "the 3D step left pieces apart"), concept]
            elif seen.get("D1") != "pass":
                choices = [("route.concept", "the concept did not clearly show it")]
            elif requirement.kind in {"color", "material"} or requirement.painted:
                choices = [("route.surface", "the paint did not carry it"), concept]
            elif requirement.kind in {"absent", "style"}:
                choices = [concept]
            elif seen.get("D2") != "pass" or seen.get("D3") == "fail":
                choices = [("route.geometry", "the concept shows it but the 3D shape lost it"),
                           ("route.concept", "the concept hid it from the 3D model")]
            else:
                choices = [("route.surface", "earlier stages showed it; the paint may hide it"),
                           ("route.geometry", "lost in 3D"), concept]
            for operation, cause in choices:
                if operation in available:
                    options.append({"operation": operation, "for_check": check, "cause": cause,
                                    "record": "no recorded outcome yet"})
        return options

    def _stage_folder(self, run: StudioRun, stage: StudioStageState, name: str) -> Path:
        return self.store.run_root(run.run_id) / name / f"iteration-{stage.iteration:02d}"  # type: ignore[attr-defined]
