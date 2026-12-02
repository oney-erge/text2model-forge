"""A derived, lineage-aware view of the facts already recorded on a Studio run."""
from __future__ import annotations

from typing import Literal
from pydantic import Field

from .requirements import current_results
from .schemas import StrictModel
from .studio_models import StudioRun


class DossierCell(StrictModel):
    result: Literal["pass", "fail", "unknown"]
    method: str
    detail: str
    iteration: int
    artifact: str


class DossierFinding(StrictModel):
    requirement_id: str
    kind: Literal["regression", "gap"]
    owner: str
    earlier_stage: str | None = None
    detail: str = ""
    repairable: bool = True


class DossierStage(StrictModel):
    state: str
    iteration: int
    selected_evidence_id: str | None = None
    selected_sha256: str | None = None
    result_evidence_id: str | None = None
    result_sha256: str | None = None
    anchor_evidence_id: str | None = None
    anchor_sha256: str | None = None
    seconds: float | None = None
    metrics: dict = Field(default_factory=dict)
    pending_overrides: dict = Field(default_factory=dict)


class Dossier(StrictModel):
    version: Literal[1] = 1
    run_id: str
    run_revision: int
    state: str
    current_stage: str
    stages: dict[str, DossierStage]
    requirements: dict[str, dict[str, DossierCell]]
    findings: list[DossierFinding]
    repairs: list[dict]
    max_repair_attempts: int


def build_dossier(run: StudioRun) -> Dossier:
    rows: dict[str, dict[str, DossierCell]] = {item.id: {} for item in run.requirements}
    stages: dict[str, DossierStage] = {}
    for stage in run.stages:
        active = stage.state not in {"pending", "queued", "skipped"}
        evidence_by_id = {item.evidence_id: item for item in stage.evidence}
        current_artifacts = set(evidence_by_id) | {item.sha256 for item in stage.evidence}
        approved = next((item.selected_evidence_id for item in reversed(stage.human_decisions)
                         if item.decision == "approve" and item.selected_evidence_id in evidence_by_id), None)
        recommended = stage.metrics.get("recommended_evidence_id")
        verdicts = current_results(stage) if active else []
        result_ids = {item.artifact for item in verdicts if item.artifact and item.artifact in current_artifacts}
        result_evidence = None
        if len(result_ids) == 1:
            result_id = next(iter(result_ids))
            result_evidence = next((item for item in stage.evidence
                                    if result_id in {item.evidence_id, item.sha256}), None)
        selected = (approved or (recommended if recommended in evidence_by_id else None)
                    or (result_evidence.evidence_id if result_evidence else None)) if active else None
        evidence = evidence_by_id.get(selected)
        anchor = next((item for item in stage.evidence if item.metrics.get("role") == "concept_anchors"
                       and item.metrics.get("source_evidence_id") == selected), None)
        seconds = ((stage.finished_at - stage.started_at).total_seconds()
                   if stage.started_at and stage.finished_at else None)
        stages[stage.stage_id] = DossierStage(
            state=stage.state, iteration=stage.iteration, selected_evidence_id=selected,
            selected_sha256=evidence.sha256 if evidence else None, seconds=seconds,
            result_evidence_id=result_evidence.evidence_id if result_evidence else None,
            result_sha256=result_evidence.sha256 if result_evidence else None,
            anchor_evidence_id=anchor.evidence_id if anchor else None,
            anchor_sha256=anchor.sha256 if anchor else None,
            metrics=stage.metrics, pending_overrides=stage.pending_overrides,
        )
        if not active:
            continue
        for result in verdicts:
            if result.requirement_id not in rows:
                continue
            # Evidence removed by invalidation cannot support a current verdict.
            if result.artifact and result.artifact not in current_artifacts:
                continue
            rows[result.requirement_id][stage.stage_id] = DossierCell(
                result=result.result, method=result.method, detail=result.detail,
                iteration=result.iteration, artifact=result.artifact,
            )
    findings: list[DossierFinding] = []
    for requirement in run.requirements:
        cells = list(rows[requirement.id].items())
        observed = [(stage, cell) for stage, cell in cells if cell.result != "unknown"]
        if not observed or observed[-1][1].result != "fail":
            continue
        last_pass = next((i for i in range(len(observed) - 1, -1, -1) if observed[i][1].result == "pass"), None)
        failing = observed[last_pass + 1:] if last_pass is not None else observed
        first_stage, first_cell = next((stage, cell) for stage, cell in failing if cell.result == "fail")
        findings.append(DossierFinding(requirement_id=requirement.id,
                                       kind="regression" if last_pass is not None else "gap",
                                       owner=first_stage,
                                       earlier_stage=observed[last_pass][0] if last_pass is not None else None,
                                       detail=first_cell.detail, repairable=requirement.verifier != "none"))
    return Dossier(run_id=run.run_id, run_revision=run.revision, state=run.state,
                   current_stage=run.current_stage, stages=stages, requirements=rows, findings=findings,
                   repairs=[item.model_dump(mode="json") for item in run.repairs],
                   max_repair_attempts=run.optimizer.max_attempts)
