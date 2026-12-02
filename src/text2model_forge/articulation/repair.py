"""Constrained AI-assisted search restarts; numerical checks remain authoritative."""
from __future__ import annotations

from typing import Any

from pydantic import Field

from ..localdeploy import LocalDeployStructuredClient
from ..schemas import StrictModel
from .contracts import ArticulationSpec
from .search import SearchRequest, SearchResult, _check_request, _digest


class InitialAdjustment(StrictModel):
    joint_id: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)


class RepairProposal(StrictModel):
    diagnosis: str = Field(min_length=1, max_length=1000)
    candidate_iteration: int = Field(ge=0)
    candidate_index: int = Field(ge=0)
    adjustments: list[InitialAdjustment] = Field(min_length=1, max_length=64)


def apply_repair(rig: ArticulationSpec, request: SearchRequest, result: SearchResult,
                 proposal: RepairProposal) -> SearchRequest:
    """Recenter a bounded restart; never change constraints, goal or budget."""
    if result.rig_sha256 != _digest(rig) or result.request_sha256 != _digest(request):
        raise ValueError("repair evidence does not match the current rig and request")
    if not any(c.iteration == proposal.candidate_iteration and c.candidate == proposal.candidate_index
               for c in result.candidates):
        raise ValueError("repair must cite a recorded candidate")
    names = [item.joint_id for item in proposal.adjustments]
    if len(names) != len(set(names)):
        raise ValueError("repair cannot adjust the same joint twice")
    variables = {v.joint_id: v for v in request.variables}
    if set(names) - variables.keys():
        raise ValueError("repair references an unregistered search joint")
    changes = {item.joint_id: item.value for item in proposal.adjustments}
    revised = request.model_copy(deep=True)
    for variable in revised.variables:
        if variable.joint_id in changes:
            value = changes[variable.joint_id]
            if not variable.lower <= value <= variable.upper:
                raise ValueError("repair cannot exceed existing variable bounds")
            variable.initial = value
    _check_request(rig, revised)
    return revised


def request_repair(rig: ArticulationSpec, request: SearchRequest, result: SearchResult, *,
                   client: LocalDeployStructuredClient[RepairProposal], model: str,
                   image_content: list[dict[str, Any]] | None = None) -> tuple[RepairProposal, SearchRequest]:
    """Ask a configured reviewer for a structured restart and validate it.

    Include bounded numerical evidence and optional caller-supplied calibrated
    images. This is not a visual quality or release verdict.
    """
    if result.rig_sha256 != _digest(rig) or result.request_sha256 != _digest(request):
        raise ValueError("repair evidence does not match the current rig and request")
    ranked = sorted(result.candidates, key=lambda c: (not c.feasible, c.score))[:5]
    content: list[dict[str, Any]] = [{"type": "text", "text": (
        "Suggest one bounded restart for the specified kinematic search. Cite a candidate and adjust only "
        "initial joint values within their listed bounds. Never change targets, contacts, tolerances or limits. "
        "Do not infer visual success from numerical scores.\n"
        f"rig={rig.model_dump_json()}\nrequest={request.model_dump_json()}\n"
        f"status={result.status}\ncandidates={[c.model_dump(mode='json') for c in ranked]}"
    )}]
    content.extend(image_content or [])
    proposal = client.request(model=model, messages=[{"role": "user", "content": content}],
                              response_model=RepairProposal, max_attempts=2, temperature=0, max_tokens=1000)
    return proposal, apply_repair(rig, request, result, proposal)
