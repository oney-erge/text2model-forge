"""Bounded, reproducible kinematic search for explicitly specified target rigs.

This module does not infer a skeleton, skin a mesh, simulate dynamics or certify
an exported animation. Its feasibility checks cover only the declared sampled
joint limits and contact positions. Results are experimental evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from ..schemas import StrictModel
from .contracts import ArticulationSpec
from .kinematics import forward_kinematics


class SearchVariable(StrictModel):
    joint_id: str = Field(min_length=1)
    lower: float = Field(allow_inf_nan=False)
    upper: float = Field(allow_inf_nan=False)
    initial: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self) -> "SearchVariable":
        if not self.lower <= self.initial <= self.upper or self.lower == self.upper:
            raise ValueError("variable bounds must contain the initial value and have positive width")
        return self


class PositionGoal(StrictModel):
    joint_id: str = Field(min_length=1)
    position: tuple[float, float, float]
    time_fraction: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)
    tolerance: float = Field(gt=0, allow_inf_nan=False)
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def finite_position(self) -> "PositionGoal":
        if not all(math.isfinite(x) for x in self.position):
            raise ValueError("goal position must be finite")
        return self


class PositionContact(PositionGoal):
    """A world-space positional contact sampled over a declared interval."""

    start_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    end_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    samples: int = Field(default=9, ge=2, le=101)

    @model_validator(mode="after")
    def ordered_interval(self) -> "PositionContact":
        if self.end_fraction < self.start_fraction:
            raise ValueError("contact interval must be ordered")
        return self


class SearchRequest(StrictModel):
    schema_version: Literal[1] = 1
    action: str = Field(min_length=1)
    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    variables: list[SearchVariable] = Field(min_length=1, max_length=64)
    goals: list[PositionGoal] = Field(min_length=1, max_length=64)
    contacts: list[PositionContact] = Field(default_factory=list, max_length=64)
    primitive: Literal["smoothstep", "oscillator"] = "smoothstep"
    cycles: int = Field(default=1, ge=1, le=16)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    iterations: int = Field(default=12, ge=1, le=100)
    population: int = Field(default=64, ge=4, le=512)
    elite_fraction: float = Field(default=0.2, gt=0, le=0.5, allow_inf_nan=False)

    @model_validator(mode="after")
    def unique_variables(self) -> "SearchRequest":
        if len({v.joint_id for v in self.variables}) != len(self.variables):
            raise ValueError("each joint may appear only once in the search")
        if self.iterations * self.population > 10000:
            raise ValueError("search budget exceeds 10000 candidates")
        if self.primitive == "smoothstep" and self.cycles != 1:
            raise ValueError("cycles apply only to the oscillator primitive")
        return self


class CandidateEvidence(StrictModel):
    iteration: int
    candidate: int
    parameters: dict[str, float]
    feasible: bool
    goal_errors: list[float]
    contact_max_errors: list[float]
    score: float


class SearchResult(StrictModel):
    schema_version: Literal[1] = 1
    rig_sha256: str
    request_sha256: str
    status: Literal["target_reached", "target_unmet", "no_feasible_candidate"]
    best: CandidateEvidence | None
    candidates: list[CandidateEvidence]
    limitations: list[str]


def _digest(model: StrictModel) -> str:
    payload = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _check_request(rig: ArticulationSpec, request: SearchRequest) -> None:
    joints = {joint.joint_id: joint for joint in rig.joints}
    for variable in request.variables:
        joint = joints.get(variable.joint_id)
        if joint is None or joint.kind not in {"revolute", "prismatic"}:
            raise ValueError(f"{variable.joint_id}: search requires a known revolute or prismatic joint")
        if joint.lower is None or joint.upper is None or variable.lower < joint.lower or variable.upper > joint.upper:
            raise ValueError(f"{variable.joint_id}: search bounds exceed the rig joint limits")
        if not joint.lower <= 0 <= joint.upper:
            raise ValueError(f"{variable.joint_id}: the neutral pose must lie within joint limits")
    for goal in [*request.goals, *request.contacts]:
        if goal.joint_id not in joints:
            raise ValueError(f"{goal.joint_id}: target references an unknown joint")
    # All joints, including those not being optimized, must have a valid rest pose.
    forward_kinematics(rig, {})


def _positions(variables: list[SearchVariable], parameters: np.ndarray, t: float, *,
               primitive: str = "smoothstep", cycles: int = 1) -> dict[str, float]:
    # Smoothstep starts and ends at zero velocity; it is a single transition.
    # The oscillator is one closed sinusoidal cycle whose amplitude sign sets
    # phase opposition between joints. Neither is a general motion program, a
    # phase/spline timeline, or a claim of natural movement.
    if primitive == "oscillator":
        fraction = math.sin(2.0 * math.pi * cycles * t)
    else:
        fraction = t * t * (3.0 - 2.0 * t)
    return {var.joint_id: float(value * fraction) for var, value in zip(variables, parameters, strict=True)}


def evaluate_candidate(rig: ArticulationSpec, request: SearchRequest, parameters: np.ndarray,
                       *, iteration: int = 0, candidate: int = 0) -> CandidateEvidence:
    """Measure a candidate against the actual rig and declared sampled contacts."""
    _check_request(rig, request)
    values = np.asarray(parameters, dtype=float)
    if values.shape != (len(request.variables),) or not np.isfinite(values).all():
        raise ValueError("one finite parameter is required for each variable")
    if any(not var.lower <= value <= var.upper for var, value in zip(request.variables, values, strict=True)):
        raise ValueError("candidate exceeds declared search bounds")
    cache: dict[float, dict[str, np.ndarray]] = {}

    def error(target: PositionGoal, t: float) -> float:
        if t not in cache:
            cache[t] = forward_kinematics(rig, _positions(request.variables, values, t,
                                                          primitive=request.primitive, cycles=request.cycles))
        return float(np.linalg.norm(cache[t][target.joint_id][:3, 3] - np.asarray(target.position)))

    goal_errors = [error(goal, goal.time_fraction) for goal in request.goals]
    contact_errors = [max(error(contact, float(t)) for t in np.linspace(contact.start_fraction, contact.end_fraction, contact.samples))
                      for contact in request.contacts]
    score = sum(goal.weight * (err / goal.tolerance) ** 2 for goal, err in zip(request.goals, goal_errors, strict=True))
    return CandidateEvidence(iteration=iteration, candidate=candidate,
                             parameters={var.joint_id: float(value) for var, value in zip(request.variables, values, strict=True)},
                             feasible=all(err <= c.tolerance for c, err in zip(request.contacts, contact_errors, strict=True)),
                             goal_errors=goal_errors, contact_max_errors=contact_errors, score=score)


def optimize(rig: ArticulationSpec, request: SearchRequest) -> SearchResult:
    """Cross-entropy search over a bounded single-transition or closed-cycle family.

    All candidates and their errors are retained. Infeasible contacts never
    become elites; no VLM opinion can bypass the declared numerical checks.
    """
    _check_request(rig, request)
    rng = np.random.default_rng(request.seed)
    lower = np.array([v.lower for v in request.variables])
    upper = np.array([v.upper for v in request.variables])
    mean = np.array([v.initial for v in request.variables])
    deviation = (upper - lower) / 3
    evidence: list[CandidateEvidence] = []
    best: CandidateEvidence | None = None
    for iteration in range(request.iterations):
        population = np.clip(rng.normal(mean, deviation, size=(request.population, len(mean))), lower, upper)
        population[0] = mean
        if best is not None:
            population[1] = [best.parameters[v.joint_id] for v in request.variables]
        batch = [evaluate_candidate(rig, request, row, iteration=iteration, candidate=i) for i, row in enumerate(population)]
        evidence.extend(batch)
        feasible = sorted((entry for entry in batch if entry.feasible), key=lambda item: item.score)
        if not feasible:
            # No candidate is silently promoted. Keep exploring the allowed domain.
            deviation = np.minimum((upper - lower) / 2, deviation * 1.25)
            continue
        if best is None or feasible[0].score < best.score:
            best = feasible[0]
        elite_count = max(1, math.ceil(request.population * request.elite_fraction))
        elites = feasible[:elite_count]
        matrix = np.array([[entry.parameters[v.joint_id] for v in request.variables] for entry in elites])
        mean = matrix.mean(axis=0)
        deviation = np.maximum(matrix.std(axis=0), (upper - lower) * 0.01)
    reached = best is not None and all(err <= goal.tolerance for goal, err in zip(request.goals, best.goal_errors, strict=True))
    return SearchResult(rig_sha256=_digest(rig), request_sha256=_digest(request),
                        status="target_reached" if reached else "target_unmet" if best else "no_feasible_candidate",
                        best=best, candidates=evidence,
                        limitations=["Experimental kinematic search only; no mesh deformation, collision, dynamics or export verification.",
                                     "Contacts are checked at the specified sample times only; intermediate violations are possible.",
                                     "A reached joint-position target does not establish visual quality, intent, or a production-ready animation."])
