"""Per-run optimizer and budget policy, resolved from ``[optimizer]`` and ``[budgets]`` in the profiles.

Kept separate from ``autonomy`` so the pieces stay independently testable: autonomy decides *who signs off*,
the optimizer policy decides *whether the judge also proposes and applies typed corrections*, and the budgets
bound how long and how large a run may get.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .schemas import StrictModel


class OptimizerPolicy(StrictModel):
    """Whether Qwen proposes a bounded, typed correction when a stage misses its goal, and applies it.

    ``advise`` records the proposal as evidence and leaves the next attempt unchanged (the old behaviour of
    only re-rolling the seed); ``auto`` applies it. Every proposal is an allowlisted operation with
    pydantic-bounded parameters -- the model never emits free-form code, paths or commands.
    """

    enabled: bool = True
    mode: Literal["advise", "auto"] = "auto"
    # Who picks among the playbook's changes: the model, the first change listed (preset), or nobody (retry). The
    # three arms of the repair trial (docs/plan.md §2.7): the model keeps its job only where it beats the preset.
    chooser: Literal["model", "preset", "retry"] = "model"
    # Stages whose loop is active. D2/D3 are the stages where a person otherwise tunes the same few knobs by hand;
    # D1 and D8 act at an AI-decided gate, D8 by repainting; D10 sends a missed requirement back to the stage that
    # can change it.
    stages: list[str] = Field(default_factory=lambda: ["D1", "D2", "D3", "D8", "D10"])
    # How many corrective proposals one stage may apply before it escalates.
    max_attempts: int = Field(default=3, ge=1, le=8)
    # Stop proposing after this many consecutive attempts without a material improvement.
    plateau_limit: int = Field(default=2, ge=1, le=6)
    # A/B-compare each new attempt against the incumbent with the blinded referee, run in both orders.
    blinded_comparison: bool = True
    # Proposals below this self-reported confidence are recorded but not applied.
    min_confidence: float = Field(default=0.35, ge=0, le=1)
    log_episodes: bool = True


class BudgetPolicy(StrictModel):
    """Wall-clock and output limits. ``None`` means unlimited."""

    # Minutes of pipeline work, summed over resumes; time spent waiting at a gate does not count.
    max_run_minutes: float | None = Field(default=None, gt=0)
    max_triangles: int | None = Field(default=None, ge=1000)
    max_glb_megabytes: float | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _drop_unused_stage_limit(cls, data: object) -> object:
        # An earlier preview stored a per-stage limit that nothing enforced. Old runs carry it as null; a value
        # someone actually set is still rejected, so it is never silently ignored.
        if isinstance(data, dict) and "max_stage_minutes" in data and data["max_stage_minutes"] is None:
            return {key: value for key, value in data.items() if key != "max_stage_minutes"}
        return data


# Output limits implied by the brief's "intended use" when the user set none. The crate in the 25 Nov field
# test shipped at 357k triangles and ~60 MB, which suits a visualization but not a game.
INTENDED_USE_OUTPUT_BUDGETS: dict[str, dict[str, float]] = {
    "Game-ready asset": {"max_triangles": 100_000, "max_glb_megabytes": 25.0},
    "Animation or cinematic": {"max_triangles": 1_000_000, "max_glb_megabytes": 250.0},
    "Visualization or prototype": {"max_triangles": 500_000, "max_glb_megabytes": 100.0},
}


def effective_output_budget(policy: BudgetPolicy, intended_use: str | None) -> dict[str, float | None]:
    """Explicit budgets win; otherwise the intended-use default applies; otherwise unlimited."""
    defaults = INTENDED_USE_OUTPUT_BUDGETS.get(intended_use or "", {})
    return {
        "max_triangles": policy.max_triangles if policy.max_triangles is not None else defaults.get("max_triangles"),
        "max_glb_megabytes": (
            policy.max_glb_megabytes if policy.max_glb_megabytes is not None else defaults.get("max_glb_megabytes")
        ),
    }


def bounded_voxel_faces(requested: int, cap: int) -> int:
    """Zero selects the run cap, or unlimited when both values are zero."""
    if not cap:
        return requested
    return min(requested, cap) if requested else cap


def budget_report(
    policy: BudgetPolicy, intended_use: str | None, *, triangles: int | None, glb_bytes: int | None
) -> dict[str, object]:
    """Compare a delivered mesh with the effective budget. Pure; the caller decides what a miss means."""
    limits = effective_output_budget(policy, intended_use)
    problems: list[str] = []
    unmeasured = (limits["max_triangles"] is not None and triangles is None) or (
        limits["max_glb_megabytes"] is not None and glb_bytes is None
    )
    if limits["max_triangles"] is not None and triangles is not None and triangles > limits["max_triangles"]:
        problems.append(f"{triangles:,} triangles exceeds the {int(limits['max_triangles']):,} budget")
    if limits["max_glb_megabytes"] is not None and glb_bytes is not None:
        megabytes = glb_bytes / (1024 * 1024)
        if megabytes > limits["max_glb_megabytes"]:
            problems.append(f"{megabytes:.1f} MB exceeds the {limits['max_glb_megabytes']:g} MB budget")
    return {
        "budget_max_triangles": limits["max_triangles"],
        "budget_max_glb_megabytes": limits["max_glb_megabytes"],
        # None while a limit exists but nothing has measured against it (a run that stopped before delivery):
        # "within budget" is a claim about a model that was measured.
        "within_budget": False if problems else (None if unmeasured else True),
        "budget_problems": "; ".join(problems),
    }
