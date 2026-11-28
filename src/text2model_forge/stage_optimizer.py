"""The per-stage judge-and-optimizer loop.

When a stage misses its goal, the local vision model does not just say "no" and re-roll a seed. It looks at the
evidence together with the numbers, and proposes ONE correction chosen from a short, typed list of operations
that stage actually honours. Each attempt is then compared with the best one so far by a blinded A/B referee,
run in both orders, and the stage keeps the better result, so a stage never hands on something worse than it
already had.

Design rules, all enforced here rather than hoped for in a prompt:

* The model can only emit an operation from the stage's catalog. The JSON schema sent to the LLM is a
  discriminated union of that catalog, so a small 8B model cannot invent an operation, and every parameter has
  pydantic bounds.
* No operation relaxes a hard quality gate (visual-change budgets, topology limits, license policy). The judge
  cannot move its own goalposts.
* A proposal that repeats an already tried correction, or changes nothing, is rejected and re-asked once.
* Everything is logged to ``optimizer/episodes.jsonl`` in the run, so the same data can later tune the local
  model.
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Union

from pydantic import Field, ValidationError, create_model

from .localdeploy import LocalDeployStructuredClient, StructuredResponseError
from .referee import LocalDeployReferee, RefereeDecision, RefereeEvidence, RefereeOutcome, unblind_referee
from .run_policy import OptimizerPolicy
from .schemas import AssetStage, StrictModel

# --------------------------------------------------------------------------------------------------------------
# Operation catalogs


class GeometryReseed(StrictModel):
    # No seed field: code draws it. Asked for one, the 9B chose 42 eight times and 12345678 three times.
    op: Literal["geometry.reseed"]


class GeometrySetQuality(StrictModel):
    op: Literal["geometry.set_quality"]
    octree_resolution: Literal[128, 192, 256, 320, 384]
    steps: int = Field(ge=12, le=50)
    cfg: float = Field(ge=4.0, le=8.0)


class GeometrySwitchBackend(StrictModel):
    op: Literal["geometry.switch_backend"]
    backend: Literal["hunyuan3d", "trellis2.4b", "instantmesh.large", "triposg.1.5b"]


_ALL_BACKENDS = ("hunyuan3d", "trellis2.4b", "instantmesh.large", "triposg.1.5b")


@lru_cache(maxsize=None)
def switch_backend_model(options: tuple[str, ...]) -> type[GeometrySwitchBackend]:
    """GeometrySwitchBackend whose ``backend`` may only be one of ``options`` (the backends that can run here)."""
    return create_model(  # type: ignore[return-value]
        "GeometrySwitchBackend", __base__=GeometrySwitchBackend, backend=(Literal[options], ...)
    )


class GeometryPrepareInput(StrictModel):
    op: Literal["geometry.prepare_input"]
    # Erode the cut-out edge to drop halo pixels, and pad the subject so it does not touch the frame.
    alpha_erosion_px: int = Field(ge=0, le=6)
    padding_fraction: float = Field(ge=0.0, le=0.15)


class CleanupManifoldPolicy(StrictModel):
    op: Literal["cleanup.set_manifold_policy"]
    manifold_policy: Literal["weld_only", "if_needed", "always"]


class CleanupVoxelRemesh(StrictModel):
    op: Literal["cleanup.set_voxel_remesh"]
    # Fraction of the longest axis. Finer keeps thin parts separate (fingers, straps) but costs triangles.
    voxel_fraction: float = Field(ge=0.002, le=0.008)
    # Face budget applied after the remesh; 0 disables decimation.
    voxel_target_faces: Literal[0, 60000, 100000, 150000, 200000, 300000]


class CleanupComponentPolicy(StrictModel):
    op: Literal["cleanup.set_component_policy"]
    component_policy: Literal["auto", "none", "drop_fragments", "keep_largest"]


class CleanupWeldDistance(StrictModel):
    op: Literal["cleanup.set_weld_distance"]
    weld_distance: float = Field(ge=1e-6, le=1e-3)


class ConceptReseed(StrictModel):
    op: Literal["concept.reseed"]


class ConceptMoreCandidates(StrictModel):
    op: Literal["concept.more_candidates"]
    concept_candidates: int = Field(ge=3, le=8)


class ConceptSetCanvas(StrictModel):
    op: Literal["concept.set_canvas"]
    concept_width: Literal[512, 640, 768, 896, 1024]
    concept_height: Literal[640, 768, 896, 1024, 1152]


_Phrase = Annotated[str, Field(min_length=3, max_length=120)]


class RouteConcept(StrictModel):
    """Go back to the concept (D1) and draw it again with these changes. For a defect the concept caused, such as a
    leg hidden behind another that the 3D model then rebuilt as an extra leg: no mesh or cleanup setting can fix it.

    ``show`` is put first in the concept prompt (what the new drawing must make visible); ``avoid`` is added to the
    negative prompt. The concept's own brief checks still run on the new drawing."""

    op: Literal["route.concept"]
    show: list[_Phrase] = Field(min_length=1, max_length=3)
    avoid: list[_Phrase] = Field(default_factory=list, max_length=3)


def _route_overrides(action: RouteConcept) -> dict[str, Any]:
    return {"route_to": "D1", "concept_show": list(action.show), "concept_avoid": list(action.avoid)}


def _geometry_overrides(action: StrictModel) -> dict[str, Any]:
    if isinstance(action, GeometryReseed):
        return {"seed": None}  # drawn by StageOptimizer._to_proposal
    if isinstance(action, GeometrySetQuality):
        return {"octree_resolution": action.octree_resolution, "steps": action.steps, "cfg": action.cfg}
    if isinstance(action, GeometrySwitchBackend):  # includes the narrowed subclasses
        return {"backend": action.backend, "worker_id": action.backend}
    if isinstance(action, GeometryPrepareInput):
        return {"alpha_erosion_px": action.alpha_erosion_px, "padding_fraction": action.padding_fraction}
    if isinstance(action, RouteConcept):
        return _route_overrides(action)
    raise TypeError(type(action).__name__)


def _cleanup_overrides(action: StrictModel) -> dict[str, Any]:
    if isinstance(action, CleanupManifoldPolicy):
        return {"manifold_policy": action.manifold_policy}
    if isinstance(action, CleanupVoxelRemesh):
        # A voxel size only means something when a remesh runs, so the correction turns it on.
        return {
            "manifold_policy": "always",
            "voxel_fraction": action.voxel_fraction,
            "voxel_target_faces": action.voxel_target_faces,
        }
    if isinstance(action, CleanupComponentPolicy):
        return {"component_policy": action.component_policy}
    if isinstance(action, CleanupWeldDistance):
        return {"weld_distance": action.weld_distance}
    if isinstance(action, RouteConcept):
        return _route_overrides(action)
    raise TypeError(type(action).__name__)


def _concept_overrides(action: StrictModel) -> dict[str, Any]:
    if isinstance(action, ConceptReseed):
        return {"seed": None}  # drawn by StageOptimizer._to_proposal
    if isinstance(action, ConceptMoreCandidates):
        return {"concept_candidates": action.concept_candidates}
    if isinstance(action, ConceptSetCanvas):
        return {"concept_width": action.concept_width, "concept_height": action.concept_height}
    raise TypeError(type(action).__name__)


@dataclass(frozen=True)
class StageCatalog:
    stage_id: str
    asset_stage: AssetStage
    goal: str
    operations: tuple[type[StrictModel], ...]
    root_causes: tuple[str, ...]
    to_overrides: Callable[[StrictModel], dict[str, Any]]
    # What each operation does, for the prompt. Bounds come from the schema itself.
    operation_help: dict[str, str] = field(default_factory=dict)


CATALOGS: dict[str, StageCatalog] = {
    "D1": StageCatalog(
        stage_id="D1",
        asset_stage=AssetStage.concept,
        goal="a clean, full-body, single-subject concept image that matches the brief and can be cut out for 3D",
        operations=(ConceptReseed, ConceptMoreCandidates, ConceptSetCanvas),
        root_causes=("wrong_subject", "bad_framing", "missing_features", "artifacts", "low_variety"),
        to_overrides=_concept_overrides,
        operation_help={
            "concept.reseed": "draw new candidates with a different random seed",
            "concept.more_candidates": "generate more candidates for the reviewer to choose from",
            "concept.set_canvas": "change the image size, e.g. taller for a standing figure",
        },
    ),
    "D2": StageCatalog(
        stage_id="D2",
        asset_stage=AssetStage.geometry,
        goal="a complete, coherent 3D shape whose silhouette and parts match the approved concept",
        operations=(GeometryReseed, GeometrySetQuality, GeometrySwitchBackend, GeometryPrepareInput, RouteConcept),
        root_causes=("fragmented_geometry", "missing_parts", "wrong_proportions", "noisy_surface", "bad_input_cutout",
                     "backend_weakness", "hidden_in_concept"),
        to_overrides=_geometry_overrides,
        operation_help={
            "geometry.reseed": "re-roll the generator with a new seed (use when the shape is plausible but flawed)",
            "geometry.set_quality": "raise octree resolution and diffusion steps for finer shapes (slower, more memory; only the native Hunyuan3D backend reads these)",
            "geometry.switch_backend": "try a different image-to-3D model; use when this backend keeps failing the same way",
            "geometry.prepare_input": "erode the cut-out edge and pad the subject; use when the input silhouette has halos or touches the frame",
            "route.concept": "go back to the concept and draw it again so every counted part is separate and visible; "
            "use when the concept hid a part and the 3D model invented it. Write show (what the drawing must make "
            "visible, from the brief) and avoid (the error to forbid)",
        },
    ),
    "D3": StageCatalog(
        stage_id="D3",
        asset_stage=AssetStage.anatomy,
        goal="a clean single mesh that keeps the identity and thin parts of the geometry it was given",
        operations=(CleanupManifoldPolicy, CleanupVoxelRemesh, CleanupComponentPolicy, CleanupWeldDistance, RouteConcept),
        root_causes=("non_manifold_surface", "fragmented_input", "fused_thin_parts", "lost_parts", "too_dense",
                     "hidden_in_concept"),
        to_overrides=_cleanup_overrides,
        operation_help={
            "cleanup.set_manifold_policy": "weld_only never touches topology; if_needed voxel-remeshes only broken meshes; always remeshes every time",
            "cleanup.set_voxel_remesh": "remesh at a voxel size (finer keeps thin parts apart) and decimate to a face budget",
            "cleanup.set_component_policy": "drop_fragments removes floating specks under 1% of faces and keeps real parts; keep_largest keeps only the biggest piece (can lose real detached parts); none keeps everything",
            "cleanup.set_weld_distance": "merge vertices closer than this distance (deformable assets only)",
            "route.concept": "go back to the concept and draw it again; use when the defect is attached geometry the "
            "concept caused (an extra leg), which cleanup cannot remove. Write show and avoid",
        },
    ),
}


class StageProposalBase(StrictModel):
    diagnosis: str = Field(min_length=1, max_length=400)
    expected_effect: str = Field(min_length=1, max_length=240)
    preserve: list[str] = Field(default_factory=list, max_length=6)
    confidence: float = Field(ge=0, le=1)
    # True when no available operation can plausibly fix this; the stage then escalates rather than guessing.
    give_up: bool = False
    # The failed check this change is meant to fix; code verifies it after the next attempt.
    target_check: str = Field(default="", max_length=40)


_MODEL_CACHE: dict[tuple[Any, ...], type[StageProposalBase]] = {}


def proposal_model(
    catalog: StageCatalog, allowed: tuple[type[StrictModel], ...] | None = None, targets: tuple[str, ...] = (),
) -> type[StageProposalBase]:
    """The response schema for one stage: a discriminated union over exactly its (available) operations, and, when
    the failed checks are known, a target that must name one of them."""
    operations = allowed or catalog.operations
    # Keyed on the classes, not their names: every narrowed switch-backend class is called GeometrySwitchBackend,
    # so a name key handed a schema offering one machine's backends to a run that cannot use them.
    key = (catalog.stage_id, tuple(operations), tuple(targets))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    action: Any = operations[0] if len(operations) == 1 else Annotated[Union[operations], Field(discriminator="op")]
    fields: dict[str, Any] = {"root_cause": (Literal[catalog.root_causes], ...), "action": (action, ...)}
    if targets:
        fields["target_check"] = (Literal[tuple(targets)], ...)
    model = create_model(f"{catalog.stage_id}Proposal", __base__=StageProposalBase, **fields)
    _MODEL_CACHE[key] = model
    return model


# --------------------------------------------------------------------------------------------------------------
# Proposals and episodes


@dataclass(frozen=True)
class Proposal:
    stage_id: str
    operation_id: str
    action: dict[str, Any]
    overrides: dict[str, Any]
    diagnosis: str
    root_cause: str
    expected_effect: str
    confidence: float
    preserve: list[str]
    give_up: bool
    signature: str
    target_check: str = ""

    def as_record(self) -> dict[str, Any]:
        return {
            "target_check": self.target_check,
            "operation_id": self.operation_id,
            "action": self.action,
            "overrides": self.overrides,
            "diagnosis": self.diagnosis,
            "root_cause": self.root_cause,
            "expected_effect": self.expected_effect,
            "confidence": self.confidence,
            "give_up": self.give_up,
        }


def overrides_signature(overrides: dict[str, Any]) -> str:
    return json.dumps(overrides, sort_keys=True, separators=(",", ":"), default=str)


class ProposalRejected(ValueError):
    """The model's proposal was well-formed but unusable (a repeat, a no-op)."""


class EpisodeLog:
    """Append-only JSONL of every optimizer episode in a run: proposal, applied overrides, outcome."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"recorded_at": datetime.now(timezone.utc).isoformat(), **record}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def read(self, stage_id: str | None = None) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if stage_id is None or row.get("stage_id") == stage_id:
                rows.append(row)
        return rows

    def incumbent(self, stage_id: str) -> dict[str, Any] | None:
        """The best attempt so far for a stage, as recorded by its latest episode."""
        for row in reversed(self.read(stage_id)):
            if row.get("incumbent_evidence_id"):
                return row
        return None

    def outcomes(self, stage_id: str) -> list[RefereeOutcome]:
        found: list[RefereeOutcome] = []
        for row in self.read(stage_id):
            try:
                found.append(RefereeOutcome(row.get("outcome")))
            except ValueError:
                continue
        return found


def combine_blinded(first: RefereeOutcome, second: RefereeOutcome) -> RefereeOutcome:
    """Two independent looks, with the option order swapped, must agree.

    A verdict that flips when only the position of the images changes is position bias, not a preference,
    so disagreement collapses to ``uncertain`` and the incumbent is kept.
    """
    if first == second:
        return first
    return RefereeOutcome.uncertain


def _op_id(operation: type[StrictModel]) -> str:
    return operation.model_fields["op"].annotation.__args__[0]


def _free_instructions(
    stage_id: str, catalog: StageCatalog, allowed_ids: list[str], spec_summary: dict[str, Any],
    effective: dict[str, Any], numeric: dict[str, Any], review: dict[str, Any], history: list[dict[str, Any]],
) -> str:
    """The older prompt, kept for a stage whose checks are not recorded: free diagnosis over all its metrics."""
    return (
        f"You are the stage optimizer for the {stage_id} stage of Text2Model Forge. A deterministic attempt "
        f"did not reach its goal: {catalog.goal}. Look at the evidence images and the numbers, diagnose the "
        "most likely root cause, and choose exactly ONE allowed operation that would correct it.\n"
        "Rules: the supplied numeric verdicts are authoritative. Never repeat a correction listed under "
        "tried_corrections, and do not merely shrink its magnitude; change the approach. Prefer the smallest "
        "intervention that addresses the cause. Keep everything in preserve unchanged. No operation can relax a "
        "quality gate, so do not try. If no allowed operation can plausibly help, set give_up=true.\n\n"
        "Allowed operations:\n"
        + "\n".join(f"- {oid}: {catalog.operation_help.get(oid, '')}" for oid in allowed_ids)
        + "\n\n"
        + json.dumps(
            {
                "asset": spec_summary,
                "current_settings": effective,
                "numeric_diagnostics": numeric,
                "reviewer": review,
                "tried_corrections": [
                    {
                        "iteration": row.get("iteration"),
                        "operation": (row.get("proposal") or {}).get("operation_id"),
                        "overrides": row.get("applied_overrides"),
                        "outcome": row.get("outcome"),
                    }
                    for row in history
                ],
            },
            default=str,
            separators=(",", ":"),
        )
    )


def _card_instructions(
    stage_id: str, catalog: StageCatalog, allowed_ids: list[str], card: dict[str, Any], effective: dict[str, Any],
) -> str:
    """The repair prompt: labelled facts, a short list of fitting changes, and one decision to make (docs/plan.md §2)."""
    options = [item for item in card.get("options", []) if item["operation"] in allowed_ids]
    lines = [
        f"You are repairing one stage of a text-to-3D pipeline. Stage {stage_id} {card['where_you_are']['this_stage']}.",
        f"Its input: {card['where_you_are']['its_input']}. After it: {card['where_you_are']['repaired_later']}.",
        "",
        "A measured or narrow visual check failed. The results under failed_checks are facts from measurement; do not "
        "argue with them, and do not diagnose anything under normal_here_not_defects (later stages handle those).",
        "Choose the ONE change below most likely to make a failed check pass without breaking a passed one. Name that "
        "check in target_check. Prefer a change with a good record; avoid one already tried in this run without "
        "effect. Code chooses random seeds itself. If no change below can help, set give_up=true.",
        "",
        "Changes you can make:",
    ]
    for item in options:
        line = f"- {item['operation']}: {catalog.operation_help.get(item['operation'], '')} Addresses {item['for_check']}"
        line += f" (likely cause: {item['cause']}; {item['record']})."
        if item.get("effect"):
            line += f" Effect: {item['effect']}."
        if item.get("note"):
            line += f" Note: {item['note']}"
        lines.append(line)
    facts = {key: value for key, value in card.items() if key not in {"options", "where_you_are"}}
    facts["current_settings"] = effective
    lines += ["", "FACTS=" + json.dumps(facts, default=str, separators=(",", ":"))]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# The optimizer


class StageOptimizer:
    def __init__(
        self,
        *,
        policy: OptimizerPolicy,
        episode_path: Path,
        model: str,
        base_url: str,
        timeout_seconds: float = 300,
        client: LocalDeployStructuredClient | None = None,
        referee: LocalDeployReferee | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.policy = policy
        self.log = EpisodeLog(episode_path)
        self.model = model
        self.client = client or LocalDeployStructuredClient(base_url=base_url, timeout_seconds=timeout_seconds)
        self.referee = referee or LocalDeployReferee(self.client, model=model)
        self.rng = rng or random.Random()
        # Seeds for reseed corrections; separate from the A/B order so a scripted order does not fix the seeds.
        self.seed_rng = random.Random()

    # -- availability ---------------------------------------------------------------------------------------

    def active_for(self, stage_id: str) -> bool:
        return self.policy.enabled and stage_id in self.policy.stages and stage_id in CATALOGS

    def catalog_for(self, stage_id: str, *, available_backends: list[str] | None = None) -> tuple[StageCatalog, tuple[type[StrictModel], ...]]:
        """The stage's operations, with backend switching limited to backends that can actually run.

        ``available_backends[0]`` is the backend in use. The schema's own enumeration is narrowed to the others, so a
        model cannot name a backend that is not installed (it did, on the first live run, and crashed the stage).
        """
        catalog = CATALOGS[stage_id]
        operations = catalog.operations
        if stage_id == "D2" and available_backends is not None:
            others = tuple(item for item in available_backends[1:] if item in _ALL_BACKENDS)
            operations = tuple(
                (switch_backend_model(others) if op is GeometrySwitchBackend else op)
                for op in operations
                if op is not GeometrySwitchBackend or others
            )
        return catalog, operations

    # -- proposing ------------------------------------------------------------------------------------------

    def propose(
        self,
        *,
        stage_id: str,
        spec_summary: dict[str, Any],
        current_settings: dict[str, Any],
        numeric: dict[str, Any],
        review: dict[str, Any],
        history: list[dict[str, Any]],
        image_content: list[dict[str, Any]],
        available_backends: list[str] | None = None,
        card: dict[str, Any] | None = None,
    ) -> Proposal | None:
        """Ask the judge for one typed correction. Returns None when it declines or cannot produce a usable one.

        With a failure card (repair.failure_card) the model sees only labelled facts and chooses among the card's
        options; without one it gets the older free diagnosis over the stage's metrics."""
        if not self.active_for(stage_id):
            return None
        catalog, operations = self.catalog_for(stage_id, available_backends=available_backends)
        targets: tuple[str, ...] = ()
        if card is not None:
            option_ids = [item["operation"] for item in card.get("options", [])]
            narrowed = tuple(op for op in operations if _op_id(op) in option_ids)
            operations = tuple(sorted(narrowed, key=lambda op: option_ids.index(_op_id(op)))) or operations
            targets = tuple(item["id"] for item in card.get("failed_checks", []))
        schema_model = proposal_model(catalog, operations, targets)
        tried = {row["signature"] for row in history if row.get("signature")}
        effective = {k: v for k, v in current_settings.items() if k in _setting_keys(catalog, operations)}
        allowed_ids = [_op_id(op) for op in operations]
        if card is not None:
            instructions = _card_instructions(stage_id, catalog, allowed_ids, card, effective)
        else:
            instructions = _free_instructions(stage_id, catalog, allowed_ids, spec_summary, effective, numeric, review, history)
        content: list[dict[str, Any]] = [{"type": "text", "text": instructions}, *image_content]
        return self._request_proposal(stage_id, catalog, schema_model, content, current_settings, tried, history)

    def _request_proposal(
        self, stage_id: str, catalog: StageCatalog, schema_model: type[StageProposalBase], content: list[dict[str, Any]],
        current_settings: dict[str, Any], tried: set[str], history: list[dict[str, Any]],
    ) -> Proposal | None:
        last_error = ""
        for semantic_attempt in range(2):
            try:
                result = self.client.request(
                    model=self.model,
                    messages=[{"role": "user", "content": content}],
                    response_model=schema_model,
                    max_attempts=2,
                    temperature=0.0,
                    max_tokens=1200,
                )
            except StructuredResponseError as exc:
                last_error = str(exc)
                return None
            try:
                return self._to_proposal(
                    stage_id, catalog, result, current_settings, tried,
                    [row.get("applied_overrides") or {} for row in history],
                )
            except ProposalRejected as exc:
                last_error = str(exc)
                content = [
                    *content,
                    {
                        "type": "text",
                        "text": (
                            f"Your proposal was rejected: {exc}. Return a different complete proposal that "
                            "uses a different correction."
                        ),
                    },
                ]
        self.log.append({"kind": "proposal_unusable", "stage_id": stage_id, "outcome": "proposal_unusable", "error": last_error})
        return None

    def _to_proposal(
        self,
        stage_id: str,
        catalog: StageCatalog,
        result: StageProposalBase,
        current_settings: dict[str, Any],
        tried: set[str],
        tried_settings: list[dict[str, Any]],
    ) -> Proposal:
        action: StrictModel = result.action  # type: ignore[attr-defined]
        overrides = catalog.to_overrides(action)
        if "seed" in overrides and overrides["seed"] is None:
            overrides["seed"] = self.seed_rng.randrange(1, 2**31 - 1)
        signature = overrides_signature(overrides)
        if not result.give_up:
            # Attempts carry their accumulated settings, so a correction also counts as tried when an earlier
            # attempt already ran with all of it.
            if signature in tried or any(
                applied and all(applied.get(key) == value for key, value in overrides.items())
                for applied in tried_settings
            ):
                raise ProposalRejected("that exact correction was already tried")
            if all(current_settings.get(key) == value for key, value in overrides.items()):
                raise ProposalRejected("it changes nothing about the current settings")
        return Proposal(
            stage_id=stage_id,
            operation_id=action.op,  # type: ignore[attr-defined]
            action=action.model_dump(mode="json"),
            overrides=overrides,
            diagnosis=result.diagnosis,
            root_cause=str(result.root_cause),  # type: ignore[attr-defined]
            expected_effect=result.expected_effect,
            confidence=result.confidence,
            preserve=list(result.preserve),
            give_up=result.give_up,
            signature=signature,
            target_check=str(result.target_check or ""),
        )

    def usable(self, proposal: Proposal | None) -> bool:
        return bool(
            proposal is not None
            and not proposal.give_up
            and proposal.confidence >= self.policy.min_confidence
        )

    # -- comparing ------------------------------------------------------------------------------------------

    def compare(
        self,
        *,
        stage_id: str,
        pair_id: str,
        candidate_image: dict[str, Any],
        incumbent_image: dict[str, Any],
        numeric: dict[str, Any],
        locked_invariants: list[str],
    ) -> tuple[RefereeOutcome, list[RefereeDecision]]:
        """Blinded A/B of a new attempt against the incumbent, asked twice with the options swapped."""
        catalog = CATALOGS[stage_id]
        decisions: list[RefereeDecision] = []
        outcomes: list[RefereeOutcome] = []
        for candidate_is in ("a", "b") if self.rng.random() < 0.5 else ("b", "a"):
            first, second = (
                (candidate_image, incumbent_image) if candidate_is == "a" else (incumbent_image, candidate_image)
            )
            evidence = RefereeEvidence(
                pair_id=f"{pair_id}.{candidate_is}",
                stage=catalog.asset_stage,
                goal=catalog.goal,
                option_a_artifact_id="option_a",
                option_b_artifact_id="option_b",
                numeric_diagnostics={k: v for k, v in numeric.items() if isinstance(v, (int, float, bool, str))},
                locked_invariants=locked_invariants[:6],
            )
            decision = self.referee.review(evidence, image_content=[first, second])
            decisions.append(decision)
            outcomes.append(unblind_referee(decision, candidate_option=candidate_is))  # type: ignore[arg-type]
        return combine_blinded(outcomes[0], outcomes[1]), decisions


def _setting_keys(catalog: StageCatalog, operations: tuple[type[StrictModel], ...]) -> set[str]:
    keys: set[str] = set()
    for op in operations:
        fields = {name for name in op.model_fields if name != "op"}
        keys.update(fields)
    if catalog.stage_id == "D2":
        keys.update({"backend", "worker_id"})
    if catalog.stage_id == "D3":
        keys.update({"manifold_policy", "voxel_fraction", "voxel_target_faces"})
    return keys


def spec_summary(spec: Any) -> dict[str, Any]:
    """The few spec fields that matter to a correction, small enough for an 8B model's context."""
    return {
        "title": spec.title,
        "kind": spec.asset_kind,
        "behavior": spec.behavior,
        "locked_features": list(spec.locked_features)[:8],
        "components": [item.component_id for item in spec.components][:10],
        "equipment": [item.equipment_id for item in spec.equipment][:6],
    }


def validation_error_summary(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:4])
