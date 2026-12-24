"""The autonomy policy and the optimizer loop, driven through the real coordinator with the suite's fakes."""
from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError
from patience import PATIENCE

from test_stage_optimizer import ScriptedClient, ScriptedReferee, proposal_payload
from test_studio import (
    CHAIR_DESCRIPTION,
    ChairQwen,
    FakeComfy,
    FakeScriptRunner,
    FakeWorkerExecutor,
    _machine_config_with_blender,
    _wait_for_stage_settled,
    wait_for,
)
from text2model_forge.autonomy import release_status
from text2model_forge.external_worker import ExternalWorkerContractError
from text2model_forge.run_policy import BudgetPolicy, OptimizerPolicy
from text2model_forge.schemas import ExternalWorkerOutput, ExternalWorkerResponse
from text2model_forge.stage_optimizer import StageOptimizer
from text2model_forge.studio_pipeline import StudioCoordinator
from text2model_forge.studio_store import StudioStore


@pytest.fixture(autouse=True)
def blender_machine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.load_local_config",
        lambda *a, **k: _machine_config_with_blender(tmp_path),
    )


def build(tmp_path: Path, executor, *, qwen=None, worker=None, optimizer_factory=None) -> tuple[StudioStore, StudioCoordinator, FakeWorkerExecutor]:
    store = StudioStore(tmp_path)
    worker = worker or FakeWorkerExecutor()
    coordinator = StudioCoordinator(
        store,
        qwen_factory=lambda run: qwen or ChairQwen(),
        comfy_factory=lambda run: FakeComfy(),
        worker_executor=worker,
        script_runner=FakeScriptRunner(),
        optimizer_factory=optimizer_factory,
        executor=executor,
    )
    return store, coordinator, worker


def wait_for_completion(store: StudioStore, run_id: str, timeout: float = PATIENCE):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = store.load(run_id)
        if run.state in {"completed", "failed", "blocked"}:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run did not finish: {store.load(run_id).state} at {store.load(run_id).current_stage}")


def wait_for_gate(store: StudioStore, run_id: str, stage_id: str, timeout: float = PATIENCE):
    """Wait until the run is parked at `stage_id`'s gate. Gates the AI judge owns are also 'awaiting_review' for an
    instant before it decides, so waiting on the run state alone would return too early."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = store.load(run_id)
        if run.state == "awaiting_review" and run.current_stage == stage_id and run.stage(stage_id).state == "awaiting_review":
            return run
        if run.state in {"failed", "blocked", "completed"}:
            break
        time.sleep(0.02)
    run = store.load(run_id)
    raise AssertionError(f"never parked at {stage_id}: {run.state} at {run.current_stage}: {run.stage(run.current_stage).message}")


def approve(store: StudioStore, coordinator: StudioCoordinator, run_id: str, stage_id: str):
    run = wait_for_gate(store, run_id, stage_id)
    candidate = next(item for item in run.stage(stage_id).evidence if item.metrics.get("selectable") is True)
    store.decide(run_id, stage_id, "approve", "Looks good.", candidate.evidence_id)
    coordinator.submit(run_id)


def decisions(run, stage_id: str):
    return [(item.decision, item.actor) for item in run.stage(stage_id).human_decisions]


# ------------------------------------------------------------------------------------------------ autonomy


def test_level_three_runs_the_static_chain_to_completion_without_asking(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        store.create("auto-3", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("auto-3")
        run = wait_for_completion(store, "auto-3")

    assert run.state == "completed", (run.current_stage, run.stage(run.current_stage).message)
    for stage_id in ("D1", "D8", "D10"):
        assert decisions(run, stage_id) == [("approve", "ai_judge")], stage_id
    approval = run.stage("D10").human_decisions[-1]
    assert approval.judge_model and approval.judge_review_id and approval.autonomy_level == 3
    assert approval.selected_evidence_id is None or approval.evidence_hashes  # hash-bound like a person's decision
    # An AI-approved asset is not releasable until a person takes responsibility for it.
    assert release_status(run)["release_eligible"] is False
    store.confirm_release("auto-3", "Ada Lovelace", "Checked the delivery board.")
    confirmed = store.load("auto-3")
    assert release_status(confirmed)["release_eligible"] is True
    assert confirmed.release_confirmed_by == "Ada Lovelace"
    events = [json.loads(line) for line in (store.run_root("auto-3") / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event_type"] == "release_confirmed"
    assert any(item["event_type"] == "gate_approved" and item["payload"]["actor"] == "ai_judge" for item in events)

    # A finished run cannot be reopened today. Whatever reopens it later must withdraw the confirmation, which
    # vouched for the asset being replaced, and keep the decision history.
    StudioStore._invalidate_from(confirmed, [s.stage_id for s in confirmed.stages].index("D8"), "Reopened.")
    assert confirmed.release_confirmed_by is None and confirmed.release_confirmed_at is None
    status = release_status(confirmed)
    assert status["final_approved"] is False and status["release_eligible"] is False
    assert any(d.decision == "approve" for d in confirmed.stage("D10").human_decisions)


def test_confirming_a_release_requires_a_name_and_an_approved_final_gate(tmp_path: Path) -> None:
    store = StudioStore(tmp_path)
    store.create("unfinished", CHAIR_DESCRIPTION)
    with pytest.raises(ValueError, match="final gate is approved"):
        store.confirm_release("unfinished", "Ada")
    with pytest.raises(ValueError, match="say who"):
        store.confirm_release("unfinished", "  ")


def test_level_two_stops_at_the_concept_and_final_gates_and_judges_the_rest(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        store.create("auto-2", CHAIR_DESCRIPTION, {"autonomy": {"level": 2}})
        coordinator.submit("auto-2")
        approve(store, coordinator, "auto-2", "D1")
        approve_final = wait_for_gate(store, "auto-2", "D10")
        assert decisions(approve_final, "D8") == [("approve", "ai_judge")]
        store.decide("auto-2", "D10", "approve", "Ship it.", None)
        run = store.load("auto-2")

    assert decisions(run, "D1") == [("approve", "human")]
    assert decisions(run, "D10") == [("approve", "human")]
    assert release_status(run)["release_eligible"] is True


def test_level_one_also_asks_after_geometry_and_cleanup(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        store.create("auto-1", CHAIR_DESCRIPTION, {"autonomy": {"level": 1}})
        coordinator.submit("auto-1")
        approve(store, coordinator, "auto-1", "D1")
        geometry = wait_for_gate(store, "auto-1", "D2")
        assert geometry.stage("D2").gate_required
        approve(store, coordinator, "auto-1", "D2")
        wait_for_gate(store, "auto-1", "D3")
        approve(store, coordinator, "auto-1", "D3")
        approve(store, coordinator, "auto-1", "D8")
        approve(store, coordinator, "auto-1", "D10")
        run = wait_for_completion(store, "auto-1")

    assert run.state == "completed"
    assert all(actor == "human" for stage in run.stages for _, actor in decisions(run, stage.stage_id))


def test_the_run_budget_stops_before_the_next_stage(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        store.create("budgeted", CHAIR_DESCRIPTION, {"budgets": {"max_run_minutes": 1e-9}})
        coordinator.submit("budgeted")
        run = wait_for_completion(store, "budgeted")
    assert run.state == "blocked"
    assert "budget" in run.stage(run.current_stage).message
    assert any("run_budget_exhausted" in line for line in (store.run_root("budgeted") / "events.jsonl").read_text(encoding="utf-8").splitlines())
    assert "--max-minutes" in run.stage(run.current_stage).message
    assert store.active_seconds("budgeted") > 0


def test_time_spent_waiting_does_not_spend_the_run_budget(tmp_path: Path) -> None:
    """A clean-machine run left overnight was refused with "50-minute budget is spent (338 minutes elapsed)"."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        run = store.create("waited", CHAIR_DESCRIPTION, {"budgets": {"max_run_minutes": 30}})
        run.created_at = run.created_at - timedelta(hours=6)
        store.save(run)
        assert coordinator._run_budget_exhausted(store.load("waited")) is None
        store.add_active_seconds("waited", 31 * 60)
        assert "31.0 minutes of pipeline work" in coordinator._run_budget_exhausted(store.load("waited"))
        store.set_run_budget("waited", 60)
        assert coordinator._run_budget_exhausted(store.load("waited")) is None


def test_old_runs_with_the_unused_stage_limit_still_load() -> None:
    assert BudgetPolicy.model_validate({"max_stage_minutes": None}).max_run_minutes is None
    with pytest.raises(ValidationError):
        BudgetPolicy.model_validate({"max_stage_minutes": 5})


# ----------------------------------------------------------------------------------------- the optimizer


class GeometryQwen(ChairQwen):
    """Fails geometry review on the listed attempts."""

    def __init__(self, fail_on=(1,)) -> None:
        self.fail_on = set(fail_on)

    def review_geometry(self, spec, stage, selected_concept, diagnostic, metrics):
        review, _ = super().review_geometry(spec, stage, selected_concept, diagnostic, metrics)
        passed = stage.iteration not in self.fail_on
        if not passed:
            review.issues = ["the legs are fused into a block"]
            review.recommended_changes = ["raise the geometry resolution"]
        return review, passed


def optimizer_for(tmp_path: Path, client, referee=None, **policy):
    def factory(run):
        return StageOptimizer(
            policy=run.optimizer if not policy else OptimizerPolicy(**policy),
            episode_path=tmp_path / "studio" / "runs" / run.run_id / "optimizer" / "episodes.jsonl",
            model="test-model",
            base_url="http://unused",
            client=client,
            referee=referee,
            rng=type("Fixed", (), {"random": lambda self: 0.0})(),
        )

    return factory


QUALITY = {"op": "geometry.set_quality", "octree_resolution": 320, "steps": 30, "cfg": 6.5}


def test_a_failed_geometry_attempt_is_retried_with_the_judges_typed_correction(tmp_path: Path) -> None:
    client = ScriptedClient(proposal_payload(QUALITY, root_cause="noisy_surface"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(
            tmp_path, executor, qwen=GeometryQwen(fail_on=(1,)), optimizer_factory=optimizer_for(tmp_path, client)
        )
        store.create("opt-d2", CHAIR_DESCRIPTION)
        coordinator.submit("opt-d2")
        approve(store, coordinator, "opt-d2", "D1")
        run = _wait_for_stage_settled(store, "opt-d2", "D2")
        while run.stage("D2").state != "approved":
            run = _wait_for_stage_settled(store, "opt-d2", "D2")
            time.sleep(0.05)

    d2 = run.stage("D2")
    assert d2.iteration == 2 and d2.state == "approved"
    # The correction reached the stage as an override and was recorded as applied.
    events = [json.loads(line) for line in (store.run_root("opt-d2") / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    applied = [item for item in events if item["event_type"] == "stage_overrides_applied" and item["payload"]["stage_id"] == "D2"]
    assert applied and applied[0]["payload"]["overrides"] == {"octree_resolution": 320, "steps": 30, "cfg": 6.5}
    assert any("optimizer will apply geometry.set_quality" in (item["payload"].get("message") or "") for item in events) or d2.optimizer_proposals
    assert d2.optimizer_proposals[0]["operation_id"] == "geometry.set_quality" and d2.optimizer_proposals[0]["applied"] is True
    second = next(item for item in d2.evidence if item.evidence_id == "d2-i02-diagnostic")
    assert second.metrics["octree_resolution"] == 320  # the override reached the generator, not just the log
    # Episode log: a baseline, then an improvement because the second attempt cleared the hard gates the first failed.
    rows = [json.loads(line) for line in (store.run_root("opt-d2") / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    attempts = [row for row in rows if row["kind"] == "attempt" and row["stage_id"] == "D2"]
    assert [row["outcome"] for row in attempts] == ["baseline", "material_improvement"]
    assert attempts[1]["applied_overrides"] == {"octree_resolution": 320, "steps": 30, "cfg": 6.5}
    assert any(row["kind"] == "proposal" and row["proposal"]["root_cause"] == "noisy_surface" for row in rows)


def test_without_a_usable_proposal_the_stage_retries_the_old_way(tmp_path: Path) -> None:
    from text2model_forge.localdeploy import StructuredResponseError

    client = ScriptedClient(StructuredResponseError(["model unreachable"]))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(
            tmp_path, executor, qwen=GeometryQwen(fail_on=(1,)), optimizer_factory=optimizer_for(tmp_path, client)
        )
        store.create("opt-fallback", CHAIR_DESCRIPTION)
        coordinator.submit("opt-fallback")
        approve(store, coordinator, "opt-fallback", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-fallback").stage("D2").state != "approved":
            time.sleep(0.05)
        run = store.load("opt-fallback")
    assert run.stage("D2").state == "approved" and run.stage("D2").iteration == 2
    assert run.stage("D2").optimizer_proposals == []
    assert not any(
        item["event_type"] == "stage_overrides_applied"
        for item in (json.loads(line) for line in (store.run_root("opt-fallback") / "events.jsonl").read_text(encoding="utf-8").splitlines())
    )


class FailingCleanupWorker(FakeWorkerExecutor):
    """Cleanup's own hard gate fails the first time, as it did on the real crate (148 components against 32)."""

    def __init__(self) -> None:
        super().__init__()
        self.repair_calls = 0

    def _op_blender_repair(self, request, output_root):
        self.repair_calls += 1
        if self.repair_calls == 1:
            raise ExternalWorkerContractError(
                "worker failed: return_code=23 timed_out=False cancelled=False; connected component count 148 exceeds 32"
            )
        return super()._op_blender_repair(request, output_root)


def test_a_cleanup_that_fails_its_hard_gate_is_retried_with_a_typed_correction(tmp_path: Path) -> None:
    worker = FailingCleanupWorker()
    client = ScriptedClient(proposal_payload({"op": "cleanup.set_voxel_remesh", "voxel_fraction": 0.003, "voxel_target_faces": 100000}))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, worker=worker, optimizer_factory=optimizer_for(tmp_path, client))
        store.create("opt-d3", CHAIR_DESCRIPTION)
        coordinator.submit("opt-d3")
        approve(store, coordinator, "opt-d3", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-d3").stage("D3").state != "approved":
            time.sleep(0.05)
        run = store.load("opt-d3")

    d3 = run.stage("D3")
    assert d3.state == "approved" and d3.iteration == 2, (d3.state, d3.error, d3.message)
    repairs = [item for item in worker.requests if item.operation_id == "blender.repair"]
    assert len(repairs) == 2
    # Hunyuan3D output is cleaned with remeshing from the first attempt; the correction then forces it.
    assert repairs[0].parameters["manifold_policy"] == "if_needed"
    assert repairs[1].parameters["manifold_policy"] == "always"
    assert repairs[1].parameters["voxel_fraction"] == 0.003
    assert repairs[1].parameters["voxel_target_faces"] == 100000
    failure = next(item for item in d3.evidence if item.evidence_id == "d3-i01-failure")
    assert "148" in store.artifact_path("opt-d3", failure.relative_path).read_text(encoding="utf-8")
    # The failed attempt is on the record, and it never became the incumbent.
    rows = [json.loads(line) for line in (store.run_root("opt-d3") / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    cleanup_attempts = [row for row in rows if row["kind"] == "attempt" and row["stage_id"] == "D3"]
    assert [row["outcome"] for row in cleanup_attempts] == ["failed_hard_gate", "baseline"]


def test_an_out_of_memory_cleanup_failure_is_left_to_the_existing_retry_path(tmp_path: Path) -> None:
    class OomWorker(FakeWorkerExecutor):
        def _op_blender_repair(self, request, output_root):
            raise ExternalWorkerContractError("worker failed: return_code=1; CUDA out of memory")

    client = ScriptedClient()  # must not be consulted
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, worker=OomWorker(), optimizer_factory=optimizer_for(tmp_path, client))
        store.create("opt-oom", CHAIR_DESCRIPTION)
        coordinator.submit("opt-oom")
        approve(store, coordinator, "opt-oom", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-oom").stage("D3").state not in {"failed", "approved"}:
            time.sleep(0.05)
    assert client.calls == []


def test_the_best_attempt_is_kept_and_is_what_cleanup_consumes(tmp_path: Path) -> None:
    """Three attempts that all miss; the blinded referee says the newer ones are worse. The gate that opens points
    at attempt 1, and approving it makes D3 clean up attempt 1's mesh, not the newest."""
    client = ScriptedClient(
        proposal_payload(QUALITY, root_cause="noisy_surface"),
        proposal_payload({"op": "geometry.prepare_input", "alpha_erosion_px": 2, "padding_fraction": 0.05},
                         root_cause="bad_input_cutout"),
    )
    # Fixed order (candidate first as A, then as B): a worse candidate loses as "b", then as "a".
    referee = ScriptedReferee("b", "a", "b", "a")
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, worker = build(
            tmp_path, executor, qwen=GeometryQwen(fail_on=(1, 2, 3)),
            optimizer_factory=optimizer_for(tmp_path, client, referee=referee),
        )
        store.create("opt-best", CHAIR_DESCRIPTION)
        coordinator.submit("opt-best")
        approve(store, coordinator, "opt-best", "D1")
        gate = wait_for_gate(store, "opt-best", "D2")
        d2 = gate.stage("D2")
        assert d2.iteration == 3 and len(referee.seen) == 4
        assert d2.qwen_reviews[-1].recommended_evidence_id == "d2-i01-diagnostic"  # the best, not the newest
        best = next(item for item in d2.evidence if item.evidence_id == "d2-i01-diagnostic")
        assert best.metrics["selectable"] is True
        store.decide("opt-best", "D2", "approve", "Attempt one was the best.", best.evidence_id)
        coordinator.submit("opt-best")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-best").stage("D3").state != "approved":
            time.sleep(0.05)
        run = store.load("opt-best")

    cleanup = next(item for item in worker.requests if item.operation_id == "blender.repair")
    assert "iteration-01" in next(iter(cleanup.input_paths.values()))
    rows = [json.loads(line) for line in (store.run_root("opt-best") / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    attempts = [row for row in rows if row["kind"] == "attempt" and row["stage_id"] == "D2"]
    assert [row["outcome"] for row in attempts] == ["baseline", "regression", "regression"]
    assert {row["incumbent_evidence_id"] for row in attempts} == {"d2-i01-diagnostic"}
    assert [row["parent_iteration"] for row in attempts] == [None, 1, 1]
    assert run.stage("D3").state == "approved"


def test_the_judge_corrects_a_rejected_gate_with_overrides_at_level_three(tmp_path: Path) -> None:
    """At an AI-owned gate the rejection carries the optimizer's typed correction, as an `edit` decision."""
    from text2model_forge.studio_models import StudioQwenReview

    class UnconvincedQwen(ChairQwen):
        reviews = 0

        def review_concepts(self, spec, stage, images, *, comparison_board=None):
            self.reviews += 1
            ids = [item[0] for item in images]
            ok = self.reviews > 1
            return StudioQwenReview(
                review_id=f"review-{stage.iteration}", stage_id="D1", iteration=stage.iteration,
                summary="The chair is cropped." if not ok else "Complete chair.",
                issues=[] if ok else ["cropped at the legs"], recommended_changes=[] if ok else ["use a taller canvas"],
                candidate_ranking=ids, recommended_evidence_id=ids[0], confidence=0.9,
                hard_requirements_satisfied=ok, request_human_review=False,
            )

    # D1's own correction planner asserts a human comment, so use the concept_plan path (a plain regeneration).
    class Qwen(UnconvincedQwen):
        def concept_correction_plan(self, spec, stage, candidate_ids, comparison_board=None):
            from text2model_forge.studio_qwen import ConceptCorrectionPlan

            return ConceptCorrectionPlan(
                operation_id="regenerate_complete_asset", base_evidence_id=candidate_ids[0],
                edit_box_normalized=[0.0, 0.0, 1.0, 1.0],
                positive_prompt="A " * 45 + "complete original oak chair, full legs visible.",
                negative_prompt="cropped, partial, missing legs, wrong proportions", seeds=[505, 606], denoise=0.8, diagnosis="Cropped.", preserve=["slats"],
            )

    client = ScriptedClient(proposal_payload({"op": "concept.set_canvas", "concept_width": 768, "concept_height": 1152}, root_cause="bad_framing"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, qwen=Qwen(), optimizer_factory=optimizer_for(tmp_path, client))
        store.create("opt-d1", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("opt-d1")
        run = wait_for_completion(store, "opt-d1")

    d1 = run.stage("D1")
    ai = [(item.decision, item.actor) for item in d1.human_decisions]
    assert ai[0] == ("edit", "ai_judge") and ai[-1] == ("approve", "ai_judge"), ai
    assert d1.human_decisions[0].overrides == {"concept_width": 768, "concept_height": 1152}
    assert "cropped at the legs" in d1.human_decisions[0].comment
    assert run.state == "completed"


# ------------------------------------------------------------------------------------- the drive-loop race


def test_a_decision_that_lands_while_the_drive_loop_is_finishing_is_not_lost(tmp_path: Path) -> None:
    """Regression: submit() returned False when the previous drive thread was still on its way out, and the
    decision recorded in that window left the run 'running' with nothing driving it."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        store.create("race", CHAIR_DESCRIPTION)
        calls: list[int] = []

        def drive(run_id: str) -> None:
            calls.append(len(calls))
            if len(calls) == 1:
                run = store.load(run_id)
                run.state = "running"  # a decision was just recorded
                store.save(run)
                assert coordinator.submit(run_id) is False  # the loop has not exited yet
            else:
                run = store.load(run_id)
                run.state = "awaiting_review"
                store.save(run)

        coordinator._drive = drive  # type: ignore[method-assign]
        assert coordinator.submit("race") is True
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and coordinator.busy("race"):
            time.sleep(0.01)
    assert calls == [0, 1]


def test_a_submit_during_a_failing_stage_does_not_retry_it(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        store.create("no-retry", CHAIR_DESCRIPTION)
        calls: list[int] = []

        def drive(run_id: str) -> None:
            calls.append(1)
            assert coordinator.submit(run_id) is False  # an impatient "resume" while the stage is running
            run = store.load(run_id)
            run.state = "failed"
            store.save(run)

        coordinator._drive = drive  # type: ignore[method-assign]
        coordinator.submit("no-retry")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and coordinator.busy("no-retry"):
            time.sleep(0.01)
    assert calls == [1]


# ----------------------------------------------------------------------- a correction that cannot run


class BrokenBackendWorker(FakeWorkerExecutor):
    """The backend the judge switches to is configured but fails, as Hunyuan3D did on the first live run (HTTP 400)."""

    def _op_geometry_generate_from_rgba(self, request, output_root):
        raise ExternalWorkerContractError("worker failed: return_code=1 timed_out=False cancelled=False; checkpoint missing")


def test_a_correction_that_crashes_is_rolled_back_not_fatal_and_is_never_proposed_again(tmp_path: Path) -> None:
    switch = proposal_payload({"op": "geometry.switch_backend", "backend": "trellis2.4b"}, root_cause="backend_weakness")
    client = ScriptedClient(switch)
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, worker = build(
            tmp_path, executor, qwen=GeometryQwen(fail_on=(1,)), worker=BrokenBackendWorker(),
            optimizer_factory=optimizer_for(tmp_path, client),
        )
        coordinator._available_backends = lambda run: ["hunyuan3d", "trellis2.4b"]  # type: ignore[method-assign]
        store.create("opt-crash", CHAIR_DESCRIPTION)
        coordinator.submit("opt-crash")
        approve(store, coordinator, "opt-crash", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-crash").stage("D2").state != "approved":
            time.sleep(0.05)
        run = store.load("opt-crash")

    d2 = run.stage("D2")
    assert d2.state == "approved" and d2.iteration == 3, (d2.state, d2.error, d2.message)  # fail, crash, then a plain retry
    assert d2.pending_overrides == {} and d2.error is None
    failed = next(item for item in d2.evidence if item.evidence_id == "d2-i02-correction-failed")
    assert "checkpoint missing" in store.artifact_path("opt-crash", failed.relative_path).read_text(encoding="utf-8")
    events = [json.loads(line) for line in (store.run_root("opt-crash") / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(item["event_type"] == "optimizer_correction_failed" and item["payload"]["operation"] == "geometry.switch_backend" for item in events)
    rows = [json.loads(line) for line in (store.run_root("opt-crash") / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    attempts = [row for row in rows if row["kind"] == "attempt" and row["stage_id"] == "D2"]
    assert [row["outcome"] for row in attempts][:2] == ["baseline", "failed_to_run"]
    assert attempts[1]["signature"] == overrides_signature_for_switch()


def overrides_signature_for_switch() -> str:
    from text2model_forge.stage_optimizer import overrides_signature

    return overrides_signature({"backend": "trellis2.4b", "worker_id": "trellis2.4b"})


def test_a_failure_the_correction_did_not_cause_still_fails_the_stage(tmp_path: Path) -> None:
    """No optimizer proposal was applied, so a worker crash is the stage's own failure and must be reported, not retried."""

    class AlwaysBroken(FakeWorkerExecutor):
        def _op_blender_repair(self, request, output_root):
            raise ExternalWorkerContractError("worker failed: return_code=1; the blender binary crashed")

    client = ScriptedClient()
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, worker=AlwaysBroken(), optimizer_factory=optimizer_for(tmp_path, client, enabled=True, stages=["D1"]))
        store.create("not-ours", CHAIR_DESCRIPTION)
        coordinator.submit("not-ours")
        approve(store, coordinator, "not-ours", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("not-ours").stage("D3").state != "failed":
            time.sleep(0.05)
    assert store.load("not-ours").stage("D3").state == "failed"
    assert client.calls == []


def test_a_correction_that_crashes_on_the_last_attempt_keeps_the_best_attempt_at_a_gate(tmp_path: Path) -> None:
    """Out of attempts, the work already done is handed to whoever owns the gate rather than lost."""
    client = ScriptedClient(
        proposal_payload({"op": "geometry.reseed"}),
        proposal_payload({"op": "geometry.switch_backend", "backend": "trellis2.4b"}, root_cause="backend_weakness"),
    )

    class FailsOnTheSwitch(FakeWorkerExecutor):
        def _op_geometry_generate_from_rgba(self, request, output_root):
            raise ExternalWorkerContractError("worker failed: return_code=1; checkpoint missing")

    referee = ScriptedReferee("b", "a")
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(
            tmp_path, executor, qwen=GeometryQwen(fail_on=(1, 2)), worker=FailsOnTheSwitch(),
            optimizer_factory=optimizer_for(tmp_path, client, referee=referee),
        )
        coordinator._available_backends = lambda run: ["hunyuan3d", "trellis2.4b"]  # type: ignore[method-assign]
        store.create("opt-last", CHAIR_DESCRIPTION)
        coordinator.submit("opt-last")
        approve(store, coordinator, "opt-last", "D1")
        gate = wait_for_gate(store, "opt-last", "D2")
    d2 = gate.stage("D2")
    assert d2.iteration == 3 and d2.error is None and d2.gate_required
    assert "failed" in d2.message and "best attempt so far" in d2.message
    assert d2.qwen_reviews[-1].iteration == d2.iteration and "could not run" in d2.qwen_reviews[-1].summary
    assert d2.qwen_reviews[-1].recommended_evidence_id == "d2-i01-diagnostic"
    assert next(e for e in d2.evidence if e.evidence_id == "d2-i01-diagnostic").metrics["selectable"] is True


def test_a_correction_that_is_denied_gpu_memory_is_rolled_back_not_shrunk_into_nonsense(tmp_path: Path) -> None:
    """Fourth live run: switching to a 24 GiB backend was denied admission; the memory retry then replaced the switch
    with octree/steps overrides the worker ignores, reran the old backend, and the judge kept proposing the switch."""

    class Denied(FakeWorkerExecutor):
        def _op_geometry_generate_from_rgba(self, request, output_root):
            raise ExternalWorkerContractError("GPU admission denied: job needs 24.00 GiB plus 0.75 GiB safety headroom, but only 19.12 GiB is free")

    client = ScriptedClient(proposal_payload({"op": "geometry.switch_backend", "backend": "trellis2.4b"}, root_cause="backend_weakness"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(
            tmp_path, executor, qwen=GeometryQwen(fail_on=(1,)), worker=Denied(),
            optimizer_factory=optimizer_for(tmp_path, client),
        )
        coordinator._available_backends = lambda run: ["hunyuan3d", "trellis2.4b"]  # type: ignore[method-assign]
        store.create("opt-denied", CHAIR_DESCRIPTION)
        coordinator.submit("opt-denied")
        approve(store, coordinator, "opt-denied", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-denied").stage("D2").state != "approved":
            time.sleep(0.05)
        run = store.load("opt-denied")
    d2 = run.stage("D2")
    assert d2.state == "approved" and d2.retry_attempt == 0  # the generic memory retry never ran
    events = [json.loads(line) for line in (store.run_root("opt-denied") / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any(item["event_type"] == "automatic_retry_scheduled" for item in events)
    assert any(item["event_type"] == "optimizer_correction_failed" for item in events)
    rows = [json.loads(line) for line in (store.run_root("opt-denied") / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "failed_to_run" in [row["outcome"] for row in rows if row["kind"] == "attempt"]


def test_a_hard_gate_crash_past_the_stage_limit_keeps_the_best_attempt_for_the_gate(tmp_path: Path) -> None:
    """Fifth live run: after the judge asked for a fourth cleanup attempt it crashed on a topology gate and the whole
    run failed. The best of the earlier attempts must go to the gate instead."""

    class FourthAttemptCrashes(FakeWorkerExecutor):
        calls = 0

        def _op_blender_repair(self, request, output_root):
            FourthAttemptCrashes.calls += 1
            if FourthAttemptCrashes.calls >= 4:
                raise ExternalWorkerContractError("worker failed: return_code=1; exported candidate failed Blender topology hard gates")
            return super()._op_blender_repair(request, output_root)

    class CleanupNeverPasses(ChairQwen):
        def review_cleanup(self, spec, stage, selected_concept, diagnostic, metrics):
            review, _ = super().review_cleanup(spec, stage, selected_concept, diagnostic, metrics)
            review.issues, review.recommended_changes = ["the seat is missing"], ["remesh finer"]
            return review, False

    FourthAttemptCrashes.calls = 0
    voxel = {"op": "cleanup.set_voxel_remesh", "voxel_fraction": 0.004, "voxel_target_faces": 100000}
    rework = {"op": "cleanup.set_component_policy", "component_policy": "none"}
    client = ScriptedClient(proposal_payload(voxel), proposal_payload(rework), proposal_payload({"op": "cleanup.set_weld_distance", "weld_distance": 0.0002}))
    referee = ScriptedReferee("tie", "tie", "tie", "tie")
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(
            tmp_path, executor, qwen=CleanupNeverPasses(), worker=FourthAttemptCrashes(),
            optimizer_factory=optimizer_for(tmp_path, client, referee=referee, plateau_limit=6),
        )
        store.create("opt-over", CHAIR_DESCRIPTION, {"autonomy": {"level": 3, "max_ai_rejections": 2}})
        coordinator.submit("opt-over")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("opt-over").stage("D3").state not in {"approved", "failed"}:
            time.sleep(0.05)
        run = store.load("opt-over")
    d3 = run.stage("D3")
    assert d3.state == "approved", (d3.state, d3.error, d3.message)  # delivered best, not failed
    approvals = [d for d in d3.human_decisions if d.decision == "approve"]
    assert approvals and approvals[-1].actor == "ai_judge" and approvals[-1].needs_attention is True
    assert approvals[-1].selected_evidence_id.startswith("d3-i0")


@pytest.mark.parametrize("outcome", ["rejects", "crashes"])
def test_autopilot_does_not_approve_the_final_asset_unseen(tmp_path: Path, outcome: str) -> None:
    """D10's review was written in code with confidence 0.75 and "requirements satisfied", so the AI judge approved
    every finished asset without looking at it."""

    class Critical(ChairQwen):
        seen: list[Path] = []

        def review_delivery(self, spec, stage, selected_concept, delivery_board, metrics):
            Critical.seen.append(Path(delivery_board))
            if outcome == "crashes":
                raise TimeoutError("reviewer did not answer")
            review = super().review_delivery(spec, stage, selected_concept, delivery_board, metrics)
            review.hard_requirements_satisfied, review.request_human_review = False, True
            review.summary, review.issues = "The back of the chair is missing.", ["missing back"]
            return review

    Critical.seen = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, qwen=Critical())
        store.create("seen", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("seen")
        run = wait_for_completion(store, "seen")

    assert Critical.seen and Critical.seen[-1].is_file()  # the judge was given the delivery board
    d10 = run.stage("D10")
    review = d10.qwen_reviews[-1]
    if outcome == "crashes":
        assert review.review_id.startswith("d10.qwen.unavailable") and review.confidence == 0
    else:
        assert review.summary == "The back of the chair is missing."
    approval = d10.human_decisions[-1]
    assert approval.actor == "ai_judge" and approval.needs_attention is True  # shipped, but flagged for a person
    assert "D10" in release_status(run)["needs_attention_stages"]


@pytest.mark.parametrize(("use", "expected"), [("Game-ready asset", 50_000), (None, 180_000)])
def test_cleanup_decimates_to_fit_the_output_budget(tmp_path: Path, use: str | None, expected: int) -> None:
    """A game asset left D3 at 150,000 quads and shipped at 300,000 triangles against a 100,000 budget."""
    seen: list[int] = []

    class Recording(FakeWorkerExecutor):
        def _op_blender_repair(self, request, output_root):
            seen.append(request.parameters["voxel_target_faces"])
            return super()._op_blender_repair(request, output_root)

    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, worker=Recording())
        overrides = {"autonomy": {"level": 3}, **({"intended_use": use} if use else {})}
        store.create("budgeted-mesh", CHAIR_DESCRIPTION, overrides)
        coordinator.submit("budgeted-mesh")
        wait_for_completion(store, "budgeted-mesh")
    assert seen and set(seen) == {expected}, seen


def test_corrections_accumulate_until_the_mesh_passes(tmp_path: Path) -> None:
    """A clean-machine mesh needed both a remesh (non-manifold edges) and a fragment filter (121 components). Each
    correction replaced the last, so no attempt could ever carry both."""

    class NeedsBoth(FakeWorkerExecutor):
        def _op_blender_repair(self, request, output_root):
            remeshed = request.parameters["manifold_policy"] == "always"
            filtered = request.parameters["component_policy"] == "keep_largest"
            if not (remeshed and filtered):
                problem = "18056 non-manifold edges" if not remeshed else "121 connected components (allowed 1 to 32)"
                raise ExternalWorkerContractError(f"worker failed: exported candidate failed Blender topology hard gates: {problem}")
            return super()._op_blender_repair(request, output_root)

    worker = NeedsBoth()
    client = ScriptedClient(
        proposal_payload({"op": "cleanup.set_voxel_remesh", "voxel_fraction": 0.004, "voxel_target_faces": 100000}),
        proposal_payload({"op": "cleanup.set_component_policy", "component_policy": "keep_largest"}),
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, worker=worker, optimizer_factory=optimizer_for(tmp_path, client))
        store.create("both", CHAIR_DESCRIPTION)
        coordinator.submit("both")
        approve(store, coordinator, "both", "D1")
        deadline = time.monotonic() + PATIENCE
        while time.monotonic() < deadline and store.load("both").stage("D3").state not in {"approved", "failed"}:
            time.sleep(0.05)
        run = store.load("both")

    d3 = run.stage("D3")
    assert d3.state == "approved" and d3.iteration == 3, (d3.state, d3.error, d3.message)
    last = [item for item in worker.requests if item.operation_id == "blender.repair"][-1].parameters
    assert (last["manifold_policy"], last["voxel_fraction"], last["component_policy"]) == ("always", 0.004, "keep_largest")


def test_hunyuan_cleanup_starts_with_remesh_fragment_removal_and_a_budget_sized_voxel(tmp_path: Path) -> None:
    """Run C needed five cleanup attempts (about four minutes each) to arrive at what these settings start with."""
    seen: list[dict] = []

    class Recording(FakeWorkerExecutor):
        def _op_blender_repair(self, request, output_root):
            seen.append(dict(request.parameters))
            return super()._op_blender_repair(request, output_root)

    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, worker=Recording())
        store.create("starts-right", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}, "intended_use": "Game-ready asset"})
        coordinator.submit("starts-right")
        wait_for_completion(store, "starts-right")
    first = seen[0]
    assert (first["manifold_policy"], first["component_policy"]) == ("if_needed", "drop_fragments")
    assert first["voxel_target_faces"] == 50_000 and first["voxel_fraction"] == 0.0048
    assert first["source_render_cache"].endswith("render_cache")


ROUTE = {"op": "route.concept"}
ROUTE_SHOW = "Every leg stands apart and is fully visible, none in front of another."


def test_a_defect_the_concept_caused_is_routed_back_to_the_concept(tmp_path: Path, monkeypatch) -> None:
    """An extra leg rebuilt from a leg the concept hid cannot be fixed by a new seed or by cleanup; live, every D2
    retry on the same cutout repeated it. At autopilot the AI rolls back to D1 with what the new drawing must show,
    and the next mesh is measured again (docs/plan.md §2.4)."""
    from text2model_forge.asset_judge import CheckResult

    calls = {"supports": 0}

    def measured(check, values):
        if check.id == "supports":
            calls["supports"] += 1
            if calls["supports"] == 1:
                return CheckResult(check=check, result="fail", detail="measured 5 supports at ground level", confidence=0.99)
        return CheckResult(check=check, result="pass", detail="ok", confidence=0.99)

    monkeypatch.setattr("text2model_forge.studio_pipeline.evaluate_measured", measured)
    client = ScriptedClient(proposal_payload(ROUTE, target_check="supports", root_cause="hidden_in_concept"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, optimizer_factory=optimizer_for(tmp_path, client))
        coordinator.measured_gates = True
        store.create("route", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("route")
        run = wait_for_completion(store, "route")

    assert run.state == "completed", run.stage(run.current_stage).message
    rollback = next(d for d in run.stage("D2").human_decisions if d.decision == "rollback")
    assert rollback.actor == "ai_judge" and rollback.target_stage_id == "D1"
    assert rollback.overrides["concept_show"] == [ROUTE_SHOW]
    plans = sorted((tmp_path / "studio" / "runs" / "route" / "D1_concept").glob("iteration-*/qwen_plan.json"))
    first, last = (json.loads(path.read_text(encoding="utf-8"))["plan"] for path in (plans[0], plans[-1]))
    assert len(plans) == 2 and not first["positive_prompt"].startswith("Every leg stands apart")
    assert last["positive_prompt"].startswith(ROUTE_SHOW + " ")
    assert last["negative_prompt"].endswith("a leg hidden behind another leg, an extra leg or support")
    assert run.stage("D2").metrics["measured_failed"] == 0
    episodes = [json.loads(line) for line in
                (tmp_path / "studio" / "runs" / "route" / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    routed = next(row for row in episodes if row.get("kind") == "proposal")
    assert routed["card"]["failed_checks"][0]["id"] == "supports"
    assert [item["operation"] for item in routed["card"]["options"]][0] == "route.concept"


def test_a_route_is_only_a_recommendation_when_a_person_owns_the_concept(tmp_path: Path, monkeypatch) -> None:
    from text2model_forge.asset_judge import CheckResult

    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.evaluate_measured",
        lambda check, values: CheckResult(check=check, result="fail" if check.id == "supports" else "pass",
                                          detail="measured 5 supports at ground level", confidence=0.99),
    )
    client = ScriptedClient(proposal_payload(ROUTE, target_check="supports", root_cause="hidden_in_concept"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, optimizer_factory=optimizer_for(tmp_path, client))
        coordinator.measured_gates = True
        store.create("advice", CHAIR_DESCRIPTION, {"autonomy": {"level": 3, "human_stages": ["D1", "D2"]}})
        coordinator.submit("advice")
        approve(store, coordinator, "advice", "D1")
        run = wait_for_gate(store, "advice", "D2")

    d2 = run.stage("D2")
    assert not any(d.decision == "rollback" for d in d2.human_decisions)
    assert "the defect comes from D1" in d2.message and "Every leg stands apart" in d2.message
