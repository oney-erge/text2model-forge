"""Measured geometry checks decide D2 before the model is asked: a count is a fact, not an opinion."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from test_autonomy_pipeline import approve, wait_for_completion, wait_for_gate
from test_studio import (
    CHAIR_DESCRIPTION,
    ChairQwen,
    FakeComfy,
    FakeScriptRunner,
    FakeWorkerExecutor,
    _machine_config_with_blender,
)
from text2model_forge.asset_judge import CheckResult, measured_checks
from text2model_forge.studio_pipeline import StudioCoordinator
from text2model_forge.studio_store import StudioStore


@pytest.fixture(autouse=True)
def blender_machine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.load_local_config",
        lambda *a, **k: _machine_config_with_blender(tmp_path),
    )


class CountingReviewQwen(ChairQwen):
    geometry_reviews = 0

    def review_geometry(self, *args, **kwargs):
        self.geometry_reviews += 1
        return super().review_geometry(*args, **kwargs)


def test_a_mesh_without_the_briefs_four_legs_is_rejected_without_asking_the_model(tmp_path: Path) -> None:
    qwen = CountingReviewQwen()
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: qwen, comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(), executor=executor,
        )
        coordinator.measured_gates = True
        store.create("measured", CHAIR_DESCRIPTION, {"autonomy": {"level": 2}, "optimizer": {"enabled": False}})
        coordinator.submit("measured")
        approve(store, coordinator, "measured", "D1")
        run = wait_for_gate(store, "measured", "D2")

    d2 = run.stage("D2")  # the fake reconstruction is a sphere: one "support", not four
    assert qwen.geometry_reviews == 0
    assert d2.metrics["measured_failed"] >= 1 and d2.metrics["qwen_goal_satisfied"] is False
    review = d2.qwen_reviews[-1]
    assert review.review_id.startswith("d2.measured")
    assert any(issue.startswith("stands on exactly 4 legs") for issue in review.issues)
    assert any(item.metrics.get("role") == "measurements" for item in d2.evidence)


def test_each_stage_is_held_only_to_what_it_can_fix() -> None:
    brief = "A three-legged stool with a round seat."
    assert {check.id for check in measured_checks("D2", brief)} == {
        "supports", "hanging", "seat_present", "upright", "seat_shape", "sheets"}
    assert {"floating", "holes"} <= {check.id for check in measured_checks("D3", brief)}
    assert "budget" in {check.id for check in measured_checks("D10", brief, max_triangles=1000)}
    # A concept that already had the wrong count (reported at D1) is not held against reconstruction.
    assert "supports" not in {check.id for check in measured_checks("D2", brief, ignore=frozenset({"supports"}))}
    # On a chair the highest surface is the backrest, so the seat measurements do not apply.
    assert {check.id for check in measured_checks("D2", "A chair with four legs and a slatted back")} == {"supports", "sheets"}


class SilentCleanupAndDeliveryQwen(ChairQwen):
    """Answers the narrow questions; the broad cleanup and delivery reviews must not be asked."""

    def review_cleanup(self, *args, **kwargs):
        raise AssertionError("D3 asked the broad question although measurements decide it")

    def review_delivery(self, *args, **kwargs):
        raise AssertionError("D10 asked the broad question although the checklist decides it")

    def visual_checks(self, checks, views):
        return [CheckResult(check=check, result="pass", detail="seen", confidence=0.9) for check in checks]


def test_measurements_decide_cleanup_and_the_checklist_decides_delivery(tmp_path: Path, monkeypatch) -> None:
    """On qwen3.5:9b the broad question rejected every clean stool, inventing breaks where one leg hid another."""
    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.evaluate_measured",
        lambda check, values: CheckResult(check=check, result="pass", detail="ok", confidence=0.99),
    )
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: SilentCleanupAndDeliveryQwen(), comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(), executor=executor,
        )
        coordinator.measured_gates = True
        store.create("decide", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("decide")
        run = wait_for_completion(store, "decide")

    assert run.state == "completed", run.stage(run.current_stage).message
    assert run.stage("D3").qwen_reviews[-1].review_id.startswith("d3.measured")
    d10 = run.stage("D10")
    assert d10.qwen_reviews[-1].review_id.startswith("d10.checklist")
    assert d10.qwen_reviews[-1].hard_requirements_satisfied is True
    assert any(item.metrics.get("role") == "checklist" for item in d10.evidence)


def test_static_assets_are_painted_with_the_configured_denoise(tmp_path: Path) -> None:
    """0.44 painted a grainless wooden stool; the profile's value must reach the painter."""
    scripts = FakeScriptRunner()
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: ChairQwen(), comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=scripts, executor=executor,
        )
        store.create("paint", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("paint")
        wait_for_completion(store, "paint")

    bake = next(command for command in scripts.commands if any(str(part).endswith("bake_surface.py") for part in command))
    assert bake[bake.index("--denoise") + 1] == "0.8"


def test_fewer_measured_failures_beats_the_visual_referee() -> None:
    from types import SimpleNamespace

    from text2model_forge.studio_autonomy import AutonomyMixin

    candidate = SimpleNamespace(evidence_id="d2-i02-diagnostic")
    incumbent_row = {"incumbent_evidence_id": "d2-i01-diagnostic", "passed": False, "metrics": {"measured_failed": 1}}
    referee = SimpleNamespace(compare=lambda **kwargs: (_ for _ in ()).throw(AssertionError("asked the referee")))
    outcome, best = AutonomyMixin._compare_with_incumbent(
        None, None, SimpleNamespace(metrics={"measured_failed": 0}), referee,
        candidate=candidate, passed=False, incumbent_row=incumbent_row,
    )
    assert (outcome, best) == ("material_improvement", "d2-i02-diagnostic")
    worse = AutonomyMixin._compare_with_incumbent(
        None, None, SimpleNamespace(metrics={"measured_failed": 2}), referee,
        candidate=candidate, passed=False, incumbent_row=incumbent_row,
    )
    assert worse == ("regression", "d2-i01-diagnostic")


def test_the_d2_reviewer_is_not_given_topology_that_cleanup_repairs(tmp_path: Path) -> None:
    from PIL import Image

    from text2model_forge.studio_models import StudioStageState
    from text2model_forge.studio_qwen import AutomaticAssessment, StudioQwen

    from test_studio import chair_spec

    sent = []

    class Client:
        def request(self, **kwargs):
            sent.append(kwargs["messages"][0]["content"][0]["text"])
            return AutomaticAssessment(summary="ok", goal_satisfied=True, confidence=0.9)

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    qwen = StudioQwen(base_url="http://127.0.0.1:9", model="m")
    qwen.client = Client()
    qwen.review_geometry(chair_spec(), StudioStageState(stage_id="D2", label="3D", gate_required=False, iteration=1), tmp_path / "a.png",
                         tmp_path / "a.png", {"watertight": False, "connected_components": 2027, "silhouette_iou": 0.8})
    assert "silhouette_iou" in sent[0] and "connected_components" not in sent[0] and "2027" not in sent[0]
