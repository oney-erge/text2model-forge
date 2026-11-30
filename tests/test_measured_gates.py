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


@pytest.mark.parametrize("own_steps, steps, expected", [
    (28, 0, None),   # SDXL base, no cap
    (28, 10, "10"),  # SDXL base, capped
    (7, 10, None),   # a Turbo model keeps its own 7
    (7, 5, "5"),
])
def test_paint_steps_cap_the_checkpoints_own_count(tmp_path: Path, monkeypatch, own_steps: int, steps: int,
                                                   expected: str | None) -> None:
    """The replayed speed lever (plan §3): 10 steps painted like 28 on SDXL base, 8 s faster."""
    monkeypatch.setattr("text2model_forge.studio_pipeline.sampler_settings", lambda checkpoint: (own_steps, 6.0, "dpmpp_2m"))
    scripts = FakeScriptRunner()
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: ChairQwen(), comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=scripts, executor=executor,
        )
        original = coordinator._stage_settings
        coordinator._stage_settings = lambda run, stage_id: (
            {**original(run, stage_id), "steps": steps} if stage_id == "D8" else original(run, stage_id))
        store.create("steps", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("steps")
        wait_for_completion(store, "steps")

    bake = next(command for command in scripts.commands if any(str(part).endswith("bake_surface.py") for part in command))
    assert (bake[bake.index("--steps") + 1] if "--steps" in bake else None) == expected


def test_discarded_attempt_cannot_lower_the_bar_for_the_next_candidate(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from text2model_forge.stage_optimizer import EpisodeLog
    from text2model_forge.studio_autonomy import AutonomyMixin

    mixin = AutonomyMixin()
    log = EpisodeLog(tmp_path / "episodes.jsonl")
    evidence = [SimpleNamespace(evidence_id=f"d2-i{i:02d}-diagnostic") for i in (1, 2, 3)]
    for i, failures in ((1, 1), (2, 3)):
        log.append({"kind": "attempt", "stage_id": "D2", "iteration": i, "passed": False,
                    "candidate_evidence_id": evidence[i - 1].evidence_id, "incumbent_evidence_id": evidence[0].evidence_id,
                    "metrics": {"measured_failed": failures}})
    stage = SimpleNamespace(stage_id="D2", evidence=evidence, iteration=3, metrics={"measured_failed": 2}, optimizer_proposals=[])
    run = SimpleNamespace(stage=lambda stage_id: stage)
    monkeypatch.setattr(mixin, "_optimizer_for", lambda *args: SimpleNamespace(log=log))
    monkeypatch.setattr(mixin, "_run_budget_exhausted", lambda run: None)
    monkeypatch.setattr(mixin, "_attempt_check_records", lambda *args: [])
    verdict = mixin._judge_attempt(run, "D2", candidate=evidence[2], passed=False, attempt_overrides={},
                                  max_iterations=3, legacy_retry_message="", retry_scheduled_message="")
    assert verdict.incumbent is evidence[0]
    assert log.read("D2")[-1]["outcome"] == "regression"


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


class BroadVetoQwen(ChairQwen):
    """The broad D2 review says no to everything, as qwen3.5:9b did to sound three-legged stools."""

    broad_reviews = 0
    parts_answer = "pass"

    def review_geometry(self, spec, stage, selected_concept, diagnostic, metrics):
        self.broad_reviews += 1
        review, _ = super().review_geometry(spec, stage, selected_concept, diagnostic, metrics)
        return review.model_copy(update={"summary": "catastrophic geometry: missing leg"}), False

    def visual_checks(self, checks, views):
        assert [check.id for check in checks] == ["concept_parts"]
        assert set(views) == {"concept", "front", "quarter"} and all(path.is_file() for path in views.values())
        return [CheckResult(check=check, result=self.parts_answer, detail="the concept's parts", confidence=0.9)
                for check in checks]


def _run_d2_with(tmp_path: Path, monkeypatch, qwen: ChairQwen, name: str):
    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.evaluate_measured",
        lambda check, values: CheckResult(check=check, result="pass", detail="ok", confidence=0.99),
    )
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: qwen, comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(), executor=executor,
        )
        coordinator.measured_gates = True
        store.create(name, CHAIR_DESCRIPTION, {"autonomy": {"level": 2, "human_stages": ["D1", "D2"]},
                                             "optimizer": {"enabled": False}})
        coordinator.submit(name)
        approve(store, coordinator, name, "D1")
        return wait_for_gate(store, name, "D2")


def test_a_measured_clean_mesh_is_decided_by_the_parts_question_not_the_broad_review(tmp_path: Path, monkeypatch) -> None:
    qwen = BroadVetoQwen()
    d2 = _run_d2_with(tmp_path, monkeypatch, qwen, "parts").stage("D2")

    assert qwen.broad_reviews == 0
    assert d2.iteration == 1 and d2.metrics["qwen_goal_satisfied"] is True
    assert d2.metrics["d2_review"] == "checklist"
    assert d2.qwen_reviews[-1].review_id == "d2.checklist.iteration-01"
    assert any(item.metrics.get("role") == "checklist" for item in d2.evidence)


def test_a_mesh_missing_a_concept_part_in_both_view_orders_is_rejected(tmp_path: Path, monkeypatch) -> None:
    qwen = BroadVetoQwen()
    qwen.parts_answer = "fail"
    d2 = _run_d2_with(tmp_path, monkeypatch, qwen, "missing").stage("D2")

    assert qwen.broad_reviews == 0
    assert d2.metrics["qwen_goal_satisfied"] is False
    assert d2.qwen_reviews[-1].issues[0].startswith("no major part of the concept is missing or added")


def test_an_unsure_parts_answer_does_not_veto_a_measured_clean_mesh(tmp_path: Path, monkeypatch) -> None:
    qwen = BroadVetoQwen()
    qwen.parts_answer = "unknown"
    d2 = _run_d2_with(tmp_path, monkeypatch, qwen, "unsure").stage("D2")

    assert d2.iteration == 1 and d2.metrics["qwen_goal_satisfied"] is True
    assert "asked again on the delivered asset" in d2.qwen_reviews[-1].summary



class SecondLookQwen:
    """Unsure on the full renders, sure once they are cropped to the asset."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def visual_checks(self, checks, views):
        close = any(path.name.endswith("_close.png") for path in views.values())
        self.calls.append({name: path.name for name, path in views.items()})
        return [CheckResult(check=check, result="pass" if close else "unknown",
                            detail="seen closer" if close else "not sure (cant_tell / yes)", confidence=0.9)
                for check in checks]


def test_an_unsure_final_answer_gets_one_closer_look(tmp_path: Path) -> None:
    """19 of 28 final verdicts on 27 November were uncertain; replayed with renders cropped to the asset, 18 of 31
    unsure answers were settled. An answer that is unknown for lack of views is not asked again."""
    from PIL import Image

    from text2model_forge.asset_judge import build_checklist

    store = StudioStore(tmp_path)
    run = store.create("closer", CHAIR_DESCRIPTION)
    coordinator = StudioCoordinator(store, qwen_factory=lambda run: ChairQwen(), comfy_factory=lambda run: FakeComfy(),
                                    worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner())
    views = {}
    for name in ("concept", "front", "quarter"):
        image = Image.new("RGB", (400, 400), (24, 26, 31))
        image.paste((180, 120, 60), (150, 100, 250, 330))
        views[name] = tmp_path / f"{name}.png"
        image.save(views[name])
    parts, material = (next(c for c in build_checklist(CHAIR_DESCRIPTION, materials=["oak"]) if c.id == key)
                       for key in ("concept_parts", "material"))
    results = [CheckResult(check=parts, result="unknown", detail="not sure (cant_tell / yes)", confidence=0.4),
               CheckResult(check=material, result="unknown", detail="missing views: quarter", confidence=0.0)]
    qwen = SecondLookQwen()
    settled = coordinator._second_look(run, qwen, results, views)

    assert settled[0].result == "pass" and settled[0].detail.startswith("second look, closer views")
    assert settled[1].result == "unknown"  # nothing better to look at
    assert qwen.calls == [{"concept": "concept.png", "front": "front_close.png", "quarter": "quarter_close.png"}]


def test_cropping_to_the_subject_makes_a_small_asset_fill_the_picture(tmp_path: Path) -> None:
    from PIL import Image

    from text2model_forge.concept_quality import crop_to_subject

    image = Image.new("RGB", (400, 400), (24, 26, 31))
    image.paste((180, 120, 60), (180, 150, 220, 300))
    image.save(tmp_path / "render.png")
    with Image.open(crop_to_subject(tmp_path / "render.png", tmp_path / "close.png")) as cropped:
        assert (cropped.width, cropped.height) == (72, 182)  # 40 x 150 plus 4% of 400 px on each side
