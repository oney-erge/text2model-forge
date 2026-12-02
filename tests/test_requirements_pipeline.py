"""The user's requirements through the real coordinator: judged at every stage, repaired where they fail, and sent back
from the final asset to the stage that can fix them (docs/plan.md §5)."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import ImageDraw

from test_autonomy_pipeline import optimizer_for, wait_for_completion, wait_for_gate
from test_source_image import gradient_background, save
from test_stage_optimizer import ScriptedClient, proposal_payload
from test_studio import ChairQwen, FakeComfy, FakeScriptRunner, FakeWorkerExecutor, _machine_config_with_blender
from text2model_forge.requirements import ExtractedRequirement, RequirementResult
from text2model_forge.studio_pipeline import StudioCoordinator
from text2model_forge.studio_qwen import ConceptCorrectionPlan
from text2model_forge.studio_store import StudioStore

BRIEF = "An original oak dining chair with an armrest, painted dark red, four tapered legs."


@pytest.fixture(autouse=True)
def blender_machine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("text2model_forge.studio_pipeline.load_local_config",
                        lambda *a, **k: _machine_config_with_blender(tmp_path))


class RequirementQwen(ChairQwen):
    """Extracts an armrest and a color; ``verdict(requirement, stage, seen)`` says what each stage shows, where
    ``seen`` counts how often that requirement was already judged at that stage."""

    def __init__(self, verdict=lambda requirement, stage, seen: "pass") -> None:
        self.verdict = verdict
        self.asked: list[tuple[str, list[str], list[str]]] = []
        self.counts: dict[tuple[str, str], int] = {}

    def extract_requirements(self, brief, *, asset_kind):
        return [
            ExtractedRequirement(source="an armrest", kind="part", subject="armrest", value="", count=0, side="none"),
            ExtractedRequirement(source="painted dark red", kind="color", subject="chair", value="dark red",
                                 count=0, side="none"),
        ]

    def judge_requirements(self, requirements, views, context):
        self.asked.append((context.stage_id, [item.id for item in requirements], sorted(views)))
        results = []
        for item in requirements:
            seen = self.counts.get((item.id, context.stage_id), 0)
            self.counts[(item.id, context.stage_id)] = seen + 1
            results.append(RequirementResult(requirement_id=item.id, stage_id=context.stage_id,
                                             result=self.verdict(item, context.stage_id, seen), detail="scripted"))
        return results

    def concept_correction_plan(self, spec, stage, candidate_ids, comparison_board=None):
        return ConceptCorrectionPlan(
            operation_id="regenerate_complete_asset", base_evidence_id=candidate_ids[0],
            edit_box_normalized=[0.0, 0.0, 1.0, 1.0], positive_prompt="A " * 45 + "original oak chair.",
            negative_prompt="copied design, people, weapons", seeds=[11, 22], denoise=0.8, diagnosis="Redraw.", preserve=[])


def run_chair(tmp_path: Path, qwen: RequirementQwen, *proposals, run_id: str = "armrest"):
    client = ScriptedClient(*proposals)
    scripts = FakeScriptRunner()
    with ThreadPoolExecutor(max_workers=1) as executor:
        store = StudioStore(tmp_path)
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: qwen, comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=scripts,
            optimizer_factory=optimizer_for(tmp_path, client), executor=executor,
        )
        store.create(run_id, BRIEF, {"autonomy": {"level": 3}})
        coordinator.submit(run_id)
        run = wait_for_completion(store, run_id, timeout=40)
    return store, run, client, scripts


def episodes(store: StudioStore, run_id: str) -> list[dict]:
    path = store.run_root(run_id) / "optimizer" / "episodes.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def results(run, stage_id: str) -> dict[str, str]:
    return {item.requirement_id: item.result for item in run.stage(stage_id).requirement_results}


def test_every_requirement_gets_a_verdict_at_every_stage_that_shows_it(tmp_path: Path) -> None:
    qwen = RequirementQwen()
    store, run, _, _ = run_chair(tmp_path, qwen)

    assert run.state == "completed", run.stage(run.current_stage).message
    assert [item.id for item in run.requirements] == [
        "req_count_leg", "req_part_armrest", "req_color_chair_dark_red", "req_single_object", "req_attached_object"]
    for stage_id in ("D1", "D2", "D3", "D10"):
        assert results(run, stage_id)["req_part_armrest"] == "pass", stage_id
    for stage_id in ("D1", "D8", "D10"):
        assert results(run, stage_id)["req_color_chair_dark_red"] == "pass", stage_id
    assert "req_color_chair_dark_red" not in results(run, "D2")  # bare shape renders have no color
    shape_views = next(views for stage, _, views in qwen.asked if stage == "D2")
    assert shape_views == ["back", "front", "quarter", "side", "top"]
    assert any(item.metrics.get("role") == "requirements" for item in run.stage("D2").evidence)
    assert (store.run_root(run.run_id) / "D0_brief" / "requirements.json").is_file()


def test_configured_existing_mesh_texturer_reaches_the_surface_adapter(tmp_path: Path, monkeypatch) -> None:
    original = StudioCoordinator._stage_settings

    def stage_settings(coordinator, run, stage):
        settings = original(coordinator, run, stage)
        if stage == "D8":
            return {**settings, "backend": "trellis2", "trellis2_command": ["texture-worker"],
                    "trellis2_texture_size": 2048}
        return settings

    monkeypatch.setattr(StudioCoordinator, "_stage_settings", stage_settings)
    _, run, _, scripts = run_chair(tmp_path, RequirementQwen())
    assert run.state == "completed", run.stage(run.current_stage).message
    bake = next(command for command in scripts.commands if any(str(part).endswith("bake_surface.py") for part in command))
    assert bake[bake.index("--texture-backend") + 1] == "trellis2"
    assert json.loads(bake[bake.index("--texture-command") + 1]) == ["texture-worker"]
    assert bake[bake.index("--trellis2-texture-size") + 1] == "2048"


def test_a_concept_missing_a_requirement_is_redrawn_with_it_emphasized(tmp_path: Path) -> None:
    def verdict(requirement, stage, seen):
        # Every concept of the first round lacks the armrest.
        return "fail" if requirement.id == "req_part_armrest" and stage == "D1" and seen < 6 else "pass"

    proposal = proposal_payload({"op": "concept.emphasize"}, target_check="req_part_armrest",
                                root_cause="missing_features")
    store, run, client, _ = run_chair(tmp_path, RequirementQwen(verdict), proposal)

    assert run.state == "completed", run.stage(run.current_stage).message
    rejected = run.stage("D1").human_decisions[0]
    assert rejected.actor == "ai_judge" and rejected.decision == "edit"
    assert rejected.overrides["concept_show"][0] == "A large, clearly visible armrest."
    plans = sorted((store.run_root(run.run_id) / "D1_concept").glob("iteration-*/qwen_plan.json"))
    redrawn = json.loads(plans[-1].read_text(encoding="utf-8"))["plan"]
    assert redrawn["positive_prompt"].startswith("A large, clearly visible armrest. ")
    asked = next(row for row in episodes(store, run.run_id) if row.get("kind") == "proposal")
    assert asked["card"]["failed_checks"][0]["id"] == "req_part_armrest"
    assert "has an armrest" in asked["card"]["your_requirements"]
    # A correction applied at a gate is recorded and checked by the next attempt.
    assert [(item.target, item.operation, item.outcome) for item in run.repairs] == [
        ("req_part_armrest", "concept.emphasize", "fixed")]
    assert run.stage("D1").optimizer_proposals[-1]["applied"] is True


def test_a_part_lost_in_3d_rejects_the_mesh_and_is_repaired(tmp_path: Path) -> None:
    def verdict(requirement, stage, seen):
        return "fail" if requirement.id == "req_part_armrest" and stage == "D2" and seen == 0 else "pass"

    proposal = proposal_payload({"op": "geometry.reseed"}, target_check="req_part_armrest", root_cause="missing_parts")
    store, run, _, _ = run_chair(tmp_path, RequirementQwen(verdict), proposal)

    assert run.state == "completed", run.stage(run.current_stage).message
    attempts = [row for row in episodes(store, run.run_id) if row.get("kind") == "attempt" and row["stage_id"] == "D2"]
    assert [row["passed"] for row in attempts] == [False, True]
    assert attempts[0]["checks"]["req_part_armrest"] == "fail"
    assert attempts[1]["operation"] == "geometry.reseed" and attempts[1]["verification"] == "fixed"


def test_a_color_the_paint_missed_is_repainted(tmp_path: Path) -> None:
    def verdict(requirement, stage, seen):
        return "fail" if requirement.kind == "color" and stage == "D8" and seen == 0 else "pass"

    proposal = proposal_payload({"op": "surface.repaint", "denoise": 0.85},
                                target_check="req_color_chair_dark_red", root_cause="wrong_color")
    store, run, _, scripts = run_chair(tmp_path, RequirementQwen(verdict), proposal)

    assert run.state == "completed", run.stage(run.current_stage).message
    bakes = [command for command in scripts.commands if any(str(part).endswith("bake_surface.py") for part in command)]
    assert len(bakes) == 2 and "--force" in bakes[1]
    assert bakes[1][bakes[1].index("--denoise") + 1] == "0.85" and "--seed" in bakes[1]
    spec = json.loads(Path(bakes[1][bakes[1].index("--asset-spec") + 1]).read_text(encoding="utf-8"))
    assert spec["description"].startswith("A clearly dark red chair. ")


def test_concept_retry_emphasizes_only_failed_requested_parts():
    from text2model_forge.requirements import Requirement, RequirementResult
    from text2model_forge.studio_requirements import concept_retry_emphasis

    requirements = [
        Requirement(id="req_part_sword", kind="part", subject="sword", text="has a sword"),
        Requirement(id="req_part_staff", kind="part", subject="staff", text="has a staff"),
    ]
    results = [RequirementResult(requirement_id="req_part_sword", stage_id="D1", result="fail", method="judge"),
               RequirementResult(requirement_id="req_part_staff", stage_id="D1", result="pass", method="judge")]
    prefix = concept_retry_emphasis(requirements, results, figure=True)
    assert "sword" in prefix.lower()
    assert "staff" not in prefix.lower()
    assert concept_retry_emphasis(requirements, [], figure=True) == ""


def test_next_concept_candidate_focuses_on_failed_requirement(tmp_path: Path) -> None:
    qwen = RequirementQwen(lambda requirement, stage, seen:
                           "fail" if requirement.id == "req_part_armrest" and stage == "D1" and seen == 0 else "pass")
    _, run, _, _ = run_chair(tmp_path, qwen)
    candidates = [item for item in run.stage("D1").evidence
                  if item.evidence_id in {"d1-i01-candidate-1", "d1-i01-candidate-2"}]
    assert len(candidates) == 2
    assert candidates[0].metrics["retry_focus"] == ""
    assert "armrest" in candidates[1].metrics["retry_focus"].lower()


def test_a_requirement_missing_from_the_final_asset_is_routed_back(tmp_path: Path) -> None:
    """The exit test of plan milestone M1: caught at D10 and sent to the stage that can fix it."""

    def verdict(requirement, stage, seen):
        return "fail" if requirement.id == "req_part_armrest" and stage == "D10" and seen == 0 else "pass"

    proposal = proposal_payload({"op": "route.concept"}, target_check="req_part_armrest", root_cause="missing_from_concept")
    store, run, client, _ = run_chair(tmp_path, RequirementQwen(verdict), proposal)

    assert run.state == "completed", run.stage(run.current_stage).message
    rollback = next(item for item in run.stage("D10").human_decisions if item.decision == "rollback")
    assert rollback.actor == "ai_judge" and rollback.target_stage_id == "D1"
    assert rollback.overrides["route_check"] == "req_part_armrest"
    assert rollback.overrides["concept_show"][0] == "A large, clearly visible armrest."
    assert results(run, "D10")["req_part_armrest"] == "pass"
    assert [(item.target, item.stage_id, item.owner, item.outcome) for item in run.repairs] == [
        ("req_part_armrest", "D10", "D1", "fixed")]
    asked = next(row for row in episodes(store, run.run_id) if row.get("kind") == "proposal")
    # The optimizer is told what every earlier stage saw, and is offered only places that can change it.
    assert asked["card"]["upstream"]["requirement_verdicts_at_earlier_stages"]["req_part_armrest"] == {
        "D1": "pass", "D2": "pass", "D3": "pass"}
    assert [item["operation"] for item in asked["card"]["options"]] == [
        "route.surface", "route.geometry", "route.concept"]


def test_a_reference_picture_is_judged_too(tmp_path: Path) -> None:
    qwen = RequirementQwen(lambda requirement, stage, seen: "fail" if requirement.id == "req_part_armrest" else "pass")
    with ThreadPoolExecutor(max_workers=1) as executor:
        store = StudioStore(tmp_path)
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: qwen, comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(), executor=executor,
        )
        store.create("reference", BRIEF, {"source_image": "source/reference.png"})
        picture = gradient_background((200, 280))
        ImageDraw.Draw(picture).rectangle([50, 40, 150, 250], fill=(110, 70, 35))
        save(picture, store.run_root("reference") / "source" / "reference.png")
        coordinator.submit("reference")
        run = wait_for_gate(store, "reference", "D1")

    assert results(run, "D1")["req_part_armrest"] == "fail"
    review = run.stage("D1").qwen_reviews[-1]
    assert not review.hard_requirements_satisfied
    assert review.issues[0].startswith("Requirement not met: has an armrest")


def test_without_a_judge_nothing_changes(tmp_path: Path) -> None:
    store, run, _, _ = run_chair(tmp_path, ChairQwen(), run_id="plain")  # type: ignore[arg-type]
    assert run.state == "completed" and run.requirements == []
    assert not any(item.requirement_results for item in run.stages)
