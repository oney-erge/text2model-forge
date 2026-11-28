"""D1 checks every concept against what the brief asks for, before any 3D work is spent on it.

Clean-machine runs shipped four-legged stools for a three-legged brief because nothing looked at the concept's legs."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from test_autonomy_pipeline import wait_for_completion, wait_for_gate
from test_studio import (
    CHAIR_DESCRIPTION,
    ChairQwen,
    FakeComfy,
    FakeScriptRunner,
    FakeWorkerExecutor,
    _machine_config_with_blender,
)
from text2model_forge.asset_judge import CheckResult, build_concept_checks, lower_part, requirement_prompt
from text2model_forge.studio_pipeline import StudioCoordinator
from text2model_forge.studio_store import StudioStore


@pytest.fixture(autouse=True)
def blender_machine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.load_local_config",
        lambda *a, **k: _machine_config_with_blender(tmp_path),
    )


class CountingQwen(ChairQwen):
    """Fails the leg count until the ``passes_on``-th picture."""

    def __init__(self, passes_on: int = 99) -> None:
        self.passes_on = passes_on
        self.pictures: list[list[str]] = []

    def visual_checks(self, checks, views):
        self.pictures.append(sorted(views))
        passed = len(self.pictures) >= self.passes_on
        return [
            CheckResult(check=check, result="pass" if passed or check.id != "count_leg" else "fail",
                        detail="counted 4" if passed else "counted 3", confidence=0.9)
            for check in checks
        ]


def _run(tmp_path: Path, qwen: CountingQwen, level: int):
    comfy = FakeComfy()
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: qwen, comfy_factory=lambda run: comfy,
            worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(), executor=executor,
        )
        store.create("brief", CHAIR_DESCRIPTION, {"autonomy": {"level": level}})
        coordinator.submit("brief")
        run = wait_for_completion(store, "brief") if level == 3 else wait_for_gate(store, "brief", "D1")
    candidates = [item for item in run.stage("D1").evidence if re.fullmatch(r"d1-i01-candidate-\d+", item.evidence_id)]
    return run, candidates, comfy


def test_the_judge_keeps_generating_until_a_concept_meets_the_brief(tmp_path: Path) -> None:
    qwen = CountingQwen(passes_on=3)
    run, candidates, comfy = _run(tmp_path, qwen, level=3)

    assert [item.evidence_id for item in candidates] == [f"d1-i01-candidate-{n}" for n in (1, 2, 3)]
    assert [item.metrics["requirements_ok"] for item in candidates] == [False, False, True]
    assert run.stage("D1").human_decisions[-1].selected_evidence_id == "d1-i01-candidate-3"
    # The count is asked about the lower part of the picture, and the prompt asks for it in words that work.
    assert qwen.pictures[0] == ["concept", "concept_lower"]
    assert any("Exactly four legs" in str(value) for node in comfy.workflows[0].values() for value in node["inputs"].values())


def test_a_person_still_gets_every_planned_candidate_when_the_first_passes(tmp_path: Path) -> None:
    run, candidates, _ = _run(tmp_path, CountingQwen(passes_on=1), level=2)
    assert len(candidates) == 2
    assert run.stage("D1").qwen_reviews[-1].hard_requirements_satisfied is True


def test_when_no_concept_meets_the_brief_the_critic_is_overruled_and_says_why(tmp_path: Path) -> None:
    run, candidates, _ = _run(tmp_path, CountingQwen(), level=2)
    assert len(candidates) == 6  # [stages.D1].requirement_max_candidates
    review = run.stage("D1").qwen_reviews[-1]
    assert review.hard_requirements_satisfied is False
    assert review.issues[0].startswith("Requirement not met: has exactly 4 legs")


def test_the_brief_becomes_checks_and_prompt_words() -> None:
    brief = "A three-legged wooden stool with a round seat."
    checks = build_concept_checks(brief)
    assert [check.id for check in checks] == ["count_leg", "single_object", "seat_shape"]
    assert checks[0].views == ["concept_lower"] and checks[0].expected == 3
    # A leg farther back ends higher in the picture; asking which ends "stand on the floor" dropped it.
    assert "stand on the floor" not in checks[0].question and "farther" in checks[0].question
    assert requirement_prompt(checks).startswith("A tripod with exactly three legs")
    # A leg toward the camera hid a fourth one behind it, so the single leg goes at the back.
    assert "one single leg at the back" in requirement_prompt(checks)
    assert "one leg toward the camera" not in requirement_prompt(checks)
    assert requirement_prompt(build_concept_checks("a plain barrel")) == ""
    one = requirement_prompt(build_concept_checks("A short sword with a single straight blade."))
    assert one == "A single blade, exactly one."


def test_the_lower_part_follows_the_subject_not_the_frame(tmp_path: Path) -> None:
    image = Image.new("RGB", (100, 200), (0, 200, 0))
    cutout = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
    cutout.paste((90, 60, 30, 255), (30, 40, 70, 140))  # subject spans rows 40-139
    image.save(tmp_path / "image.png")
    cutout.save(tmp_path / "cutout.png")
    with Image.open(lower_part(tmp_path / "image.png", tmp_path / "cutout.png", tmp_path / "lower.png")) as cropped:
        # From 45% of the subject's height (row 85) to just below its feet, with the same small margin each side.
        assert cropped.size == (56, 63)


class VetoingQwen(CountingQwen):
    """Every concept meets the brief's checks, and the broad critic still says no."""

    def __init__(self, issues: list[str]) -> None:
        super().__init__(passes_on=1)
        self.issues = issues

    def review_concepts(self, spec, stage, images, comparison_board=None):
        review = super().review_concepts(spec, stage, images, comparison_board=comparison_board)
        return review.model_copy(update={"hard_requirements_satisfied": False, "issues": self.issues})


@pytest.mark.parametrize(("issues", "satisfied"), [([], True), (["The seat is cracked through."], False)])
def test_a_veto_without_a_named_defect_does_not_outweigh_the_brief_checks(tmp_path: Path, issues, satisfied) -> None:
    run, _, _ = _run(tmp_path, VetoingQwen(issues), level=2)
    assert run.stage("D1").qwen_reviews[-1].hard_requirements_satisfied is satisfied


class _NamingClient:
    def __init__(self, name: str) -> None:
        self.name = name
        self.questions: list[str] = []

    def request(self, *, model, messages, response_model, **kwargs):
        self.questions.append(messages[0]["content"][0]["text"])
        return response_model.model_validate({"seen": "a small green creature with big ears", "name": self.name,
                                              "confidence": 90})


def test_a_generated_character_must_not_copy_a_named_character(tmp_path: Path) -> None:
    """A goblin came out as a copy of a franchise character and nothing checked. Asked yes/no, the 9B also said no to a
    generic goblin; asked to name the copied character, it wrote none for the goblin and named all six lookalikes."""
    from text2model_forge.asset_judge import ChecklistJudge, build_concept_checks

    assert "original_design" not in {check.id for check in build_concept_checks("A wooden stool with three legs")}
    check = next(item for item in build_concept_checks("A small goblin adventurer", figure=True)
                 if item.id == "original_design")
    image = tmp_path / "concept.png"
    from PIL import Image

    Image.new("RGB", (8, 8), (20, 200, 40)).save(image)
    for name, expected in (("Grogu", "fail"), ("none", "pass"), ("None.", "pass"), ("a goblin", "pass")):
        judge = ChecklistJudge(model="test", client=_NamingClient(name), image_content=lambda path: {"type": "text", "text": "img"})
        result = judge.visual(check, {"concept": image})
        assert result.result == expected, name
    assert "resembles Grogu" in ChecklistJudge(
        model="test", client=_NamingClient("Grogu"), image_content=lambda path: {"type": "text", "text": "img"},
    ).visual(check, {"concept": image}).detail
