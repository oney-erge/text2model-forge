"""Focused contract tests for Studio's structured Qwen review boundary."""
from __future__ import annotations

import pytest

from text2model_forge.studio_qwen import GateAssessment, _validated_concept_selection


IDS = ["d1-i01-candidate-1", "d1-i01-candidate-2"]


def test_negated_shield_is_not_required_by_handedness_check():
    from test_studio import footman_spec
    from text2model_forge.studio_qwen import StudioQwen

    spec = footman_spec().model_copy(update={"equipment": []})
    StudioQwen._validate_explicit_handedness("A warrior without a shield.", spec)
    with pytest.raises(ValueError, match="left-shield contract"):
        StudioQwen._validate_explicit_handedness("A warrior carrying a shield.", spec)


def _assessment(**updates) -> GateAssessment:
    values = {
        "summary": "Both candidates visibly miss a locked feature.",
        "candidate_ranking": IDS,
        "recommended_evidence_id": "none",
        "confidence": 0.9,
        "hard_requirements_satisfied": False,
    }
    values.update(updates)
    return GateAssessment.model_validate(values)


def test_a_complete_reject_all_review_is_not_mislabeled_as_reviewer_unavailability():
    assert _validated_concept_selection(_assessment(), IDS) is None


def test_a_passing_review_must_recommend_one_supplied_candidate():
    with pytest.raises(ValueError, match="recommendation was not one"):
        _validated_concept_selection(
            _assessment(hard_requirements_satisfied=True),
            IDS,
        )


def test_the_ranking_must_still_contain_each_candidate_exactly_once():
    with pytest.raises(ValueError, match="ranking did not contain each"):
        _validated_concept_selection(
            _assessment(candidate_ranking=[IDS[0], IDS[0]]),
            IDS,
        )


def test_a_correction_on_an_unoffered_base_uses_an_offered_one() -> None:
    """A live run died here: the referee named a candidate it had read about in the history but was not offered."""
    from text2model_forge.studio_models import StudioStageState
    from text2model_forge.studio_qwen import ConceptCorrectionPlan, StudioQwen

    from test_studio import chair_spec

    def plan(base: str) -> ConceptCorrectionPlan:
        return ConceptCorrectionPlan(
            operation_id="regenerate_complete_asset", base_evidence_id=base, edit_box_normalized=[0.0, 0.0, 1.0, 1.0],
            positive_prompt="one wooden chair with four legs, a flat seat and a back, whole object in view, " * 2,
            negative_prompt="extra legs, cropped object, text", seeds=[1, 2], denoise=0.8, diagnosis="wrong legs",
        )

    answers = iter([plan("d1-i02-candidate-1"), plan("d1-i03-candidate-4")])

    class Client:
        def request(self, **kwargs):
            return next(answers)

    qwen = StudioQwen(base_url="http://127.0.0.1:9", model="m")
    qwen.client = Client()
    stage = StudioStageState(stage_id="D1", label="Concept", gate_required=True, iteration=4)
    result = qwen.concept_correction_plan(chair_spec(), stage, ["d1-i01-candidate-1", "d1-i02-candidate-1"])
    assert result.base_evidence_id == "d1-i02-candidate-1"


def test_presentation_wishes_are_not_locked_asset_features() -> None:
    from text2model_forge.chunked_spec import asset_features

    locked = ["round worn seat", "Neutral studio presentation", "Neutral studio look", "plain backdrop",
              "studio microphone", "simple joinery"]
    assert asset_features(locked) == ["round worn seat", "studio microphone", "simple joinery"]


def test_the_concept_reviewer_is_told_the_backdrop_is_ours(tmp_path) -> None:
    from PIL import Image

    from text2model_forge.studio_models import StudioStageState
    from text2model_forge.studio_qwen import StudioQwen

    from test_studio import chair_spec

    sent = []

    class Client:
        def request(self, **kwargs):
            sent.append(kwargs["messages"][0]["content"][0]["text"])
            return GateAssessment.model_validate({
                "summary": "Fine.", "candidate_ranking": ["d1-i01-candidate-1"],
                "recommended_evidence_id": "d1-i01-candidate-1", "confidence": 0.9, "hard_requirements_satisfied": True,
            })

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    qwen = StudioQwen(base_url="http://127.0.0.1:9", model="m")
    qwen.client = Client()
    stage = StudioStageState(stage_id="D1", label="Concept", gate_required=True, iteration=1)
    qwen.review_concepts(chair_spec(), stage, [("d1-i01-candidate-1", tmp_path / "a.png", {})])
    assert len(sent) == 2 and all("cut-out backdrop" in text for text in sent)


def _prompts_for(spec, tmp_path) -> list[str]:
    """Every D1 prompt the model sees for ``spec``: plan, correction and review, each with its referee."""
    from PIL import Image

    from text2model_forge.studio_models import StudioStageState
    from text2model_forge.studio_qwen import ConceptCorrectionPlan, ConceptPlan, StudioQwen

    sent: list[str] = []
    long_text = "one whole asset in view on a flat green backdrop, every part visible and attached. " * 3

    class Client:
        def request(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            sent.append(content if isinstance(content, str) else content[0]["text"])
            model = kwargs["response_model"]
            if model is ConceptCorrectionPlan:
                return ConceptCorrectionPlan(
                    operation_id="regenerate_complete_asset", base_evidence_id="d1-i01-candidate-1",
                    edit_box_normalized=[0.0, 0.0, 1.0, 1.0], positive_prompt=long_text, negative_prompt=long_text,
                    seeds=[1, 2], denoise=0.8, diagnosis="x")
            if model is ConceptPlan:
                return ConceptPlan(positive_prompt=long_text, negative_prompt=long_text, seeds=[1, 2], rationale="x")
            return GateAssessment.model_validate({
                "summary": "Fine.", "candidate_ranking": ["d1-i01-candidate-1"],
                "recommended_evidence_id": "d1-i01-candidate-1", "confidence": 0.9, "hard_requirements_satisfied": True})

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    qwen = StudioQwen(base_url="http://127.0.0.1:9", model="m")
    qwen.client = Client()
    stage = StudioStageState(stage_id="D1", label="Concept", gate_required=True, iteration=2)
    qwen.concept_plan(spec, stage)
    qwen.concept_correction_plan(spec, stage, ["d1-i01-candidate-1"])
    qwen.review_concepts(spec, stage, [("d1-i01-candidate-1", tmp_path / "a.png", {})])
    # The spec and history are quoted inside the prompts; only the instructions are under test.
    return [text.replace(spec.model_dump_json(), "") for text in sent]


def test_an_object_is_never_prompted_with_character_rules(tmp_path) -> None:
    from test_studio import chair_spec

    prompts = _prompts_for(chair_spec(), tmp_path)
    assert len(prompts) == 6
    for text in prompts:
        lowered = text.lower()
        assert not any(word in lowered for word in ("anatomical", "sword", "shield", "openpose", "handedness")), text
        assert "person" in lowered, text


def test_a_character_still_gets_the_handedness_rules(tmp_path) -> None:
    from test_studio import chair_spec

    from text2model_forge.studio_models import StudioEquipment

    sword = StudioEquipment(equipment_id="sword", category="weapon", side="right", socket="hand_right.grip",
                            grip="palm_and_fingers", description="short sword")
    knight = chair_spec().model_copy(update={"asset_kind": "character", "behavior": "deformable_animated",
                                             "anatomy_family": "humanoid", "animations": ["idle"], "equipment": [sword]})
    prompts = _prompts_for(knight, tmp_path)
    assert all("anatomical" in text or "sword" in text for text in prompts)


def test_a_character_with_nothing_to_hold_is_told_to_hold_nothing(tmp_path) -> None:
    from test_studio import chair_spec

    villager = chair_spec().model_copy(update={"asset_kind": "creature", "behavior": "deformable_animated",
                                               "anatomy_family": "short_biped", "animations": ["idle"], "equipment": []})
    for text in _prompts_for(villager, tmp_path):
        lowered = text.lower()
        assert not any(word in lowered for word in ("anatomical", "sword", "openpose", "handedness")), text
        assert "carries nothing" in lowered or "unlisted item" in lowered, text
