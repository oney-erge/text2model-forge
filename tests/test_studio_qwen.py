"""Focused contract tests for Studio's structured Qwen review boundary."""
from __future__ import annotations

import pytest

from text2model_forge.studio_qwen import GateAssessment, _validated_concept_selection


IDS = ["d1-i01-candidate-1", "d1-i01-candidate-2"]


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
