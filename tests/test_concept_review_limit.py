"""Regression: the default sent three concepts to a reviewer that accepts one or two, so a first live review failed."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from test_studio import FakeQwen, _drive_to_first_d1_review
from text2model_forge.settings import resolve_settings, studio_overrides
from text2model_forge.studio_models import StudioRun
from text2model_forge.studio_store import StudioStore


class StrictReviewerQwen(FakeQwen):
    """Enforces what the real reviewer enforces (StudioQwen.review_concepts), instead of accepting any number."""

    def review_concepts(self, spec, stage, images, *, comparison_board=None):
        if not 1 <= len(images) <= 2:
            raise ValueError("the qualified Qwen profile accepts one or two concept images")
        return super().review_concepts(spec, stage, images, comparison_board=comparison_board)


@pytest.mark.parametrize("profile", ["simple", "advanced", "8gb"])
def test_no_profile_can_ask_the_reviewer_for_more_than_it_accepts(profile: str) -> None:
    assert studio_overrides(resolve_settings(profile=profile))["concept_review_limit"] <= 2


def test_the_run_model_refuses_a_limit_the_reviewer_cannot_honour() -> None:
    with pytest.raises(ValidationError):
        StudioRun(run_id="x", description="d" * 30, stages=[], concept_review_limit=3)


def test_three_generated_candidates_are_reviewed_without_the_reviewer_refusing(tmp_path: Path) -> None:
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        _drive_to_first_d1_review(store, "three-candidates", StrictReviewerQwen(), executor, overrides={"concept_candidates": 3})
    run = store.load("three-candidates")
    review = run.stage("D1").qwen_reviews[-1]
    assert not review.issues or not any("critic error" in item for item in review.issues), review.issues
    assert review.confidence > 0 and review.recommended_evidence_id
    candidates = [item for item in run.stage("D1").evidence if item.metrics.get("selectable") is True and item.evidence_id.startswith("d1-i01-candidate-")]
    assert len(candidates) == 3  # all three are still generated, and still selectable by a person
    assert len(review.candidate_ranking) == 2  # but only two were put to the model
