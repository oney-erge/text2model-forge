"""A concept whose subject is painted in its backdrop's colour is refused."""
from __future__ import annotations

from PIL import Image, ImageDraw

from text2model_forge.concept_quality import assess_concept_image, backdrop_coloured_share
from text2model_forge.requirements import _PRESENTATION

GREEN = (30, 220, 40)


def _pair(tmp_path, fill):
    raw = Image.new("RGB", (768, 1024), GREEN)
    ImageDraw.Draw(raw).ellipse((184, 312, 584, 712), fill=fill)
    cut = raw.convert("RGBA")
    mask = Image.new("L", raw.size, 0)
    ImageDraw.Draw(mask).ellipse((184, 312, 584, 712), fill=255)
    cut.putalpha(mask)
    raw.save(tmp_path / "raw.png")
    cut.save(tmp_path / "cut.png")
    return tmp_path / "raw.png", tmp_path / "cut.png"


def test_a_green_shield_on_a_green_backdrop_is_refused_and_a_grey_one_is_not(tmp_path) -> None:
    raw, cut = _pair(tmp_path, (10, 90, 20))          # a green shield, darker than its backdrop
    assert backdrop_coloured_share(raw, cut) > 0.9
    refused = assess_concept_image(raw, alpha_source=cut, minimum_score=0.0)
    assert not refused.hard_requirements_satisfied and any("colour" in reason or "green" in reason for reason in refused.reasons)
    raw, cut = _pair(tmp_path, (40, 40, 55))        # a dark steel shield
    assert backdrop_coloured_share(raw, cut) < 0.05
    assert assess_concept_image(raw, alpha_source=cut, minimum_score=0.0).hard_requirements_satisfied


def test_how_a_prop_is_asked_for_is_not_a_style() -> None:
    for words in ("alone", "the object alone", "whole object visible", "plain background"):
        assert _PRESENTATION.search(words), words
    assert not _PRESENTATION.search("a lonely old wizard") and not _PRESENTATION.search("a wholesome farmer")
