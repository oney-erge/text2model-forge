from pathlib import Path

from PIL import Image

from text2model_forge.concept_quality import assess_concept_image


FIXTURES = Path(__file__).parent / "fixtures" / "concepts"


def test_known_geometry_ready_fixture_passes_deterministic_quality_gate() -> None:
    result = assess_concept_image(
        FIXTURES / "short_biped_fixture_chroma_v1.png",
        FIXTURES / "short_biped_fixture_rgba_v1.png",
        minimum_score=0.4,
    )
    assert result.hard_requirements_satisfied is True
    assert result.metrics["meaningful_alpha"] is True
    assert result.metrics["border_touch_fraction"] <= 0.08


def test_missing_alpha_fails_before_semantic_review() -> None:
    result = assess_concept_image(
        FIXTURES / "short_biped_fixture_chroma_v1.png",
        None,
        minimum_score=0.1,
    )
    assert result.hard_requirements_satisfied is False
    assert any("background mask" in reason for reason in result.reasons)


def test_cropped_foreground_fails_layout_contract(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    alpha = tmp_path / "alpha.png"
    Image.new("RGB", (512, 512), "#8f3344").save(source)
    Image.new("RGBA", (512, 512), (143, 51, 68, 255)).save(alpha)
    result = assess_concept_image(source, alpha, minimum_score=0.1)
    assert result.hard_requirements_satisfied is False
    assert result.metrics["border_touch_fraction"] == 1.0


def _alpha_with(tmp_path: Path, box: tuple[int, int, int, int]) -> tuple[Path, Path]:
    source, alpha = tmp_path / "source.png", tmp_path / "alpha.png"
    picture = Image.new("RGB", (768, 1024), "#2ebd4f")
    cutout = Image.new("RGBA", (768, 1024), (0, 0, 0, 0))
    for x in range(box[0], box[2], 6):  # texture, so contrast and edges are measurable
        picture.paste((200, 205, 215), (x, box[1], x + 3, box[3]))
        picture.paste((40, 30, 25), (x + 3, box[1], x + 6, box[3]))
    cutout.paste((120, 120, 120, 255), box)
    picture.save(source)
    cutout.save(alpha)
    return source, alpha


def test_a_long_thin_subject_that_fills_the_frame_is_accepted(tmp_path: Path) -> None:
    blade = _alpha_with(tmp_path, (372, 80, 396, 944))  # about 3% of the frame, 84% of its height
    result = assess_concept_image(*blade, minimum_score=0.4)
    assert result.metrics["foreground_fraction"] < 0.05
    assert result.hard_requirements_satisfied is True, result.reasons


def test_a_tiny_subject_is_still_rejected(tmp_path: Path) -> None:
    blob = _alpha_with(tmp_path, (324, 446, 444, 640))  # the same 3%, but small in both directions
    result = assess_concept_image(*blob, minimum_score=0.1)
    assert result.hard_requirements_satisfied is False
    assert any("long thin" in reason for reason in result.reasons)
