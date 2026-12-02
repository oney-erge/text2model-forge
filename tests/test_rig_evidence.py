import pytest

from text2model_forge.rig_evidence import summarize_rig_evidence


def test_existing_heuristic_exposes_uncertainty_and_normalized_surface_distances():
    report = summarize_rig_evidence({
        "method": "bounded_short_biped_proportions_v1",
        "bounds": {"extents": [1, 1, 2]},
        "landmarks": {"wrist_l": [0, 0, 0]},
        "surface_landmarks": {"palm_l": {"proposal_distance": 0.2}},
    }, has_equipment=True)
    assert report.assessment == "needs_review"
    assert report.surface_anchors[0].distance_over_height == pytest.approx(0.1)
    assert not report.finger_landmarks_present
    assert any("equipment" in item for item in report.limitations)
    assert any("finger" in item for item in report.limitations)


def test_invalid_scale_cannot_create_a_plausible_report():
    with pytest.raises(ValueError, match="positive height"):
        summarize_rig_evidence({"bounds": {"extents": [1, 1, 0]}}, has_equipment=False)
