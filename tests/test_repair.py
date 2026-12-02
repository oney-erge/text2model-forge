"""The repair loop's context: labelled failures, a fitting short list, history with effects (docs/plan.md §2)."""
from __future__ import annotations

import json
from pathlib import Path

from text2model_forge import repair
from text2model_forge.stage_optimizer import CATALOGS


def _op_ids(stage_id: str) -> set[str]:
    return {operation.model_fields["op"].annotation.__args__[0] for operation in CATALOGS[stage_id].operations}


def test_every_playbook_change_is_an_operation_its_stage_offers() -> None:
    """A lever nothing can apply would be shown to the model and silently dropped."""
    playbook = repair.load_playbook()
    for entry in playbook["lever"]:
        assert entry["stage"] in playbook["stage"], entry
        unknown = set(entry["operations"]) - _op_ids(entry["stage"])
        assert not unknown, (entry["stage"], entry["check"], unknown)


def test_a_hidden_leg_points_back_to_the_concept_first() -> None:
    options = repair.shortlist("D2", ["supports"], sorted(_op_ids("D2")))
    assert [item["operation"] for item in options] == ["route.concept", "geometry.reseed"]
    assert "hidden" in options[0]["cause"]


def test_a_change_tried_without_effect_moves_to_the_end() -> None:
    rows = [{"iteration": 2, "operation": "geometry.set_quality", "verification": "not_fixed"}]
    options = repair.shortlist("D2", ["sheets"], sorted(_op_ids("D2")), rows)
    assert [item["operation"] for item in options] == ["geometry.reseed", "geometry.set_quality"]
    assert "without fixing it" in options[-1]["note"]


def test_changes_another_stage_owns_are_named_not_offered() -> None:
    available = sorted(_op_ids("D3") - {"route.concept"})
    assert repair.shortlist("D3", ["supports"], available) == []
    assert repair.owned_elsewhere("D3", ["supports"], available) == ["route.concept"]


def test_the_card_labels_failures_and_hides_numbers_cleanup_repairs(tmp_path: Path) -> None:
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps({"results": [
        {"check": {"id": "supports", "description": "stands on exactly 3 legs or supports", "severity": "critical",
                   "kind": "measured"}, "result": "fail", "detail": "measured 4 supports at ground level"},
        {"check": {"id": "seat_present", "description": "has a solid seat", "severity": "critical", "kind": "measured"},
         "result": "pass", "detail": "flat top covers 98% of the top outline"},
    ]}), encoding="utf-8")
    records = repair.read_check_results(path)
    card = repair.failure_card(
        "D2", records, metrics={"connected_components": 1542, "watertight": False, "seed": 1},
        history=["attempt 1 (first attempt): failed supports"], upstream={"concept_met_the_brief_checks": True},
        options=repair.shortlist("D2", ["supports"], sorted(_op_ids("D2"))),
    )
    assert card["failed_checks"] == [{"id": "supports", "requirement": "stands on exactly 3 legs or supports",
                                      "severity": "critical", "observed": "measured 4 supports at ground level"}]
    assert card["passed_critical_checks"] == ["seat_present: flat top covers 98% of the top outline"]
    assert set(card["normal_here_not_defects"]) == {"connected_components", "watertight"}
    assert "cleanup" in card["where_you_are"]["repaired_later"]


def test_the_history_says_what_changed_and_what_it_did() -> None:
    rows = [
        {"iteration": 1, "applied_overrides": {}, "checks": {"sheets": "fail", "supports": "pass"}},
        {"iteration": 2, "applied_overrides": {"octree_resolution": 384, "steps": 30},
         "checks": {"sheets": "pass", "supports": "pass"}},
        {"iteration": 3, "applied_overrides": {"octree_resolution": 384, "steps": 30, "seed": 99},
         "checks": {"sheets": "pass", "supports": "fail"}},
    ]
    lines = repair.history_digest(rows)
    assert lines[0] == "attempt 1 (first attempt): failed sheets"
    assert lines[1] == "attempt 2 (octree_resolution default->384, steps default->30): every check passed; fixed sheets"
    assert lines[2] == "attempt 3 (new seed): failed supports; broke supports"


def test_verification_is_about_the_targeted_check() -> None:
    before = {"sheets": "fail", "supports": "pass"}
    assert repair.verification("sheets", before, {"sheets": "pass", "supports": "pass"}) == "fixed"
    assert repair.verification("sheets", before, {"sheets": "fail", "supports": "pass"}) == "not_fixed"
    assert repair.verification("sheets", before, {"sheets": "pass", "supports": "fail"}) == "regressed"
    assert repair.verification(None, before, before) == "untargeted"
    assert repair.verification("sheets", before, {"sheets": "pass"}) == "inconclusive"
    assert repair.verification("sheets", before, {"sheets": "unknown", "supports": "pass"}) == "inconclusive"
    assert repair.verification("sheets", {"sheets": "pass"}, {"sheets": "pass"}) == "inconclusive"
    assert repair.verification("sheets", {}, {"sheets": "pass"}) == "inconclusive"


def test_software_failures_are_told_apart_from_asset_failures() -> None:
    assert repair.is_software_error("FileExistsError: [WinError 183] Cannot create a file when that file already exists")
    assert repair.is_software_error("RuntimeError: worker failed: Traceback ... json.decoder.JSONDecodeError: Expecting value")
    assert not repair.is_software_error("RuntimeError: hard gate failed: 6492 non-manifold edges after cleanup")


def test_a_software_failure_never_reaches_the_optimizer(tmp_path: Path) -> None:
    """Live, a FileExistsError at cleanup was answered with a manifold-policy change. The recovery returns before it
    looks at the run at all (self and run are deliberately absent here)."""
    from text2model_forge.studio_autonomy import AutonomyMixin

    error = FileExistsError("[WinError 183] Cannot create a file when that file already exists: 'cleaned.glb'")
    assert AutonomyMixin._recover_stage_failure(
        None, None, "D3", error, attempt_overrides={}, attempt_root=tmp_path, max_iterations=3) is False



def test_a_correction_never_builds_on_an_attempt_a_rollback_discarded(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from text2model_forge.stage_optimizer import EpisodeLog
    from text2model_forge.studio_autonomy import AutonomyMixin

    log = EpisodeLog(tmp_path / "episodes.jsonl")
    log.append({"kind": "attempt", "stage_id": "D2", "iteration": 1, "applied_overrides": {"octree_resolution": 384},
                "outcome": "baseline", "candidate_evidence_id": "d2-i01-diagnostic",
                "incumbent_evidence_id": "d2-i01-diagnostic"})
    mixin = AutonomyMixin.__new__(AutonomyMixin)
    optimizer = SimpleNamespace(log=log)
    before = SimpleNamespace(iteration=1, evidence=[SimpleNamespace(evidence_id="d2-i01-diagnostic")])
    after_rollback = SimpleNamespace(iteration=2, evidence=[])  # the rollback discarded attempt 1's evidence
    assert mixin._correction_base(optimizer, "D2", before) == {"octree_resolution": 384}
    assert mixin._correction_base(optimizer, "D2", after_rollback) == {}


def test_unresolved_observations_stay_visible_in_the_next_attempt():
    rows = [{"iteration": 1, "checks": {"supports": "pass", "strands": "unknown"}}]
    digest = repair.history_digest(rows)[0]
    assert "unknown: strands" in digest
    assert "every check passed" not in digest


def test_a_shared_lever_can_address_each_of_its_documented_targets():
    options = repair.shortlist("D2", ["sheets", "supports"], sorted(_op_ids("D2")))
    assert {item["for_check"] for item in options if item["operation"] == "geometry.reseed"} == {"sheets", "supports"}


def test_history_reports_the_target_measurement_even_when_both_attempts_failed():
    rows = [
        {"iteration": 1, "checks": {"sheets": "fail"}, "observations": {"sheets": "1 sheet-like region"}},
        {"iteration": 2, "operation": "geometry.set_quality", "target_check": "sheets",
         "applied_overrides": {"octree_resolution": 384}, "checks": {"sheets": "fail"},
         "observations": {"sheets": "4 sheet-like regions"}},
    ]
    last = repair.history_digest(rows)[-1]
    assert "geometry.set_quality" in last
    assert "1 sheet-like region -> 4 sheet-like regions" in last

    # The third correction was built from the first candidate, after the second was discarded.
    rows.append({"iteration": 3, "parent_iteration": 1, "operation": "geometry.set_quality", "target_check": "sheets",
                 "checks": {"sheets": "pass"}, "observations": {"sheets": "0 regions"}})
    last = repair.history_digest(rows)[-1]
    assert "parent attempt 1" in last and "1 sheet-like region -> 0 regions" in last
