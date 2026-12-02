"""The repair record counts only applied changes, against the attempt each one was built on."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import curate_playbook


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _attempt_files(run: Path, iteration: int, **results: str) -> None:
    _write(run / "D2_geometry" / f"iteration-{iteration:02d}" / "measurements.json", {"results": [
        {"check": {"id": name, "description": name, "severity": "critical", "kind": "measured"}, "result": result,
         "detail": f"{name} {result}"}
        for name, result in results.items()
    ]})


def _run(root: Path, name: str, episodes: list[dict], attempts: dict[int, dict[str, str]]) -> Path:
    run = root / "campaign-x" / "workspace" / "studio" / "runs" / name
    _write(run / "run.json", {"run_id": name, "created_at": name})
    for iteration, results in attempts.items():
        _attempt_files(run, iteration, **results)
    (run / "optimizer").mkdir(parents=True, exist_ok=True)
    (run / "optimizer" / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes), encoding="utf-8")
    return run


QUALITY = {"operation_id": "geometry.set_quality", "overrides": {"octree_resolution": 384}}


def test_a_correction_is_compared_with_the_attempt_it_was_built_on(tmp_path: Path) -> None:
    """Attempt 2 regressed, so attempt 3's correction builds on attempt 1 (the incumbent). Comparing with attempt 2
    would credit it with fixing supports, which attempt 1 never failed."""
    run = _run(tmp_path, "stool-on-1", [
        {"kind": "attempt", "stage_id": "D2", "iteration": 2, "incumbent_evidence_id": "d2-i01-diagnostic"},
        {"kind": "proposal", "stage_id": "D2", "iteration": 2, "proposal": QUALITY},
        {"kind": "attempt", "stage_id": "D2", "iteration": 3, "applied_overrides": {"octree_resolution": 384},
         "operation": "geometry.set_quality"},
    ], {1: {"sheets": "fail", "supports": "pass"}, 2: {"sheets": "fail", "supports": "fail"},
        3: {"sheets": "pass", "supports": "pass"}})

    corrected = [item for item in curate_playbook.run_outcomes(run) if item["operation"] != "retry"]
    assert [(item["check"], item["outcome"], item["parent"], item["iteration"]) for item in corrected] == [
        ("sheets", "fixed", 1, 3)]


def test_a_proposal_that_was_not_applied_counts_as_a_plain_retry(tmp_path: Path) -> None:
    run = _run(tmp_path, "stool-on-2", [
        {"kind": "proposal", "stage_id": "D2", "iteration": 1, "proposal": QUALITY},  # advised, never applied
        {"kind": "attempt", "stage_id": "D2", "iteration": 2, "applied_overrides": {}},
    ], {1: {"sheets": "fail"}, 2: {"sheets": "pass"}})

    assert [(item["operation"], item["outcome"]) for item in curate_playbook.run_outcomes(run)] == [("retry", "fixed")]


def test_an_unmeasured_target_contributes_no_evidence_for_or_against_a_change(tmp_path: Path) -> None:
    _run(tmp_path, "crate-on-1", [
        {"kind": "attempt", "stage_id": "D2", "iteration": 2, "operation": "geometry.set_quality",
         "parent_iteration": 1},
    ], {1: {"sheets": "fail"}, 2: {"sheets": "unknown"}})
    item = curate_playbook.curate([tmp_path])["entries"][0]
    assert (item["fixed"], item["not_fixed"], item["inconclusive"]) == (0, 0, 1)


def test_an_evaluation_can_leave_its_asset_family_out(tmp_path: Path) -> None:
    for name in ("crate-on-1", "stool-on-1"):
        _run(tmp_path, name, [], {1: {"sheets": "fail"}, 2: {"sheets": "pass"}})

    everything = curate_playbook.curate([tmp_path])
    without = curate_playbook.curate([tmp_path], exclude_families=("crate",))
    assert everything["entries"][0]["fixed"] == 2 and everything["runs_read"] == 2
    assert without["entries"][0]["fixed"] == 1 and without["entries"][0]["runs"] == ["campaign-x/stool-on-1"]
