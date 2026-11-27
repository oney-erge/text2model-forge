"""The optimizer on-vs-off experiment: summaries, the sign test, a whole fake run of both arms, and the blind sheet."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test_autonomy_pipeline import GeometryQwen, QUALITY, blender_machine_config, build, optimizer_for  # noqa: F401
from test_stage_optimizer import ScriptedClient, proposal_payload
from test_studio import CHAIR_DESCRIPTION
from text2model_forge.experiment import (
    ARMS,
    build_preference_sheet,
    compare_arms,
    run_experiment,
    score_preferences,
    sign_test,
    summarize_run,
)
from text2model_forge.golden import GoldenCase, GoldenCorpus


def record(case: str, arm: str, passed: bool, *, minutes=5.0, geometry=1, corrections=0, attention=()) -> dict:
    return {
        "run_id": f"{case}-{arm}", "case_id": case, "arm": arm, "state": "completed", "completed": True, "minutes": minutes,
        "attempts": {"D1": 1, "D2": geometry, "D3": 1}, "ai_decisions": 3, "needs_attention": list(attention),
        "optimizer_corrections": corrections, "triangles": 1000, "within_budget": True, "silhouette_iou": 0.7, "passed": passed,
    }


def test_the_sign_test_is_exact_and_two_sided() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert sign_test(8, 0) == 0.0078  or abs(sign_test(8, 0) - 2 * (1 / 256)) < 1e-12
    assert abs(sign_test(7, 1) - 2 * (1 + 8) / 256) < 1e-12
    assert sign_test(3, 0) == 0.25  # three straight wins out of three is not yet evidence


def test_the_comparison_counts_paired_cases_and_refuses_to_overclaim() -> None:
    rows = []
    for case, off, on in (("a", False, True), ("b", False, True), ("c", True, True), ("d", False, False), ("e", True, False)):
        rows += [record(case, "optimizer-off", off, minutes=4), record(case, "optimizer-on", on, minutes=6, corrections=1)]
    comparison = compare_arms(rows)
    assert comparison["optimizer_better"] == 2 and comparison["optimizer_worse"] == 1 and comparison["same"] == 2
    assert comparison["arms"]["optimizer-on"]["passed"] == 3 and comparison["arms"]["optimizer-off"]["passed"] == 2
    assert comparison["arms"]["optimizer-on"]["median_minutes"] == 6.0 and comparison["arms"]["optimizer-on"]["total_optimizer_corrections"] == 5
    assert comparison["sign_test_p"] == 1.0  # 2 against 1: no evidence either way
    assert "not a quality judgement" in comparison["note"]


def test_an_unpaired_case_is_not_compared() -> None:
    comparison = compare_arms([record("a", "optimizer-on", True)])
    assert comparison["paired_cases"] == 0 and comparison["optimizer_better"] == 0


def corpus() -> GoldenCorpus:
    return GoldenCorpus(
        corpus_id="mini-v1", title="mini", target_profile="simple", required_attempts=1, minimum_passing_cases=1,
        cases=[GoldenCase(case_id="oak-chair", category="furniture", prompt=CHAIR_DESCRIPTION, required_features=["four legs", "slatted back"])],
    )


def test_both_arms_run_from_the_same_prompt_and_only_the_optimizer_differs(tmp_path: Path) -> None:
    client = ScriptedClient(proposal_payload(QUALITY, root_cause="noisy_surface"))

    def factory(run):
        # The optimizer arm gets the scripted judge; the baseline arm gets none, exactly as `enabled = false` does.
        return optimizer_for(tmp_path, client)(run) if run.optimizer.enabled else None

    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor, qwen=GeometryQwen(fail_on=(1,)), optimizer_factory=factory)
        progress: list[str] = []
        checkpoints: list[dict] = []
        result = run_experiment(
            corpus=corpus(), store=store, coordinator=coordinator, autonomy=3, on_progress=progress.append, prefix="t",
            on_record=checkpoints.append,
        )
    off, on = (next(r for r in result.records if r["arm"] == arm) for arm in ARMS)
    assert [r["run_id"] for r in result.records] == ["t-oak-chair-off-1", "t-oak-chair-on-1"]
    assert off["completed"] and on["completed"]
    assert off["optimizer_corrections"] == 0 and on["optimizer_corrections"] == 1
    assert off["attempts"]["D2"] == 2 and on["attempts"]["D2"] == 2  # both missed once; only one was corrected
    off_run, on_run = store.load("t-oak-chair-off-1"), store.load("t-oak-chair-on-1")
    assert off_run.optimizer.enabled is False and on_run.optimizer.enabled is True
    assert off_run.autonomy.level == on_run.autonomy.level == 3
    assert off_run.description == on_run.description
    assert "four legs; slatted back" in (on_run.must_have_features or "")
    assert any("starting" in line for line in progress) and result.comparison["paired_cases"] == 1
    assert checkpoints == result.records
    json.loads(result.to_json())


def test_summaries_flag_what_the_judge_shipped_unsure(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path, executor)
        run_experiment(corpus=corpus(), store=store, coordinator=coordinator, autonomy=3, prefix="s")
    run = store.load("s-oak-chair-on-1")
    summary = summarize_run(run, case_id="oak-chair", arm="optimizer-on")
    # The fakes' reviews carry request_human_review=True, which at autonomy 3 becomes needs_attention: a run the judge
    # was not fully sure of must not count as a clean pass.
    assert summary["completed"] and summary["needs_attention"] and summary["passed"] is False
    assert summary["triangles"] and summary["within_budget"] is True


def test_the_preference_sheet_hides_the_arms_and_scoring_joins_them_afterwards(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, _ = build(tmp_path / "ws", executor)
        result = run_experiment(corpus=corpus(), store=store, coordinator=coordinator, autonomy=3, prefix="p")
        out = tmp_path / "sheet"
        key = build_preference_sheet(result.records, store, out, seed=3)
    sheet = (out / "preference.html").read_text(encoding="utf-8")
    assert "optimizer" not in sheet.lower() and "oak-chair" in sheet  # nothing on the page names an arm
    assert (out / "images" / "oak-chair-A.png").is_file() and (out / "images" / "oak-chair-B.png").is_file()
    assert set(key["oak-chair"]) == {"A", "B"} and set(key["oak-chair"].values()) == set(ARMS)
    assert json.loads((out / "preference_key.json").read_text(encoding="utf-8")) == key
    on_label = next(label for label, arm in key["oak-chair"].items() if arm == "optimizer-on")
    assert score_preferences(key, {"oak-chair": on_label}) == {
        "optimizer_preferred": 1, "baseline_preferred": 0, "no_difference": 0, "sign_test_p": 1.0,
    }
    assert score_preferences(key, {"oak-chair": "tie", "unknown": "A"})["no_difference"] == 1


def test_repetitions_are_separate_pairs() -> None:
    """Keyed by the brief alone, each repetition overwrote the last and three wins read as one pair."""
    records = []
    for repetition in (1, 2, 3):
        for arm, passed in (("optimizer-off", False), ("optimizer-on", True)):
            records.append({**record("chair", arm, passed), "repetition": repetition})
    comparison = compare_arms(records)
    assert comparison["paired_cases"] == 3 and comparison["optimizer_better"] == 3 and comparison["optimizer_worse"] == 0

