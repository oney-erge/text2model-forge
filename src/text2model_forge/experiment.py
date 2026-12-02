"""The experiment behind the product's central claim: does the judge-and-optimizer loop produce better assets?

Each corpus prompt is run twice from the same settings and seeds: once with the optimizer off (a miss re-rolls the seed,
the behaviour before the loop existed) and once with it on, both under the same autonomy level and run budget. The
report counts what each arm delivered, compares them case by case with a sign test, and writes a blinded A/B sheet so
a person can say which asset they prefer without knowing which arm made it.

Nothing here decides the answer. It only produces numbers and an unbiased way to collect the human half; the README may
quote a result only after this has been run on real hardware, and it quotes this report.
"""
from __future__ import annotations

import html
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Callable

from .golden import GoldenCorpus
from .make import build_overrides
from .autonomy import release_status
from .studio_models import StudioRun
from .studio_pipeline import StudioCoordinator
from .studio_store import StudioStore

ARMS = ("optimizer-off", "optimizer-on")
_STAGES = ("D1", "D2", "D3")


def summarize_run(run: StudioRun, *, case_id: str, arm: str, repetition: int = 1) -> dict[str, Any]:
    """The comparable facts of one finished (or stopped) run."""
    attention = release_status(run)["needs_attention_stages"]
    delivered = next((item for item in reversed(run.stage("D9").evidence) if item.metrics.get("role") == "candidate_runtime_glb"), None)
    d2_diagnostic = next((item for item in reversed(run.stage("D2").evidence) if "silhouette_iou" in item.metrics), None)
    corrections = sum(1 for stage in run.stages for item in stage.optimizer_proposals if item.get("applied"))
    completed = run.state == "completed"
    within_budget = bool(delivered.metrics.get("within_budget", True)) if delivered is not None else None
    return {
        "run_id": run.run_id,
        "case_id": case_id,
        "repetition": repetition,
        "arm": arm,
        "state": run.state,
        "completed": completed,
        "minutes": round((run.updated_at - run.created_at).total_seconds() / 60, 2),
        "attempts": {stage_id: run.stage(stage_id).iteration for stage_id in _STAGES},
        "ai_decisions": sum(1 for stage in run.stages for d in stage.human_decisions if d.actor != "human"),
        "needs_attention": attention,
        "optimizer_corrections": corrections,
        "triangles": delivered.metrics.get("triangles") if delivered is not None else None,
        "within_budget": within_budget,
        "silhouette_iou": d2_diagnostic.metrics.get("silhouette_iou") if d2_diagnostic is not None else None,
        # "Passed" is deliberately strict and mechanical: delivered, nothing the judge flagged, inside its budget.
        "passed": bool(completed and not attention and within_budget is not False and delivered is not None),
    }


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign-test p-value for ``wins`` against ``losses`` (ties are excluded by the caller)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare_arms(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm = {arm: [r for r in records if r["arm"] == arm] for arm in ARMS}
    summary: dict[str, Any] = {}
    for arm, rows in by_arm.items():
        if not rows:
            continue
        summary[arm] = {
            "runs": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "completed": sum(1 for r in rows if r["completed"]),
            "needs_attention": sum(1 for r in rows if r["needs_attention"]),
            "median_minutes": round(median(r["minutes"] for r in rows), 2),
            "mean_geometry_attempts": round(sum(r["attempts"]["D2"] for r in rows) / len(rows), 2),
            "total_optimizer_corrections": sum(r["optimizer_corrections"] for r in rows),
        }
    # A pair is one brief run once with and once without the optimizer. Keying on the brief alone let each repetition
    # overwrite the one before it, so a ten-repeat experiment was compared as a single pair.
    pairs: dict[tuple[str, int], dict[str, bool]] = {}
    for row in records:
        pairs.setdefault((row["case_id"], row.get("repetition", 1)), {})[row["arm"]] = bool(row["passed"])
    wins = sum(1 for p in pairs.values() if len(p) == 2 and p["optimizer-on"] and not p["optimizer-off"])
    losses = sum(1 for p in pairs.values() if len(p) == 2 and p["optimizer-off"] and not p["optimizer-on"])
    ties = sum(1 for p in pairs.values() if len(p) == 2 and p["optimizer-on"] == p["optimizer-off"])
    return {
        "arms": summary,
        "paired_cases": sum(1 for p in pairs.values() if len(p) == 2),
        "optimizer_better": wins,
        "optimizer_worse": losses,
        "same": ties,
        "sign_test_p": round(sign_test(wins, losses), 4),
        "note": (
            "Pass is mechanical (delivered, nothing flagged, within budget). It is not a quality judgement: use the blinded "
            "preference sheet for that. With few cases the sign test cannot separate the arms; report the counts, not a verdict."
        ),
    }


@dataclass
class ExperimentResult:
    records: list[dict[str, Any]]
    comparison: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps({"records": self.records, "comparison": self.comparison}, indent=2, sort_keys=True)


def run_experiment(
    *,
    corpus: GoldenCorpus,
    store: StudioStore,
    coordinator: StudioCoordinator,
    case_ids: list[str] | None = None,
    profile: str = "simple",
    autonomy: int = 3,
    max_run_minutes: float | None = None,
    repeat: int = 1,
    prefix: str = "exp",
    on_progress: Callable[[str], None] = lambda text: None,
    on_record: Callable[[dict[str, Any]], None] = lambda record: None,
) -> ExperimentResult:
    cases = [case for case in corpus.cases if not case_ids or case.case_id in case_ids]
    records: list[dict[str, Any]] = []
    for case in cases:
        for repetition in range(repeat):
            for arm in ARMS:
                run_id = f"{prefix}-{case.case_id}-{arm.split('-')[1]}-{repetition + 1}"
                extra = {"budgets": {"max_run_minutes": max_run_minutes}} if max_run_minutes else {}
                overrides = build_overrides(
                    profile=profile, autonomy=autonomy, optimizer=(arm == "optimizer-on"), animate=None,
                    intended_use="Game-ready asset", must_have="; ".join(case.required_features), extra=extra,
                )
                on_progress(f"{run_id}: starting")
                store.create(run_id, case.prompt, overrides)
                coordinator.run_to_stop(run_id)
                run = store.load(run_id)
                record = summarize_run(run, case_id=case.case_id, arm=arm, repetition=repetition + 1)
                records.append(record)
                on_record(record)
                on_progress(f"{run_id}: {run.state} in {record['minutes']} min, passed={record['passed']}")
    return ExperimentResult(records, compare_arms(records))


# ---------------------------------------------------------------------------------------------- blinded sheet


def _best_image(run: StudioRun, store: StudioStore) -> Path | None:
    """The picture a person should judge: the painted delivery board when there is one, else the latest mesh diagnostic."""
    wanted = (
        ("D9", lambda item: item.metrics.get("role") == "delivery_board"),
        ("D3", lambda item: item.evidence_id.endswith("-diagnostic")),
        ("D2", lambda item: item.evidence_id.endswith("-diagnostic")),
    )
    for stage_id, matches in wanted:
        for item in reversed(run.stage(stage_id).evidence):
            if item.media_type.startswith("image/") and matches(item):
                try:
                    return store.artifact_path(run.run_id, item.relative_path)
                except FileNotFoundError:
                    continue
    return None


def build_preference_sheet(records: list[dict[str, Any]], store: StudioStore, out: Path, *, seed: int = 0) -> dict[str, Any]:
    """Write ``out/preference.html`` (A/B per case, order randomized) and ``out/preference_key.json`` (which arm was A).

    The sheet shows images only. The key is kept apart, and scoring joins the two after the votes are in.
    """
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    key: dict[str, dict[str, str]] = {}
    sections: list[str] = []
    repeated = {r["case_id"] for r in records if r.get("repetition", 1) > 1}
    for case_name, repetition in sorted({(r["case_id"], r.get("repetition", 1)) for r in records}):
        case_id = f"{case_name}-r{repetition}" if case_name in repeated else case_name
        by_arm = {
            r["arm"]: r for r in records
            if r["case_id"] == case_name and r.get("repetition", 1) == repetition and r["completed"]
        }
        if set(by_arm) != set(ARMS):
            continue
        images: dict[str, str] = {}
        for arm, record in by_arm.items():
            source = _best_image(store.load(record["run_id"]), store)
            if source is None:
                break
            images[arm] = str(source)
        if len(images) != 2:
            continue
        order = list(ARMS)
        rng.shuffle(order)
        key[case_id] = {"A": order[0], "B": order[1]}
        cells = []
        for label, arm in zip("AB", order):
            name = f"{case_id}-{label}{Path(images[arm]).suffix}"
            shutil.copyfile(images[arm], out / "images" / name)
            cells.append(f'<figure><img src="images/{html.escape(name)}" alt="Option {label}"><figcaption>Option {label}</figcaption></figure>')
        sections.append(
            f'<section data-case="{html.escape(case_id)}"><h2>{html.escape(case_id)}</h2><div class=pair>{"".join(cells)}</div>'
            f'<label><input type=radio name="{html.escape(case_id)}" value=A> A is better</label> '
            f'<label><input type=radio name="{html.escape(case_id)}" value=B> B is better</label> '
            f'<label><input type=radio name="{html.escape(case_id)}" value=tie> No clear difference</label></section>'
        )
    page = (
        "<!doctype html><meta charset=utf-8><title>Blind preference sheet</title>"
        "<style>body{font:15px system-ui;max-width:60rem;margin:2rem auto;padding:0 1rem}.pair{display:flex;gap:12px;flex-wrap:wrap}"
        "figure{margin:0;flex:1 1 18rem}img{max-width:100%;border:1px solid #888}section{margin:2rem 0}</style>"
        "<h1>Which asset is better?</h1><p>For each pair, pick the one you would rather ship. You are not told how they were made.</p>"
        + "".join(sections)
        + "<button id=save>Show my votes as JSON</button><pre id=votes></pre>"
        "<script>document.getElementById('save').onclick=function(){var v={};document.querySelectorAll('section').forEach(function(s){"
        "var c=s.querySelector('input:checked');if(c)v[s.dataset.case]=c.value});document.getElementById('votes').textContent=JSON.stringify(v,null,2)}</script>"
    )
    (out / "preference.html").write_text(page, encoding="utf-8")
    (out / "preference_key.json").write_text(json.dumps(key, indent=2, sort_keys=True), encoding="utf-8")
    return key


def score_preferences(key: dict[str, dict[str, str]], votes: dict[str, str]) -> dict[str, Any]:
    wins = {arm: 0 for arm in ARMS}
    ties = 0
    for case_id, vote in votes.items():
        if case_id not in key:
            continue
        if vote == "tie":
            ties += 1
        elif vote in {"A", "B"}:
            wins[key[case_id][vote]] += 1
    decided = wins["optimizer-on"] + wins["optimizer-off"]
    return {
        "optimizer_preferred": wins["optimizer-on"],
        "baseline_preferred": wins["optimizer-off"],
        "no_difference": ties,
        "sign_test_p": round(sign_test(wins["optimizer-on"], wins["optimizer-off"]), 4) if decided else 1.0,
    }
