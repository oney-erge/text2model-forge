"""A campaign: every case × arm × repetition on the live stack, one GPU job at a time, into one results folder.

The folder holds everything needed to find where to optimize without rerunning anything (``docs/run-data.md``):
``manifest.json``, the runs themselves under ``workspace/studio/runs/<run id>/``, ``results.csv`` (one row per run),
``summary.md`` and a ``share/`` copy of the two tables. A campaign resumes: finished runs are not repeated.

"Accepted" is mechanical: delivered, every measured check on the delivered mesh passed, and the concept met the
brief's counts. It is not a person's judgement of quality.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import time
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Callable

from pydantic import Field

from .asset_judge import evaluate_measured, measured_checks
from .env_snapshot import snapshot
from .experiment import compare_arms, summarize_run
from .make import build_overrides
from .paths import resource_root
from .requirements import current_results
from .run_policy import effective_output_budget
from .run_profile import profile_run
from .schemas import StrictModel
from .studio_models import StudioRun
from .studio_store import StudioStore

_FINISHED = {"completed", "failed", "blocked"}
_STAGES = ("D0", "D1", "D2", "D3", "D4", "D7", "D8", "D9", "D10")


class CampaignCase(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    brief: str = Field(min_length=20)
    must_have: str | None = None


class CampaignArm(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    optimizer: bool | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)  # merged into the run, e.g. {studio = {model = "…"}}


class CampaignPlan(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    profile: str = "simple"
    autonomy: int = Field(default=3, ge=1, le=3)
    repeat: int = Field(default=1, ge=1, le=20)
    intended_use: str = "Game-ready asset"
    max_run_minutes: float = Field(default=10, gt=0, le=240)
    case: list[CampaignCase] = Field(min_length=1)
    arm: list[CampaignArm] = Field(default_factory=lambda: [CampaignArm(name="default")])


def load_plan(path: Path) -> CampaignPlan:
    return CampaignPlan.model_validate(tomllib.loads(Path(path).read_text(encoding="utf-8")))


def bundled_plan(name: str) -> Path:
    return resource_root() / "campaigns" / f"{name}.toml"


def _git(*args: str) -> str:
    try:
        completed = subprocess.run(["git", "-C", str(resource_root().parent), *args], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def revision_label() -> str:
    # A container built from `git archive` has no repository; its launcher states which commit it holds.
    return os.environ.get("TEXT2MODEL_FORGE_REVISION", "").strip() or _git("rev-parse", "--short", "HEAD") or "unversioned"


def _manifest(plan: CampaignPlan, store: StudioStore, run_id: str) -> dict[str, Any]:
    diff = _git("diff", "HEAD")
    return {
        "plan": plan.model_dump(mode="json"),
        "revision": revision_label(),
        "uncommitted_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else None,
        "environment": snapshot(store.load(run_id)),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _evidence_path(store: StudioStore, run: StudioRun, stage_id: str, role: str) -> Path | None:
    for item in reversed(run.stage(stage_id).evidence):
        if item.metrics.get("role") == role:
            try:
                return store.artifact_path(run.run_id, item.relative_path)
            except FileNotFoundError:
                return None
    return None


def _acceptance(store: StudioStore, run: StudioRun) -> dict[str, Any]:
    approval = next((d for d in reversed(run.stage("D1").human_decisions) if d.decision == "approve"), None)
    concept = next((item.metrics for item in run.stage("D1").evidence
                    if approval and item.evidence_id == approval.selected_evidence_id), {})
    failed = [f"concept: {concept['requirement_failures']}"] if concept.get("requirements_ok") is False else []
    final = {item.requirement_id: item.result for item in current_results(run.stage("D10"))}
    severity = {item.id: (item.severity, item.text) for item in run.requirements}
    failed += [f"requirement: {severity[key][1]}" for key, value in final.items()
               if value == "fail" and key in severity and severity[key][0] != "minor"]
    glb = _evidence_path(store, run, "D9", "candidate_runtime_glb")
    measured_ran = False
    if glb is not None and run.spec is not None:
        checks = measured_checks(
            "D10", run.spec.description, features=run.spec.locked_features,
            max_triangles=effective_output_budget(run.budgets, run.intended_use)["max_triangles"],
        )
        try:
            from .mesh_measures import measure

            values = measure(glb)
            failed += [f"{item.check.id}: {item.detail}" for item in (evaluate_measured(c, values) for c in checks)
                       if item.result == "fail" and item.check.severity != "minor"]
            measured_ran = True
        except Exception as exc:
            failed.append(f"measurement error: {type(exc).__name__}")
    accepted = bool(run.state == "completed" and glb is not None and measured_ran and not failed)
    return {
        "accepted": accepted,
        "failed_checks": "; ".join(failed)[:600],
        "requirements": len(run.requirements),
        "requirements_met": sum(value == "pass" for value in final.values()),
        "requirements_unsure": sum(value == "unknown" for value in final.values()),
        "glb_mb": round(glb.stat().st_size / 1e6, 2) if glb is not None else None,
    }


def campaign_row(store: StudioStore, run_id: str, *, case: str, arm: str, repetition: int) -> dict[str, Any]:
    run = store.load(run_id)
    facts = summarize_run(run, case_id=case, arm=arm, repetition=repetition)
    profile = profile_run(store.run_root(run_id))
    stages = profile["stages"]
    message = run.stage(run.current_stage).message if run.state in {"failed", "blocked"} else ""
    return {
        "run_id": run_id, "case": case, "arm": arm, "repetition": repetition, "state": run.state,
        **_acceptance(store, run),
        "seconds": profile["stage_seconds"],
        **{f"seconds_{stage}": (stages.get(stage) or {}).get("seconds", 0) for stage in _STAGES},
        "attempts_D1": run.stage("D1").iteration, "attempts_D2": run.stage("D2").iteration,
        "attempts_D3": run.stage("D3").iteration,
        "model_calls": profile["model_calls"]["count"], "model_seconds": profile["model_calls"]["seconds"],
        "renders": profile["renders"]["count"], "render_seconds": profile["renders"]["seconds"],
        "triangles": facts["triangles"], "needs_attention": " ".join(facts["needs_attention"]),
        "optimizer_corrections": facts["optimizer_corrections"],
        "error": message[:400],
        "passed": facts["passed"], "completed": facts["completed"], "minutes": facts["minutes"],
        "attempts": facts["attempts"],
    }


_CSV_SKIP = {"passed", "completed", "minutes", "attempts"}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = [key for key in rows[0] if key not in _CSV_SKIP]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]]) -> str:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["case"], row["arm"])].append(row)
    lines = ["| case | arm | runs | accepted | completed | median s | median D2 attempts | model s | render s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (case, arm), items in grouped.items():
        lines.append(
            f"| {case} | {arm} | {len(items)} | {sum(r['accepted'] for r in items)} | {sum(r['completed'] for r in items)} | "
            f"{median(r['seconds'] for r in items):.1f} | {median(r['attempts_D2'] for r in items):g} | "
            f"{median(r['model_seconds'] for r in items):.1f} | {median(r['render_seconds'] for r in items):.1f} |"
        )
    lines += ["", "Median seconds per stage:", "", "| case | arm | " + " | ".join(_STAGES) + " |",
              "|---|---|" + "---|" * len(_STAGES)]
    for (case, arm), items in grouped.items():
        lines.append(f"| {case} | {arm} | " + " | ".join(f"{median(r[f'seconds_{s}'] for r in items):.1f}" for s in _STAGES) + " |")
    if {"optimizer-on", "optimizer-off"} <= {row["arm"] for row in rows}:
        comparison = compare_arms([{**row, "case_id": row["case"], "passed": row["accepted"]} for row in rows])
        lines += ["", f"Optimizer on vs off (accepted, paired by case and repetition): better {comparison['optimizer_better']}, "
                      f"worse {comparison['optimizer_worse']}, same {comparison['same']}, sign test p = {comparison['sign_test_p']}."]
    failures = [f"- {row['run_id']}: {row['failed_checks'] or row['error']}" for row in rows if not row["accepted"]]
    if failures:
        lines += ["", "Not accepted:", *failures]
    return "\n".join(lines) + "\n"


def run_campaign(
    plan: CampaignPlan, root: Path, *, coordinator_factory: Callable[[StudioStore], Any],
    cases: list[str] | None = None, progress: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run (or resume) ``plan`` into ``root``. One run at a time; an exception is recorded and the campaign goes on."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    store = StudioStore(root / "workspace")
    selected = [case for case in plan.case if not cases or case.id in cases]
    jobs = []
    for repetition in range(1, plan.repeat + 1):
        # Alternate the arm order each repetition so neither arm always runs with colder caches.
        arms = plan.arm if repetition % 2 else list(reversed(plan.arm))
        jobs += [(case, arm, repetition) for case in selected for arm in arms]
    rows: list[dict[str, Any]] = []
    # A campaign stopped mid-run leaves that run "running", which no coordinator would pick up again. Mark it
    # interrupted (the campaign's workspace is its own) and retry it from its saved stage.
    interrupted = set(store.recover_interrupted_runs())
    coordinator = coordinator_factory(store)
    try:
        for index, (case, arm, repetition) in enumerate(jobs, start=1):
            run_id = f"{case.id}-{arm.name}-{repetition}"
            existing = store.load(run_id) if (store.run_root(run_id) / "run.json").is_file() else None
            if existing is None:
                extra = {"budgets": {"max_run_minutes": plan.max_run_minutes}, **arm.overrides}
                overrides = build_overrides(
                    profile=plan.profile, autonomy=plan.autonomy, optimizer=arm.optimizer, animate=None,
                    intended_use=plan.intended_use, must_have=case.must_have, extra=extra,
                )
                store.create(run_id, case.brief, overrides)
            if not (root / "manifest.json").is_file():
                (root / "manifest.json").write_text(json.dumps(_manifest(plan, store, run_id), indent=2, default=str),
                                                    encoding="utf-8")
            error = ""
            if existing is None or run_id in interrupted or existing.state not in _FINISHED:
                progress(f"[{index}/{len(jobs)}] {run_id}: running")
                try:
                    coordinator.run_to_stop(run_id)
                except Exception as exc:  # an infrastructure fault must not lose the rest of the campaign
                    error = f"{type(exc).__name__}: {exc}"[:400]
            row = campaign_row(store, run_id, case=case.id, arm=arm.name, repetition=repetition)
            if error:
                row["error"] = error
            rows.append(row)
            progress(f"[{index}/{len(jobs)}] {run_id}: {row['state']}, accepted={row['accepted']}, {row['seconds']:.0f} s"
                     + (f" ({row['failed_checks'] or row['error']})" if not row["accepted"] else ""))
            _write_csv(root / "results.csv", rows)
            (root / "summary.md").write_text(summarize(rows), encoding="utf-8")
    finally:
        close = getattr(coordinator, "close", None)
        if callable(close):
            close()
    share = root / "share"
    share.mkdir(exist_ok=True)
    _write_csv(share / "results.csv", [{**row, "error": "", "failed_checks": row["failed_checks"]} for row in rows])
    (share / "summary.md").write_text(summarize(rows), encoding="utf-8")
    (root / "results.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    return rows
