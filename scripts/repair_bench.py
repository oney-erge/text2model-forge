"""Replay saved failed attempts through the optimizer's old prompt and the repair card (docs/plan.md §2.7, tier T1r).

For every D2/D3 attempt in saved campaign runs whose measured checks failed, this rebuilds what each prompt would
have been shown (the same images, the attempt's own measurements and the run's earlier attempts) and asks the live
model once per prompt. It reports, per prompt:

* usable: a proposal the optimizer would apply (not refused, not a give-up);
* fitting: the change is one the labels below accept for the failed check;
* non-defect diagnoses: the diagnosis blames raw-mesh numbers that cleanup repairs;
* seconds per call.

The labels are the author's reading of the 27 November campaigns (which change fixed which check, see
repair_playbook.toml), not an independent review. A route back to the concept counts as fitting only where the
labels say the concept caused the failure.

The shortlist's record of what each change did before (``repair_outcomes.json``) is recounted for every case with
that case's asset family left out, so a case is never scored with a record that includes its own answer.

    python scripts/repair_bench.py --campaigns ../forge-bench/campaigns --out ../forge-bench/repair-bench-<date>
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from text2model_forge import repair
from text2model_forge.run_policy import BudgetPolicy, OptimizerPolicy, effective_output_budget
from text2model_forge.stage_optimizer import StageOptimizer, spec_summary
from text2model_forge.studio_models import StudioAssetSpec
from text2model_forge.studio_qwen import _image_content

try:  # run as a script (scripts/ on the path) or imported as scripts.repair_bench
    from scripts import curate_playbook
except ImportError:
    import curate_playbook

# Which changes fit each failed check (author's labels from the 27 November runs).
FITTING: dict[tuple[str, str], set[str]] = {
    ("D2", "supports"): {"route.concept"},
    ("D2", "hanging"): {"route.concept"},
    ("D2", "sheets"): {"geometry.set_quality"},
    ("D2", "concept_parts"): {"geometry.reseed", "geometry.set_quality", "route.concept"},
    ("D3", "supports"): {"route.concept"},
    ("D3", "hanging"): {"route.concept"},
    ("D3", "floating"): {"cleanup.set_component_policy", "cleanup.set_voxel_remesh"},
    ("D3", "strands"): {"cleanup.set_voxel_remesh", "cleanup.set_component_policy"},
    ("D3", "sheets"): {"cleanup.set_voxel_remesh"},
    ("D3", "holes"): {"cleanup.set_manifold_policy", "cleanup.set_weld_distance"},
}
NON_DEFECT = re.compile(r"connected component|\bcomponents\b|watertight|\bfaces\b|vertices|poly ?count|polygon count|"
                        r"triangle count|non-manifold|fragment", re.I)
STAGE_FOLDER = {"D2": "D2_geometry", "D3": "D3_cleanup"}


def _runs(campaigns: Path) -> list[Path]:
    return sorted(path.parent.parent for path in campaigns.glob("*/workspace/studio/runs/*/optimizer/episodes.jsonl"))


def _attempt_records(run: Path, stage_id: str, iteration: int) -> list[dict[str, Any]]:
    folder = run / STAGE_FOLDER[stage_id] / f"iteration-{iteration:02d}"
    for name in ("checklist.json", "measurements.json"):
        records = repair.read_check_results(folder / name)
        if records:
            return records
    return []


def _concept_path(run: Path, state: dict[str, Any], recorded_at: str | None) -> Path | None:
    d1 = next(stage for stage in state["stages"] if stage["stage_id"] == "D1")
    approved = [d for d in d1["human_decisions"] if d["decision"] == "approve" and d.get("selected_evidence_id")]
    if recorded_at:
        cutoff = datetime.fromisoformat(recorded_at)
        approved = [d for d in approved if d.get("created_at") and datetime.fromisoformat(d["created_at"]) <= cutoff]
    elif len(approved) > 1:
        return None  # An undated episode cannot identify which reference had been approved.
    if not approved:
        return None
    item = next((e for e in d1["evidence"] if e["evidence_id"] == approved[-1]["selected_evidence_id"]), None)
    if item is None:
        return None
    for base in (run, run.parents[1], run.parents[2]):
        candidate = base / item["relative_path"]
        if candidate.is_file():
            return candidate
    return None


def cases(campaigns: Path) -> list[dict[str, Any]]:
    found = []
    for run in _runs(campaigns):
        state = json.loads((run / "run.json").read_text(encoding="utf-8"))
        brief = state.get("description", "")
        asset = {"brief": brief[:1000]}
        if state.get("spec"):
            asset = spec_summary(StudioAssetSpec.model_validate(state["spec"]), brief=brief,
                                 must_have=state.get("must_have_features"))
        rows = [json.loads(line) for line in (run / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        trace_path = run / "trace.jsonl"
        spans = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()] if trace_path.is_file() else []
        attempts = [row for row in rows if row.get("kind") == "attempt" and row.get("stage_id") in STAGE_FOLDER]
        for row in attempts:
            if row.get("passed") or row.get("outcome") in {"failed_hard_gate", "failed_to_run"}:
                continue
            stage_id, iteration = row["stage_id"], int(row["iteration"])
            records = _attempt_records(run, stage_id, iteration)
            failed = repair.failed_check_ids(records)
            if not failed:
                continue
            earlier = []
            for previous in attempts:
                if previous["stage_id"] == stage_id and int(previous["iteration"]) < iteration:
                    previous = dict(previous)
                    past_checks = _attempt_records(run, stage_id, int(previous["iteration"]))
                    previous["checks"] = repair.compact_checks(past_checks)
                    previous["observations"] = {item["id"]: item["detail"][:120] for item in past_checks if item["kind"] == "measured"}
                    earlier.append(previous)
            review_path = run / STAGE_FOLDER[stage_id] / f"iteration-{iteration:02d}" / (
                "qwen_geometry_review.json" if stage_id == "D2" else "qwen_cleanup_review.json")
            found.append({
                "case": f"{run.parents[3].name}/{run.name}/{stage_id}.i{iteration:02d}",
                "run": run, "asset": asset, "stage_id": stage_id, "iteration": iteration, "records": records, "failed": failed,
                "history": earlier, "metrics": row.get("metrics") or {},
                "review": json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {},
                "concept": _concept_path(run, state, row.get("recorded_at")),
                "settings": _settings(run, state, row, spans),
                "diagnostic": run / STAGE_FOLDER[stage_id] / f"iteration-{iteration:02d}" / (
                    "geometry_diagnostic.png" if stage_id == "D2" else "cleanup_diagnostic.png"),
            })
    return found


def _settings(run: Path, state: dict[str, Any], row: dict[str, Any], spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Recover the executed controls. An absent historical setting stays absent."""
    stage, iteration = row["stage_id"], int(row["iteration"])
    settings = dict(row.get("applied_overrides") or {})
    if stage == "D2":
        keys = ("backend", "seed", "octree_resolution", "steps", "cfg")
        metrics = row.get("metrics") or {}
        settings.update({key: metrics[key] for key in keys if key in metrics})
        parents = {span.get("id") for span in spans if span.get("kind") == "stage" and span.get("name") == stage
                   and span.get("iteration") == iteration and span.get("id")}
        for span in spans:
            actual = span.get("settings") or {}
            if span.get("parent") in parents and span.get("kind") == "comfy" and "octree_resolution" in actual:
                settings.update({key: actual[key] for key in keys if key in actual})
        return settings

    worker = run.parents[2] / "jobs" / f"studio.{run.name}.d3.i{iteration:02d}" / "request.json"
    if worker.is_file():
        params = json.loads(worker.read_text(encoding="utf-8"))["parameters"]
        keys = ("manifold_policy", "component_policy", "weld_distance", "voxel_fraction", "voxel_target_faces")
        settings.update({key: params[key] for key in keys if key in params})
    report = run / STAGE_FOLDER[stage] / f"iteration-{iteration:02d}" / "blender" / "repair_report.json"
    if report.is_file():
        settings["voxel_remesh_applied"] = bool(json.loads(report.read_text(encoding="utf-8")).get("voxel_remesh"))
    if "budgets" in state:
        limit = effective_output_budget(BudgetPolicy.model_validate(state["budgets"]), state.get("intended_use"))
        settings["voxel_face_cap"] = int(limit["max_triangles"] or 0) // 2
    return settings


def _options(optimizer: StageOptimizer, case: dict[str, Any]) -> list[dict[str, Any]]:
    stage = case["stage_id"]
    _, operations = optimizer.catalog_for(stage, available_backends=["hunyuan3d"] if stage == "D2" else None)
    op_ids = [operation.model_fields["op"].annotation.__args__[0] for operation in operations]
    return repair.shortlist(stage, case["failed"], op_ids, case["history"], outcomes=case.get("outcomes", {}))


def first_choice(case: dict[str, Any], options: list[dict[str, Any]]) -> dict[str, Any]:
    """Score only the first operation/target label. Its numeric parameters and output are untested."""
    if not options:
        return {"target": "", "operation": "", "fitting": False}
    target, operation = options[0]["for_check"], options[0]["operation"]
    return {"target": target, "operation": operation, "fitting": operation in FITTING.get((case["stage_id"], target), set())}


def ask(optimizer: StageOptimizer, case: dict[str, Any], *, with_card: bool) -> dict[str, Any]:
    images = []
    for label, path in (("Approved concept reference", case["concept"]),
                        (f"{case['stage_id']} attempt evidence", case["diagnostic"])):
        if path and Path(path).is_file():
            images.extend([{"type": "text", "text": label}, _image_content(path)])
    available = None
    if case["stage_id"] == "D2":
        available = ["hunyuan3d"]
    card = None
    if with_card:
        card = repair.failure_card(case["stage_id"], case["records"], metrics=case["metrics"],
                                   history=repair.history_digest(case["history"]), upstream={}, options=_options(optimizer, case))
    review = case["review"]
    started = time.perf_counter()
    proposal = optimizer.propose(
        stage_id=case["stage_id"], spec_summary=case["asset"],
        current_settings=case["settings"],
        numeric={k: v for k, v in case["metrics"].items() if isinstance(v, (int, float, bool, str))},
        review={"summary": review.get("summary", ""), "issues": review.get("issues", [])[:5],
                "recommended_changes": review.get("recommended_changes", [])[:5]},
        history=case["history"], image_content=images, available_backends=available, card=card,
    )
    seconds = time.perf_counter() - started
    if proposal is None:
        return {"usable": False, "operation": "", "fitting": False, "non_defect": False, "seconds": seconds,
                "diagnosis": "", "target": ""}
    # Older free-form proposals may omit a target. A named target must match its own operation.
    targets = [proposal.target_check] if proposal.target_check else case["failed"]
    fitting_ops = set().union(*(FITTING.get((case["stage_id"], check), set()) for check in targets if check in case["failed"]))
    return {
        "usable": optimizer.usable(proposal),
        "operation": proposal.operation_id,
        "target": proposal.target_check,
        "overrides": proposal.overrides,
        "fitting": optimizer.usable(proposal) and proposal.operation_id in fitting_ops,
        "non_defect": bool(NON_DEFECT.search(proposal.diagnosis)),
        "seconds": seconds,
        "diagnosis": proposal.diagnosis,
        "give_up": proposal.give_up,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaigns", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    found = cases(args.campaigns)
    if args.limit:
        found = found[: args.limit]
    print(f"{len(found)} failed attempts with measured failures", flush=True)
    records, runs = curate_playbook.collect([args.campaigns])
    for case in found:
        family = curate_playbook.family_of(case["run"])
        held_out = curate_playbook.summarize([item for item in records if item["family"] != family], runs)
        case["outcomes"] = {(item["stage"], item["check"], item["operation"]): item for item in held_out["entries"]}
    optimizer = StageOptimizer(
        policy=OptimizerPolicy(stages=["D2", "D3"]), episode_path=args.out / "episodes.jsonl", model=args.model,
        base_url=args.base_url, timeout_seconds=600,
    )
    results = []
    for index, case in enumerate(found, 1):
        row = {"case": case["case"], "stage": case["stage_id"], "failed": case["failed"],
               "first_choice": first_choice(case, _options(optimizer, case))}
        for arm, with_card in (("old", False), ("card", True)):
            try:
                row[arm] = ask(optimizer, case, with_card=with_card)
            except Exception as exc:  # one broken case must not end the bench
                row[arm] = {"usable": False, "operation": "", "fitting": False, "non_defect": False, "seconds": 0.0,
                            "diagnosis": f"error: {type(exc).__name__}: {exc}"[:300], "target": ""}
        results.append(row)
        print(f"[{index}/{len(found)}] {row['case']} failed={','.join(case['failed'])} "
              f"old={row['old']['operation'] or '-'} card={row['card']['operation'] or '-'}", flush=True)
        (args.out / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")

    def summary(arm: str) -> dict[str, Any]:
        items = [row[arm] for row in results]
        return {
            "cases": len(items),
            "usable": sum(item["usable"] for item in items),
            "fitting": sum(item["fitting"] for item in items),
            "non_defect_diagnoses": sum(item["non_defect"] for item in items),
            "median_seconds": round(statistics.median(item["seconds"] for item in items), 2) if items else None,
        }

    report = {"model": args.model, "old": summary("old"), "card": summary("card"),
              "first_choice": {"cases": len(results), "fitting": sum(row["first_choice"]["fitting"] for row in results)}}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
