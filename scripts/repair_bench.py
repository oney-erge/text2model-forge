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

    python scripts/repair_bench.py --campaigns ../forge-bench/campaigns --out ../forge-bench/repair-bench-<date>
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from text2model_forge import repair
from text2model_forge.run_policy import OptimizerPolicy
from text2model_forge.stage_optimizer import StageOptimizer
from text2model_forge.studio_qwen import _image_content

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


def _concept_path(run: Path) -> Path | None:
    state = json.loads((run / "run.json").read_text(encoding="utf-8"))
    d1 = next(stage for stage in state["stages"] if stage["stage_id"] == "D1")
    approved = [d for d in d1["human_decisions"] if d["decision"] == "approve" and d.get("selected_evidence_id")]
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
        rows = [json.loads(line) for line in (run / "optimizer" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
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
                    previous["checks"] = repair.compact_checks(_attempt_records(run, stage_id, int(previous["iteration"])))
                    earlier.append(previous)
            review_path = run / STAGE_FOLDER[stage_id] / f"iteration-{iteration:02d}" / (
                "qwen_geometry_review.json" if stage_id == "D2" else "qwen_cleanup_review.json")
            found.append({
                "case": f"{run.parents[3].name}/{run.name}/{stage_id}.i{iteration:02d}",
                "run": run, "stage_id": stage_id, "iteration": iteration, "records": records, "failed": failed,
                "history": earlier, "metrics": row.get("metrics") or {},
                "review": json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {},
                "concept": _concept_path(run),
                "diagnostic": run / STAGE_FOLDER[stage_id] / f"iteration-{iteration:02d}" / (
                    "geometry_diagnostic.png" if stage_id == "D2" else "cleanup_diagnostic.png"),
            })
    return found


def _settings(stage_id: str, metrics: dict[str, Any]) -> dict[str, Any]:
    if stage_id == "D2":
        return {"octree_resolution": metrics.get("octree_resolution", 256), "steps": 20, "cfg": 8.0,
                "seed": metrics.get("seed", 7132026), "backend": "hunyuan3d"}
    return {"manifold_policy": "if_needed", "component_policy": "auto", "voxel_fraction": 0.006, "voxel_target_faces": 0}


def ask(optimizer: StageOptimizer, case: dict[str, Any], *, with_card: bool) -> dict[str, Any]:
    images = [_image_content(path) for path in (case["concept"], case["diagnostic"]) if path and Path(path).is_file()]
    available = None
    if case["stage_id"] == "D2":
        available = ["hunyuan3d"]
    _, operations = optimizer.catalog_for(case["stage_id"], available_backends=available)
    op_ids = [operation.model_fields["op"].annotation.__args__[0] for operation in operations]
    card = None
    if with_card:
        options = repair.shortlist(case["stage_id"], case["failed"], op_ids, case["history"])
        card = repair.failure_card(case["stage_id"], case["records"], metrics=case["metrics"],
                                   history=repair.history_digest(case["history"]), upstream={}, options=options)
    review = case["review"]
    started = time.perf_counter()
    proposal = optimizer.propose(
        stage_id=case["stage_id"], spec_summary={"title": case["case"].split("/")[1]},
        current_settings=_settings(case["stage_id"], case["metrics"]),
        numeric={k: v for k, v in case["metrics"].items() if isinstance(v, (int, float, bool, str))},
        review={"summary": review.get("summary", ""), "issues": review.get("issues", [])[:5],
                "recommended_changes": review.get("recommended_changes", [])[:5]},
        history=[], image_content=images, available_backends=available, card=card,
    )
    seconds = time.perf_counter() - started
    if proposal is None:
        return {"usable": False, "operation": "", "fitting": False, "non_defect": False, "seconds": seconds,
                "diagnosis": "", "target": ""}
    fitting_ops = set().union(*(FITTING.get((case["stage_id"], check), set()) for check in case["failed"]))
    return {
        "usable": optimizer.usable(proposal),
        "operation": proposal.operation_id,
        "target": proposal.target_check,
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
    optimizer = StageOptimizer(
        policy=OptimizerPolicy(stages=["D2", "D3"]), episode_path=args.out / "episodes.jsonl", model=args.model,
        base_url=args.base_url, timeout_seconds=600,
    )
    results = []
    for index, case in enumerate(found, 1):
        row = {"case": case["case"], "stage": case["stage_id"], "failed": case["failed"]}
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

    report = {"model": args.model, "old": summary("old"), "card": summary("card")}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
