"""Count what each repair actually did, from saved runs, into ``repair_outcomes.json`` (docs/plan.md §2.1, step 8).

Reads every run under the given campaign folders. For each D2 or D3 attempt that followed another, it takes the
attempt it was built on (its *parent*: the stage's incumbent when the correction was chosen, otherwise the previous
attempt) and records, for each check the parent failed, whether this attempt passed it (``fixed``), did not
(``not_fixed``) or broke another check (``regressed``), and how long it took.

The change is the optimizer's operation only when that operation was really applied: the attempt row names it, or
(older runs) every setting the proposal asked for is among the attempt's settings. Anything else counts as ``retry``
(the stage run again without a chosen change), which gives the shortlist a baseline. A retry that did not complete is
not counted. Checks are read from each attempt's saved files, so runs from before the repair loop count too. Only
measured outcomes are used; the model never writes this file.

    python scripts/curate_playbook.py --campaigns ../forge-bench/campaigns
    python scripts/curate_playbook.py --campaigns ... --exclude-family crate --out /tmp/without-crates.json

An evaluation must leave out the family of assets it is scored on (``--exclude-family``), or the shortlist's record
of past results would include the answers.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from text2model_forge import repair

STAGE_FOLDER = {"D2": "D2_geometry", "D3": "D3_cleanup"}
_ITERATION = re.compile(r"-i(\d+)(?:-|$)")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _records(run: Path, stage: str, iteration: int) -> list[dict[str, Any]]:
    folder = run / STAGE_FOLDER[stage] / f"iteration-{iteration:02d}"
    for name in ("checklist.json", "measurements.json"):
        records = repair.read_check_results(folder / name)
        if records:
            return records
    return []


def family_of(run: Path) -> str:
    """The asset family of a campaign run, from its case id (``crate-optimizer-on-1`` -> ``crate``)."""
    return run.name.split("-")[0]


def _applied_operation(proposal: dict[str, Any] | None, attempt: dict[str, Any] | None) -> str:
    if attempt and attempt.get("operation"):
        return str(attempt["operation"])
    settings = (attempt or {}).get("applied_overrides") or {}
    wanted = (proposal or {}).get("overrides") or {}
    if proposal and proposal.get("operation_id") and wanted and all(
        key in settings and settings[key] == value for key, value in wanted.items()
    ):
        return str(proposal["operation_id"])
    return "retry"


def run_outcomes(run: Path) -> list[dict[str, Any]]:
    """One record per (stage, check the parent failed) for every attempt after the first."""
    episodes = _jsonl(run / "optimizer" / "episodes.jsonl")
    proposals = {(row.get("stage_id"), row.get("iteration")): row["proposal"]
                 for row in episodes if row.get("kind") == "proposal"}
    attempts = {(row.get("stage_id"), row.get("iteration")): row for row in episodes if row.get("kind") == "attempt"}
    seconds = {(row.get("name"), row.get("iteration")): row["seconds"]
               for row in _jsonl(run / "trace.jsonl") if row.get("kind") == "stage"}
    records = []
    for stage, folder in STAGE_FOLDER.items():
        iterations = sorted(int(path.name.split("-")[1]) for path in (run / folder).glob("iteration-*"))
        for previous, following in zip(iterations, iterations[1:]):
            attempt = attempts.get((stage, following))
            operation = _applied_operation(proposals.get((stage, previous)), attempt)
            parent = previous
            if operation != "retry":
                if attempt and "parent_iteration" in attempt:
                    parent = attempt["parent_iteration"]
                    if parent is None:
                        continue  # No attributable comparison on this run.
                else:
                    # Older episodes recorded the selected incumbent on the preceding attempt.
                    incumbent = str((attempts.get((stage, previous)) or {}).get("incumbent_evidence_id") or "")
                    match = _ITERATION.search(incumbent)
                    if match:
                        parent = int(match.group(1))
            before_records = _records(run, stage, parent)
            failed = repair.failed_check_ids(before_records)
            if not failed:
                continue
            after = repair.compact_checks(_records(run, stage, following))
            if not after and operation == "retry":
                continue
            before = repair.compact_checks(before_records)
            for check in failed:
                outcome = repair.verification(check, before, after)
                records.append({"stage": stage, "check": check, "operation": operation, "outcome": outcome,
                                "seconds": seconds.get((stage, following)), "parent": parent, "iteration": following})
    return records


def collect(campaigns: list[Path]) -> tuple[list[dict[str, Any]], int]:
    seen: set[tuple[str, str]] = set()
    records: list[dict[str, Any]] = []
    runs = 0
    for root in campaigns:
        for state in sorted(root.glob("*/workspace/studio/runs/*/run.json")):
            run = state.parent
            data = json.loads(state.read_text(encoding="utf-8"))
            identity = (str(data.get("run_id")), str(data.get("created_at")))
            if identity in seen:  # a copied campaign folder is the same evidence once
                continue
            seen.add(identity)
            runs += 1
            for record in run_outcomes(run):
                record["run"] = f"{run.parents[3].name}/{run.name}"
                record["family"] = family_of(run)
                records.append(record)
    return records, runs


def summarize(records: list[dict[str, Any]], runs: int) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(record["stage"], record["check"], record["operation"])].append(record)
    entries = []
    for (stage, check, operation), items in sorted(grouped.items()):
        times = [item["seconds"] for item in items if item["seconds"] is not None]
        entries.append({
            "stage": stage, "check": check, "operation": operation,
            "fixed": sum(item["outcome"] == "fixed" for item in items),
            "not_fixed": sum(item["outcome"] == "not_fixed" for item in items),
            "regressed": sum(item["outcome"] == "regressed" for item in items),
            "inconclusive": sum(item["outcome"] == "inconclusive" for item in items),
            "median_seconds": round(statistics.median(times)) if times else None,
            "runs": sorted({item["run"] for item in items}),
        })
    return {"version": 1, "runs_read": runs, "entries": entries}


def curate(campaigns: list[Path], *, exclude_families: tuple[str, ...] = ()) -> dict[str, Any]:
    records, runs = collect(campaigns)
    return summarize([item for item in records if item["family"] not in exclude_families], runs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaigns", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=repair.OUTCOMES_PATH)
    parser.add_argument("--exclude-family", action="append", default=[],
                        help="leave out one asset family (stool, crate, ...); repeatable")
    args = parser.parse_args(argv)
    result = curate(args.campaigns, exclude_families=tuple(args.exclude_family))
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['runs_read']} runs read; {len(result['entries'])} (stage, check, change) rows -> {args.out}")
    for item in result["entries"]:
        print(f"  {item['stage']} {item['check']:13s} {item['operation']:30s} fixed {item['fixed']:2d}  "
              f"not {item['not_fixed']:2d}  regressed {item['regressed']:2d}  median {item['median_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
