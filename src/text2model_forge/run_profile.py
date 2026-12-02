"""Where a run's time went, from ``<run>/trace.jsonl`` (and ``events.jsonl`` for time between stages)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# How a step is named in the summary: the kind, then what distinguishes it.
_LABELS = {
    "llm": lambda row: f"model call: {row['name']}",
    "comfy": lambda row: "ComfyUI job",
    "worker": lambda row: f"worker: {row['name']}",
    "script": lambda row: f"script: {row['name']}",
    "bake": lambda row: f"bake step: {row['name']}",
    "surface": lambda row: f"surface: {row['name']}",
    "blender": lambda row: f"blender: {row['name']}" + (f" ({row['prefix']})" if row.get("prefix") else ""),
    "vram": lambda row: f"memory handoff: {row['name']}",
    "gate": lambda row: "gate decision",
}


def label(row: dict[str, Any]) -> str:
    return _LABELS.get(row.get("kind", ""), lambda r: f"{r.get('kind')}: {r.get('name')}")(row)


def read_trace(run_root: Path) -> list[dict[str, Any]]:
    path = Path(run_root) / "trace.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def run_wall_seconds(run_root: Path) -> float | None:
    """First to last event of the run, including any time it waited for a person."""
    path = Path(run_root) / "events.jsonl"
    if not path.is_file():
        return None
    stamps = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            stamps.append(datetime.fromisoformat(json.loads(line)["occurred_at"].replace("Z", "+00:00")))
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
    return (max(stamps) - min(stamps)).total_seconds() if len(stamps) > 1 else None


def profile_run(run_root: Path) -> dict[str, Any]:
    """Per stage: total seconds, each kind of step's own time (excluding its children), and the unexplained rest."""
    rows = read_trace(run_root)
    by_id = {row["id"]: row for row in rows if "id" in row}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("parent") in by_id:
            children[row["parent"]].append(row)

    def self_seconds(row: dict[str, Any]) -> float:
        return max(0.0, float(row.get("seconds", 0)) - sum(float(c.get("seconds", 0)) for c in children.get(row.get("id"), [])))

    def stage_of(row: dict[str, Any]) -> str:
        seen = set()
        while row is not None and row.get("kind") != "stage":
            parent = row.get("parent")
            if parent in seen:
                break
            seen.add(parent)
            row = by_id.get(parent)
        return str(row.get("name")) if row else "-"

    stages: dict[str, dict[str, Any]] = {}
    steps: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0])
    for row in rows:
        stage = stage_of(row)
        entry = stages.setdefault(stage, {"seconds": 0.0, "attempts": 0, "unexplained": 0.0})
        if row.get("kind") == "stage":
            entry["seconds"] += float(row.get("seconds", 0))
            entry["attempts"] += 1
            entry["unexplained"] += self_seconds(row)
            continue
        key = (stage, label(row))
        steps[key][0] += self_seconds(row)
        steps[key][1] += 1
    llm = [row for row in rows if row.get("kind") == "llm"]
    return {
        "run": Path(run_root).name,
        "stage_seconds": round(sum(item["seconds"] for item in stages.values()), 2),
        "wall_seconds": run_wall_seconds(run_root),
        "stages": {name: {**item, "seconds": round(item["seconds"], 2), "unexplained": round(item["unexplained"], 2)}
                   for name, item in sorted(stages.items(), key=lambda pair: _stage_order(pair[0]))},
        "steps": sorted(
            ({"stage": stage, "step": name, "seconds": round(value[0], 2), "count": int(value[1])}
             for (stage, name), value in steps.items()),
            key=lambda item: -item["seconds"],
        ),
        "model_calls": {
            "count": len(llm),
            "seconds": round(sum(float(row.get("seconds", 0)) for row in llm), 2),
            "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in llm),
            "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in llm),
        },
        "renders": {
            "count": sum(1 for row in rows if row.get("kind") == "blender" and row.get("name") == "render"),
            "seconds": round(sum(float(row.get("seconds", 0)) for row in rows
                                 if row.get("kind") == "blender" and row.get("name") == "render"), 2),
        },
    }


def _stage_order(name: str) -> tuple[int, str]:
    return (int(name[1:]), "") if name.startswith("D") and name[1:].isdigit() else (99, name)


def format_profile(report: dict[str, Any], *, top: int = 15) -> str:
    total = report["stage_seconds"] or 1.0
    lines = [f"Run {report['run']}: {report['stage_seconds']:.1f} s of stage work"
             + (f", {report['wall_seconds']:.0f} s wall clock" if report.get("wall_seconds") else "")]
    lines.append("")
    lines.append(f"{'Stage':6s} {'attempts':>8s} {'seconds':>9s} {'share':>6s} {'untimed':>8s}")
    for name, stage in report["stages"].items():
        if name == "-":
            continue
        lines.append(f"{name:6s} {stage['attempts']:8d} {stage['seconds']:9.1f} {stage['seconds'] / total:6.0%} "
                     f"{stage['unexplained']:8.1f}")
    lines.append("")
    lines.append(f"Slowest steps (own time):")
    for item in report["steps"][:top]:
        lines.append(f"  {item['seconds']:8.1f} s  {item['seconds'] / total:5.0%}  x{item['count']:<3d} {item['stage']:4s} {item['step']}")
    calls = report["model_calls"]
    lines.append("")
    lines.append(f"Model calls: {calls['count']} in {calls['seconds']:.1f} s "
                 f"({calls['prompt_tokens']:,} prompt, {calls['completion_tokens']:,} answer tokens). "
                 f"Renders: {report['renders']['count']} in {report['renders']['seconds']:.1f} s.")
    return "\n".join(lines)


def compare_csv(reports: list[dict[str, Any]], path: Path) -> None:
    """One row per run and step, so runs can be compared in a spreadsheet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "stage", "step", "count", "seconds"])
        for report in reports:
            for name, stage in report["stages"].items():
                writer.writerow([report["run"], name, "(stage total)", stage["attempts"], stage["seconds"]])
            for item in report["steps"]:
                writer.writerow([report["run"], item["stage"], item["step"], item["count"], item["seconds"]])
