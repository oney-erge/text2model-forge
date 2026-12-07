"""Step: coverage. Windows and groups per (family, action) cell against 8A's targets, as numbers and a heatmap.

    python -m text2model_forge.learn.curation --run <run> coverage [--include-synthetic <D6 folder>]

Writes ``coverage.json``, ``coverage.md`` and ``coverage.png`` in the run. Every cell under target is a line
of the D6 work list (8A): ``work_list`` in the JSON, most missing first.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .paths import RunPaths
from .taxonomy import TIER_TARGETS, cells

RUN_ROOT: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT
    RUN_ROOT = paths.run_root


def _rows(run: Path) -> list[dict]:
    path = run / "manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _synthetic_rows(folder: Path) -> list[dict]:
    """Accepted D6 clips as rows: family and action from their folders, group from their rig seed."""
    rows = []
    for meta_path in sorted(folder.glob("accepted/*/*/*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        brief = meta.get("brief", {})
        rows.append({"family": meta_path.parent.parent.name, "action": meta_path.parent.name,
                     "group_id": f"d6-{brief.get('family')}-{brief.get('rig_seed')}", "source_id": "d6-synthetic",
                     "lineage": {"synthetic": meta.get("synthetic", {})}})
    return rows


def compute(rows: list[dict]) -> dict:
    windows: dict[tuple[str, str], int] = defaultdict(int)
    synthetic: dict[tuple[str, str], int] = defaultdict(int)
    groups: dict[tuple[str, str], set] = defaultdict(set)
    sources: dict[tuple[str, str], set] = defaultdict(set)
    for row in rows:
        key = (str(row.get("family") or "humanoid"), str(row.get("action")))
        windows[key] += 1
        groups[key].add(str(row.get("group_id")))
        sources[key].add(str(row.get("source_id")))
        if (row.get("lineage") or {}).get("synthetic"):
            synthetic[key] += 1
    table, work = [], []
    for family, action, tier in cells():
        key = (family, action)
        target = TIER_TARGETS[tier]
        have, have_groups = windows.get(key, 0), len(groups.get(key, ()))
        fraction = min(have / target["windows"], have_groups / target["groups"], 1.0)
        status = "met" if fraction >= 1.0 else "empty" if have == 0 else "short"
        entry = {"family": family, "action": action, "tier": tier, "windows": have, "groups": have_groups,
                 "synthetic": synthetic.get(key, 0), "real": have - synthetic.get(key, 0),
                 "sources": sorted(sources.get(key, ())), "target_windows": target["windows"],
                 "target_groups": target["groups"], "fraction": round(fraction, 3), "status": status}
        table.append(entry)
        if status != "met":
            work.append({"family": family, "action": action, "tier": tier,
                         "missing_windows": max(0, target["windows"] - have),
                         "missing_groups": max(0, target["groups"] - have_groups)})
    work.sort(key=lambda w: (w["tier"], -w["missing_windows"]))
    extra = sorted({f"{f}/{a}" for f, a in windows} - {f"{c[0]}/{c[1]}" for c in cells()})
    return {"cells": table, "work_list": work, "untargeted_cells": extra,
            "met": sum(e["status"] == "met" for e in table), "total": len(table)}


def heatmap(result: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    families = sorted({c["family"] for c in result["cells"]}, key=["humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine",
                                                                         "kaiju", "floating"].index)
    actions = sorted({c["action"] for c in result["cells"]})
    grid = np.full((len(families), len(actions)), np.nan)
    labels = {}
    for c in result["cells"]:
        i, j = families.index(c["family"]), actions.index(c["action"])
        grid[i, j] = c["fraction"]
        labels[(i, j)] = f"{c['windows']}\n{c['tier']}"
    fig, ax = plt.subplots(figsize=(max(10, len(actions) * 0.55), 1.2 + len(families) * 0.7))
    ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for (i, j), text in labels.items():
        ax.text(j, i, text, ha="center", va="center", fontsize=6)
    ax.set_xticks(range(len(actions)), actions, rotation=70, fontsize=7)
    ax.set_yticks(range(len(families)), families, fontsize=8)
    ax.set_title(f"Coverage against 8A targets: {result['met']} of {result['total']} cells met (number = windows, tier)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def markdown(result: dict, title: str) -> str:
    lines = [f"# Coverage: {title}", "", f"{result['met']} of {result['total']} cells meet their 8A target.", "",
             "| Family | Action | Tier | Windows (real + synthetic) | Groups | Target | Status |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in sorted(result["cells"], key=lambda c: (c["family"], c["tier"], c["action"])):
        lines.append(f"| {c['family']} | {c['action']} | {c['tier']} | {c['windows']} ({c['real']} + {c['synthetic']}) | "
                     f"{c['groups']} | {c['target_windows']} / {c['target_groups']} | {c['status']} |")
    if result["untargeted_cells"]:
        lines += ["", "Cells with data but no target (check the label or the taxonomy): " + ", ".join(result["untargeted_cells"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    RunPaths.require(RUN_ROOT)
    parser = argparse.ArgumentParser(description="Coverage of a curated dataset against data-curation-plan 8A.")
    parser.add_argument("--include-synthetic", type=Path, help="a D6 output folder whose accepted clips also count")
    args = parser.parse_args(argv)
    rows = _rows(RUN_ROOT) + (_synthetic_rows(args.include_synthetic) if args.include_synthetic else [])
    result = compute(rows)
    (RUN_ROOT / "coverage.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (RUN_ROOT / "coverage.md").write_text(markdown(result, RUN_ROOT.name), encoding="utf-8")
    heatmap(result, RUN_ROOT / "coverage.png")
    print(json.dumps({"met": result["met"], "total": result["total"], "work_list": len(result["work_list"])}))
    return 0
