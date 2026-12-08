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
        if (row.get("lineage") or {}).get("synthetic") or (row.get("flags") or {}).get("synthetic"):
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


def _status(run: Path) -> str:
    path = run / "status.json"
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("status", "?")) if path.exists() else "no status"
    except (OSError, ValueError):
        return "unreadable"


def combined(runs: list[Path], out: Path, *, title: str = "all motion datasets") -> dict:
    """One coverage report over several datasets: ``coverage.json``, ``coverage.md``, ``coverage.png`` and a page.

    The page lists each dataset with its rows and review status, every body type's cells against the targets, the held
    items and the persona words. A creature cell's "groups" are rigs, not animators (data plan 11C), so the page says
    how many different reference clips fed each synthetic cell."""
    from collections import Counter

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, datasets = [], []
    for run in runs:
        found = _rows(Path(run))
        datasets.append({"name": Path(run).name, "path": str(run), "rows": len(found), "status": _status(Path(run))})
        rows += found
    result = compute(rows)
    props, personas, references = Counter(), Counter(), defaultdict(set)
    for row in rows:
        for prop in row.get("props") or []:
            props[prop.get("category", "?")] += 1
        for caption in (row.get("text") or {}).get("persona_captions") or []:
            words = caption.split()
            if len(words) > 1:
                personas[words[1].strip(",.").lower()] += 1
        reference = (row.get("lineage") or {}).get("reference")
        if reference:
            references[(row.get("family"), row.get("action"))].add(reference)
    for cell in result["cells"]:
        cell["reference_clips"] = len(references.get((cell["family"], cell["action"]), ()))
    result.update(datasets=datasets, props=dict(props.most_common()), personas=dict(personas.most_common()))
    (out / "coverage.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "coverage.md").write_text(markdown(result, title), encoding="utf-8")
    heatmap(result, out / "coverage.png")
    (out / "index.html").write_text(page(result, title), encoding="utf-8")
    return result


def page(result: dict, title: str) -> str:
    """A self-contained page (the heatmap beside it)."""
    from html import escape

    families = []
    for cell in result["cells"]:
        if cell["family"] not in families:
            families.append(cell["family"])
    out = ["<!doctype html><meta charset='utf-8'>", f"<title>Coverage: {escape(title)}</title>",
           "<style>body{font:14px system-ui,sans-serif;margin:24px;max-width:1100px;color-scheme:light dark}"
           "table{border-collapse:collapse;margin:8px 0 24px}td,th{border:1px solid #8886;padding:3px 8px;text-align:right}"
           "td:first-child,th:first-child{text-align:left}.met{background:#2a72}.short{background:#d902}.empty{background:#d334}"
           "img{max-width:100%}h2{margin-top:28px}</style>",
           f"<h1>Coverage: {escape(title)}</h1>",
           f"<p>{result['met']} of {result['total']} body-type and action cells meet their target "
           "(tier A: 1,000 clips from 20 groups; tier B: 300 from 10).</p>",
           "<h2>Datasets</h2><table><tr><th>Dataset</th><th>Clips</th><th>Status</th></tr>"]
    out += [f"<tr><td>{escape(d['name'])}</td><td>{d['rows']:,}</td><td>{escape(d['status'])}</td></tr>"
            for d in result["datasets"]]
    out.append("</table><h2>Heatmap</h2><img src='coverage.png' alt='coverage heatmap'>")
    for family in families:
        cells = [c for c in result["cells"] if c["family"] == family]
        met = sum(c["status"] == "met" for c in cells)
        out.append(f"<h2>{escape(family)}: {met} of {len(cells)} cells met</h2><table><tr><th>Action</th><th>Tier</th>"
                   "<th>Clips</th><th>Real</th><th>Synthetic</th><th>Groups</th><th>Reference clips</th></tr>")
        for c in sorted(cells, key=lambda c: (c["tier"], c["action"])):
            out.append(f"<tr class='{c['status']}'><td>{escape(c['action'])}</td><td>{c['tier']}</td><td>{c['windows']:,}"
                       f" / {c['target_windows']:,}</td><td>{c['real']:,}</td><td>{c['synthetic']:,}</td>"
                       f"<td>{c['groups']} / {c['target_groups']}</td><td>{c.get('reference_clips', 0) or ''}</td></tr>")
        out.append("</table>")
    for heading, counts in (("Held items (clips)", result.get("props", {})), ("Persona words (captions)", result.get("personas", {}))):
        out.append(f"<h2>{heading}</h2><table><tr><th>Word</th><th>Count</th></tr>")
        out += [f"<tr><td>{escape(k)}</td><td>{v:,}</td></tr>" for k, v in counts.items()]
        out.append("</table>")
    return "\n".join(out)


def combined_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.curation.coverage",
                                     description="One coverage report over several curated datasets.")
    parser.add_argument("runs", nargs="+", type=Path, help="dataset folders (each with a manifest.jsonl)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = combined(args.runs, args.out)
    print(json.dumps({"met": result["met"], "total": result["total"], "rows": sum(d["rows"] for d in result["datasets"]),
                      "page": str(args.out / "index.html")}))
    return 0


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


if __name__ == "__main__":
    raise SystemExit(combined_main())
