"""A one-minute test for the AI judge: labelled cases, check-by-check scores, every model call kept.

Cases live in folders with a ``cases.json``: ``{name: {mesh, brief, labels, concept?}}``. Each mesh is rendered once
with the production renderer (and cached), then any number of strategies and models judge it:

* ``checklist`` -- measured checks plus narrow visual questions (``asset_judge``), hidden reasoning off;
* ``checklist_think`` -- the same with the model's reasoning on;
* ``holistic``  -- the single "would you ship it?" review D10 used before;
* ``holistic_matched`` -- the same review with the checklist's front and quarter views;
* ``measured``  -- measurements only, no model.

The numbers that matter are critical defects approved and clean assets rejected.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from . import trace
from .asset_judge import Check, ChecklistJudge, build_checklist, verdict
from .env_snapshot import _http_json
from .mesh_measures import measure
from .paths import resource_root

VIEWS = ("front", "right", "back", "left", "quarter", "bottom")
SMOKE = ("good3", "good3_stretchers", "legs4", "sheet", "strands", "floating_chunk", "no_seat", "wrong_colour")


def load_cases(folders: list[Path]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for folder in folders:
        folder = Path(folder)
        for name, case in json.loads((folder / "cases.json").read_text(encoding="utf-8-sig")).items():
            if name in cases:
                raise ValueError(f"duplicate case name: {name}")
            case = {**case, "mesh": str(folder / case["mesh"])}
            if case.get("concept"):
                case["concept"] = str(folder / case["concept"])
            cases[name] = case
    return cases


def render_case(name: str, mesh: Path, out: Path, blender_command: list[str]) -> dict[str, Path]:
    """The six judge views, rendered once with the pipeline's own Blender worker."""
    folder = out / "renders" / name
    paths = {view: folder / f"source_{view}.png" for view in VIEWS}
    digest = hashlib.sha256()
    for path in (mesh, resource_root() / "adapters" / "blender_worker.py",
                 resource_root() / "adapters" / "render_glb_diagnostic.py"):
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    executable = Path(blender_command[0])
    executable_stat = executable.stat() if executable.is_file() else None
    digest.update(json.dumps({"command": blender_command,
                              "executable_size": executable_stat.st_size if executable_stat else None,
                              "executable_mtime_ns": executable_stat.st_mtime_ns if executable_stat else None,
                              "size": 768, "materials": True,
                              "judge_views": True, "views": VIEWS}, sort_keys=True).encode())
    cache_key = digest.hexdigest()
    key_path = folder / "render.sha256"
    if (key_path.is_file() and key_path.read_text(encoding="utf-8") == cache_key
            and all(path.is_file() for path in paths.values())):
        return paths
    folder.mkdir(parents=True, exist_ok=True)
    key_path.unlink(missing_ok=True)
    for path in paths.values():
        path.unlink(missing_ok=True)
    request = folder / "request.json"
    request.write_text(json.dumps({
        "job_id": f"judge-{name}", "operation_id": "blender.render_diagnostics", "input_paths": {"mesh": str(mesh)},
        "output_directory": str(folder), "parameters": {"render_size": 768, "render_materials": True, "judge_views": True},
    }), encoding="utf-8")
    completed = subprocess.run(
        [*blender_command, "--request", str(request), "--response", str(folder / "response.json")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
    )
    trace.record_marked_lines(completed.stdout)
    if completed.returncode != 0 or not all(path.is_file() for path in paths.values()):
        raise RuntimeError(f"rendering {name} failed: {(completed.stdout + completed.stderr)[-1500:]}")
    key_path.write_text(cache_key, encoding="utf-8")
    return paths


def _board(views: dict[str, Path], out: Path, names: tuple[str, ...] = ("front", "right", "back", "left")) -> Path:
    board = Image.new("RGB", (360 * len(names), 480), (18, 22, 28))
    draw = ImageDraw.Draw(board)
    for index, name in enumerate(names):
        x = 8 + index * 360
        board.paste(Image.open(views[name]).convert("RGB").resize((344, 344)), (x, 82))
        draw.text((x, 20), "source_" + name, fill=(230, 230, 230))
    board.save(out)
    return out


def _holistic(model: str, url: str, spec: Any, stage: Any, concept: Path | None, board: Path) -> tuple[str, float, list]:
    from .studio_qwen import StudioQwen

    review = StudioQwen(model=model, base_url=url, timeout_seconds=600).review_delivery(spec, stage, concept, board, {})
    return ("pass" if review.hard_requirements_satisfied else "reject"), review.confidence, []


def _truth(labels: dict[str, Any], checks: list[Check]) -> dict[str, bool]:
    """Score labeled observations against the actual requested checks."""
    expected = {check.id: check.expected for check in checks}
    truth = {}
    for check, label in (("floating", "floating"), ("sheets", "sheets"), ("strands", "strands"), ("holes", "hole")):
        if label in labels:
            truth[check] = not labels[label]
    if "seat" in labels and "upright" in labels:
        truth["seat_present"] = labels["seat"] != "none" and labels["upright"]
    if "upright" in labels:
        truth["upright"] = labels["upright"]
    if "material_ok" in labels:
        truth["material"] = labels["material_ok"]
    if "supports" in expected and "legs" in labels:
        truth["supports"] = labels["legs"] == expected["supports"]
    if "seat_shape" in expected and "seat" in labels:
        truth["seat_shape"] = labels["seat"] == expected["seat_shape"]
    return truth


def _spec_and_stage(spec_path: Path | None) -> tuple[Any, Any]:
    from .studio_models import StudioAssetSpec, StudioStageState

    data = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    return StudioAssetSpec.model_validate(data), StudioStageState(
        stage_id="D10", label="Runtime validation", gate_required=True, iteration=1
    )


def run_bench(
    *, case_folders: list[Path], out: Path, strategies: list[str], models: list[str], blender_command: list[str],
    url: str = "http://127.0.0.1:11434/v1", spec_path: Path | None = None, subset: str = "full",
    progress: Callable[[str], None] = print, resume: bool = False,
) -> dict[str, Any]:
    available = {"checklist", "checklist_think", "measured", "holistic", "holistic_matched"}
    unknown = set(strategies) - available
    if unknown:
        raise ValueError(f"unknown judge strategies: {', '.join(sorted(unknown))}")
    if any(strategy in {"holistic", "holistic_matched"} for strategy in strategies) and spec_path is None:
        raise ValueError("holistic strategies require --spec")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(case_folders)
    if subset == "smoke":
        cases = {name: case for name, case in cases.items() if name in SMOKE or case.get("source") == "real"}
    inputs = []
    for folder in case_folders:
        inputs.append(Path(folder) / "cases.json")
    for case in cases.values():
        inputs.append(Path(case["mesh"]))
        if case.get("concept"):
            inputs.append(Path(case["concept"]))
    if spec_path:
        inputs.append(Path(spec_path))
    inputs.extend([Path(__file__), Path(__file__).with_name("asset_judge.py"),
                   Path(__file__).with_name("mesh_measures.py"),
                   resource_root() / "adapters" / "blender_worker.py",
                   resource_root() / "adapters" / "render_glb_diagnostic.py"])
    fingerprint = hashlib.sha256()
    for path in inputs:
        fingerprint.update(str(path.resolve()).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                fingerprint.update(block)
    executable = Path(blender_command[0])
    executable_stat = executable.stat() if executable.is_file() else None
    model_root = url.rstrip("/")
    if model_root.endswith("/v1"):
        model_root = model_root[:-3]
    tags = _http_json(model_root + "/api/tags") if any(s != "measured" for s in strategies) else None
    installed = {item.get("name"): item for item in (tags or {}).get("models", [])}
    model_info = {
        model: {"digest": installed.get(model, {}).get("digest"),
                "details": installed.get(model, {}).get("details")}
        for model in models
    }
    fingerprint.update(json.dumps({"strategies": strategies, "models": models, "url": url,
                                   "model_info": model_info,
                                   "subset": subset, "blender": blender_command,
                                   "blender_size": executable_stat.st_size if executable_stat else None,
                                   "blender_mtime_ns": executable_stat.st_mtime_ns if executable_stat else None},
                                  sort_keys=True).encode())
    manifest_path = out / "bench-input.sha256"
    results_path = out / "results.jsonl"
    rows: list[dict[str, Any]] = []
    if resume:
        if not manifest_path.is_file() or manifest_path.read_text(encoding="utf-8") != fingerprint.hexdigest():
            raise ValueError("cannot resume: benchmark inputs or configuration changed")
        if results_path.is_file():
            content = results_path.read_text(encoding="utf-8")
            lines = content.splitlines()
            needs_repair = bool(content) and not content.endswith("\n")
            for index, line in enumerate(lines):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        if index != len(lines) - 1:
                            raise
                        needs_repair = True
            if needs_repair:
                repaired = results_path.with_suffix(".recovered")
                repaired.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                repaired.replace(results_path)
    else:
        if results_path.exists() or manifest_path.exists():
            raise FileExistsError(f"benchmark results already exist in {out}; use --resume or a new output folder")
        manifest_path.write_text(fingerprint.hexdigest(), encoding="utf-8")
        (out / "models.json").write_text(json.dumps(model_info, indent=2) + "\n", encoding="utf-8")
        results_path.write_text("", encoding="utf-8")
    completed_cases = {(row["strategy"], row["model"], row["case"]) for row in rows}
    with trace.activate(out / "trace.jsonl"):
        rendered: dict[str, dict[str, Path]] = {}
        for name, case in cases.items():
            rendered[name] = render_case(name, Path(case["mesh"]), out, blender_command)
        progress(f"rendered {len(rendered)} cases")
        for strategy in strategies:
            for model in (models if strategy != "measured" else ["-"]):
                for name, case in cases.items():
                    if (strategy, model, name) in completed_cases:
                        continue
                    started = time.perf_counter()
                    views = dict(rendered[name])
                    materials = case.get("materials", ["wood"] if "wood" in case["brief"].lower() else [])
                    concept = Path(case["concept"]) if case.get("concept") else None
                    if concept:
                        views["concept"] = concept
                    results: list[Any] = []
                    error = None
                    with trace.span("bench", name, strategy=strategy, model=model) as span:
                        if strategy in {"holistic", "holistic_matched"}:
                            spec, stage = _spec_and_stage(spec_path)
                            board_names = ("front", "quarter") if strategy == "holistic_matched" else ("front", "right", "back", "left")
                            board = _board(views, out / "renders" / name / f"{strategy}-board.png", board_names)
                            try:
                                outcome, confidence, results = _holistic(model, url, spec, stage, concept, board)
                            except Exception as exc:
                                outcome, confidence = "uncertain", 0.0
                                error = f"{type(exc).__name__}: {exc}"[:500]
                                span["failed"] = error
                        else:
                            checks = build_checklist(case["brief"], materials=materials,
                                                     features=case.get("features", []))
                            measurements = measure(Path(case["mesh"]))
                            if strategy == "measured":
                                report = verdict([r for r in ChecklistJudge(model="-", image_content=lambda p: {})
                                                  .judge([c for c in checks if c.kind == "measured"], measurements, {}).results])
                            else:
                                options = {"reasoning_effort": None, "max_tokens": 6000} if strategy == "checklist_think" else {}
                                report = ChecklistJudge(model=model, base_url=url, **options).judge(checks, measurements, views)
                            outcome, confidence, results = report.verdict, report.confidence, report.results
                        span["verdict"] = outcome
                    seconds = time.perf_counter() - started
                    labels = case["labels"]
                    if strategy in {"holistic", "holistic_matched"}:
                        checks = build_checklist(case["brief"], materials=materials,
                                                 features=case.get("features", []))
                    truth = _truth(labels, checks)
                    checks_scored = {
                        item.check.id: {"result": item.result, "correct": item.result == ("pass" if truth[item.check.id] else "fail"),
                                        "kind": item.check.kind, "detail": item.detail,
                                        "expected": "pass" if truth[item.check.id] else "fail"}
                        for item in results if item.check.id in truth
                    }
                    row = {
                        "case": name, "strategy": strategy, "model": model, "verdict": outcome, "confidence": confidence,
                        "defective": bool(labels["defective"]), "source": case.get("source", "synthetic"),
                        "seconds": round(seconds, 2), "checks": checks_scored,
                        "infrastructure_error": error,
                        "unscored_checks": {item.check.id: {"result": item.result, "detail": item.detail}
                                            for item in results if item.check.id not in truth},
                        "skipped_checks": [check.id for check in checks
                                           if check.id not in {item.check.id for item in results}],
                        "issues": [f"{r.check.id}: {r.result} ({r.detail[:160]})" for r in results if r.result != "pass"],
                    }
                    rows.append(row)
                    with results_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    mark = ("?  " if outcome == "uncertain" else
                            "OK " if (outcome == "pass") != row["defective"] else "BAD")
                    progress(f"{mark} {strategy:9s} {model:22s} {name:18s} -> {outcome:9s} {seconds:6.1f}s")
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(format_summary(summary), encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary["configurations"][0]) if summary["configurations"] else [])
        writer.writeheader()
        writer.writerows(summary["configurations"])
    return summary


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["strategy"], row["model"])].append(row)
    configurations = []
    per_check: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    check_outcomes: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"pass": 0, "fail": 0, "unknown": 0})
    )
    by_source: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"cases": 0, "defects_approved": 0, "clean_rejected": 0, "uncertain": 0})
    )
    for (strategy, model), items in grouped.items():
        bad = [r for r in items if r["defective"]]
        good = [r for r in items if not r["defective"]]
        configurations.append({
            "strategy": strategy, "model": model, "cases": len(items),
            "defects_approved": sum(r["verdict"] == "pass" for r in bad), "defective_cases": len(bad),
            "defects_rejected": sum(r["verdict"] == "reject" for r in bad),
            "defects_uncertain": sum(r["verdict"] == "uncertain" for r in bad),
            "clean_rejected": sum(r["verdict"] == "reject" for r in good), "clean_cases": len(good),
            "clean_uncertain": sum(r["verdict"] == "uncertain" for r in good),
            "uncertain": sum(r["verdict"] == "uncertain" for r in items),
            "infrastructure_errors": sum(bool(r.get("infrastructure_error")) for r in items),
            "seconds_per_case": round(sum(r["seconds"] for r in items) / len(items), 2),
        })
        for row in items:
            source = by_source[f"{strategy} / {model}"][row["source"]]
            source["cases"] += 1
            source["defects_approved"] += int(row["defective"] and row["verdict"] == "pass")
            source["clean_rejected"] += int(not row["defective"] and row["verdict"] == "reject")
            source["uncertain"] += int(row["verdict"] == "uncertain")
            for check, scored in row["checks"].items():
                per_check[f"{strategy} / {model}"][check].append(scored["correct"])
                check_outcomes[f"{strategy} / {model}"][check][scored["result"]] += 1
    return {
        "configurations": configurations,
        "per_check": {name: {check: f"{sum(v)}/{len(v)}" for check, v in sorted(checks.items())}
                      for name, checks in per_check.items()},
        "check_outcomes": {name: dict(checks) for name, checks in check_outcomes.items()},
        "by_source": {name: dict(sources) for name, sources in by_source.items()},
        "missed": [{"strategy": r["strategy"], "model": r["model"], "case": r["case"], "verdict": r["verdict"],
                    "issues": r["issues"][:4]} for r in rows
                   if r["verdict"] != "uncertain" and (r["verdict"] == "pass") == r["defective"]],
    }


def format_summary(summary: dict[str, Any]) -> str:
    lines = ["| strategy | model | defects approved | clean rejected | uncertain | s/case |", "|---|---|---|---|---|---|"]
    for item in summary["configurations"]:
        lines.append(f"| {item['strategy']} | {item['model']} | {item['defects_approved']}/{item['defective_cases']} | "
                     f"{item['clean_rejected']}/{item['clean_cases']} | {item['uncertain']} | {item['seconds_per_case']} |")
    lines.append("")
    for name, checks in summary["per_check"].items():
        lines.append(f"**{name}** per check: " + ", ".join(f"{check} {score}" for check, score in checks.items()))
        outcomes = summary.get("check_outcomes", {}).get(name, {})
        lines.append("Uncertain answers: " + ", ".join(f"{check} {counts['unknown']}" for check, counts in outcomes.items()))
    return "\n".join(lines) + "\n"


def default_blender_command() -> list[str]:
    """The configured Blender worker command (``config.local.toml``)."""
    from .config import load_local_config, worker_binding

    config = load_local_config()
    binding = worker_binding(config, "blender") if config else None
    if binding is None:
        raise RuntimeError("no Blender worker configured; pass --blender")
    return [str(item) for item in binding.command_prefix]


def blender_command_for(executable: str) -> list[str]:
    return [executable, "--background", "--factory-startup", "--offline-mode", "--python-exit-code", "23",
            "--python", str(resource_root() / "adapters" / "blender_worker.py"), "--"]
