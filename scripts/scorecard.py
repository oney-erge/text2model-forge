"""Score the requirement judge on a labelled set of finished assets (docs/plan.md §5.2).

    python scripts/scorecard.py <set_dir> [--labels labels.json] [--model qwen3.5:9b] [--only KEY]

``set_dir`` holds ``assets.json`` (per asset: ``run_dir``, ``brief``, ``kind``, ``figure``, ``views`` as name -> picture
path, and ``requirements``) and the labels file (per asset: requirement id -> "P", "F" or "U"). The labels are written
by someone other than the judge being scored. Verdicts are cached in ``scorecard.json`` per judge code and model, so
only a changed judge asks again. The defects caught, defects passed and clean answers lost are printed and saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from text2model_forge import mesh_measures, requirement_judge, requirements, studio_requirements
from text2model_forge.asset_judge import evaluate_measured, measured_checks
from text2model_forge.requirement_judge import JudgeContext, RequirementJudge, color_shares, mesh_facts
from text2model_forge.requirements import Requirement, object_noun
from text2model_forge.studio_requirements import RequirementsMixin


def _fingerprint(model: str) -> str:
    digest = hashlib.sha256(model.encode())
    for module in (requirement_judge, requirements, studio_requirements, mesh_measures):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()[:16]


def _judge_asset(judge: RequirementJudge, asset: dict, crops: Path) -> dict:
    rows = [Requirement.model_validate(item) for item in asset["requirements"]]
    views = {name: Path(path) for name, path in asset["views"].items() if Path(path).is_file()}
    glb = next(iter(sorted(Path(asset["run_dir"]).glob("D9_delivery/iteration-*/candidate.glb"))[-1:]), None)
    run = SimpleNamespace(requirements=rows, description=asset["brief"])
    facts: list[str] = []
    known: dict = {}
    if glb is not None:
        values = mesh_measures.measure(glb)
        checks = [evaluate_measured(check, values) for check in measured_checks("D10", asset["brief"])]
        coordinator = SimpleNamespace(_is_posed=lambda _: bool(asset.get("figure")))
        known = {**RequirementsMixin._known_from_measures(coordinator, run, "D10", values),
                 **RequirementsMixin._known_from_checks(run, "D10", checks)}
        facts = mesh_facts(values)
    if "front" in views:
        shares = color_shares(views["front"])
        if shares:
            facts.append(f"the object's main colors in the first picture: {shares}")
    context = JudgeContext("D10", noun=object_noun(asset["brief"]) or "object", asset_kind=asset["kind"],
                           figure=bool(asset.get("figure")), facts=tuple(facts))
    started = time.perf_counter()
    results = {item.requirement_id: item
               for item in judge.judge([item for item in rows if item.id not in known], views, context, crops)}
    results.update(known)
    return {"seconds": round(time.perf_counter() - started, 1),
            "results": {key: {"result": value.result, "method": value.method, "detail": value.detail[:300]}
                        for key, value in results.items()}}


def score(assets: dict, labels: dict, judged: dict) -> tuple[dict, list[str]]:
    counts: Counter = Counter()
    by_kind: dict[str, Counter] = {}
    critical_passed = 0
    misses: list[str] = []
    for key, asset in assets.items():
        if key not in judged or not isinstance(labels.get(key), dict):
            continue
        rows = {item["id"]: item for item in asset["requirements"]}
        for identifier, truth in labels[key].items():
            verdict = judged[key]["results"].get(identifier, {})
            got = verdict.get("result", "missing")
            counts[(truth, got)] += 1
            row = rows.get(identifier, {})
            if truth != "U":
                by_kind.setdefault(row.get("kind", "?"), Counter())["right" if got == {"P": "pass", "F": "fail"}[truth] else "wrong"] += 1
            if truth == "F" and got == "pass" and row.get("severity") == "critical":
                critical_passed += 1
            if truth == "U" or got != {"P": "pass", "F": "fail"}.get(truth):
                misses.append(f"{key} {identifier}: label {truth}, judge {got} ({verdict.get('detail', '')[:150]})")
    summary = {
        "assets": sum(key in judged and isinstance(labels.get(key), dict) for key in assets),
        "defects": {"caught": counts[("F", "fail")], "passed": counts[("F", "pass")],
                    "unsure": counts[("F", "unknown")]},
        "met": {"passed": counts[("P", "pass")], "failed": counts[("P", "fail")], "unsure": counts[("P", "unknown")]},
        "critical_defects_passed": critical_passed,
        "label_unsure": sum(value for (truth, _), value in counts.items() if truth == "U"),
        "right_by_kind": {kind: f"{c['right']}/{c['right'] + c['wrong']}" for kind, c in sorted(by_kind.items())},
        "median_seconds_per_asset": sorted(item["seconds"] for item in judged.values())[len(judged) // 2] if judged else 0,
    }
    return summary, misses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set_dir", type=Path)
    parser.add_argument("--labels", default="labels.json")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--only", help="judge only assets whose name contains this")
    args = parser.parse_args()
    assets = json.loads((args.set_dir / "assets.json").read_text(encoding="utf-8"))
    labels = json.loads((args.set_dir / args.labels).read_text(encoding="utf-8"))
    store = args.set_dir / "scorecard.json"
    cache = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}
    judged = cache.setdefault(_fingerprint(args.model), {})
    judge = RequirementJudge(model=args.model, base_url=args.base_url)
    for key, asset in sorted(assets.items()):
        if key in judged or not isinstance(labels.get(key), dict) or (args.only and args.only not in key):
            continue
        judged[key] = _judge_asset(judge, asset, args.set_dir / "crops" / key.replace("/", "_"))
        store.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print(f"{key}: {judged[key]['seconds']} s", flush=True)
    summary, misses = score(assets, labels, judged)
    report = json.dumps(summary, indent=2) + "\n" + "\n".join(misses) + "\n"
    (args.set_dir / "scorecard.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
