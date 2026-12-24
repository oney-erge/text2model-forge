"""Step 5, review: the mechanical half of the reviewer pass (``docs/data-curation-plan.md`` 6A).

It checks what code can settle, and writes ``review/REVIEW_CHECKS.json`` and ``review/REVIEW_CHECKS.md``:

- 6A.2: no gate metric past its plausibility limit unless the take is rejected; the reference takes read
  inside their expected ranges; body height ``h`` agrees with the motion (4.6);
- 6A.5: every row's ``family`` matches its rig's anatomy (rule 1.12);
- 6A.6: splits: every split has every action, val and test each hold enough groups, no group crosses splits;
- 6A.7: shrinkage against the previous version (rule 1.14);
- 6A.8: status against the verifier (rule 1.13) and files outside the run directory (rule 1.15).

It does not replace the reviewer. Pictures, label meaning (6A.3), rule scope (6A.4) and readers (6A.9)
stay the reviewer's. Run it with ``python -m text2model_forge.learn.curation --run DIR review
[--previous DIR] [--litter-dir DIR]``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec

from .paths import RunPaths

RUN_ROOT: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT
    RUN_ROOT = paths.run_root


# Plan 4.5 v2: the expected ranges on the reference takes, and the plausibility limits.
REFERENCE_TAKES = {
    "Male1_B3_Walk": {"thigh_swing_deg": (30.0, 80.0), "upper_arm_median_deg": (5.0, 30.0)},
    "Male1_A1_Stand": {"knee_above_hip_fraction": (0.0, 0.0), "head_below_hips_fraction": (0.0, 0.0)},
}
PLAUSIBLE = {"thigh_swing_deg": (0.0, 150.0), "upper_arm_median_deg": (0.0, 180.0),
             "knee_above_hip_fraction": (0.0, 1.0), "head_below_hips_fraction": (0.0, 1.0)}
HEIGHT_RATIO = (0.95, 1.10)  # plan 4.6: h against the p95 head height in the take's own motion
ANATOMY_FAMILIES = ("humanoid", "quadruped", "bird", "dragon", "serpent", "marine", "arthropod", "kaiju", "floating",
                    "other")
READY_STATUSES = ("ready_for_review", "ready_for_owner_review", "ready_for_training")
SHRINK_LIMIT = 0.30  # rule 1.14
LITTER_PATTERNS = ("tmp_*", "*.asf", "*.amc", "debug_*.py")


def anatomy_family(spec: ArticulationSpec) -> str:
    """The family a rig's anatomy implies (rule 1.12): :func:`.anatomy.family_from_anatomy`, the one implementation.

    Returns ``unknown`` when only the rig's shape could decide (no usable joint names); those rows go to the
    reviewer with a skeleton overlay.
    """
    from .anatomy import family_from_anatomy

    found = family_from_anatomy(spec)
    return found.family if found.confident else "unknown"


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(run: Path) -> list[dict[str, Any]]:
    path = run / "manifest.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _item(name: str, ok: bool, detail: str, *, level: str = "error", data: Any = None) -> dict[str, Any]:
    return {"check": name, "ok": bool(ok), "level": "ok" if ok else level, "detail": detail, "data": data}


def check_gate(run: Path) -> list[dict[str, Any]]:
    gate = _read_json(run / "gate.json")
    if not isinstance(gate, dict):
        return [_item("6A.2 gate", False, "no gate.json: plan 4.5 runs on every take before windowing")]
    results = gate.get("results", [])
    unflagged = []
    for row in results:
        for metric, (low, high) in PLAUSIBLE.items():
            value = row.get(metric)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            if not low <= float(value) <= high and row.get("ok"):
                unflagged.append(f"{row.get('take_id')}: {metric}={value:.3g}")
    items = [_item("6A.2 plausibility", not unflagged,
                   "every metric inside its plausibility limit, or the take rejected" if not unflagged
                   else f"{len(unflagged)} accepted takes read past a plausibility limit (rule 1.11)",
                   data=unflagged[:20])]
    by_take = {row.get("take_id"): row for row in results}
    for take, expected in REFERENCE_TAKES.items():
        row = by_take.get(take)
        if row is None:
            items.append(_item(f"6A.2 reference {take}", True, "not in this dataset (skipped)", level="info"))
            continue
        outside = [f"{metric}={row.get(metric)!r} not in {low}–{high}" for metric, (low, high) in expected.items()
                   if row.get(metric) is None or not low <= float(row[metric]) <= high]
        items.append(_item(f"6A.2 reference {take}", not outside,
                           "inside the expected ranges" if not outside else "; ".join(outside)))
    return items


def check_height(run: Path, *, per_source: int = 10, seed: int = 1729) -> list[dict[str, Any]]:
    """Plan 4.6: ``h`` (the take's ``rest_height``) against the p95 head height of its own motion."""
    from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions

    converted = run / "converted"
    if not converted.exists():
        return [_item("6A.2 body height", True, "no converted/ directory (skipped)", level="info")]
    rng = random.Random(seed)
    outside, checked = [], 0
    for source_dir in sorted(p for p in converted.iterdir() if p.is_dir()):
        paths = sorted(source_dir.glob("*.npz"))
        for path in rng.sample(paths, min(per_source, len(paths))):
            with np.load(path, allow_pickle=False) as data:
                if not {"spec_json", "joint_ids", "rotations", "root_translation"} <= set(data.files):
                    continue
                spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
                clip = MotionClip(joint_ids=[str(x) for x in data["joint_ids"]], fps=30.0,
                                  rotations=np.asarray(data["rotations"], dtype=np.float64),
                                  root_translation=np.asarray(data["root_translation"], dtype=np.float64))
                measurements = json.loads(str(data["measurements"])) if "measurements" in data.files else {}
            head = [i for i, joint in enumerate(spec.joints) if joint.semantic == "head"]
            height = float(measurements.get("rest_height") or 0.0)
            if not head or height <= 0:
                continue
            positions = joint_positions(clip_world(spec, clip))
            standing = float(np.percentile(positions[:, head[0], 2] - positions[:, :, 2].min(axis=1), 95))
            checked += 1
            ratio = height / standing if standing > 1e-6 else float("inf")
            if not HEIGHT_RATIO[0] <= ratio <= HEIGHT_RATIO[1]:
                outside.append(f"{source_dir.name}/{path.stem}: h/head = {ratio:.3f}")
    return [_item("6A.2 body height", not outside,
                  f"{checked} sampled takes, h within {HEIGHT_RATIO[0]}–{HEIGHT_RATIO[1]} of the head height"
                  if not outside else f"{len(outside)} of {checked} sampled takes outside "
                  f"{HEIGHT_RATIO[0]}–{HEIGHT_RATIO[1]} (plan 4.6)", level="warning", data=outside[:20])]


def check_families(run: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mismatched, unknown, not_anatomy = Counter(), Counter(), Counter()
    cache: dict[str, str] = {}
    for row in rows:
        rig = str(row.get("rig_id") or row.get("file"))
        if rig not in cache:
            with np.load(run / row["file"], allow_pickle=False) as data:
                cache[rig] = anatomy_family(ArticulationSpec.model_validate_json(str(data["spec_json"])))
        anatomy, family = cache[rig], str(row.get("family"))
        if family not in ANATOMY_FAMILIES:
            not_anatomy[(family, anatomy)] += 1
        elif anatomy == "unknown":
            unknown[family] += 1
        elif anatomy != family:
            mismatched[(row.get("source_id"), family, anatomy)] += 1
    items = [_item("6A.5 family = anatomy", not mismatched,
                   "every row's family matches its rig" if not mismatched
                   else f"{sum(mismatched.values())} rows whose family disagrees with the rig (rule 1.12)",
                   data=[f"{s}: family {f}, rig {a}: {n}" for (s, f, a), n in mismatched.most_common(20)])]
    if not_anatomy:
        items.append(_item("6A.5 family field", False,
                           "the family field holds a non-anatomy value (rule 1.12 wants the skeleton family)",
                           level="warning",
                           data=[f"family {f!r} on {a} rigs: {n} rows" for (f, a), n in not_anatomy.items()]))
    if unknown:
        items.append(_item("6A.5 rigs without semantics", False,
                           "anatomy cannot be read from joint names; the reviewer checks skeleton overlays",
                           level="warning", data=dict(unknown)))
    return items


def check_splits(run: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    actions = sorted({str(row.get("action")) for row in rows})
    by_split_action: dict[str, Counter] = defaultdict(Counter)
    groups_by_split: dict[str, set] = defaultdict(set)
    split_of_group: dict[str, set] = defaultdict(set)
    for row in rows:
        split, group = str(row.get("split")), str(row.get("group_id"))
        by_split_action[split][str(row.get("action"))] += 1
        groups_by_split[split].add(group)
        split_of_group[group].add(split)
    crossing = sorted(group for group, splits in split_of_group.items() if len(splits) > 1)
    total_groups = len(split_of_group)
    need = max(math.ceil(0.10 * total_groups), 3)
    items = [_item("6A.6 groups stay in one split", not crossing,
                   "no group crosses splits" if not crossing else f"{len(crossing)} groups cross splits",
                   data=crossing[:20])]
    for split in ("val", "test"):
        have = len(groups_by_split.get(split, ()))
        items.append(_item(f"6A.6 {split} groups", have >= need,
                           f"{have} of {total_groups} groups (needs at least {need})", level="warning"))
    for split in ("train", "val", "test"):
        missing = [action for action in actions if by_split_action[split][action] == 0]
        thin = [f"{action}: {by_split_action[split][action]}" for action in actions
                if 0 < by_split_action[split][action] < 5]
        items.append(_item(f"6A.6 {split} has every action", not missing,
                           "every action present" if not missing else f"missing {missing}",
                           data={"thin (under 5 rows)": thin} if thin else None))
    return items


def check_shrinkage(rows: list[dict[str, Any]], previous: Path | None) -> list[dict[str, Any]]:
    if previous is None:
        return [_item("6A.7 shrinkage", True, "no --previous run given (skipped)", level="info")]
    before = Counter((row.get("source_id"), row.get("action")) for row in _rows(previous))
    after = Counter((row.get("source_id"), row.get("action")) for row in rows)
    drops = []
    for key, count in sorted(before.items(), key=lambda item: str(item[0])):
        now = after.get(key, 0)
        if count and (count - now) / count > SHRINK_LIMIT:
            drops.append(f"{key[0]} {key[1]}: {count} → {now}")
    total_before, total_after = sum(before.values()), sum(after.values())
    shrank = total_before and (total_before - total_after) / total_before > SHRINK_LIMIT
    return [_item("6A.7 shrinkage", not drops and not shrank,
                  f"{total_before} → {total_after} rows" + ("" if not drops else
                  f"; {len(drops)} source/action cells dropped more than 30%: explain each (rule 1.14)"),
                  level="warning", data=drops)]


def check_status(run: Path) -> list[dict[str, Any]]:
    from . import verify

    status = (_read_json(run / "status.json", {}) or {}).get("status")
    verify.configure(RunPaths.of(run))
    try:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            verify_ok = verify.main(["--no-write"]) == 0
    except Exception as error:  # a broken verifier is itself a finding
        return [_item("6A.8 status", False, f"verify_dataset failed to run: {error}")]
    ok = verify_ok or status not in READY_STATUSES
    return [_item("6A.8 status", ok, f"status {status!r}, verifier {'passes' if verify_ok else 'fails'}"
                  + ("" if ok else ": a failing dataset may not be marked ready (rule 1.13)"))]


def check_files(run: Path, litter_dir: Path | None) -> list[dict[str, Any]]:
    report = run / "REPORT.md"
    outside = []
    if report.exists():
        for line in report.read_text(encoding="utf-8").splitlines():
            lowered = line.lower().replace("\\", "/")
            if "appdata/local/temp" in lowered or "/tmp/" in lowered:
                outside.append(line.strip()[:160])
    litter = sorted({path.name for pattern in LITTER_PATTERNS
                     for path in (litter_dir.glob(pattern) if litter_dir else ())})
    return [_item("6A.8 reproduction stays in the run directory", not outside,
                  "REPORT.md names no temp paths" if not outside else "REPORT.md depends on temp paths (rule 1.15)",
                  data=outside[:10]),
            _item("6A.8 no litter", not litter, "nothing left outside the run" if not litter
                  else f"{len(litter)} files in {litter_dir} (rule 1.15)", level="warning", data=litter[:30])]


def run_checks(run: Path, *, previous: Path | None = None, litter_dir: Path | None = None) -> list[dict[str, Any]]:
    rows = _rows(run)
    items = [_item("manifest", bool(rows), f"{len(rows)} rows")]
    if rows:
        items += check_gate(run) + check_height(run) + check_families(run, rows) + check_splits(run, rows)
        items += check_shrinkage(rows, previous) + check_status(run) + check_files(run, litter_dir)
    return items


def _markdown(run: Path, items: list[dict[str, Any]]) -> str:
    mark = {"ok": "pass", "info": "skip", "warning": "**warn**", "error": "**FAIL**"}
    lines = [f"# Mechanical review checks: {run.name}", "",
             "Plan 6A, the checks code can settle. Pictures, label meaning (6A.3), rule scope (6A.4) and readers",
             "(6A.9) are the reviewer's.", "", "| Check | Result | Detail |", "| --- | --- | --- |"]
    for item in items:
        lines.append(f"| {item['check']} | {mark[item['level']]} | {item['detail']} |")
    details = [item for item in items if item.get("data")]
    if details:
        lines += ["", "## Details", ""]
        for item in details:
            lines.append(f"**{item['check']}**")
            lines.append("")
            data = item["data"]
            entries = data.items() if isinstance(data, dict) else enumerate(data)
            for key, value in entries:
                lines.append(f"- {value}" if isinstance(key, int) else f"- {key}: {value}")
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    RunPaths.require(RUN_ROOT)
    parser = argparse.ArgumentParser(description="Mechanical reviewer checks (plan 6A) on one curation run.")
    parser.add_argument("--previous", type=Path, help="the version this dataset replaces, for shrinkage (6A.7)")
    parser.add_argument("--litter-dir", type=Path, help="a folder to scan for left-behind scratch files (1.15)")
    args = parser.parse_args(argv)
    items = run_checks(RUN_ROOT, previous=args.previous, litter_dir=args.litter_dir)
    out = RUN_ROOT / "review"
    out.mkdir(parents=True, exist_ok=True)
    (out / "REVIEW_CHECKS.json").write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")
    (out / "REVIEW_CHECKS.md").write_text(_markdown(RUN_ROOT, items), encoding="utf-8")
    failed = [item for item in items if item["level"] == "error"]
    print(json.dumps({"errors": len(failed), "warnings": sum(item["level"] == "warning" for item in items),
                      "report": str(out / "REVIEW_CHECKS.md")}, indent=2))
    return 1 if failed else 0
