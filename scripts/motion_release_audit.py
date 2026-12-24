"""Compare archived motion exams, dataset index and staged model metadata before publication.

    python scripts/motion_release_audit.py --index PACKAGE/index.jsonl
    python scripts/motion_release_audit.py --t1 RUN --t2 RUN --t3 RUN [--matched FILE] [--staged-model DIR]

All inputs are optional and read-only. Prints JSON. Exit 0 means the audit ran, 2 means bad
or incomplete evidence. The report never authorizes an upload. Run the package's verify.py
separately to check files against its index. No torch import or checkpoint deserialization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fraction(value):
    require(type(value) in (int, float) and 0 <= value <= 1, "expected a fraction in [0, 1]")
    return value


def sha(value):
    require(re.fullmatch("[a-fA-F0-9]{64}", value), "expected a SHA-256 digest")
    return value.lower()


def audit_index(path: Path) -> dict:
    """Count novelty on the package's declared splits. IDs and captions use exact matches."""
    fields = ("source_movement", "rig_id", "caption")
    hashes = ("npz_sha256", "bvh_sha256", "glb_sha256")
    groups = {"train": [], "val": [], "test": []}
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for r in rows:
        require(r["split"] in groups, "unknown split")
        require(all(isinstance(r[k], str) and r[k].strip() for k in (*fields, "family", "action", "id")),
                "missing identity, action or primary caption")
        require(isinstance(r["other_captions"], list)
                and all(isinstance(c, str) and c.strip() for c in r["other_captions"]), "invalid other captions")
        for k in hashes:
            r[k] = sha(r[k])
        groups[r["split"]].append(r)
    require(all(groups.values()), "need train, val and test splits")
    require(len({r["id"] for r in rows}) == len(rows), "duplicate clip ID")
    train, test = groups["train"], groups["test"]
    seen = {k: {r[k] for r in train} for k in fields}
    pairs = {(r["source_movement"], r["rig_id"]) for r in train}
    vocabulary = {c for r in train for c in (r["caption"], *r["other_captions"])}
    cells = Counter((f, a) for f, a, _ in {(r["family"], r["action"], r["source_movement"]) for r in rows})
    cohorts, alternate, novel = Counter(), Counter(), []
    for r in test:
        flags = ["seen" if r[k] in seen[k] else "new" for k in fields]
        cohorts["/".join(flags)] += 1
        if "seen" not in flags:
            novel.append(r)
        if vocabulary.intersection([r["caption"], *r["other_captions"]]):
            flags[-1] = "seen"
        alternate["/".join(flags)] += 1
    overlaps = {}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        overlaps[f"{a}/{b}"] = {k: len({r[k] for r in groups[a]} & {r[k] for r in groups[b]}) for k in hashes}
    return {
        "index_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": {k: len(v) for k, v in groups.items()},
        "distinct": {k: len({r[k] for r in rows}) for k in fields},
        "family_action_cells": len(cells), "single_source_cells": sum(n == 1 for n in cells.values()),
        "cohort_key": "source_movement/rig_id/caption, exact test vs train, excluding validation",
        "primary": cohorts, "any_caption_overlap": alternate,
        "primary_all_new_distinct": {k: len({r[k] for r in novel}) for k in fields},
        "primary_all_new_by_action": Counter(f"{r['family']}/{r['action']}" for r in novel),
        "repeated_primary_caption_rows": sum(r["caption"] in seen["caption"] for r in test),
        "repeated_source_rig_pair_rows": sum((r["source_movement"], r["rig_id"]) in pairs for r in test),
        "distinct_shared_file_digests": overlaps,
        "scope": "Index only. A new ID can share motion ancestry. Model exposure requires the training manifest.",
    }


def audit_t1(run: Path) -> dict:
    path = run / "exam/summary.json"
    reports = read(path)
    selected = [r for r in reports if r["label"] == "best"]
    require(len(selected) == 1, "expected one best T1 evaluation")
    best = selected[0]
    result = {"summary_sha256": digest(path), "weights_sha256": digest(run / "best.pt"),
              "recorded_pass": best["passes"], "evaluations": []}
    for row in reports:
        warrior = row["warrior"]
        require(type(row["passes"]) is bool, "invalid T1 gate")
        result["evaluations"].append({
            "label": row["label"], "held_out_weapon_recall": fraction(row["val"]["statues"]["held_recall"]),
            "sword_recall": fraction(warrior["sword_recall"]) if warrior else None,
            "body_false_rigid": fraction(warrior["body_false_rigid"]) if warrior else None,
            "recorded_pass": row["passes"],
        })
        # The M3 thresholds in forge_motion.t1_d4.GATE, checked without loading torch.
        passed = bool(warrior and warrior["sword_recall"] >= 0.50 and warrior["body_false_rigid"] <= 0.10
                      and row["val"]["statues"]["held_recall"] >= 0.70)
        require(passed == row["passes"], "inconsistent T1 gate for welded statue and validation weapon results")
    return result


def checkpoint_members(path):
    """PyTorch ZIP wrappers can have different root folder names for identical contents."""
    with zipfile.ZipFile(path) as archive:
        members = {}
        for item in archive.infolist():
            name = item.filename.partition("/")[2]
            require(name and name not in members, "missing or duplicate checkpoint member")
            with archive.open(item) as stream:
                members[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        require("data.pkl" in members and any(n.startswith("data/") for n in members), "missing checkpoint data")
        return members


def audit_t2(run: Path, staged: Path | None = None) -> dict:
    metrics = run / "exam/best/release-metrics.json"
    wording = run / "exam/wording-dev.json"
    exam, dev = read(metrics), read(wording)
    seeds = exam["seeds"]
    require(len(set(seeds)) == len(seeds) == 3 and exam["gate_needs"] == 2, "need three distinct sampling seeds")
    require(exam["planted"] is False, "raw exam required before foot planting")
    require(dev["seeds"] == seeds and dev["split"] == "dev" and dev["run"] == run.name and dev["rigs"] is None,
            "need the same run and seeds on the complete development split")
    require(exam["checkpoint"] == "best.pt" and re.fullmatch(r"(best|ema_[0-9]+)\.pt", dev["checkpoint"]),
            "unexpected checkpoint name")
    best = run / "best.pt"
    other = run / dev["checkpoint"]
    require(best == other or checkpoint_members(best) == checkpoint_members(other), "different checkpoint contents")
    manifest = sha(exam["release_cache"]["manifest_sha256"])
    require(manifest == sha(read(run / "meta.json")["manifest_sha256"]), "training and exam manifests differ")
    counts, frozen = defaultdict(Counter), {}
    for case in exam["cases"]:
        samples = case["samples"]
        require([s["seed"] for s in samples] == seeds, "missing or reordered sample")
        scores = [s["pass"] for s in samples]
        require(all(v is None or type(v) is bool for v in scores), "invalid seed result")
        status = "visual review" if None in scores else "pass" if sum(scores) >= 2 else "fail"
        require(case["verdict"] == status, "inconsistent case verdict")
        counts[case["cohort"]][status] += 1
        if case["cohort"] == "frozen D5":
            key = (case["rig"], case["action"])
            require(key not in frozen and type(case["caption_seen_in_train"]) is bool, "invalid frozen case")
            frozen[key] = case["prompt"]
    require(dict(counts) == exam["counts"] and len(frozen) == 52, "incomplete or inconsistent release exam")
    require({"both", "performance", "rig"} <= counts.keys(), "missing holdout cohort")
    groups, passed = defaultdict(set), Counter()
    for row in dev["rows"]:
        key = (row["rig"], row["action"])
        require(key in frozen and row["kind"] in {"frozen", "fresh"}, "unknown wording case")
        require((row["kind"] == "frozen") == (row["prompt"] == frozen[key]), "wrong frozen prompt")
        scores = row["by_seed"]
        require(len(scores) == 3 and all(type(s) is bool for s in scores) and row["passes"] == sum(scores),
                "invalid wording samples")
        group = groups[key, row["kind"]]
        require(row["prompt"] not in group, "duplicate wording case")
        group.add(row["prompt"])
        passed[row["kind"]] += sum(scores) >= 2
    require(all(len(groups[k, "frozen"]) == 1 and len(groups[k, "fresh"]) == 3 for k in frozen),
            "incomplete wording development split")
    for kind, n in (("fresh", 156), ("frozen", 52)):
        require(dev["summary"]["kind"][kind] == {"passed": passed[kind], "sentences": n}, "stale wording summary")
    out = {
        "weights_sha256": digest(best), "wording_weights_sha256": digest(other), "checkpoint_contents_match": True,
        "metrics_sha256": digest(metrics), "wording_sha256": digest(wording),
        "manifest_sha256": manifest, "step": exam["step"], "sampling_seeds": seeds,
        "cohorts": counts,
        "frozen_seen_caption_cases": sum(c["caption_seen_in_train"] for c in exam["cases"] if c["cohort"] == "frozen D5"),
        "fresh_dev": {"passed": passed["fresh"], "cases": 156,
                      "distinct_sentences": len({r["prompt"] for r in dev["rows"] if r["kind"] == "fresh"})},
        "development_bars_met": counts["frozen D5"]["pass"] >= 46 and passed["fresh"] / 156 >= 0.60,
        "scope": "Raw development scores only. Keep visual reviews, confirmation, fallback and owner votes separate.",
    }
    if staged is not None:
        config = read(staged / "config.json")
        out["staging"] = {
            "manifest_matches": sha(config["manifest_sha256"]) == manifest,
            "step_matches": config["checkpoint_step"] == exam["step"],
            "manifest_sha256": config["manifest_sha256"], "step": config["checkpoint_step"],
            "staged_weights_sha256": digest(staged / "model.safetensors"),
            "scope": "Metadata comparison only. Check exported tensors, statistics, examples and scorer separately.",
        }
    return out


def audit_t3(run: Path, matched: Path | None = None) -> dict:
    path = run / "t3_eval.json"
    exam = read(path)
    weights = digest(run / "best.pt")
    pair = exam.get("caption_pairs")
    if matched:
        require(pair is None, "matched pairs already present")
        matches = [v for v in read(matched)["checkpoints"].values() if sha(v["weights_sha256"]) == weights]
        require(len(matches) == 1, "expected one matching T3 checkpoint digest")
        pair = matches[0]
    if pair is not None:
        pair = {k: pair[k] for k in ("wins", "ties", "clips")}
        require(all(type(n) is int and n >= 0 for n in pair.values()) and pair["clips"] > 0
                and pair["wins"] + pair["ties"] <= pair["clips"], "invalid caption pairs")
    require(exam["n_clean_real_mocap"] > 0, "missing clean motion cohort")
    auroc, false_alarms = fraction(exam["test_auroc"]), fraction(exam["false_alarms_clean_real_mocap"])
    return {
        "weights_sha256": weights, "evaluation_sha256": digest(path),
        "test_auroc": auroc, "physical_auroc": fraction(exam["physical_auroc"]) if "physical_auroc" in exam else None,
        "false_alarm_rate": false_alarms, "clean_clips": exam["n_clean_real_mocap"],
        "caption_pairs": pair, "external_matched_sha256": digest(matched) if matched else None,
        "test_bars_met": auroc >= 0.95 and false_alarms <= 0.05,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "t1", "t2", "t3", "matched", "staged-model"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args(argv)
    if not any((args.index, args.t1, args.t2, args.t3)):
        cli.error("supply a package --index or one or more training run folders")
    if (args.matched and not args.t3) or (args.staged_model and not args.t2):
        cli.error("--matched requires --t3 and --staged-model requires --t2")
    report = {"schema_version": 1, "scope": "Offline evidence only. Rights and publication require separate review."}
    try:
        if args.index:
            report["dataset"] = audit_index(args.index)
        if args.t1:
            report["t1"] = audit_t1(args.t1)
        if args.t2:
            report["t2"] = audit_t2(args.t2, args.staged_model)
        if args.t3:
            report["t3"] = audit_t3(args.t3, args.matched)
        print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        cli.error(f"Check the selected archive files. {exc}")


if __name__ == "__main__":
    main()
