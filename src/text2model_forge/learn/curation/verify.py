"""Step 4, verify: the dataset contract check (plan sections 5, 1.13 and 4.5 v2).

Errors block the dataset; warnings are reported. Moved from D1.1's ``verify_dataset.py`` (5 December
2026) without behaviour changes; call ``curation.configure(run_dir)`` first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .paths import RunPaths

# Set by configure().
RUN_ROOT: Path = None  # type: ignore[assignment]
MANIFEST_PATH: Path = None  # type: ignore[assignment]
WINDOWS_DIR: Path = None  # type: ignore[assignment]
CENSUS_PATH: Path = None  # type: ignore[assignment]
GROUPS_PATH: Path = None  # type: ignore[assignment]
SPLITS_PATH: Path = None  # type: ignore[assignment]
DATASET_PATH: Path = None  # type: ignore[assignment]
GATE_PATH: Path = None  # type: ignore[assignment]
GATE_POLICY_PATH: Path = None  # type: ignore[assignment]
GATE_FAILURES_PATH: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT, MANIFEST_PATH, WINDOWS_DIR, CENSUS_PATH, GROUPS_PATH, SPLITS_PATH, DATASET_PATH
    global GATE_PATH, GATE_POLICY_PATH, GATE_FAILURES_PATH
    RUN_ROOT = paths.run_root
    MANIFEST_PATH = paths.manifest
    WINDOWS_DIR = paths.windows
    CENSUS_PATH = RUN_ROOT / "census.json"
    GROUPS_PATH = RUN_ROOT / "groups.json"
    SPLITS_PATH = RUN_ROOT / "splits.json"
    DATASET_PATH = RUN_ROOT / "dataset.json"
    GATE_PATH = RUN_ROOT / "gate.json"
    GATE_POLICY_PATH = RUN_ROOT / "gate_policy.json"
    GATE_FAILURES_PATH = RUN_ROOT / "gate_failures.jsonl"


ACTIONS = ("idle", "walk_in_place", "walk_forward", "march_in_place")
SPLIT_ACTIONS = ("idle", "walk_in_place", "walk_forward")
SPLITS = ("train", "val", "test")
BANNED_SOURCE_TOKENS = ("mixamo", "quaternius")
REQUIRED_ACTIONS_PER_ACTION_GROUP = 3
REQUIRED_FULL_ACTION_GROUPS = 2


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _decode_scalar(value: Any) -> str:
    raw = np.asarray(value).reshape(-1)[0]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _root_index(data: np.lib.npyio.NpzFile) -> int:
    joint_ids = [str(item) for item in np.asarray(data["joint_ids"]).reshape(-1)]
    for idx, joint_id in enumerate(joint_ids):
        if joint_id in {"root", "hips", "hip", "pelvis", "hips_root"}:
            return idx
    spec_text = _decode_scalar(data["spec_json"])
    try:
        spec = json.loads(spec_text)
    except json.JSONDecodeError:
        return 0
    for idx, joint in enumerate(spec.get("joints", [])):
        identifiers = {
            str(joint.get("joint_id", "")),
            str(joint.get("semantic", "")),
            str(joint.get("bone_name", "")),
        }
        if identifiers & {"root", "hips", "hip", "pelvis", "hips_root"}:
            return idx
    return 0


def exam_excluded_hashes(path: Path | None = None) -> set[str]:
    """D5's ``excluded_hashes`` (exam rigs and baseline clips; plan section 11). Empty if D5 is not built yet.

    The exam set lives at ``<data root>/train/exam-set-v1/exam_set.json`` (``FORGE_TRAIN_ROOT``, default
    ``~/t2mf-native``)."""
    import os

    if path is None:
        root = Path(os.environ.get("FORGE_TRAIN_ROOT", Path.home() / "t2mf-native"))
        path = root / "train" / "exam-set-v1" / "exam_set.json"
    data = _read_json(path, {}) or {}
    return {str(h) for h in data.get("excluded_hashes", [])}


def _counter_json(counter: Counter[str] | dict[str, Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _validate_gate(rows: list[dict[str, Any]], errors: list[str], warnings: list[str]) -> set[str]:
    gate = _read_json(GATE_PATH)
    gate_policy = _read_json(GATE_POLICY_PATH)
    if gate is None:
        errors.append("missing gate.json")
    elif not isinstance(gate, dict):
        errors.append("gate.json must be an object")
    gate_by_source = gate.get("by_source") if isinstance(gate, dict) else None
    if not isinstance(gate_by_source, dict) or not gate_by_source:
        errors.append("gate.json has no by_source gate results")
        gate_by_source = {}
    if not GATE_FAILURES_PATH.exists():
        errors.append("missing gate_failures.jsonl")
    if gate_policy is None:
        errors.append("missing gate_policy.json")
        return set()
    if not isinstance(gate_policy, dict):
        errors.append("gate_policy.json must be an object")
        return set()
    allowed_sources = {str(source_id) for source_id in gate_policy.get("allowed_sources", [])}
    stopped_sources: set[str] = set()
    for entry in gate_policy.get("stopped_sources", []):
        if isinstance(entry, dict):
            stopped_sources.add(str(entry.get("source_id", "")))
    if not allowed_sources:
        errors.append("gate_policy.json has no allowed sources")
    if allowed_sources & stopped_sources:
        errors.append(f"sources are both allowed and stopped: {sorted(allowed_sources & stopped_sources)}")
    for source_id, source_gate in gate_by_source.items():
        if not isinstance(source_gate, dict):
            errors.append(f"gate result for source {source_id!r} must be an object")
            continue
        evaluated = int(source_gate.get("evaluated", 0))
        passed = int(source_gate.get("passed", 0))
        failed = int(source_gate.get("failed", 0))
        if evaluated <= 0:
            errors.append(f"gate evaluated no takes for source {source_id!r}")
        if passed + failed != evaluated:
            errors.append(f"gate counts do not add up for source {source_id!r}")
        if failed > 0 and not GATE_FAILURES_PATH.exists():
            errors.append(f"source {source_id!r} has gate failures but gate_failures.jsonl is missing")
        if source_id not in allowed_sources and source_id not in stopped_sources:
            errors.append(f"gate source {source_id!r} is neither allowed nor stopped in gate_policy.json")
        if source_id in allowed_sources and int(source_gate.get("sample_reader_failed", 0)) != 0:
            errors.append(f"allowed source {source_id!r} has a reader-level failure in its gate sample (plan 4.5)")
    # Gate v2: a take that failed the 4.5 checks may not reach the manifest.
    failed_takes = {
        (str(row.get("source_id")), str(row.get("take_id")))
        for row in (gate.get("results", []) if isinstance(gate, dict) else [])
        if not row.get("ok")
    }
    leaked = sorted({str(row.get("take_id")) for row in rows
                     if (str(row.get("source_id", "")), str(row.get("take_id", ""))) in failed_takes})
    if leaked:
        errors.append(f"rows from takes that failed the kinematic gate: {leaked[:10]}")
    row_sources = {str(row.get("source_id", "")) for row in rows}
    for source_id in row_sources:
        if source_id not in allowed_sources:
            errors.append(f"row source {source_id!r} is not allowed by gate_policy.json")
    for source_id in row_sources & stopped_sources:
        errors.append(f"accepted rows exist for stopped source {source_id!r}")
    return allowed_sources


def main(argv: list[str] | None = None) -> int:
    RunPaths.require(RUN_ROOT)
    if argv and "--profile" in argv:   # D2.1's contract (plan 8.0a step 11)
        from . import profile_d21

        result = profile_d21.verify(exam_excluded_hashes())
        print(json.dumps({k: v for k, v in result.items() if k != "errors"} | {"first_errors": result["errors"][:20]}, indent=1))
        return 0 if result["ok"] else 1
    parser = argparse.ArgumentParser(description="Verify t2-loco-data-v1 before owner review.")
    parser.add_argument("--overwrite", action="store_true", help="Write verification artifacts (default).")
    parser.add_argument("--no-write", action="store_true", help="Only print and validate counts.")
    args = parser.parse_args(argv)

    rows = _jsonl(MANIFEST_PATH)
    thresholds = _read_json(RUN_ROOT / "thresholds.json", {})
    errors: list[str] = []
    warnings: list[str] = []
    _validate_gate(rows, errors, warnings)
    by_source: Counter[str] = Counter()
    by_licence: Counter[str] = Counter()
    by_bucket: Counter[str] = Counter()
    by_action: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    by_action_split: Counter[str] = Counter()
    by_derived: Counter[str] = Counter()
    by_mirrored: Counter[str] = Counter()
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_actions: dict[str, set[str]] = defaultdict(set)
    split_actions: dict[str, set[str]] = Counter.__new__(Counter)
    split_actions = defaultdict(set)
    split_group_counts: Counter[str] = Counter()
    native_in_place_by_split: Counter[str] = Counter()
    derived_in_place_by_split: Counter[str] = Counter()
    row_id_to_split: dict[str, str] = {}
    group_to_rows: dict[str, list[str]] = defaultdict(list)
    expected_files: set[str] = set()
    exam_hashes = exam_excluded_hashes()
    if not exam_hashes:
        warnings.append("no D5 exam set found: exam rigs cannot be checked out of this dataset")

    for row in rows:
        row_id = str(row.get("row_id", ""))
        split = str(row.get("split", ""))
        group_id = str(row.get("group_id", ""))
        action = str(row.get("action", ""))
        source_id = str(row.get("source_id", ""))
        file_ref = str(row.get("file", ""))
        if not row_id or not split or not group_id or not action:
            errors.append(f"missing row_id, split, group_id or action in manifest row {row}")
            continue
        if action not in ACTIONS:
            errors.append(f"unexpected action {action!r} for row {row_id}")
        if split not in SPLITS:
            errors.append(f"unexpected split {split!r} for row {row_id}")
        row_id_to_split[row_id] = split
        by_source[source_id] += 1
        by_licence[str(row.get("rights", {}).get("licence"))] += 1
        by_bucket[str(row.get("rights", {}).get("bucket"))] += 1
        by_action[action] += 1
        by_split[split] += 1
        by_action_split[f"{split}:{action}"] += 1
        lineage = row.get("lineage", {})
        derived = lineage.get("derived")
        mirrored = bool(lineage.get("mirrored", False))
        by_derived[str(derived or "")] += 1
        by_mirrored[str(mirrored)] += 1
        group_splits[group_id].add(split)
        group_actions[group_id].add(action)
        group_to_rows[group_id].append(row_id)
        split_actions[split].add(action)
        if action == "walk_in_place" and not mirrored:
            if derived:
                derived_in_place_by_split[split] += 1
            else:
                native_in_place_by_split[split] += 1
        if mirrored and split != "train":
            errors.append(f"mirrored row {row_id} is in {split}, augmentation belongs in train")
        if derived and not mirrored:
            parent = str(lineage.get("parent_row_id") or "")
            if parent and parent in row_id_to_split and row_id_to_split[parent] != split:
                errors.append(f"derived row {row_id} is not in its parent split")
        if source_id in BANNED_SOURCE_TOKENS:
            errors.append(f"banned source {source_id!r} in row {row_id}")
        serialized = json.dumps(row, sort_keys=True).lower()
        for token in BANNED_SOURCE_TOKENS:
            if token in serialized:
                errors.append(f"banned token {token!r} appears in row {row_id}")
        if bool(row.get("rights", {}).get("evaluation_only", False)):
            errors.append(f"evaluation-only row {row_id} is present in accepted manifest")
        if not row.get("rights", {}).get("licence"):
            errors.append(f"missing licence in row {row_id}")
        if not row.get("rights", {}).get("terms_url"):
            errors.append(f"missing terms_url in row {row_id}")
        if not row.get("rights", {}).get("bucket"):
            errors.append(f"missing bucket in row {row_id}")

        if not file_ref:
            errors.append(f"missing file path in row {row_id}")
        else:
            path = RUN_ROOT / file_ref
            expected_files.add(file_ref)
            if not path.exists():
                errors.append(f"missing window file {file_ref} for row {row_id}")
                continue
            expected_sha = str(row.get("file_sha256", ""))
            if not expected_sha:
                errors.append(f"missing file_sha256 for row {row_id}")
            elif _sha256_file(path) != expected_sha:
                errors.append(f"file hash mismatch for row {row_id}")
            if expected_sha in exam_hashes:
                errors.append(f"row {row_id} is a D5 exam clip (section 11): exam data never trains")
            try:
                with np.load(path, allow_pickle=True) as data:
                    if "spec_json" in data and exam_hashes and hashlib.sha256(
                            _decode_scalar(data["spec_json"]).encode("utf-8")).hexdigest() in exam_hashes:
                        errors.append(f"row {row_id} uses a D5 exam rig (section 11): exam rigs never train")
                    for key in ("rotations", "root_translation", "features", "fps"):
                        if key not in data:
                            errors.append(f"missing {key} in {file_ref}")
                            break
                    rotations = np.asarray(data["rotations"], dtype=np.float32)
                    root_translation = np.asarray(data["root_translation"], dtype=np.float32)
                    features = np.asarray(data["features"], dtype=np.float32)
                    if rotations.shape[0] != 60:
                        errors.append(f"{file_ref} rotations frame count {rotations.shape[0]} != 60")
                    if root_translation.shape[0] != 60:
                        errors.append(f"{file_ref} root_translation frame count {root_translation.shape[0]} != 60")
                    if features.shape[0] != 60:
                        errors.append(f"{file_ref} features frame count {features.shape[0]} != 60")
                    if rotations.ndim != 3 or rotations.shape[-1] != 4:
                        errors.append(f"{file_ref} rotations shape {rotations.shape} must be (60, joints, 4)")
                    if root_translation.ndim != 2 or root_translation.shape[-1] != 3:
                        errors.append(f"{file_ref} root_translation shape {root_translation.shape} must be (60, 3)")
                    if not np.isfinite(rotations).all() or not np.isfinite(root_translation).all() or not np.isfinite(features).all():
                        errors.append(f"non-finite arrays in {file_ref}")
                    root_idx = _root_index(data)
                    if features.ndim == 3 and features.shape[1] > root_idx:
                        offset = np.asarray(features[0, root_idx, 6:8], dtype=np.float64)
                    elif features.ndim == 2 and features.shape[1] >= (root_idx + 1) * 12:
                        start = root_idx * 12
                        offset = np.asarray(features[0, start + 6 : start + 8], dtype=np.float64)
                    else:
                        errors.append(f"{file_ref} features shape {features.shape} cannot locate root offset")
                        offset = np.asarray([1.0, 1.0], dtype=np.float64)
                    if np.any(np.abs(offset) > 1e-6):
                        errors.append(f"{file_ref} frame-0 root horizontal offset is not zero: {offset.tolist()}")
            except Exception as exc:
                errors.append(f"failed to verify {file_ref}: {exc}")

    for group_id, splits in group_splits.items():
        if len(splits) > 1:
            errors.append(f"group {group_id} appears in multiple splits: {sorted(splits)}")
    for split in SPLITS:
        missing = [action for action in SPLIT_ACTIONS if action not in split_actions.get(split, set())]
        if missing:
            errors.append(f"split {split} is missing required actions: {missing}")
    for action in SPLIT_ACTIONS:
        groups_for_action = {group_id for group_id, actions in group_actions.items() if action in actions}
        if len(groups_for_action) < REQUIRED_ACTIONS_PER_ACTION_GROUP:
            errors.append(f"action {action} has only {len(groups_for_action)} groups")
    full_action_groups = {group_id for group_id, actions in group_actions.items() if set(SPLIT_ACTIONS).issubset(actions)}
    if len(full_action_groups) < REQUIRED_FULL_ACTION_GROUPS:
        errors.append(f"only {len(full_action_groups)} groups contain all three actions")
    test_all = {
        group_id
        for group_id, splits in group_splits.items()
        if "test" in splits and set(SPLIT_ACTIONS).issubset(group_actions.get(group_id, set()))
    }
    if not test_all:
        errors.append("no test group contains all three actions")
    for split in SPLITS:
        split_group_counts[split] = len({group_id for group_id, splits in group_splits.items() if split in splits})
    if split_group_counts.get("train", 0) <= split_group_counts.get("val", 0) or split_group_counts.get("train", 0) <= split_group_counts.get("test", 0):
        warnings.append("split groups are not clearly train-dominant")
    for action in SPLIT_ACTIONS:
        count = by_action.get(action, 0)
        if count < 100:
            warnings.append(f"action {action} is short of the 100-300 target range with {count} accepted rows")
        elif count > 300:
            warnings.append(f"action {action} has {count} accepted rows, above the 100-300 target range")

    # Plan 7A.4 lifts D1's 50% cap on derived walk_in_place rows: walk_in_place is the root-stripped
    # forward walk, so derived rows are the class. No warning.

    mirror_fraction = thresholds.get("mirrored_train_max_fraction")
    if mirror_fraction is not None:
        train_rows = by_split.get("train", 0)
        mirrored_train_rows = sum(
            1 for row in rows
            if str(row.get("split")) == "train" and bool(row.get("lineage", {}).get("mirrored", False))
        )
        if train_rows and mirrored_train_rows > float(mirror_fraction) * train_rows + 1e-9:
            errors.append(
                f"mirrored train rows exceed {mirror_fraction}: "
                f"mirrored={mirrored_train_rows} train={train_rows}"
            )

    actual_window_files = {path.relative_to(RUN_ROOT).as_posix() for path in WINDOWS_DIR.rglob("*.npz")}
    extra_files = sorted(actual_window_files - expected_files)
    if extra_files:
        errors.append(f"window files without manifest rows: {extra_files}")

    groups_payload = {
        group_id: {
            "row_ids": row_ids,
            "actions": sorted(group_actions[group_id]),
            "split": sorted(group_splits[group_id]),
        }
        for group_id, row_ids in sorted(group_to_rows.items())
    }
    splits_payload = _read_json(SPLITS_PATH, None)
    if splits_payload is None:
        splits_payload = {
            "version": thresholds.get("version"),
            "seed": None,
            "seed_search_count": thresholds.get("split_seed_count"),
            "algorithm": "generated_by_verify_dataset",
            "train": sorted({group_id for group_id, splits in group_splits.items() if "train" in splits}),
            "val": sorted({group_id for group_id, splits in group_splits.items() if "val" in splits}),
            "test": sorted({group_id for group_id, splits in group_splits.items() if "test" in splits}),
            "excluded_hashes": [],
        }
    census = {
        "rows": len(rows),
        "takes": len({str(row.get("take_id")) for row in rows}),
        "groups": len(group_to_rows),
        "by_source": _counter_json(by_source),
        "by_licence": _counter_json(by_licence),
        "by_bucket": _counter_json(by_bucket),
        "by_action": _counter_json(by_action),
        "by_split": _counter_json(by_split),
        "by_action_split": _counter_json(by_action_split),
        "native_vs_derived": _counter_json(by_derived),
        "by_mirrored": _counter_json(by_mirrored),
        "split_group_counts": _counter_json(split_group_counts),
        "native_walk_in_place_by_split": _counter_json(native_in_place_by_split),
        "derived_walk_in_place_by_split": _counter_json(derived_in_place_by_split),
    }
    dataset = {
        "name": RUN_ROOT.name,
        "run_dir": RUN_ROOT.as_posix(),
        "manifest": MANIFEST_PATH.name,
        "windows_dir": WINDOWS_DIR.name,
        "thresholds": (RUN_ROOT / "thresholds.json").name,
        "census": CENSUS_PATH.name,
        "groups": GROUPS_PATH.name,
        "splits": SPLITS_PATH.name,
        "actions": list(ACTIONS),
        "window_frames": 60,
        "fps": 30,
    }
    if not args.no_write:
        _write_json(CENSUS_PATH, census)
        _write_json(GROUPS_PATH, groups_payload)
        if not SPLITS_PATH.exists():
            _write_json(SPLITS_PATH, splits_payload)
        _write_json(DATASET_PATH, dataset)
    written_census = _read_json(CENSUS_PATH)
    if written_census != census:
        errors.append("census.json does not match freshly computed counts")
    if errors:
        print(json.dumps({"ok": False, "errors": errors[:50], "warnings": warnings[:20], "counts": census}, indent=2, sort_keys=True))
        return 1
    print(json.dumps({"ok": True, "warnings": warnings[:20], "counts": census}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
