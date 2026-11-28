"""What the repair loop tells the 9B when a stage fails (docs/plan.md §2).

The 27 November campaigns gave the optimizer every raw stage metric without saying which were failures, and half its
diagnoses were about numbers cleanup repairs anyway ("1,542 connected components"). This module builds the small,
labelled context instead: where the stage sits, which checks failed with their measured values, which numbers are
normal here, what earlier attempts changed and what that did, and a short list of changes that address the failed
check, taken from ``repair_playbook.toml``.
"""
from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

PLAYBOOK_PATH = Path(__file__).with_name("repair_playbook.toml")


@dataclass(frozen=True)
class Lever:
    stage: str
    check: str
    cause: str
    operations: tuple[str, ...]
    evidence: str = ""
    effect: str = ""
    note: str = ""
    fixed: int = 0
    not_fixed: int = 0

    @property
    def record(self) -> str:
        total = self.fixed + self.not_fixed
        return f"fixed the check {self.fixed} of {total} times in recorded campaigns" if total else "no recorded outcome yet"


@lru_cache(maxsize=4)
def load_playbook(path: str = str(PLAYBOOK_PATH)) -> dict[str, Any]:
    with open(path, "rb") as stream:
        return tomllib.load(stream)


def stage_context(stage_id: str, playbook: dict[str, Any] | None = None) -> dict[str, Any]:
    return dict((playbook or load_playbook()).get("stage", {}).get(stage_id, {}))


def levers_for(stage_id: str, check_id: str, playbook: dict[str, Any] | None = None) -> list[Lever]:
    found = []
    for entry in (playbook or load_playbook()).get("lever", []):
        if entry.get("stage") == stage_id and entry.get("check") == check_id:
            found.append(Lever(
                stage=stage_id, check=check_id, cause=str(entry.get("cause", "")),
                operations=tuple(entry.get("operations", ())), evidence=str(entry.get("evidence", "")),
                effect=str(entry.get("effect", "")), note=str(entry.get("note", "")),
                fixed=int(entry.get("fixed", 0)), not_fixed=int(entry.get("not_fixed", 0)),
            ))
    return found


# Errors that say the software or the machine failed, not the asset. Live, a FileExistsError reached the optimizer,
# which answered with a manifold-policy change; that cannot fix a file that already exists.
_SOFTWARE_ERROR = re.compile(
    r"\b(FileExistsError|FileNotFoundError|PermissionError|IsADirectoryError|NotADirectoryError|JSONDecodeError|"
    r"UnicodeDecodeError|ConnectionError|ConnectionRefusedError|ConnectionResetError|TimeoutError|ReadTimeout|"
    r"KeyError|TypeError|AttributeError|NameError|ImportError|ModuleNotFoundError|IndexError|ZeroDivisionError|"
    r"RecursionError|MemoryError|BrokenPipeError|SyntaxError|ValidationError|StructuredResponseError)\b"
)


def is_software_error(detail: str) -> bool:
    """True when an attempt failed because of the software or machine, so changing the asset's settings cannot help."""
    return bool(_SOFTWARE_ERROR.search(detail or ""))


def read_check_results(path: Path | None) -> list[dict[str, Any]]:
    """The checks of one attempt from its measurements.json or checklist.json, as plain records."""
    if path is None or not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    records = []
    for item in data.get("results", []):
        check = item.get("check") or {}
        records.append({
            "id": str(check.get("id", "")),
            "requirement": str(check.get("description", "")),
            "severity": str(check.get("severity", "")),
            "kind": str(check.get("kind", "")),
            "result": str(item.get("result", "")),
            "detail": str(item.get("detail", ""))[:240],
        })
    return [item for item in records if item["id"]]


def compact_checks(records: list[dict[str, Any]]) -> dict[str, str]:
    return {item["id"]: item["result"] for item in records}


def failed_check_ids(records: list[dict[str, Any]]) -> list[str]:
    return [item["id"] for item in records if item["result"] == "fail" and item["severity"] != "minor"]


def _settings_change(previous: dict[str, Any], current: dict[str, Any]) -> str:
    changes = []
    for key in sorted(set(previous) | set(current)):
        if previous.get(key) == current.get(key):
            continue
        if key == "seed":
            changes.append("new seed")
        else:
            before = previous.get(key, "default")
            changes.append(f"{key} {before}->{current.get(key, 'default')}")
    return ", ".join(changes) or "same settings"


def history_digest(rows: list[dict[str, Any]]) -> list[str]:
    """One line per earlier attempt: what changed and what each failed check did, oldest first."""
    lines: list[str] = []
    previous_settings: dict[str, Any] = {}
    previous_checks: dict[str, str] = {}
    for row in rows:
        iteration = row.get("iteration")
        settings = dict(row.get("applied_overrides") or {})
        change = "first attempt" if not lines else _settings_change(previous_settings, settings)
        if row.get("outcome") in {"failed_to_run", "failed_hard_gate"}:
            lines.append(f"attempt {iteration} ({change}): did not complete")
            continue
        checks = dict(row.get("checks") or {})
        failing = sorted(key for key, value in checks.items() if value == "fail")
        fixed = sorted(key for key, value in previous_checks.items() if value == "fail" and checks.get(key) == "pass")
        broke = sorted(key for key, value in checks.items() if value == "fail" and previous_checks.get(key) == "pass")
        verdict = f"failed {', '.join(failing)}" if failing else (
            "every check passed" if checks else ("passed" if row.get("passed") else "rejected"))
        line = f"attempt {iteration} ({change}): {verdict}"
        if fixed:
            line += f"; fixed {', '.join(fixed)}"
        if broke:
            line += f"; broke {', '.join(broke)}"
        lines.append(line)
        previous_settings, previous_checks = settings, checks or previous_checks
    return lines


def shortlist(
    stage_id: str, failed: list[str], available: list[str], rows: list[dict[str, Any]] | None = None,
    playbook: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """The changes that address the failed checks, best first. A change already tried in this run without fixing its
    check moves to the end; one that is not available here (another stage owns it) is left out."""
    tried_without_fix = set()
    for row in rows or []:
        operation = row.get("operation")
        if operation and row.get("verification") in {"not_fixed", "regressed"}:
            tried_without_fix.add(operation)
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for check in failed:
        for lever in levers_for(stage_id, check, playbook):
            for operation in lever.operations:
                if operation in seen or operation not in available:
                    continue
                seen.add(operation)
                item = {"operation": operation, "for_check": check, "cause": lever.cause, "record": lever.record}
                if lever.effect:
                    item["effect"] = lever.effect
                if lever.note:
                    item["note"] = lever.note
                if operation in tried_without_fix:
                    item["note"] = (item.get("note", "") + " Tried in this run without fixing it.").strip()
                items.append(item)
    items.sort(key=lambda item: item["operation"] in tried_without_fix)
    return items


def owned_elsewhere(stage_id: str, failed: list[str], available: list[str], playbook: dict[str, Any] | None = None) -> list[str]:
    """Changes the playbook names for the failed checks that this stage cannot make (an earlier stage owns them)."""
    others = []
    for check in failed:
        for lever in levers_for(stage_id, check, playbook):
            others.extend(op for op in lever.operations if op not in available and op not in others)
    return others


def failure_card(
    stage_id: str,
    records: list[dict[str, Any]],
    *,
    metrics: dict[str, Any],
    history: list[str],
    upstream: dict[str, Any],
    options: list[dict[str, str]],
    playbook: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The labelled facts the model needs to choose a repair, and nothing it would misread."""
    context = stage_context(stage_id, playbook)
    failed = [item for item in records if item["result"] == "fail" and item["severity"] != "minor"]
    return {
        "stage": stage_id,
        "where_you_are": {
            "this_stage": context.get("role", ""),
            "its_input": context.get("inputs", ""),
            "repaired_later": context.get("repaired_later", ""),
        },
        "failed_checks": [
            {"id": item["id"], "requirement": item["requirement"], "severity": item["severity"],
             "observed": item["detail"]}
            for item in failed
        ],
        "passed_critical_checks": [f"{item['id']}: {item['detail'][:100]}" for item in records
                                   if item["result"] == "pass" and item["severity"] == "critical"][:6],
        "unsettled_checks": [item["id"] for item in records if item["result"] == "unknown"][:6],
        "normal_here_not_defects": [key for key in context.get("not_defects", []) if key in metrics],
        "upstream": upstream,
        "history": history[-4:],
        "options": options,
    }


def verification(target: str | None, before: dict[str, str], after: dict[str, str]) -> str:
    """Did the change fix what it targeted? fixed, not_fixed, regressed (another check broke), or untargeted."""
    if not target:
        return "untargeted"
    broke = [key for key, value in after.items() if value == "fail" and before.get(key) == "pass" and key != target]
    if broke:
        return "regressed"
    return "fixed" if after.get(target) == "pass" else "not_fixed"
