"""What the repair loop tells the 9B when a stage fails (docs/plan.md §2).

The 27 November campaigns gave the optimizer every raw stage metric without saying which were failures, and half its
diagnoses were about numbers cleanup repairs anyway ("1,542 connected components"). This module builds the small,
labelled context instead: where the stage sits, which checks failed with their measured values, which numbers are
normal here, what earlier attempts changed and what that did, and a short list of changes that address the failed
check, taken from ``repair_playbook.toml``, each with what it actually did in saved runs
(``repair_outcomes.json``, written by ``scripts/curate_playbook.py``).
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
OUTCOMES_PATH = Path(__file__).with_name("repair_outcomes.json")


@dataclass(frozen=True)
class Lever:
    stage: str
    check: str
    cause: str
    operations: tuple[str, ...]
    evidence: str = ""
    effect: str = ""
    note: str = ""


@lru_cache(maxsize=4)
def load_playbook(path: str = str(PLAYBOOK_PATH)) -> dict[str, Any]:
    with open(path, "rb") as stream:
        return tomllib.load(stream)


@lru_cache(maxsize=4)
def load_outcomes(path: str = str(OUTCOMES_PATH)) -> dict[tuple[str, str, str], dict[str, Any]]:
    """(stage, check, change) -> what that change did to that check in saved runs; empty when none were curated."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {(item["stage"], item["check"], item["operation"]): item for item in data.get("entries", [])}


def record_text(stage_id: str, check_id: str, operation: str,
                outcomes: dict[tuple[str, str, str], dict[str, Any]] | None = None) -> str:
    """What this change did to this check before, with a plain retry as the baseline it has to beat."""
    outcomes = load_outcomes() if outcomes is None else outcomes

    def counted(name: str) -> tuple[int, int] | None:
        item = outcomes.get((stage_id, check_id, name))
        if not item:
            return None
        total = item["fixed"] + item["not_fixed"] + item.get("regressed", 0)
        return (item["fixed"], total) if total else None

    mine = counted(operation)
    text = f"fixed the check {mine[0]} of {mine[1]} times in recorded runs" if mine else "no recorded outcome yet"
    if mine and (item := outcomes[(stage_id, check_id, operation)]).get("median_seconds"):
        text += f", about {item['median_seconds']} s per try"
    baseline = counted("retry")
    if baseline:
        text += f" (retrying without a change: {baseline[0]} of {baseline[1]})"
    return text


def skills_for(check_ids: list[str], playbook: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """The skills that handle any of the failed checks, in the words the failure card shows."""
    found = []
    for skill in (playbook or load_playbook()).get("skill", []):
        handles = set(skill.get("handles", []))
        if any(handles & set(_check_names(check)) for check in check_ids):
            found.append({key: str(skill.get(key, "")) for key in ("name", "evidence", "verification", "cost")})
    return found


def stage_context(stage_id: str, playbook: dict[str, Any] | None = None) -> dict[str, Any]:
    return dict((playbook or load_playbook()).get("stage", {}).get(stage_id, {}))


def _check_names(check_id: str) -> tuple[str, ...]:
    """The playbook names a check can be listed under. A requirement (``req_<kind>_...``) and a concept count
    (``count_<part>``) differ per brief, so they are listed by kind."""
    if check_id.startswith("req_"):
        kind = check_id.split("_")[1]
        return (check_id, f"requirement:{kind}", "requirement:any")
    if check_id.startswith("count_"):
        return (check_id, "requirement:count", "requirement:any")
    return (check_id,)


def levers_for(stage_id: str, check_id: str, playbook: dict[str, Any] | None = None) -> list[Lever]:
    entries = (playbook or load_playbook()).get("lever", [])
    name = next((name for name in _check_names(check_id)
                 if any(e.get("stage") == stage_id and e.get("check") == name for e in entries)), check_id)
    found = []
    for entry in entries:
        if entry.get("stage") == stage_id and entry.get("check") == name:
            found.append(Lever(
                stage=stage_id, check=check_id, cause=str(entry.get("cause", "")),
                operations=tuple(entry.get("operations", ())), evidence=str(entry.get("evidence", "")),
                effect=str(entry.get("effect", "")), note=str(entry.get("note", "")),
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
            "method": str(item.get("method", "")),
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
    completed: dict[int, dict[str, Any]] = {}
    last_complete: dict[str, Any] = {}
    for row in rows:
        iteration = row.get("iteration")
        parent_iteration = row.get("parent_iteration")
        has_recorded_parent = "parent_iteration" in row and bool(row.get("operation"))
        parent = completed.get(parent_iteration, {}) if has_recorded_parent else last_complete
        previous_checks = parent.get("checks") or {}
        previous_observations = parent.get("observations") or {}
        settings = dict(row.get("applied_overrides") or {})
        change = "first attempt" if not lines else _settings_change(parent.get("applied_overrides") or {}, settings)
        if parent_iteration is not None:
            change = f"parent attempt {parent_iteration}, {change}"
        if row.get("outcome") in {"failed_to_run", "failed_hard_gate"}:
            lines.append(f"attempt {iteration} ({change}): did not complete")
            continue
        checks = dict(row.get("checks") or {})
        failing = sorted(key for key, value in checks.items() if value == "fail")
        fixed = sorted(key for key, value in previous_checks.items() if value == "fail" and checks.get(key) == "pass")
        broke = sorted(key for key, value in checks.items() if value == "fail" and previous_checks.get(key) == "pass")
        unknown = sorted(key for key, value in checks.items() if value == "unknown")
        verdict = "passed" if row.get("passed") else "rejected"
        if checks:
            findings = []
            if failing:
                findings.append("failed " + ", ".join(failing))
            if unknown:
                findings.append("unknown: " + ", ".join(unknown))
            verdict = "; ".join(findings) or "every check passed"
        line = f"attempt {iteration} ({change}): {verdict}"
        if fixed:
            line += f"; fixed {', '.join(fixed)}"
        if broke:
            line += f"; broke {', '.join(broke)}"
        target = row.get("target_check")
        observations = row.get("observations") or {}
        if target and row.get("operation"):
            line += f"; {row['operation']} targeted {target}"
            if target in previous_observations and target in observations:
                comparison = "parent to candidate" if parent_iteration is not None else "successive observations"
                line += f" ({comparison}: {previous_observations[target]} -> {observations[target]})"
        lines.append(line)
        if iteration is not None:
            completed[iteration] = row
        last_complete = row
    return lines


def shortlist(
    stage_id: str, failed: list[str], available: list[str], rows: list[dict[str, Any]] | None = None,
    playbook: dict[str, Any] | None = None, outcomes: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """The changes that address the failed checks, best first. A change already tried in this run without fixing its
    check moves to the end; one that is not available here (another stage owns it) is left out."""
    tried_without_fix: set[tuple[str, str]] = set()
    for row in rows or []:
        operation = row.get("operation")
        if operation and row.get("verification") in {"not_fixed", "regressed"}:
            tried_without_fix.add((row.get("target_check") or "", operation))
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for check in failed:
        for lever in levers_for(stage_id, check, playbook):
            for operation in lever.operations:
                if (check, operation) in seen or operation not in available:
                    continue
                seen.add((check, operation))
                item = {"operation": operation, "for_check": check, "cause": lever.cause,
                        "record": record_text(stage_id, check, operation, outcomes)}
                if lever.effect:
                    item["effect"] = lever.effect
                if lever.note:
                    item["note"] = lever.note
                if (check, operation) in tried_without_fix or ("", operation) in tried_without_fix:
                    item["note"] = (item.get("note", "") + " Tried in this run without fixing it.").strip()
                items.append(item)
    items.sort(key=lambda item: (item["for_check"], item["operation"]) in tried_without_fix
               or ("", item["operation"]) in tried_without_fix)
    return items


def owned_elsewhere(stage_id: str, failed: list[str], available: list[str], playbook: dict[str, Any] | None = None) -> list[str]:
    """Changes the playbook names for the failed checks that this stage cannot make (an earlier stage owns them)."""
    others = []
    for check in failed:
        for lever in levers_for(stage_id, check, playbook):
            others.extend(op for op in lever.operations if op not in available and op not in others)
    return others


_ROUTE_FALLBACK = (["every part separate and clearly visible, none hidden behind another"],
                   ["a part hidden behind another part"])


def has_route_wording(stage_id: str, check_id: str, playbook: dict[str, Any] | None = None) -> bool:
    """Whether the playbook words a redraw for this check specifically."""
    return any(entry.get("stage") == stage_id and entry.get("check") == check_id and entry.get("show")
               for entry in (playbook or load_playbook()).get("lever", []))


def route_wording(stage_id: str, check_id: str, playbook: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """What a concept redrawn for this failed check must show and avoid, from the playbook's route entry."""
    for entry in (playbook or load_playbook()).get("lever", []):
        if entry.get("stage") == stage_id and entry.get("check") == check_id and entry.get("show"):
            return {"concept_show": [str(item) for item in entry["show"]][:3],
                    "concept_avoid": [str(item) for item in entry.get("avoid", [])][:3]}
    return {"concept_show": list(_ROUTE_FALLBACK[0]), "concept_avoid": list(_ROUTE_FALLBACK[1])}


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
        "skills": skills_for([item["id"] for item in failed], playbook),
        "options": options,
    }


def verification(target: str | None, before: dict[str, str], after: dict[str, str]) -> str:
    """Verify the named failure and previously passing checks on the selected parent and candidate."""
    if not target:
        return "untargeted"
    protected = [key for key, value in before.items() if value == "pass"]
    if any(after.get(key) == "fail" for key in protected):
        return "regressed"
    if before.get(target) != "fail" or after.get(target) not in {"fail", "pass"}:
        return "inconclusive"
    if after[target] == "fail":
        return "not_fixed"
    if any(after.get(key) != "pass" for key in protected):
        return "inconclusive"
    return "fixed"
