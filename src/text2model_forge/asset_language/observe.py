"""Compare one saved D7 director request with the intended sequence, without playing the clip."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .program import CHECKS, Program, Rate

# These are candidate action labels. An idle clip alone cannot prove that the feet stopped.
_LABEL = {"walk": "walk_forward", "stop": "idle", "wait": "idle", "swing": "attack_strike"}


class _Step(BaseModel):
    """Projection of D7 read/steps entries. Ignore source-specific recipe and capture metadata."""

    model_config = ConfigDict(strict=True, extra="ignore")
    action: str | None = None
    times: int | None = Field(default=None, ge=1, le=5)
    style: str | None = None
    made: bool | None = None
    shows: str | None = None
    target: str | None = None
    rate: Rate | None = None


class _Request(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    name: str | None = None
    text: str | None = None
    read: list[_Step] | None = Field(default=None, max_length=16)
    steps: list[_Step] | None = Field(default=None, max_length=16)
    complete: bool | None = None
    checks: dict[str, bool | None] | None = None
    error: str | None = None


def compare(program: Program, request: dict) -> dict:
    """Report mismatches and missing observations. A clean comparison still needs exported motion checks."""
    findings: list[dict] = []

    def note(
        code: str, expected, observed, phase: str | None = None, severity: Literal["unknown", "mismatch"] = "mismatch"
    ) -> None:
        findings.append(
            {"phase": phase, "code": code, "expected": expected, "observed": observed, "severity": severity}
        )

    def check(code: str, expected, observed, phase: str | None = None) -> None:
        if observed is None:
            note(code + "_unverified", expected, None, phase, "unknown")
        elif observed != expected:
            note(code, expected, observed, phase)

    try:
        record = _Request.model_validate(request)
    except ValidationError as exc:
        record = _Request()
        note("malformed_evidence", "D7 request", [list(e["loc"]) for e in exc.errors()], severity="unknown")
    check("complete", True, record.complete)
    if not record.text or not record.text.strip():
        note("request_unverified", "original words", None, severity="unknown")
    if record.error:
        note("request_error", "no execution error", "error recorded")
    checks = record.checks or {}
    for name in sorted({"smooth", "no_glitch", "no_penetration"} | checks.keys()):
        check("check." + name, True, checks.get(name))

    expected = [_LABEL.get(p.action, p.action) for p in program.phases]

    def expand(source: str, rows: list[_Step] | None) -> list[_Step]:
        if rows is None:
            note(source + "_unverified", "ordered steps", None, severity="unknown")
            return []
        expanded = []
        for i, row in enumerate(rows):
            if row.times is None:
                note(source + "_repeat_unverified", "repeat count", {"index": i}, severity="unknown")
            expanded.extend([row] * (row.times or 1))
        if len(expanded) != len(expected):
            note(source + ("_missing" if len(expanded) < len(expected) else "_extra"), len(expected), len(expanded))
            if any((s.times or 1) > 1 for s in rows):
                note(source + "_repeat", expected, [s.times for s in rows])
        labels = [s.action if source == "read" else s.shows for s in expanded]
        if labels != expected and Counter(labels) == Counter(expected):
            note(source + "_order", expected, labels)
        return expanded

    read, executed = expand("read", record.read), expand("steps", record.steps)
    for i, phase in enumerate(program.phases):
        intended = read[i] if i < len(read) else None
        if intended:
            check("reader_action", expected[i], intended.action, phase.id)
            if intended.target is not None:
                check("reader_target", phase.target, intended.target, phase.id)
        if i >= len(executed):
            if record.steps is not None:
                note("missing_step", expected[i], None, phase.id)
            continue
        step = executed[i]
        check("made", True, step.made, phase.id)
        check("action", expected[i], step.shows, phase.id)
        if step.action and step.action != expected[i] and step.action != step.shows:
            note("planned_action", expected[i], step.action, phase.id)
        check("target", phase.target, step.target, phase.id)
        if phase.rate != 1 or step.rate is not None:
            check("rate", phase.rate, step.rate, phase.id)
        if intended and intended.style:
            check("style", intended.style, step.style, phase.id)
        # Phase.words carries free text. Equal style labels do not prove a manner was performed.
        if step.style and step.style != "neutral" and (not intended or intended.style in (None, step.style)):
            note("style_unverified", phase.words, step.style, phase.id, "unknown")

    status = (
        "mismatch"
        if any(f["severity"] == "mismatch" for f in findings)
        else ("unknown" if findings else "needs_motion_measurements")
    )
    return {
        "revision": program.revision,
        "request": record.name,
        "words": record.text,
        "status": status,
        "findings": findings,
        "performance_verified": False,
        "inspect": [
            {
                "phase": p.id,
                "words": p.words,
                "target": p.target,
                "seconds": p.seconds / p.rate,
                "rate": p.rate,
                "checks": list(CHECKS[p.action]),
            }
            for p in program.phases
        ],
    }
