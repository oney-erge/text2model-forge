"""Judge an asset check by check instead of asking one vague "would you ship it?".

1. The brief becomes typed checks (a leg count, a round seat, no floating pieces, a wooden surface), each critical,
   major or minor.
2. Checks a measurement can answer are answered in code (``mesh_measures``), which does not tire or flatter.
3. The rest go to the vision model one at a time, with only the pictures that matter, observation before answer,
   and "cant_tell" allowed. Critical visual checks are asked twice in a different view order; disagreement counts
   as not knowing.
4. A failed critical or major check rejects; an unknown required check is uncertain.

On the clean-machine runs the single-question judge approved stools with four legs for three and torn sheets between
the legs; the measurements catch both.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from .localdeploy import LocalDeployStructuredClient
from .mesh_measures import Measurements
from .schemas import StrictModel

Severity = Literal["critical", "major", "minor"]
Result = Literal["pass", "fail", "unknown"]

_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "single": 1,
            "twin": 2, "pair": 2}
_SUPPORT_WORDS = r"(?:legs?|legged|feet|supports?|posts?)"
_THIN_BY_DESIGN = re.compile(
    r"\b(net|chain|rope|wire|string|cloth|fabric|banner|flag|sail|wing|blade|cape|leaf|leaves|paper|fence|railing)\w*", re.I)


class Check(StrictModel):
    id: str
    kind: Literal["measured", "visual"]
    severity: Severity
    description: str
    measure: str | None = None
    expected: str | int | float | bool | None = None
    question: str | None = None
    views: list[str] = Field(default_factory=list)


class CheckResult(StrictModel):
    check: Check
    result: Result
    detail: str
    confidence: float = Field(ge=0, le=1)


class JudgeReport(StrictModel):
    verdict: Literal["pass", "reject", "uncertain"]
    confidence: float = Field(ge=0, le=1)
    results: list[CheckResult]

    def issues(self) -> list[str]:
        return [f"{item.check.description}: {item.detail}" for item in self.results if item.result != "pass"]


def _count(text: str) -> int | None:
    match = re.search(rf"\b(\d+|{'|'.join(_NUMBERS)})[\s-]*(?:{_SUPPORT_WORDS})\b", text, re.I)
    if not match:
        return None
    word = match.group(1).lower()
    return int(word) if word.isdigit() else _NUMBERS[word]


def build_checklist(
    brief: str, *, materials: list[str] | None = None, features: list[str] | None = None,
    max_triangles: int | None = None,
) -> list[Check]:
    """Typed checks from the brief. Deterministic, so the same brief is always judged the same way."""
    text = " ".join([brief, *(features or [])])
    checks: list[Check] = []

    def measured(identifier: str, severity: Severity, description: str, measure: str, expected: Any = None) -> None:
        checks.append(Check(id=identifier, kind="measured", severity=severity, description=description,
                            measure=measure, expected=expected))

    count = _count(text)
    if count is not None:
        measured("supports", "critical", f"stands on exactly {count} legs or supports", "supports", count)
    has_top = bool(re.search(r"\b(seat|table|tabletop|stool|chair|bench|top|desk)\b", text, re.I))
    if has_top:
        measured("seat_present", "critical", "has a solid seat or top surface", "seat_present")
        measured("upright", "critical", "stands the right way up", "upright")
        if re.search(r"\bround(?:ed)?\s+(?:\w+\s+){0,2}(seat|top|table)", text, re.I) or re.search(r"\bround stool\b", text, re.I):
            measured("seat_shape", "major", "the seat or top is round", "roundness", "round")
        elif re.search(r"\bsquare\s+(?:\w+\s+){0,2}(seat|top|table)", text, re.I):
            measured("seat_shape", "major", "the seat or top is square", "roundness", "square")
    measured("floating", "critical", "no pieces float apart from the model", "floating")
    measured("holes", "major", "the surface has no holes", "holes")
    if not _THIN_BY_DESIGN.search(text):
        measured("sheets", "critical", "no thin sheets or webs between parts", "sheets")
        measured("strands", "major", "no thin stray strands", "strands")
    if max_triangles:
        measured("budget", "minor", f"at most {max_triangles:,} triangles", "budget", int(max_triangles))

    wanted = [item for item in (materials or []) if item.strip()]
    if wanted:
        checks.append(Check(
            id="material", kind="visual", severity="major", views=["quarter", "front"],
            description=f"the surface looks like {', '.join(wanted)}",
            question=(f"Does the visible surface look like {', '.join(wanted)}? "
                      "Consider material appearance. If the views do not provide enough evidence, answer cant_tell."),
        ))
    color = re.search(r"\b(blue|red|green|yellow|orange|purple|brown|tan|black|white|gray|grey)\b", text, re.I)
    if color:
        checks.append(Check(
            id="palette", kind="visual", severity="major", views=["quarter", "front"],
            description=f"the surface has the requested {color.group(1)} color",
            question=f"Is the predominant surface color {color.group(1)}? Ignore background and lighting.",
        ))
    if re.search(r"\b(grain|grained|textured|texture)\b", " ".join([text, *wanted]), re.I):
        checks.append(Check(
            id="texture", kind="visual", severity="major", views=["quarter", "front"],
            description="the requested surface texture is visible",
            question=(f"The request is: {text}. Materials: {', '.join(wanted) or 'unspecified'}. "
                      "Is the requested surface texture or grain visibly present? Answer cant_tell if the view is too small."),
        ))
    checks.append(Check(
        id="concept_parts", kind="visual", severity="major", views=["concept", "quarter", "front"],
        description="no major part of the concept is missing or added",
        # Every question is phrased so that "yes" means pass. An earlier version asked "is a part missing?" and then
        # "answer yes only if it matches", and a correct "no" counted as a failure.
        question=("The first picture is the approved concept; the others are renders of the model from different "
                  "angles. Compare only whether major components are present or absent. Ignore surface color, "
                  "texture, and changes in silhouette caused by "
                  "viewpoint. Does the model have the same major parts, without a clearly missing or extra part? "
                  "If a part may be hidden, answer cant_tell."),
    ))
    return checks


def evaluate_measured(check: Check, m: Measurements) -> CheckResult:
    def done(passed: bool | None, detail: str) -> CheckResult:
        result: Result = "unknown" if passed is None else ("pass" if passed else "fail")
        return CheckResult(check=check, result=result, detail=detail, confidence=0.99 if passed is not None else 0.0)

    if check.measure == "supports":
        if m.supports == 0:
            return done(None, "no supports could be found near the ground")
        return done(m.supports == check.expected, f"measured {m.supports} supports at ground level")
    if check.measure == "floating":
        return done(m.floating_pieces == 0, f"{m.floating_pieces} floating pieces")
    if check.measure == "sheets":
        return done(m.sheet_regions == 0, f"{m.sheet_regions} thin sheet-like regions")
    if check.measure == "strands":
        if m.strand_regions == 0 and m.ambiguous_strand_regions:
            return done(None, f"{m.ambiguous_strand_regions} ambiguous small thin regions may be corners or strands")
        return done(m.strand_regions == 0, f"{m.strand_regions} thin strand-like regions")
    if check.measure == "holes":
        return done(m.open_edges == 0, f"{m.open_edges} open edges")
    if check.measure == "seat_present":
        return done(m.top_surface_ratio >= 0.6, f"flat top covers {m.top_surface_ratio:.0%} of the top outline")
    if check.measure == "upright":
        return done(m.top_regions <= 1 and m.top_surface_ratio >= 0.6,
                    f"{m.top_regions} separate regions near the top, flat top {m.top_surface_ratio:.0%}")
    if check.measure == "roundness":
        if m.top_roundness is None:
            return done(None, "the top outline could not be measured")
        round_ = m.top_roundness < 0.9
        return done(round_ == (check.expected == "round"), f"top outline fill {m.top_roundness} (circle 0.79, square 1.0)")
    if check.measure == "budget":
        return done(m.triangles <= int(check.expected or 0), f"{m.triangles:,} triangles")
    return done(None, f"unknown measurement {check.measure}")


class VisualAnswer(StrictModel):
    # Field order is generation order: the model describes before it decides.
    seen: str = Field(max_length=400)
    answer: Literal["yes", "no", "cant_tell"]
    confidence: float = Field(ge=0, le=100)


def _visual_messages(check: Check, images: list[tuple[str, Path]], image_content: Callable[[Path], dict]) -> list[dict]:
    names = ", ".join(name for name, _ in images)
    text = (
        "You are inspecting renders of a finished 3D model. The pictures, in order, are: " + names + ".\n"
        f"Question: {check.question}\n"
        "First write what you see that matters to this question, then answer yes, no, or cant_tell. "
        "Do not assume the model is correct."
    )
    return [{"role": "user", "content": [{"type": "text", "text": text}, *[image_content(path) for _, path in images]]}]


class ChecklistJudge:
    def __init__(
        self, *, model: str, base_url: str = "http://127.0.0.1:11434/v1", client: LocalDeployStructuredClient | None = None,
        image_edge: int = 768, ask_twice: bool = True, image_content: Callable[[Path], dict] | None = None,
        reasoning_effort: str | None = "none", max_tokens: int = 1200,
    ) -> None:
        # Hidden reasoning off by default: a narrow question about what is visible does not need it, and a thinking
        # model otherwise spends the whole token budget before answering.
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.model = model
        self.client = client or LocalDeployStructuredClient(base_url=base_url, timeout_seconds=600)
        self.ask_twice = ask_twice
        if image_content is None:
            from .studio_qwen import _image_content

            image_content = lambda path: _image_content(path, max_edge=image_edge)  # noqa: E731
        self.image_content = image_content

    def _ask(self, check: Check, images: list[tuple[str, Path]]) -> VisualAnswer:
        return self.client.request(
            model=self.model, messages=_visual_messages(check, images, self.image_content), response_model=VisualAnswer,
            max_attempts=2, temperature=0.0, max_tokens=self.max_tokens, reasoning_effort=self.reasoning_effort,
        )

    def visual(self, check: Check, views: dict[str, Path]) -> CheckResult:
        missing = [name for name in check.views if name not in views or not views[name].is_file()]
        if missing:
            return CheckResult(check=check, result="unknown", detail=f"missing views: {', '.join(missing)}", confidence=0.0)
        images = [(name, views[name]) for name in check.views]
        if not images:
            return CheckResult(check=check, result="unknown", detail="no pictures for this check", confidence=0.0)
        try:
            answers = [self._ask(check, images)]
            if self.ask_twice and check.severity != "minor" and len(images) > 1:
                answers.append(self._ask(check, [images[0], *reversed(images[1:])] if images[0][0] == "concept"
                                          else list(reversed(images))))
        except Exception as exc:  # an unanswered check is unknown, never a pass
            return CheckResult(check=check, result="unknown", detail=f"the reviewer did not answer: {exc}"[:300], confidence=0.0)
        values = {answer.answer for answer in answers}
        confidence = min(a.confidence / 100 if a.confidence > 1 else a.confidence for a in answers)
        detail = " / ".join(f"{a.answer}: {a.seen}" for a in answers)
        if values == {"yes"}:
            return CheckResult(check=check, result="pass", detail=detail, confidence=confidence)
        if values == {"no"}:
            return CheckResult(check=check, result="fail", detail=detail, confidence=confidence)
        return CheckResult(check=check, result="unknown", detail=f"not sure ({' / '.join(sorted(values))}): {detail}"[:400],
                           confidence=confidence)

    def judge(self, checks: list[Check], measurements: Measurements | None, views: dict[str, Path]) -> JudgeReport:
        results: list[CheckResult] = []
        for check in checks:
            if check.kind == "measured":
                results.append(evaluate_measured(check, measurements) if measurements is not None else
                               CheckResult(check=check, result="unknown", detail="no mesh to measure", confidence=0.0))
        # A measured critical or major failure already decides; skip the model calls then.
        decided = any(r.result == "fail" and r.check.severity != "minor" for r in results)
        for check in checks:
            if check.kind == "visual" and not decided:
                results.append(self.visual(check, views))
        return verdict(results)


def verdict(results: list[CheckResult]) -> JudgeReport:
    failed = [r for r in results if r.result == "fail" and r.check.severity != "minor"]
    unknown = [r for r in results if r.result == "unknown" and r.check.severity != "minor"]
    if failed:
        return JudgeReport(verdict="reject", confidence=max(r.confidence for r in failed), results=results)
    if unknown or not results:
        return JudgeReport(verdict="uncertain", confidence=0.0, results=results)
    answered = [r.confidence for r in results if r.result == "pass"]
    return JudgeReport(verdict="pass", confidence=min(answered) if answered else 0.0, results=results)
