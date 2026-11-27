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
    # "count": the model counts and code compares with ``expected``; "yes_no": "yes" means pass; "floor": a dedicated
    # schema whose field name carries the question (the generic one read perspective as a short leg).
    answer: Literal["yes_no", "count", "floor"] = "yes_no"


# Parts a brief can ask for by number. The key is the singular used in check ids and prompts.
_PARTS = {
    "leg": r"legs?|legged", "wheel": r"wheels?|wheeled", "drawer": r"drawers?", "handle": r"handles?",
    "blade": r"blades?|bladed", "door": r"doors?", "spike": r"spikes?|spiked", "horn": r"horns?|horned",
    "rung": r"rungs?", "shelf": r"shelf|shelves",
}
_PLURAL = {"shelf": "shelves"}


def requested_counts(text: str) -> dict[str, int]:
    """``{"leg": 3}`` for "a three-legged stool"; a part named with two different numbers is left out."""
    found: dict[str, set[int]] = {}
    for part, pattern in _PARTS.items():
        for match in re.finditer(rf"\b(\d+|{'|'.join(_NUMBERS)})[\s-]+(?:\w+[\s-]+)?(?:{pattern})\b", text, re.I):
            word = match.group(1).lower()
            found.setdefault(part, set()).add(int(word) if word.isdigit() else _NUMBERS[word])
    return {part: values.pop() for part, values in found.items() if len(values) == 1}


def _count_question(part: str) -> str:
    plural = _PLURAL.get(part, part + "s")
    return (
        f"How many {plural} does the object have? Count every one, including a {part} partly hidden behind another "
        "part. First describe each one and where it is, then give the number."
    )


# Asked about the lower part of the picture only. On 28 labelled images this accepted every correct three-legged
# concept (rings and stretchers included) and let one barely-visible fourth leg through; asking "how many legs" of the
# whole picture counted four on four of the correct three-legged ones.
_FEET_QUESTION = (
    "This is the lower part of an object. How many separate leg ends stand on the floor? A crossbar, ring or footrest "
    "is not a leg and does not touch the floor. Include a leg partly hidden behind another. Describe each foot's "
    "position, then give the number."
)
# 13 of 13 labelled concepts with the answer field below; the generic yes/no schema read a leg farther from the camera
# as one that stops short.
_STUB_QUESTION = (
    "Is there any leg, post or stub that hangs down from the seat but ends above the floor without touching it? "
    "Describe each leg-like part and where it ends. Answer every_leg_reaches_floor 'no' if there is such a part."
)
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def lower_part(image: Path, cutout: Path, out: Path, *, start: float = 0.45) -> Path:
    """The lower part of the subject (from ``start`` of its height), cropped using the cutout's alpha."""
    from PIL import Image

    with Image.open(cutout) as keyed:
        box = keyed.convert("RGBA").getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
    with Image.open(image) as source:
        picture = source.convert("RGB")
    if box is None:
        box = (0, 0, picture.width, picture.height)
    left, top, right, bottom = box
    pad = max(8, picture.width // 40)
    out.parent.mkdir(parents=True, exist_ok=True)
    picture.crop((max(0, left - pad), int(top + start * (bottom - top)), min(picture.width, right + pad),
                  min(picture.height, bottom + pad))).save(out)
    return out


def requirement_prompt(checks: list["Check"]) -> str:
    """Words for the front of the image prompt that make the generator more likely to draw the counted parts.

    Measured on Z-Image Turbo: the brief's "three-legged" drew four legs on 8 of 8 seeds; the tripod wording below
    drew three on 6 of 8.
    """
    phrases = []
    for check in checks:
        if check.answer != "count":
            continue
        part, number = check.id.removeprefix("count_"), int(check.expected)
        plural = _PLURAL.get(part, part + "s")
        if part == "leg" and number == 3:
            phrases.append("A tripod with exactly three legs: three splayed legs set in a triangle, one leg toward the "
                           "camera and two behind it.")
        else:
            word = _NUMBER_WORDS.get(number, str(number))
            phrases.append(f"Exactly {word} {part if number == 1 else plural}, all {word} clearly visible and separate.")
    return " ".join(phrases)


def build_concept_checks(brief: str, *, features: list[str] | None = None) -> list[Check]:
    """What a concept picture must show before any 3D work is spent on it. The written brief wins over the picture."""
    text = " ".join([brief, *(features or [])])
    checks = [
        Check(
            id=f"count_{part}", kind="visual", severity="critical", answer="count", expected=number,
            views=["concept_lower" if part == "leg" else "concept"],
            description=f"has exactly {number} {_PLURAL.get(part, part + 's') if number != 1 else part}",
            question=_FEET_QUESTION if part == "leg" else _count_question(part),
        )
        for part, number in requested_counts(text).items()
    ]
    if "leg" in requested_counts(text):
        checks.append(Check(
            id="legs_reach", kind="visual", severity="critical", views=["concept"], answer="floor",
            description="every leg reaches the floor", question=_STUB_QUESTION,
        ))
    checks.append(Check(
        id="single_object", kind="visual", severity="critical", views=["concept"],
        description="shows exactly one object",
        question="Does the picture show exactly one object, not several copies, several views or a collage?",
    ))
    if re.search(r"\bround(?:ed)?\s+(?:\w+\s+){0,2}(seat|top|table)\b|\bround stool\b", text, re.I):
        checks.append(Check(
            id="seat_shape", kind="visual", severity="major", views=["concept"],
            description="the seat or top is round", question="Is the seat or top surface round (a disc, not square)?",
        ))
    return checks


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

    # The top measurements look at the highest surface, so they apply only where that is the seat or table top; on a
    # chair it is the backrest.
    has_top = bool(re.search(r"\b(stool|table|tabletop|bench|desk)\b", text, re.I)) and not re.search(
        r"\b(chair|armchair|throne|backrest|back)\b", text, re.I)
    count = _count(text)
    if count is not None:
        measured("supports", "critical", f"stands on exactly {count} legs or supports", "supports", count)
        if has_top:
            # "Three-legged" is also broken by a fourth leg that stops in mid-air, which ground counts cannot see.
            measured("hanging", "critical", "no leg or post ends above the floor", "hanging")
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


# What each stage's mesh can be held to. A raw reconstruction has thousands of specks and small holes that cleanup
# removes, so D2 judges only what cleanup cannot fix.
STAGE_MEASURES: dict[str, frozenset[str]] = {
    "D2": frozenset({"supports", "hanging", "seat_present", "upright", "seat_shape", "sheets"}),
    "D3": frozenset({"supports", "hanging", "seat_present", "upright", "seat_shape", "sheets", "strands", "floating",
                     "holes"}),
    "D10": frozenset({"supports", "hanging", "seat_present", "upright", "seat_shape", "sheets", "strands", "floating",
                      "holes", "budget"}),
}


def measured_checks(stage_id: str, brief: str, *, features: list[str] | None = None,
                    max_triangles: int | None = None, ignore: frozenset[str] = frozenset()) -> list[Check]:
    allowed = STAGE_MEASURES.get(stage_id, frozenset())
    return [check for check in build_checklist(brief, features=features, max_triangles=max_triangles)
            if check.kind == "measured" and check.id in allowed and check.id not in ignore]


def evaluate_measured(check: Check, m: Measurements) -> CheckResult:
    def done(passed: bool | None, detail: str) -> CheckResult:
        result: Result = "unknown" if passed is None else ("pass" if passed else "fail")
        return CheckResult(check=check, result=result, detail=detail, confidence=0.99 if passed is not None else 0.0)

    if check.measure == "supports":
        if m.supports == 0:
            return done(None, "no supports could be found near the ground")
        return done(m.supports == check.expected, f"measured {m.supports} supports at ground level")
    if check.measure == "hanging":
        if m.supports == 0:
            return done(None, "no supports could be found near the ground")
        return done(m.hanging_parts == 0, f"{m.hanging_parts} leg-like parts above the floor beyond the {m.supports} that reach it")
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


class FloorAnswer(StrictModel):
    observation: str = Field(max_length=600)
    every_leg_reaches_floor: Literal["yes", "no", "cant_tell"]


class CountAnswer(StrictModel):
    seen: str = Field(max_length=600)
    count: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=100)


def _confidence(value: float) -> float:
    return value / 100 if value > 1 else value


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
        if check.answer == "count":
            return self._counted(check, images)
        if check.answer == "floor":
            return self._floor(check, images)
        try:
            answers = [self._ask(check, images)]
            if self.ask_twice and check.severity != "minor" and len(images) > 1:
                answers.append(self._ask(check, [images[0], *reversed(images[1:])] if images[0][0] == "concept"
                                          else list(reversed(images))))
        except Exception as exc:  # an unanswered check is unknown, never a pass
            return CheckResult(check=check, result="unknown", detail=f"the reviewer did not answer: {exc}"[:300], confidence=0.0)
        values = {answer.answer for answer in answers}
        confidence = min(_confidence(a.confidence) for a in answers)
        detail = " / ".join(f"{a.answer}: {a.seen}" for a in answers)
        if values == {"yes"}:
            return CheckResult(check=check, result="pass", detail=detail, confidence=confidence)
        if values == {"no"}:
            return CheckResult(check=check, result="fail", detail=detail, confidence=confidence)
        return CheckResult(check=check, result="unknown", detail=f"not sure ({' / '.join(sorted(values))}): {detail}"[:400],
                           confidence=confidence)

    def _floor(self, check: Check, images: list[tuple[str, Path]]) -> CheckResult:
        messages = [{"role": "user", "content": [{"type": "text", "text": check.question},
                                                  *[self.image_content(path) for _, path in images]]}]
        try:
            answer = self.client.request(
                model=self.model, messages=messages, response_model=FloorAnswer, max_attempts=2, temperature=0.0,
                max_tokens=self.max_tokens, reasoning_effort=self.reasoning_effort,
            )
        except Exception as exc:
            return CheckResult(check=check, result="unknown", detail=f"the reviewer did not answer: {exc}"[:300], confidence=0.0)
        value = answer.every_leg_reaches_floor
        result: Result = "pass" if value == "yes" else "fail" if value == "no" else "unknown"
        return CheckResult(check=check, result=result, detail=answer.observation[:600], confidence=0.9 if value != "cant_tell" else 0.0)

    def _counted(self, check: Check, images: list[tuple[str, Path]]) -> CheckResult:
        text = f"Look at the picture. {check.question}"
        messages = [{"role": "user", "content": [{"type": "text", "text": text},
                                                  *[self.image_content(path) for _, path in images]]}]
        try:
            answer = self.client.request(
                model=self.model, messages=messages, response_model=CountAnswer, max_attempts=2, temperature=0.0,
                max_tokens=self.max_tokens, reasoning_effort=self.reasoning_effort,
            )
        except Exception as exc:
            return CheckResult(check=check, result="unknown", detail=f"the reviewer did not answer: {exc}"[:300], confidence=0.0)
        result: Result = "pass" if answer.count == check.expected else "fail"
        return CheckResult(check=check, result=result, detail=f"counted {answer.count}: {answer.seen}"[:600],
                           confidence=_confidence(answer.confidence))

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
