"""The user's requirements, carried from the brief to the exported file (docs/plan.md §5).

D0 turns the brief into typed requirements: a part ("shield"), a count ("three legs"), a material, a color, which side
something is on, a shape, a state ("closed lid"), something that must be absent, or a style. The local model extracts
them and must quote the brief's own words for each, so it cannot invent one; code adds the ones it can derive without a
model (counts, sided equipment). Every stage that can show a requirement judges it (``requirement_judge``), a
measurement answers it where one can, and a failure names the stage that can change it.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import Field

from .schemas import StrictModel

# studio_models imports these contracts, so the counting words are imported from asset_judge only where used
# (asset_judge loads the mesh libraries).
Severity = Literal["critical", "major", "minor"]
# "single" and "attached" are system rows code adds to every checklist.
Kind = Literal["part", "count", "material", "color", "placement", "shape", "state", "absent", "style", "single",
               "attached"]
# Where something is. left/right of a figure are its own hands; for an object, the viewer's sides.
Position = Literal["left", "right", "front", "back", "top", "bottom", "middle", "end", "inside", "around", "none"]
Side = Position
Result = Literal["pass", "fail", "unknown"]
_POSITION_WORDS = {"left": "left", "right": "right", "front": "front", "back": "back", "rear": "back", "top": "top",
                   "bottom": "bottom", "middle": "middle", "end": "end", "inside": "inside", "around": "around"}
_SHADES = {"dark", "light", "pale", "deep", "bright"}

MAX_REQUIREMENTS = 16
# States that change what the object is and can be seen on its shape. Other "states" are surface qualities ("worn",
# "weathered", "dented"): a stool judged "not worn" lost its two best concepts, and the bare 3D shape cannot show wear.
_FUNCTIONAL_STATES = {"closed", "open", "shut", "sealed", "lit", "unlit", "folded", "unfolded", "raised", "lowered",
                      "empty", "full", "sheathed", "drawn", "locked", "unlocked"}
# Words about how the picture is presented rather than what the asset is.
_PRESENTATION = re.compile(
    r"\b(presentation|background|lighting|camera|studio|render(?:ed|ing)?|viewpoint|evenly\s+(?:lit|illuminated)"
    # How the figure is posed for the picture: the delivered character walks and swings, and "relaxed A-pose" judged on
    # that sent a finished dwarf back to its concept (17 December).
    r"|[at]-pose|(?:whole|full)[\s-]+body|stand(?:s|ing)?\s+upright|arms\s+(?:out|away)"
    # Empty hands are how the figure is drawn, not a state of the character: "empty hands" became "the barbarian is
    # empty", which no picture shows, and the final review sent a delivered barbarian back to his concept (19 December).
    r"|empty[\s-]+hand(?:s|ed)?"
    # How a prop made apart is asked for: "the object alone ... whole object visible" reached a prompt as "alone style".
    r"|(?:object\s+)?alone|whole\s+object|plain\s+background)\b",
    re.I,
)
# What a character is, not what it is made of: "a tall human knight" became "the character is made of human", which no
# stage could show, and a knight's paint was sent back twice for it (18 December).
_BEINGS = {"human", "humanoid", "man", "woman", "person", "elf", "elven", "dwarf", "dwarven", "orc", "orcish", "goblin", "troll",
           "halfling", "gnome", "giant", "undead"}
_QUALITIES = {"proportion", "silhouette", "shape", "size", "scale", "look", "appearance", "style", "build", "posture", "pose"}
_MOTION = re.compile(r"\banimat(?:ion|ions|ed)\b", re.I)

# Which stages can show a requirement. Geometry stages are untextured, so material and color wait for paint.
STAGES: dict[str, tuple[str, ...]] = {
    "part": ("D1", "D2", "D3", "D10"),
    "count": ("D1", "D2", "D3", "D10"),
    "placement": ("D1", "D2", "D3", "D10"),
    "shape": ("D1", "D2", "D3", "D10"),
    "state": ("D1", "D2", "D3", "D10"),
    "material": ("D1", "D8", "D10"),
    "color": ("D1", "D8", "D10"),
    "absent": ("D1", "D10"),
    "style": ("D1", "D10"),
    "single": ("D1", "D3", "D10"),
    "attached": ("D3", "D10"),
}
# Features made of paint: a bare shape cannot show a stripe, so judging it there only cost retries (live, 30 November).
_PAINTED = {"stripe", "pattern", "logo", "emblem", "symbol", "decal", "marking", "lettering", "letter", "text", "number",
            "motif", "spot", "dot"}
# Clothing on a bare shape: a long robe is a skirt-shaped body, and the judge saw "head, torso, arms, hands, legs" and no robe
# (a mage, 17 December), which sent a good mesh back to its concept. A garment is judged where its surface shows.
_WORN = {"robe", "cloak", "cape", "tunic", "dress", "gown", "skirt", "shirt", "trousers", "pants", "coat", "jacket", "vest",
         "hood", "scarf", "sash", "clothing", "clothes", "outfit", "garment", "uniform", "hair", "beard",
         # an elf's "leather armour" read as missing on the same bare shape, the same evening; a helmet or a shield has a
         # silhouette and stays with the shape
         "armour", "armor", "boot", "glove", "gauntlet", "bracer", "belt", "legging"}
_SURFACE_STAGES = ("D1", "D8", "D10")
_SEVERITY: dict[str, Severity] = {
    "part": "critical", "count": "critical", "placement": "critical", "absent": "major", "material": "major",
    "color": "major", "shape": "major", "state": "major", "style": "minor", "single": "major", "attached": "major",
}


class Requirement(StrictModel):
    """One thing the user asked for."""

    id: str = Field(pattern=r"^req_[a-z]+_[a-z0-9_]+$", max_length=40)
    kind: Kind
    text: str = Field(min_length=1, max_length=160)
    # The user's own words this came from; "" for requirements code derived from the compiled spec.
    source: str = Field(default="", max_length=160)
    subject: str = Field(min_length=1, max_length=40)
    value: str = Field(default="", max_length=40)
    count: int | None = Field(default=None, ge=0, le=100)
    side: Position = "none"
    severity: Severity = "major"
    origin: Literal["brief", "must_have", "spec", "code", "system"] = "brief"
    # How it can be checked. "none": nothing can verify it, so it is reported and never repaired.
    verifier: Literal["judge", "measured", "none"] = "judge"
    unverifiable: str = Field(default="", max_length=160)
    # A weapon or shield made on its own and joined at delivery (``make --props apart``): the body is drawn without it,
    # so only the final review, which sees the character with its props, can check it.
    made_apart: bool = False
    # The other half of that: the body's own concept must not draw what is made apart, and the delivered character has
    # it again, so this is checked on the body only (never at D9 or D10).
    body_only: bool = False

    @property
    def painted(self) -> bool:
        words = self.subject.replace("_", " ").split()
        return self.kind in {"part", "count", "placement"} and bool(words) and (
            words[-1] in _PAINTED or (self.kind == "part" and words[-1] in _WORN))

    def applies_to(self, stage_id: str) -> bool:
        if self.made_apart:
            return stage_id == "D10"
        if self.body_only and stage_id in {"D9", "D10"}:
            return False
        return stage_id in (_SURFACE_STAGES if self.painted else STAGES[self.kind])


class RequirementResult(StrictModel):
    requirement_id: str
    stage_id: str = Field(pattern=r"^D(?:10|[0-9])$")
    result: Result
    detail: str = Field(default="", max_length=600)
    confidence: float = Field(default=0, ge=0, le=1)
    # How it was decided: a mesh or image measurement, the visual judge, or an earlier check of the same thing.
    method: Literal["measured", "judge", "check", "none"] = "judge"
    # Which attempt and which artifact (candidate or mesh) this verdict is about, so a verdict is never read for an
    # attempt that was not selected.
    iteration: int = Field(default=0, ge=0)
    artifact: str = Field(default="", max_length=80)


def current_results(stage: Any) -> list[RequirementResult]:
    """The verdicts of the artifact the run actually uses: the approved candidate or attempt, else the recommended
    concept, else the latest attempt. A stage keeps every live attempt's verdicts."""
    results = list(getattr(stage, "requirement_results", None) or [])
    if not results:
        return []
    approval = next((d for d in reversed(getattr(stage, "human_decisions", []) or [])
                     if d.decision == "approve" and d.selected_evidence_id), None)
    selected = approval.selected_evidence_id if approval else None
    recommended = (getattr(stage, "metrics", None) or {}).get("recommended_evidence_id")
    for artifact in (selected, recommended):
        chosen = [item for item in results if artifact and item.artifact == artifact]
        if chosen:
            return chosen
    wanted = None
    match = re.search(r"-i(\d+)-", selected or "")
    if match:
        wanted = int(match.group(1))
    if wanted is None or not any(item.iteration == wanted for item in results):
        wanted = max(item.iteration for item in results)
    latest = [item for item in results if item.iteration == wanted]
    if any(item.artifact for item in latest) and len({item.artifact for item in latest}) > 1:
        latest = [item for item in latest if item.artifact == latest[-1].artifact]
    return latest


class ExtractedRequirement(StrictModel):
    """What the model returns for one requirement. ``source`` first: it quotes before it interprets."""

    source: str = Field(max_length=160)
    kind: Kind
    subject: str = Field(max_length=40)
    value: str = Field(max_length=40)
    count: int = Field(ge=0, le=100)
    side: Position


class ExtractedRequirements(StrictModel):
    requirements: list[ExtractedRequirement] = Field(max_length=MAX_REQUIREMENTS)


def extraction_prompt(brief: str, *, asset_kind: str) -> str:
    return (
        "List every requirement the user states about the 3D asset they want, one entry per requirement.\n"
        "source: copy the user's exact words for it, unchanged.\n"
        "kind: part (it must have this thing), count (a number of a thing), material (what something is made of), "
        "color, placement (which side or hand something is on), shape, state (open, closed, folded, lit), "
        "absent (it must not have this), style (the overall look).\n"
        "subject: the thing in one or two words, singular (shield, leg, lid, seat). For style or a whole-object "
        "material or color use the object itself.\n"
        "value: the material, color, shape, state or style; empty otherwise. count: the number for count, else 0.\n"
        "side: where the user says it is -- left or right (a side or hand), front, back, top, bottom, middle, end, "
        "inside, around -- else none.\n"
        "Split combined requirements: \"a red round seat\" is a color and a shape; \"three iron bands\" is a count "
        "(band, 3) and a material (band, iron). A shade stays with its colour (\"dark grey\" is one colour). "
        "A decoration or emblem is a part of its own (\"a red lion\"), not the "
        "color of the thing carrying it. Do not list the object itself as a part. style is only the overall art style "
        "(stylized, realistic, low-poly). Do not add anything the user did not say. Do not include the camera view, "
        "background, file format, polygon budget or intended use.\n"
        f"The asset is a {asset_kind}.\n\nUSER_BRIEF:\n{brief}"
    )


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", text.lower())).strip()


def _singular(word: str) -> str:
    word = _norm(word)
    word = re.sub(r"^(a|an|the|one|two|three|four|five|six|seven|eight)\s+", "", word)
    irregular = {"shelves": "shelf", "knives": "knife", "feet": "foot", "leaves": "leaf", "teeth": "tooth"}
    parts = word.split()
    if not parts:
        return word
    last = parts[-1]
    if last in irregular:
        last = irregular[last]
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        last = last[:-1]
    return " ".join([*parts[:-1], last])


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "item"


def _quoted(source: str, brief: str) -> bool:
    """The words the model says it quoted really are in the brief, in order (a small gap of words is allowed)."""
    words = _norm(source).split()
    if not words:
        return False
    haystack = _norm(brief)
    if _norm(source) in haystack:
        return True
    pattern = r"\b" + r"\b(?:\s+\S+){0,2}\s+\b".join(re.escape(word) for word in words) + r"\b"
    return re.search(pattern, haystack) is not None


def describe(kind: str, subject: str, value: str = "", count: int | None = None, side: str = "none",
             *, figure: bool = False) -> str:
    """The requirement in plain words, written by code so every stage and prompt words it the same way."""
    from .asset_judge import _NUMBER_WORDS, _PLURAL

    if kind == "count":
        number = int(count or 0)
        word = _NUMBER_WORDS.get(number, str(number))
        plural = _PLURAL.get(subject, subject + "s")
        return f"exactly {word} {plural if number != 1 else subject}"
    if kind == "placement":
        if side in {"left", "right"}:
            where = f"in the character's {side} hand or on its {side} arm" if figure else f"on the {side} side"
        else:
            where = {"front": "on the front", "back": "on the back", "top": "on top", "bottom": "underneath",
                     "middle": "around the middle", "end": "at one end", "inside": "inside", "around": "around it"}[side]
        return f"the {subject} is {where}"
    if kind == "single":
        return "only the requested object, with no other separate objects"
    if kind == "attached":
        return "no part floats apart from the rest"
    if kind == "material":
        return f"the {subject} is made of {value}"
    if kind == "color":
        return f"the {subject} is {value}"
    if kind in {"shape", "state"}:
        return f"the {subject} is {value}"
    if kind == "absent":
        return f"there is no {subject}"
    if kind == "style":
        return f"the style is {value or subject}"
    words = " ".join(word for word in value.split() if word not in subject.split())
    thing = f"{words} {subject}".strip()
    return f"has {'an' if thing[:1] in 'aeiou' else 'a'} {thing}"


def _requirement(kind: str, subject: str, *, value: str = "", count: int | None = None, side: str = "none",
                 source: str = "", origin: str = "brief", severity: Severity | None = None,
                 figure: bool = False) -> Requirement:
    subject = _singular(subject)[:40] or "object"
    value = _norm(value)[:40]
    key = {"material": value, "color": value, "shape": value, "state": value, "style": value, "placement": side}.get(kind, "")
    identifier = (f"req_{kind}_object" if kind in {"single", "attached"} else
                  f"req_{kind}_{_slug(subject)}" + (f"_{_slug(key)}" if key and kind != "placement" else ""))
    unverifiable = ""
    if kind == "placement" and side == "back" and not figure:
        unverifiable = "nothing defines which side of this object is its back, so no view can check it"
    return Requirement(
        id=identifier[:40].rstrip("_"), kind=kind, subject=subject, value=value,
        count=count if kind == "count" else None, side=side if side in _POSITION_WORDS else "none",
        text=describe(kind, subject, value, count, side, figure=figure)[:160], source=source[:160], origin=origin,
        severity=severity or ("major" if kind == "placement" and side not in {"left", "right"} else _SEVERITY[kind]),
        verifier="measured" if kind == "attached" else "none" if unverifiable else "judge",
        unverifiable=unverifiable,
    )


def _counted_in(source: str, subject: str) -> int | None:
    """3 for ("three iron bands", "band"): a part named with a number above one is a count."""
    from .asset_judge import _NUMBERS, number_of_another_word

    words = _singular(subject).split()
    if not words:
        return None
    match = re.search(rf"\b(\d+|{'|'.join(_NUMBERS)})\b(?:[\s-]+[a-z]+){{0,2}}[\s-]+{re.escape(words[-1])}", source, re.I)
    if not match or number_of_another_word(match.group(0), rf"{re.escape(words[-1])}\w*"):
        return None
    word = match.group(1).lower()
    number = int(word) if word.isdigit() else _NUMBERS[word]
    return number if number > 1 else None


def _opening(description: str) -> str:
    """The phrase naming the object, before what it has, holds or is made of."""
    return re.split(r"\b(?:with|holding|wearing|carrying|and|in|on|painted|made|that|which|who|of)\b|[,.;:]",
                    description.strip(), maxsplit=1, flags=re.I)[0]


def object_noun(description: str) -> str:
    """What the brief is about: the last word of its opening phrase ("A wooden treasure chest with ..." -> chest)."""
    words = re.findall(r"[A-Za-z]+", _opening(description))
    return _singular(words[-1]) if words else ""


_HEADWEAR = {"helmet", "hat", "hood", "crown", "cap", "mask", "headgear", "helm"}


def without_negations(prompt: str, subjects: list[str]) -> str:
    """The image prompt without "no helmet" or "without a lid". The concept generator runs without a negative prompt
    (cfg 1), and naming a thing in the prompt draws it: a "No helmet" knight got a helmet 8 times."""
    for subject in subjects:
        words = re.escape(subject.replace("_", " "))
        prompt = re.sub(
            rf"(?:,\s*|\s+(?:and|with))?\s*\b(?:no|without(?:\s+(?:a|an|any))?)\s+(?:[a-z]+\s+){{0,2}}?{words}(?:es|s)?\b",
            "", prompt, flags=re.I)
    prompt = re.sub(r"\s+([,.;])", r"\1", prompt)
    prompt = re.sub(r"([.;,])(?:\s*[.;,])+", r"\1", prompt)
    prompt = re.sub(r"\s{2,}", " ", prompt).strip(" ,;")
    if any(subject.split("_")[-1].split()[-1] in _HEADWEAR for subject in subjects if subject):
        prompt = f"Bare head with the face and hair fully visible. {prompt}"
    return prompt


def has_hands(brief: str) -> bool:
    """A brief that puts things in hands or on arms means the figure's own left and right, also for a statue."""
    return re.search(r"\b(?:hands?|forearms?|arms?)\b", brief, re.I) is not None


def base_color_for(requirements: list[Requirement], description: str) -> str:
    """The requested color of the whole object, for the base coat painting starts from; "" when the brief colors only
    parts. A dark green chest started from a brown wood base stayed brown through three repaints."""
    colors = [item for item in requirements if item.kind == "color" and item.value]
    noun = object_noun(description)
    for item in colors:
        if item.subject.split()[-1] in {noun, "object", "asset", "body"}:
            return item.value
    parts = {item.subject for item in requirements if item.kind in {"part", "count", "placement"}}
    if len(colors) == 1 and colors[0].subject not in parts:
        return colors[0].value
    return ""


def _number_describes(source: str, subject: str) -> bool:
    """The quote's number is joined to another word ("two-handed axe", "double" is not a number here)."""
    from .asset_judge import _NUMBERS, number_of_another_word

    match = re.search(rf"\b(?:\d+|{'|'.join(_NUMBERS)})-[a-z]+ed\b", source, re.I)
    return bool(match) and number_of_another_word(match.group(0), rf"{re.escape(subject)}\w*")


def _corrected(item: ExtractedRequirement, notes: list[str]) -> ExtractedRequirement:
    """The user's own words outrank the model's structured reading of them: a quote that says "left hand" cannot be
    recorded as right, "no helmet" cannot be a part, and "three" cannot be counted as two."""
    from .asset_judge import _NUMBERS

    words = _norm(item.source).split()
    update: dict[str, Any] = {}
    said = {_POSITION_WORDS[w] for w in words if w in {"left", "right", "front", "back", "rear", "top", "bottom"}}
    if item.side != "none" and len(said) == 1 and item.side not in said:
        update["side"] = next(iter(said))
        notes.append(f"corrected: \"{item.source}\" says {next(iter(said))}, not {item.side}")
    subject = _singular(item.subject).split()
    if item.kind in {"part", "count", "placement"} and subject and re.search(
            rf"\b(?:no|without(?:\s+(?:a|an|any))?)\b(?:\s+\w+){{0,2}}?\s+{re.escape(subject[-1])}", _norm(item.source)):
        update["kind"] = "absent"
        notes.append(f"corrected: \"{item.source}\" asks for no {item.subject}")
    if item.kind == "absent" and subject and re.search(rf"\bbare\s+(?:\w+\s+)?{re.escape(subject[-1])}", _norm(item.source)):
        # "Bare arms" are arms without sleeves, not no arms: read as "absent arm", it sent a barbarian back to his
        # concept because "the asset has arms" (19 December).
        update.update(kind="state", value="bare")
        notes.append(f"corrected: \"{item.source}\" means the {item.subject} is uncovered, not missing")
    if item.kind == "count" and subject and _number_describes(item.source, subject[-1]):
        update.update(kind="part", count=0)             # "a two-handed axe" is one axe, held with two hands
        notes.append(f"corrected: \"{item.source}\" describes the {item.subject}, it does not count it")
    elif item.kind == "count" and subject:
        number = _counted_in(item.source, item.subject) or (1 if re.search(
            rf"\b(?:one|single|1)\b(?:\s+\w+){{0,2}}?\s+{re.escape(subject[-1])}", _norm(item.source)) else None)
        if number and item.count != number:
            update["count"] = number
            notes.append(f"corrected: \"{item.source}\" says {number}, not {item.count}")
    return item.model_copy(update=update) if update else item


_NOT_A_THING = {"the", "a", "an", "one", "each", "its", "of", "and", "or", "on", "in", "is", "are", "side", "part",
                "end", "front", "back", "top", "bottom", "middle", "left", "right", "hand", "arm"}


def _stated_positions(brief: str) -> list[tuple[str, str, str]]:
    """(subject, position, quoted words) the brief states outright: "a lock on the front", "front wheel", "a stripe
    around the middle", "a horn on one end", "ring handle on top". The model dropped most of these."""
    found: list[tuple[str, str, str]] = []
    patterns = (
        (r"\b([a-z-]+)\s+(?:on|at|along|across|in)\s+(?:the\s+|its\s+)?(front|back|rear|top|bottom|middle)\b", 1, 2),
        (r"\b([a-z-]+)\s+(?:on|at)\s+(top)\b", 1, 2),
        (r"\b([a-z-]+)\s+around\s+(?:the\s+|its\s+)?(middle)\b", 1, 2),
        (r"\b([a-z-]+)\s+(?:on|at)\s+(?:one|each|the)\s+(end)\b", 1, 2),
        (r"\b(front|rear|back|top|bottom)\s+([a-z-]+)\b", 2, 1),
    )
    for pattern, subject_group, position_group in patterns:
        for match in re.finditer(pattern, brief, re.I):
            if re.search(r"\b(?:no|without(?:\s+(?:a|an|any))?)\s+(?:[a-z-]+\s+)?$", brief[:match.start()], re.I):
                continue  # "no back panel" asks for an absence, not for a panel at the back
            subject = _singular(match.group(subject_group))
            if not subject or subject in _NOT_A_THING or subject in _SHADES:
                continue
            found.append((subject, _POSITION_WORDS[match.group(position_group).lower()], match.group(0)))
    return found


def _merge_shades(requirements: list[Requirement], figure: bool) -> list[Requirement]:
    """"Dark grey" split into a "dark" and a "grey" requirement; "dark" alone matches no colour answer."""
    out = list(requirements)
    for item in list(out):
        if item.kind != "color" or item.value not in _SHADES:
            continue
        hue = next((o for o in out if o.kind == "color" and o is not item and o.subject == item.subject
                    and o.value not in _SHADES), None)
        if hue is not None:
            merged = f"{item.value} {hue.value}" if item.value not in hue.value.split() else hue.value
            out[out.index(hue)] = hue.model_copy(update={"value": merged, "text": describe("color", hue.subject, merged)})
            out.remove(item)
        else:
            out[out.index(item)] = item.model_copy(update={
                "verifier": "none", "severity": "minor",
                "unverifiable": "a shade without a hue cannot be checked against a picture"})
    return out


def without_animation_words(text: str) -> str:
    """``text`` without the list of animations to make, which ``make`` adds to the must-haves. It is an instruction for
    the motion step; a picture or paint model reads it as something to draw (19 December)."""
    out = re.sub(r"\bAnimation clips required\s*:[^.;\n]*[.;]?[ \t]*,?[ \t]*", "", text, flags=re.I)
    out = re.sub(r"\bMust[- ]have(?:\s+features)?\s*:\s*(?=$|\n)", "", out, flags=re.I)
    return re.sub(r"\n{3,}", "\n\n", out).strip(" \n,")


def build_requirements(
    brief: str, extracted: list[ExtractedRequirement] | None, *, must_have: str | None = None,
    equipment: list[Any] | None = None, figure: bool = False, title: str = "",
) -> tuple[list[Requirement], list[str]]:
    """The run's requirements and what was dropped, with the reason.

    Code-derived requirements come first (a count read from the text is exact), then the model's, which must quote the
    brief. A requirement from the must-have box is critical whatever its kind."""
    from .asset_judge import _NUMBERS, _PARTS, requested_counts
    from .requirement_judge import material_class

    must = _norm(must_have or "")
    out: list[Requirement] = []
    dropped: list[str] = []

    def add(item: Requirement) -> None:
        if (item.kind == "shape" and item.subject == noun
                and item.value in {"small", "large", "big", "tiny", "huge", "enormous", "miniature"}):
            item = item.model_copy(update={
                "verifier": "none",
                "unverifiable": "relative overall size has no reliable scale or comparison in the asset views",
            })
        for index, existing in enumerate(out):
            same = (existing.kind, existing.subject, existing.value, existing.side) == (
                item.kind, item.subject, item.value, item.side)
            # A part is one requirement however it is described; the more descriptive wording is kept.
            if item.kind == "part" and existing.kind == "part" and existing.subject == item.subject:
                if item.value and not existing.value:
                    out[index] = item.model_copy(update={"id": existing.id})
                    existing = out[index]
                same = True
            if same or (item.kind == "count" and existing.kind == "count" and existing.subject == item.subject):
                if item.severity == "critical" and existing.severity != "critical":
                    out[index] = existing.model_copy(update={"severity": "critical"})
                return
        identifier, suffix = item.id, 2
        while any(existing.id == identifier for existing in out):
            identifier, suffix = f"{item.id[:37]}_{suffix}", suffix + 1
        out.append(item.model_copy(update={"id": identifier}))

    text = " ".join([brief, must_have or ""])
    noun = object_noun(brief)
    extracted = [_corrected(item, dropped) for item in (extracted or [])]
    for part, number in requested_counts(text).items():
        quote = re.search(rf"\b(?:\d+|{'|'.join(_NUMBERS)})[\s-]+(?:\w+[\s-]+)?(?:{_PARTS[part]})\b", text, re.I)
        add(_requirement("count", part, count=number, origin="code", source=quote.group(0) if quote else "",
                         figure=figure))

    for item in extracted:
        label = f"{item.kind} {item.subject} {item.value}".strip()
        if not _quoted(item.source, text):
            dropped.append(f"{label}: \"{item.source}\" is not in the brief")
            continue
        if (_singular(item.subject or "") in {"animation", "motion", "clip"}
                or _MOTION.search(f"{item.subject} {item.value} {item.source}")) and item.kind in {
            "part", "count", "style", "state"
        }:
            # Clips belong to the D7 motion contract, not the D1 still-image checklist.
            dropped.append(f"{label}: motion belongs to the animation contract, not the still-image checklist")
            continue
        if _PRESENTATION.search(item.source) and item.kind in {"style", "state", "shape", "part"}:
            dropped.append(f"{label}: about the picture, not the asset")
            continue
        if item.kind == "style" and set(_norm(item.value or item.subject).split()) <= set(_norm(_opening(brief)).split()):
            dropped.append(f"{label}: names the object, not a style")
            continue
        if item.kind == "part" and _singular(item.subject or "") in _QUALITIES:
            dropped.append(f"{label}: a quality of the whole, not one of its parts")
            continue
        if item.kind == "part":
            subject = _singular(item.subject or "object")
            names = [_singular(word) for word in title.split()]
            opening = _norm(brief).startswith(_norm(item.source))  # "A small goblin warrior holding ..."
            if subject == object_noun(brief) or (names and (subject == names[-1] or (opening and subject in names))):
                dropped.append(f"{label}: the object itself is not one of its parts")
                continue
            if any(existing.kind == "count" and existing.subject == subject for existing in out):
                continue  # "four legs" is already checked as a count
            number = _counted_in(item.source, subject)
            if number is not None:
                item = item.model_copy(update={"kind": "count", "count": number})
        if item.kind == "count" and item.count <= 0:
            dropped.append(f"{label}: no number")
            continue
        if item.kind in {"material", "color", "shape", "state"} and not item.value.strip():
            dropped.append(f"{label}: no value")
            continue
        if item.kind == "material" and _norm(item.value) in _BEINGS:
            dropped.append(f"{label}: a kind of being, not a material")
            continue
        if item.kind == "placement" and item.side == "none":
            dropped.append(f"{label}: no position")
            continue
        if item.kind == "placement" and noun and _singular(item.subject) == noun:
            dropped.append(f"{label}: the object itself has no position")  # "the mug is around the middle"
            continue
        quality = (item.kind == "state" and not set(_norm(item.value).split()) & _FUNCTIONAL_STATES) or item.kind == "style"
        thing = _singular(item.subject or "")
        # "A simple crossguard" must still require the crossguard: the quality is style, the part is a part.
        if quality and thing and noun and thing != noun and thing not in _NOT_A_THING and thing not in _QUALITIES and thing not in {
                "style", "design", "object", "asset", "look", "joinery", "presentation", "character", "game"}:
            add(_requirement("part", thing, source=item.source, figure=figure))
        if item.kind == "state" and quality:
            item = item.model_copy(update={"kind": "style", "value": f"{item.value} {item.subject}".strip()})
        quoted_must = bool(must) and _norm(item.source) in must
        add(_requirement(item.kind, item.subject or "object", value=item.value, count=item.count or None,
                         side=item.side if item.kind == "placement" else "none", source=item.source,
                         origin="must_have" if quoted_must else "brief",
                         severity="critical" if quoted_must else None, figure=figure))
        if item.kind == "part" and item.value and material_class(item.value) and item.value in _norm(item.source):
            add(_requirement("material", item.subject, value=item.value, source=item.source, figure=figure))
        # "A shield in the left hand" is both a part and a placement; a model often returns only one of them.
        if item.side != "none" and item.kind in {"part", "placement", "count"} and _singular(item.subject) != noun:
            if item.kind != "count":
                add(_requirement("part", item.subject, source=item.source, origin="brief", figure=figure))
            add(_requirement("placement", item.subject, side=item.side, source=item.source, origin="brief",
                             figure=figure))

    # Sided equipment the compiled spec carries: asked even if the extraction missed it.
    for piece in equipment or []:
        side = getattr(piece, "side", "none")
        category = str(getattr(piece, "category", "") or "")
        if side not in {"left", "right"} or not category or category == "other":
            continue
        if _norm(category) not in _norm(text) and not any(r.subject == _singular(category) for r in out):
            continue
        add(_requirement("part", category, origin="spec", figure=figure))
        add(_requirement("placement", category, side=side, origin="spec", figure=figure))

    # What the brief says outright, whether or not the model listed it: positions, absences and "empty".
    for subject, position, quote in _stated_positions(text):
        if subject == noun:
            continue
        if not any(r.kind in {"part", "count"} and r.subject == subject for r in out):
            add(_requirement("part", subject, source=quote, origin="code", figure=figure))
        add(_requirement("placement", subject, side=position, source=quote, origin="code", figure=figure))
    for match in re.finditer(r"\b(?:no|without(?:\s+(?:a|an|any))?)\s+([a-z-]+(?:\s+(?:panel|part|door|drawer)s?)?)", text, re.I):
        thing = _singular(match.group(1))
        if thing and thing not in _NOT_A_THING and not any(r.kind == "absent" and r.subject == thing for r in out):
            add(_requirement("absent", thing, source=match.group(0), origin="code", figure=figure))
    if re.search(r"\bempty\b(?![\s-]+hand)", text, re.I) and not any(r.value == "empty" for r in out):
        add(_requirement("state", noun or "object", value="empty", source="empty", origin="code", figure=figure))

    # A must-have the model did not turn into anything still has to be judged.
    visible_must_have = without_animation_words(must_have or "")
    for phrase in [p.strip(" .") for p in re.split(r"[;\n]", visible_must_have) if p.strip(" .")]:
        if not any(_norm(r.source) and (_norm(r.source) in _norm(phrase) or _norm(phrase) in _norm(r.source))
                   for r in out):
            add(Requirement(id=f"req_part_{_slug(phrase)}"[:40].rstrip("_"), kind="part", subject=_slug(phrase)[:40],
                            text=phrase[:160], source=phrase[:160], origin="must_have", severity="critical"))

    out = _merge_shades(out, figure)
    order = {"critical": 0, "major": 1, "minor": 2}
    out.sort(key=lambda r: order[r.severity])
    keep = MAX_REQUIREMENTS - 2
    for extra in out[keep:]:
        dropped.append(f"{extra.text}: more than {keep} requirements")
    out = out[:keep]
    # System rows every checklist carries: code adds them, the user does not have to ask.
    if not re.search(r"\b(set|pair|collection|group)\s+of\b", text, re.I):
        out.append(_requirement("single", noun or "object", origin="system"))
    out.append(_requirement("attached", noun or "object", origin="system"))
    # A figure has a head. A barbarian's concept came without one, the judge passed it and he was delivered headless:
    # nothing had asked (19 December). A creature of another body plan says so itself and gets no such row.
    if figure and not any(item.subject == "head" for item in out):
        out.append(_requirement("part", "head", origin="system", severity="major"))
    return out, dropped


def emphasis(requirement: Requirement, *, figure: bool = False) -> tuple[str, str]:
    """What an image or paint prompt should show, and what to avoid, for a requirement that failed. Code words it:
    asked to write prompt text, the 9B put identifiers and its own instructions into the image prompt."""
    from .asset_judge import _NUMBER_WORDS, _PLURAL

    subject, value = requirement.subject.replace("_", " "), requirement.value
    if requirement.origin == "must_have" and requirement.kind == "part" and not value:
        return requirement.text, ""
    if requirement.kind == "count":
        number = int(requirement.count or 0)
        word = _NUMBER_WORDS.get(number, str(number))
        plural = _PLURAL.get(requirement.subject, requirement.subject + "s")
        return (f"Exactly {word} {plural}, all {word} clearly visible and separate.",
                f"a missing {requirement.subject}, an extra {requirement.subject}")
    if requirement.kind in {"single", "attached"}:
        return ("Only the one object, every part joined to it.", "extra separate objects, floating pieces")
    if requirement.kind == "placement" and requirement.side not in {"left", "right"}:
        where = {"front": "on the front, facing the viewer", "back": "on the back", "top": "on top",
                 "bottom": "underneath", "middle": "around the middle", "end": "at one end", "inside": "inside",
                 "around": "around it"}[requirement.side]
        return f"The {subject} clearly {where}.", f"a {subject} in the wrong place"
    if requirement.kind == "placement":
        if figure:
            picture = "left" if requirement.side == "right" else "right"
            return (f"The character faces the viewer, holding the {subject} on the {picture} side of the picture.",
                    f"the {subject} on the {requirement.side} side of the picture")
        return (f"The {subject} on the {requirement.side} side.", f"the {subject} on the wrong side")
    if requirement.kind == "material":
        return f"The {subject} clearly made of {value}, with a visible {value} surface.", f"a {subject} not of {value}"
    if requirement.kind == "color":
        return f"A clearly {value} {subject}.", f"a {subject} of another color"
    if requirement.kind in {"shape", "state"}:
        return f"The {subject} is clearly {value}.", f"a {subject} that is not {value}"
    if requirement.kind == "absent":
        return ("Bare head with the face and hair fully visible." if subject in _HEADWEAR else ""), subject
    if requirement.kind == "style":
        return f"{value or subject} style.", ""
    return f"A large, clearly visible {subject}.", f"a missing {subject}, a hidden {subject}"


def summarize(requirements: list[Requirement], stages: list[Any]) -> list[dict[str, Any]]:
    """Per requirement, the latest verdict at every stage that judged it, for the status view and campaigns."""
    by_stage: dict[str, dict[str, RequirementResult]] = {}
    for stage in stages:
        results = current_results(stage)
        if results and stage.state != "pending":
            by_stage[stage.stage_id] = {item.requirement_id: item for item in results}
    rows = []
    order = [stage.stage_id for stage in stages]
    for requirement in requirements:
        verdicts = {sid: by_stage[sid][requirement.id] for sid in order
                    if sid in by_stage and requirement.id in by_stage[sid]}
        latest = list(verdicts.values())[-1] if verdicts else None
        rows.append({
            "id": requirement.id,
            "requirement": requirement.text,
            "severity": requirement.severity,
            "latest": latest.result if latest else "not_judged",
            "stages": {sid: item.result for sid, item in verdicts.items()},
            "detail": latest.detail if latest else "",
        })
    return rows


def carried_nouns(spec: Any) -> list[str]:
    """What the character's weapons and shields are called ("sword", "longsword", "shield"), longest first."""
    return thing_nouns((item.equipment_id, item.description) for item in getattr(spec, "equipment", None) or []
                       if item.category in {"weapon", "shield"})


def thing_nouns(things: Iterable[tuple[str, str]]) -> list[str]:
    """What things are called that have an id and a description: the prop each one names and the last word of its id."""
    from .articulation.props import prop_word

    nouns: set[str] = set()
    for name, description in things:
        words = re.findall(r"[a-z]+", f"{name.replace('_', ' ')} {description}".lower())
        nouns.update(prop for prop in map(prop_word, words) if prop)
        nouns.update(re.findall(r"[a-z]+", name.lower())[-1:])
    return sorted(nouns, key=lambda noun: (-len(noun), noun))


_CARRY_LINKS = ("leaning on", "resting on", "armed with", "equipped with", "holding", "wielding", "carrying", "gripping",
                "brandishing", "bearing", "clutching", "swinging", "raising", "with", "and", "plus")
_CARRY_LINK = re.compile(r"(?<![-\w])(?:" + "|".join(item.replace(" ", r"\s+") for item in _CARRY_LINKS) + r")\b", re.I)


def names_carried(phrase: str, nouns: list[str]) -> bool:
    """Whether the words name one of these carried things ("two longswords" names "sword"; "elbow" names no bow)."""
    from .articulation.props import _NOT_PROPS

    for word in re.findall(r"[a-z]+", phrase.lower()):
        stems = {word, word.removesuffix("s"), word.removesuffix("es")}
        if not stems & set(_NOT_PROPS) and any(stem.endswith(noun) for stem in stems for noun in nouns):
            return True
    return False


def without_carried(text: str, nouns: list[str]) -> str:
    """A description without the things the character carries, for a body whose weapons and shields are made on their
    own: "A knight in plate armour holding a longsword in the right hand and a round shield on the left arm, whole body
    visible." becomes "A knight in plate armour, whole body visible." An image or paint model draws every thing it is
    told of, so a body described with its sword was drawn with one (19 December). Each clause is cut into phrases at
    its carry words (holding, with, and ...); a phrase that names a carried thing goes, and so does a "with ..." right
    after it, which describes that thing. The opening phrase is the character itself and only loses the word, and what led
    up to it: a "master of the pike" is a master."""
    if not nouns:
        return text.strip()
    sentences: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        clauses: list[str] = []
        for number, clause in enumerate(sentence.split(",")):
            starts = [0] + [match.start() for match in _CARRY_LINK.finditer(clause) if clause[:match.start()].strip()]
            phrases = [clause[a:b] for a, b in zip(starts, starts[1:] + [len(clause)])]
            kept: list[str] = []
            dropped: str | None = None                       # the phrase just dropped, if the last one was
            for index, phrase in enumerate(phrases):
                opening = not sentences and number == 0 and index == 0
                describes_dropped = dropped is not None and re.match(r"\s*with\b", phrase, re.I)
                if opening:
                    if names_carried(phrase, nouns):
                        phrase = " ".join(word for word in phrase.split() if not names_carried(word, nouns))
                        phrase = re.sub(r"(?:\s+(?:of|the|an?|his|her|their|its))+$", "", phrase, flags=re.I) + " "
                    kept.append(phrase)
                elif names_carried(phrase, nouns) or describes_dropped:
                    dropped = phrase
                    continue
                elif dropped is not None and not re.match(r"\s*(?:and|plus)\b", dropped, re.I):
                    kept.append(re.sub(r"^(\s*)(?:and|plus)\s+", r"\1", phrase, flags=re.I))     # the list's head went
                else:
                    kept.append(phrase)
                dropped = None
            clause = re.sub(r"\s+", " ", "".join(kept)).strip()
            if clause:
                clauses.append(clause)
        if clauses:
            sentences.append(", ".join(clauses))
    out = " ".join(sentences).strip()
    return out if not out or out[-1] in ".!?" else out + "."


# How a body is drawn when its weapons and shields are made on their own. It names no weapon: a model draws what it reads.
EMPTY_HANDS = "with empty open hands held a little away from the body"


# Words that already say what a figure wears, or that it wears nothing.
_CLOTHED = re.compile(
    r"\b(armou?r(?:ed)?|robe[sd]?|cloak(?:ed)?|cape[d]?|coat|tunic|dress(?:ed)?|gown|suit|jacket|shirt|vest|jerkin|uniform|"
    r"mail|chainmail|breastplate|leathers?|furs?|rags?|cloth(?:es|ing|ed)?|outfit|apron|kimono|pants|trousers|skirt|hood(?:ed)?|"
    r"naked|bare|shirtless|unclothed|nude)\b", re.I)
_NEVER_CLOTHED = re.compile(r"\b(robot|android|mech|golem|skeleton|elemental|slime|ghost|statue)\b", re.I)


def worn(description: str, materials: list[str]) -> str:
    """What to say a figure wears when its description says nothing about it, or "". A body drawn on its own, from words
    that named only a beard, a helmet and an axe, came out without clothes (19 December): the whole drawing shows the
    outfit a model gives such a character, and the empty-handed redraw lost it."""
    if _CLOTHED.search(description) or _NEVER_CLOTHED.search(description):
        return ""
    named = [material for material in materials if _CLOTHED.search(material)]
    return f"fully dressed in {' and '.join(named)}" if named else "fully dressed in clothes that suit them"


def body_words(text: str, nouns: list[str], *, wears: str = "") -> str:
    """The words for the body alone: ``text`` without what is carried, its first sentence ending with what it wears
    (``wears``, if the words do not say) and empty hands."""
    first, *rest = re.split(r"(?<=[.!?])\s+", without_carried(text, nouns), maxsplit=1)
    ending = ", ".join(part for part in (wears, EMPTY_HANDS) if part)
    return " ".join([first.rstrip(". ") + ", " + ending + ".", *rest]).strip()


def drawn_without(spec: Any) -> list[Requirement]:
    """For a body whose weapons and shields are made apart: its concept must not draw them. One check per carried
    thing, on the body only; a knight asked for with empty hands was drawn holding a sword, and nothing looked."""
    from .articulation.props import prop_word

    out: list[Requirement] = []
    for item in getattr(spec, "equipment", None) or []:
        if item.category not in {"weapon", "shield"}:
            continue
        words = re.findall(r"[a-z]+", f"{item.equipment_id.replace('_', ' ')} {item.description}".lower())
        noun = next((name for name in map(prop_word, words) if name), None) or (words[-1] if words else "weapon")
        made = _requirement("absent", noun, origin="system").model_copy(update={"body_only": True})
        if made.id not in {other.id for other in out}:
            out.append(made)
    return out


def drawn_dressed(description: str, spec: Any) -> list[Requirement]:
    """For a body told what to wear because the words did not say (``worn``): its picture is checked for clothes. The
    local judge approved a bare dwarf over a dressed one, because nothing it was asked mentioned clothes (19 December)."""
    biped = getattr(spec, "anatomy_family", None) in {"humanoid", "short_biped"}
    if not biped or not worn(description, list(getattr(spec, "materials", None) or [])):
        return []
    made = _requirement("part", "clothing", origin="system")
    return [made.model_copy(update={"body_only": True, "text": "the character is wearing clothes, not bare-bodied"})]


def is_carried(requirement: Requirement, spec: Any) -> bool:
    """Whether a requirement is about a weapon or shield the character carries: its subject names a kind of prop, or one
    of the spec's weapon and shield items."""
    from .articulation.props import kind_of

    subject = requirement.subject.replace("_", " ").lower()
    if kind_of(subject) is not None:
        return True
    carried = [item for item in (getattr(spec, "equipment", None) or []) if item.category in {"weapon", "shield"}]
    return any(subject in f"{item.equipment_id.replace('_', ' ')} {item.description.lower()}" for item in carried)

