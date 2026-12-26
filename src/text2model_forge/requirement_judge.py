"""The local model as the independent judge of each user requirement (docs/plan.md §5).

The observer is told what kind of object it looks at and asked one narrow question, with what was measured on this
output and pictures chosen for that requirement. It is not given the whole brief: with it, 43 of 101 answers repeated
the brief's words ("three iron bands" on a two-band chest). Code decides from the answer: it counts the boxes the model
draws, compares where a thing is, and matches color and material words. A small part's color or material is judged on a
crop of that part. A failure is asked again with other pictures; disagreement counts as not knowing, never as a pass.
"""
from __future__ import annotations

import contextvars
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from .asset_judge import CountAnswer, _PLURAL
from .localdeploy import LocalDeployStructuredClient
from .requirements import Requirement, RequirementResult
from .schemas import StrictModel

# Which pictures answer which kind of requirement: the first set, then a different one to confirm. Names missing at a
# stage are skipped (a concept has no top view), and up to three are sent.
_VIEWS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "part": (("concept", "front", "quarter", "back"), ("concept_close", "side", "top", "quarter")),
    "absent": (("concept", "front", "quarter", "back"), ("concept_close", "side", "back", "top")),
    "placement": (("concept", "front"), ("concept_close", "front", "quarter")),
    # "At one end": the second look is from above, where both ends of a long object show.
    "end": (("concept", "front"), ("concept_close", "top", "quarter")),
    "count": (("concept", "quarter", "front"), ("concept_close", "top", "front")),
    "shape": (("concept", "front", "quarter", "top"), ("concept_close", "side", "top", "quarter")),
    "state": (("concept", "quarter", "top", "front"), ("concept_close", "front", "side", "quarter")),
    "material": (("concept", "quarter", "front"), ("concept_close", "back", "quarter")),
    "color": (("concept", "quarter", "front"), ("concept_close", "back", "quarter")),
    "style": (("concept", "quarter", "front"), ("concept_close", "quarter", "back")),
    "single": (("concept", "front", "quarter"), ("concept_close", "back", "top")),
    "attached": (("concept", "front", "quarter"), ("concept_close", "side", "back")),
}

ColorName = Literal["black", "white", "gray", "brown", "tan", "red", "orange", "yellow", "green", "blue", "purple",
                    "pink", "gold", "silver", "multicolored", "cant_tell"]
_COLOR_OK: dict[str, set[str]] = {
    "black": {"black"}, "white": {"white"}, "gray": {"gray", "silver"}, "grey": {"gray", "silver"},
    "silver": {"silver", "gray", "white"}, "gold": {"gold", "yellow"}, "golden": {"gold", "yellow"},
    "brown": {"brown", "tan"}, "tan": {"tan", "brown"}, "beige": {"tan", "white", "brown"}, "red": {"red"},
    "crimson": {"red"}, "orange": {"orange"}, "yellow": {"yellow", "gold"}, "green": {"green"}, "olive": {"green", "brown"},
    "blue": {"blue"}, "navy": {"blue", "black"}, "purple": {"purple"}, "violet": {"purple"}, "pink": {"pink"},
    "bronze": {"brown", "gold", "orange"}, "copper": {"orange", "brown", "red"}, "ivory": {"white", "tan"},
}

MaterialName = Literal["wood", "metal", "stone", "fabric", "leather", "plastic", "glass", "ceramic", "cork", "bone",
                       "skin", "fur", "plant", "paper", "rubber", "other", "cant_tell"]
_MATERIAL_CLASS: dict[str, str] = {
    **{word: "wood" for word in ("wood", "wooden", "oak", "pine", "maple", "walnut", "birch", "timber", "ash", "beech",
                                 "mahogany", "bamboo")},
    **{word: "metal" for word in ("metal", "iron", "steel", "bronze", "brass", "copper", "gold", "silver", "aluminium",
                                  "aluminum", "pewter", "chrome")},
    **{word: "stone" for word in ("stone", "marble", "granite", "rock", "slate", "sandstone", "concrete", "brick")},
    **{word: "fabric" for word in ("fabric", "cloth", "linen", "cotton", "wool", "velvet", "canvas", "silk")},
    "leather": "leather", "plastic": "plastic", "glass": "glass", "crystal": "glass", "ceramic": "ceramic",
    "clay": "ceramic", "terracotta": "ceramic", "porcelain": "ceramic", "cork": "cork", "bone": "bone",
    "paper": "paper", "rubber": "rubber", "fur": "fur",
}
_SIDE_PHRASE = re.compile(r"\s*\b(?:held\s+|strapped\s+)?(?:in|on)\s+(?:(?:the|its|his|her|their)\s+)?"
                          r"(?:left|right)(?:\s+(?:hand|arm|forearm|side))?\b", re.I)


def material_class(value: str) -> str | None:
    """"dark wood" -> wood, "leather-wrapped" -> leather; None when no word names a material."""
    for word in value.replace("-", " ").split():
        if word in _MATERIAL_CLASS:
            return _MATERIAL_CLASS[word]
    return None


class PresenceAnswer(StrictModel):
    # Field order is generation order: the model describes before it decides.
    seen: str = Field(max_length=240)
    answer: Literal["yes", "no", "cant_tell"]
    confidence: float = Field(ge=0, le=100)


class InventoryAnswer(StrictModel):
    # Parts first. Asked "is there a wheel?" about bare shape renders, the 9B answered "yes: wheel"; listing what it
    # sees before answering, it was right on 37 of 38 labelled cases against 31, with no false pass (29 November).
    parts_seen: list[str] = Field(max_length=10)
    where: str = Field(max_length=100)
    answer: Literal["yes", "no", "cant_tell"]
    confidence: float = Field(ge=0, le=100)


class PlacementAnswer(StrictModel):
    # Boxes, not "left or right": asked for the side, the 9B answered "middle" for 8 of 8 goblins while naming the
    # right side in words; asked for boxes, it placed 6 of 6 correctly (29 November). Code compares the centers.
    seen: str = Field(max_length=240)
    # Asked which way the figure faced, it once answered "away" for a goblin whose face it described.
    head_shows: Literal["face", "back_of_head", "profile", "not_a_figure"]
    reference_box: list[int] = Field(min_length=4, max_length=4)
    item_visible: bool
    item_box: list[int] = Field(min_length=4, max_length=4)
    confidence: float = Field(ge=0, le=100)


class ObjectPlacementAnswer(StrictModel):
    # No question about a head: offered "not_a_figure", the 9B answered that and drew empty boxes for a potion's
    # stopper, an anvil's horn and a lantern's handle (live, 30 November).
    seen: str = Field(max_length=240)
    item_visible: bool
    item_box: list[int] = Field(min_length=4, max_length=4)
    reference_box: list[int] = Field(min_length=4, max_length=4)
    confidence: float = Field(ge=0, le=100)


class WhereAnswer(StrictModel):
    # For "at one end": boxed, an anvil's horn was failed three times of three (the box covered the anvil); asked
    # where it is, from a fixed list and without the expected answer, two of three were right.
    seen: str = Field(max_length=200)
    position: Literal["top", "middle", "bottom", "one_end", "not_there"]
    confidence: float = Field(ge=0, le=100)


class FacingAnswer(StrictModel):
    seen: str = Field(max_length=240)
    visible_in: Literal["first_picture", "second_picture", "both", "neither", "cant_tell"]
    confidence: float = Field(ge=0, le=100)


class BoxesAnswer(StrictModel):
    # One box per instance: asked "how many?", the 9B read "three iron bands" back for a chest with two.
    seen: str = Field(max_length=240)
    boxes: list[list[int]] = Field(max_length=16)
    confidence: float = Field(ge=0, le=100)


class LocateAnswer(StrictModel):
    seen: str = Field(max_length=200)
    visible: bool
    box: list[int] = Field(min_length=4, max_length=4)


class ColorAnswer(StrictModel):
    seen: str = Field(max_length=300)
    color: ColorName
    confidence: float = Field(ge=0, le=100)


class MaterialAnswer(StrictModel):
    seen: str = Field(max_length=300)
    material: MaterialName
    confidence: float = Field(ge=0, le=100)


@dataclass(frozen=True)
class JudgeContext:
    stage_id: str
    # What the object is ("chest"). The observer is told no more of the brief than this and one requirement.
    noun: str = "object"
    asset_kind: str = "prop"
    figure: bool = False
    # Shape renders have no surface: their shading is not the object's color or material.
    untextured: bool = False
    # Measured on this output, in words ("3 supports reach the floor").
    facts: tuple[str, ...] = field(default_factory=tuple)
    # Subjects the user gave a color, so a part's natural color says nothing about its material.
    colored: frozenset[str] = frozenset()


def _confidence(value: float) -> float:
    return value / 100 if value > 1 else value


def _plural(subject: str) -> str:
    return _PLURAL.get(subject, subject + "s")


def _center(box: list[int], axis: int) -> float:
    return (box[axis] + box[axis + 2]) / 2


def distinct_boxes(boxes: list[list[int]], *, overlap: float = 0.4) -> list[list[int]]:
    """The boxes without ones drawn twice over the same thing."""
    kept: list[list[int]] = []
    for box in boxes:
        if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
            continue
        for other in kept:
            width = min(box[2], other[2]) - max(box[0], other[0])
            height = min(box[3], other[3]) - max(box[1], other[1])
            shared = max(0, width) * max(0, height)
            union = ((box[2] - box[0]) * (box[3] - box[1]) + (other[2] - other[0]) * (other[3] - other[1]) - shared)
            if union and shared / union > overlap:
                break
        else:
            kept.append(box)
    return kept


def question_for(requirement: Requirement, *, figure: bool = False, whole: bool = False) -> tuple[str, type[StrictModel]]:
    """The kind's narrow question and the answer schema it expects."""
    subject, value = requirement.subject.replace("_", " "), requirement.value
    if requirement.kind == "count":
        return (f"Draw one box around each separate {requirement.subject} you can see, as [x1, y1, x2, y2] with "
                "coordinates from 0 to 1000. One box per object, never two boxes on the same one, and no box where you "
                f"are not sure there is a {requirement.subject}."), BoxesAnswer
    if requirement.kind == "placement" and requirement.side in {"front", "back"}:
        return (f"The first picture shows the front, the second the back. In which of them is the {subject} facing the "
                "viewer?"), FacingAnswer
    if requirement.kind == "placement" and requirement.side in {"left", "right"} and figure:
        return (f"Look at the first picture only. Say in head_shows whether you see a face (eyes), the back of a head, "
                f"a profile, or not_a_figure for an object. Give the box of the character's head as reference_box and "
                f"the box of the {subject} as item_box, each [x1, y1, x2, y2] with coordinates from 0 to 1000. Set "
                f"item_visible to false if the {subject} is not in the picture."), PlacementAnswer
    if requirement.kind == "placement" and requirement.side == "end":
        return (f"Where on the object is the {subject}? top: on the upper part; middle: around its middle height; "
                "bottom: underneath or at the base; one_end: sticking out at its left or right end; not_there: there "
                f"is no {subject}. Describe it first."), WhereAnswer
    if requirement.kind == "placement" and requirement.side in {"left", "right", "top", "bottom", "middle"}:
        return (f"Look at the first picture only. Give the box of the {subject} as item_box and the box of the whole "
                f"object as reference_box, each [x1, y1, x2, y2] with coordinates from 0 to 1000. Set item_visible to "
                f"false only if the {subject} is not in the picture."), ObjectPlacementAnswer
    if requirement.kind == "color" and whole:
        # A white mug with two red stripes was read as red.
        return (f"What is the main color of the {subject} itself? Ignore stripes, trim, patterns and other small parts, "
                "the background and lighting."), ColorAnswer
    if requirement.kind == "color":
        return f"What color is the {subject}? Ignore the background and lighting.", ColorAnswer
    if requirement.kind == "material" and material_class(value):
        return (f"What does the {subject} look like it is made of? Any kind of wood is wood; iron, steel, bronze or "
                "brass are metal; marble or granite are stone; cork is the pale speckled bark of stoppers."), MaterialAnswer
    inventory = ("First list in parts_seen every part, accessory and held item you can see, without being influenced "
                 "by the question. Say in where where the asked thing is, or write nowhere.")
    if requirement.kind == "absent":
        return (f"{inventory} Then answer: is there any {subject} anywhere on or around the object? Answer yes only "
                "if you can point to it."), InventoryAnswer
    if requirement.kind == "part":
        asked = requirement.text.removeprefix("has ") if requirement.text.startswith("has ") else requirement.text
        return (f"{inventory} Then answer: is this present: {asked}? Answer yes only if you can point to it; something "
                "that only resembles it does not count."), InventoryAnswer
    if requirement.kind == "placement":
        return f"Is the {subject} {requirement.side} the object?", PresenceAnswer
    if requirement.kind == "single":
        # ``value``: what the character carries, when it was made on its own and joined to the finished file. Asked only
        # about "one object", the judge counted a dwarf's axe as a second one (19 December).
        held = f" The {value} it holds or carries belongs to it and is not a separate object." if value else ""
        one = "character" if value else subject
        return (f"{inventory} Then answer: do the pictures show only one {one}, with no other separate objects "
                f"beside it?{held} Parts joined to it are not separate objects."), InventoryAnswer
    if requirement.kind == "style":
        return f"Does the overall look match this style: {value or subject}?", PresenceAnswer
    meaning = ""
    if value in {"closed", "open", "shut", "sealed"}:
        meaning = (" Closed means a lid, door or cover hides the inside. If you can see into the inside, such as an "
                   "interior floor or the inner side of a wall, it is open.")
    if value == "empty":
        meaning = " Empty means nothing lies inside it."
    return f"Is the {subject} {value}?{meaning} Look for evidence for and against before answering.", PresenceAnswer


def decide(requirement: Requirement, answer: Any, *, figure: bool) -> tuple[str, str]:
    """(pass/fail/unknown, what was seen) for one answer. A count from boxes is decided over the views together."""
    seen = str(getattr(answer, "seen", ""))
    if isinstance(answer, InventoryAnswer):
        seen = f"where: {answer.where}; sees {', '.join(answer.parts_seen)}"
    if isinstance(answer, CountAnswer):
        return ("pass" if answer.count == requirement.count else "fail"), f"counted {answer.count}: {seen}"
    if isinstance(answer, WhereAnswer):
        note = f"{answer.position.replace('_', ' ')}: {seen}"
        if answer.position == "not_there":
            return "unknown", note
        return ("pass" if answer.position == "one_end" else "fail"), note
    if isinstance(answer, FacingAnswer):
        note = f"{answer.visible_in.replace('_', ' ')}: {seen}"
        if answer.visible_in in {"cant_tell"}:
            return "unknown", note
        wanted = "first_picture" if requirement.side == "front" else "second_picture"
        return ("pass" if answer.visible_in in {wanted, "both"} else "fail"), note
    if isinstance(answer, (PlacementAnswer, ObjectPlacementAnswer)):
        return _decide_placement(requirement, answer, figure=figure, seen=seen)
    if isinstance(answer, ColorAnswer):
        note = f"looks {answer.color}: {seen}"
        if answer.color in {"cant_tell", "multicolored"}:
            return "unknown", note
        # "dark grey": the hue decides; a shade changes with the lighting.
        wanted = _COLOR_OK.get(requirement.value.split()[-1] if requirement.value else "", {requirement.value})
        return ("pass" if answer.color in wanted else "fail"), note
    if isinstance(answer, MaterialAnswer):
        note = f"looks like {answer.material}: {seen}"
        if answer.material in {"cant_tell", "other"}:
            return "unknown", note
        return ("pass" if answer.material == material_class(requirement.value) else "fail"), note
    if answer.answer == "cant_tell":
        return "unknown", f"cannot tell: {seen}"
    present = answer.answer == "yes"
    if requirement.kind == "absent":
        present = not present
    return ("pass" if present else "fail"), f"{answer.answer}: {seen}"


def _decide_placement(
    requirement: Requirement, answer: PlacementAnswer | ObjectPlacementAnswer, *, figure: bool, seen: str,
) -> tuple[str, str]:
    item, reference = answer.item_box, answer.reference_box
    head = getattr(answer, "head_shows", None)
    offset = _center(item, 0) - _center(reference, 0)
    note = (f"item center ({_center(item, 0):.0f}, {_center(item, 1):.0f}), reference center "
            f"({_center(reference, 0):.0f}, {_center(reference, 1):.0f})"
            + (f", head shows {head}" if head else "") + f": {seen}")
    if not answer.item_visible or item[2] <= item[0] or item[3] <= item[1]:
        return "unknown", f"not visible: {note}"
    if requirement.side in {"top", "bottom", "middle", "end"}:
        height = max(reference[3] - reference[1], 1)
        width = max(reference[2] - reference[0], 1)
        vertical = (_center(item, 1) - reference[1]) / height  # 0 top, 1 bottom
        if requirement.side == "top":
            return ("pass" if vertical < 0.4 else "fail"), note
        if requirement.side == "bottom":
            return ("pass" if vertical > 0.6 else "fail"), note
        if requirement.side == "middle":
            # Lines at a mug's rim passed as "around the middle" with a wider band.
            return ("pass" if 0.3 < vertical < 0.7 else "fail"), note
        outward = abs(offset) / (width / 2)  # 1 at the left or right end of the object
        return ("pass" if outward > 0.5 else "unknown" if outward > 0.3 else "fail"), note
    where = "middle" if abs(offset) < 60 else "picture_left" if offset < 0 else "picture_right"
    note = f"seen {where.replace('_', ' ')}: {note}"
    if where == "middle":
        return "unknown", note
    if figure:
        if head == "face":
            expected = "picture_left" if requirement.side == "right" else "picture_right"
        elif head == "back_of_head":
            expected = "picture_right" if requirement.side == "right" else "picture_left"
        else:
            return "unknown", note
    else:
        expected = "picture_right" if requirement.side == "right" else "picture_left"
    return ("pass" if where == expected else "fail"), note


def pick_views(kind: str, views: dict[str, Path], *, confirm: bool = False) -> list[tuple[str, Path]]:
    names = _VIEWS[kind][1 if confirm else 0]
    chosen = [(name, views[name]) for name in names if name in views and views[name].is_file()][:3]
    if confirm and not chosen:
        return pick_views(kind, views)
    return chosen


_VIEW_NAMES = {
    "concept": "the design picture", "concept_close": "the design picture, closer", "front": "front view",
    "quarter": "three-quarter view", "side": "side view", "back": "back view", "top": "view from above",
    "bottom": "view from below", "crop": "close view of the asked part",
}


def prompt_text(requirement: Requirement, context: JudgeContext, names: list[str]) -> str:
    whole = requirement.subject.split()[-1] in {context.noun, "object", "asset", "body"}
    # A geometry render cannot show a requested pigment or material. Ask for the physical part here;
    # its separate color/material requirements are evaluated on the painted output.
    appearance_value = any(word in _COLOR_OK for word in requirement.value.lower().split()) or bool(
        material_class(requirement.value.lower())
    )
    geometry_part = context.untextured and requirement.kind == "part" and appearance_value
    queried = requirement.model_copy(update={"text": f"has {requirement.subject.replace('_', ' ')}"}) if geometry_part else requirement
    question, _ = question_for(queried, figure=context.figure, whole=whole)
    lines = [f"You are looking at pictures of a 3D {context.noun or 'object'} ({context.asset_kind})."]
    if requirement.kind == "part" and requirement.source and not geometry_part:
        # Named alone, parts of a crate were not recognised: 19 of 29 labelled parts right, against 28 with the user's
        # words for that part. Only these words, never the brief; of 94 parts an asset lacked, none was then claimed.
        # The side is its own row: left in, it made the model see the shield and answer no.
        words = _SIDE_PHRASE.sub("", requirement.source).strip(" ,")
        if words:
            lines.append(f"The user's words for this part: \"{words}\".")
    if context.untextured:
        lines.append("These are renders of the bare 3D shape. The green-grey shading is not the object's color or material.")
    if context.facts:
        lines.append("Measured on this output: " + "; ".join(context.facts) + ".")
    lines.append("The pictures, in order: " + ", ".join(f"{i}. {_VIEW_NAMES.get(n, n)}" for i, n in enumerate(names, 1)) + ".")
    lines.append(question)
    lines.append("Describe what you see before you answer. Do not assume anything the pictures do not show.")
    return "\n".join(lines)


def _is_part_surface(requirement: Requirement, noun: str) -> bool:
    """A color or material of one part ("a golden lock"), to be judged on a crop of that part."""
    if requirement.kind not in {"color", "material"}:
        return False
    return requirement.subject.split()[-1] not in {noun, "object", "asset", "body"}


class RequirementJudge:
    def __init__(
        self, *, model: str, base_url: str = "http://127.0.0.1:11434/v1",
        client: LocalDeployStructuredClient | None = None, image_edge: int = 768,
        image_content: Callable[[Path], dict] | None = None, confirm_pass: frozenset[str] = frozenset({"placement"}),
        workers: int = 4, max_tokens: int = 700,
    ) -> None:
        self.model = model
        self.client = client or LocalDeployStructuredClient(base_url=base_url, timeout_seconds=600)
        if image_content is None:
            from .studio_qwen import _image_content

            image_content = lambda path: _image_content(path, max_edge=image_edge)  # noqa: E731
        self.image_content = image_content
        # Requirement kinds whose "pass" is also asked a second time: a swapped hand is the error a placement check
        # exists to catch.
        self.confirm_pass = confirm_pass
        self.workers = max(1, workers)
        self.max_tokens = max_tokens

    def _call(self, text: str, schema: type[StrictModel], images: list[tuple[str, Path]]) -> Any:
        content = [{"type": "text", "text": text}, *[self.image_content(path) for _, path in images]]
        return self.client.request(
            model=self.model, messages=[{"role": "user", "content": content}], response_model=schema,
            max_attempts=2, temperature=0.0, max_tokens=self.max_tokens, reasoning_effort="none",
        )

    def ask(self, requirement: Requirement, context: JudgeContext, images: list[tuple[str, Path]]) -> tuple[str, str, float]:
        _, schema = question_for(requirement, figure=context.figure)
        answer = self._call(prompt_text(requirement, context, [name for name, _ in images]), schema, images)
        result, detail = decide(requirement, answer, figure=context.figure)
        return result, detail, _confidence(answer.confidence)

    def _count(self, requirement: Requirement, views: dict[str, Path], context: JudgeContext) -> tuple[str, str, float]:
        """Each instance boxed on up to two views; the larger count stands (one view can hide an instance)."""
        found: list[tuple[str, int, str, float]] = []
        for confirm in (False, True):
            for name, path in pick_views("count", views, confirm=confirm)[:1]:
                answer = self._call(prompt_text(requirement, context, [name]), BoxesAnswer, [(name, path)])
                found.append((name, len(distinct_boxes(answer.boxes)), answer.seen, _confidence(answer.confidence)))
        if not found:
            return "unknown", "no pictures can answer this at this stage", 0.0
        counts = [count for _, count, _, _ in found]
        detail = "; ".join(f"{count} boxed on {_VIEW_NAMES.get(name, name)}" for name, count, _, _ in found)
        detail += f": {found[0][2]}"
        wanted, most = int(requirement.count or 0), max(counts)
        confidence = min(item[3] for item in found)
        if most == wanted:
            return "pass", detail, confidence
        if most > wanted or len(set(counts)) == 1:
            return "fail", detail, confidence
        return "unknown", detail, 0.0

    def _crop_of(self, requirement: Requirement, views: dict[str, Path], context: JudgeContext, folder: Path) -> Path | None:
        """A close picture of one part, located on the first view that shows it."""
        from PIL import Image

        subject = requirement.subject.replace("_", " ")
        for name, path in pick_views(requirement.kind, views)[:2]:
            answer = self._call(
                f"Find the {subject} on this {context.noun}. Give its box as [x1, y1, x2, y2] with coordinates from 0 "
                f"to 1000. Set visible to false if there is no {subject} in the picture.", LocateAnswer, [(name, path)])
            box = answer.box
            if not answer.visible or box[2] - box[0] < 5 or box[3] - box[1] < 5:
                continue
            with Image.open(path) as image:
                width, height = image.size
                pad_x, pad_y = (box[2] - box[0]) * 0.15, (box[3] - box[1]) * 0.15
                region = (max(0, int((box[0] - pad_x) / 1000 * width)), max(0, int((box[1] - pad_y) / 1000 * height)),
                          min(width, int((box[2] + pad_x) / 1000 * width)),
                          min(height, int((box[3] + pad_y) / 1000 * height)))
                if region[2] - region[0] < 8 or region[3] - region[1] < 8:
                    continue
                crop = image.convert("RGB").crop(region)
                scale = 384 / max(crop.size)
                if scale > 1:
                    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
                out = folder / f"crop_{requirement.id}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                crop.save(out)
                return out
        return None

    def judge_one(self, requirement: Requirement, views: dict[str, Path], context: JudgeContext,
                  folder: Path | None = None) -> RequirementResult:
        def done(result: str, detail: str, confidence: float, method: str = "judge") -> RequirementResult:
            return RequirementResult(requirement_id=requirement.id, stage_id=context.stage_id, result=result,
                                     detail=detail[:600], confidence=max(0.0, min(1.0, confidence)), method=method)

        if requirement.verifier == "none":
            return done("unknown", requirement.unverifiable or "nothing can verify this", 0.0, "none")
        look = "end" if requirement.kind == "placement" and requirement.side == "end" else requirement.kind
        first_views = pick_views(look, views)
        if requirement.kind == "placement" and requirement.side in {"front", "back"}:
            # Front and back need both pictures, in that order; a concept shows only the front.
            first_views = [(name, views[name]) for name in ("front", "back") if name in views and views[name].is_file()]
            if len(first_views) < 2:
                if requirement.side == "back":
                    return done("unknown", "the pictures at this stage do not show the back", 0.0, "none")
                first_views = pick_views("part", views)
        if not first_views:
            return done("unknown", "no pictures can answer this at this stage", 0.0, "none")
        try:
            if requirement.kind == "count":
                result, detail, confidence = self._count(requirement, views, context)
                return done(result, detail, confidence)
            if _is_part_surface(requirement, context.noun) and folder is not None:
                crop = self._crop_of(requirement, views, context, folder)
                if crop is not None and requirement.kind == "material" and material_class(requirement.value) == "cork" \
                        and requirement.subject not in context.colored:
                    # A purple stopper was called cork twice: the model takes the shape for the material.
                    share = color_share(crop, {"tan", "brown", "orange", "yellow"}, central=True)
                    if share < 0.4:
                        return done("fail", f"only {share:.0%} of the {requirement.subject} is tan or brown, as cork is",
                                    0.9, "measured")
                if crop is not None:
                    result, detail, confidence = self.ask(requirement, context, [("crop", crop)])
                    if result != "fail":
                        return done(result, detail, confidence)
                    again, again_detail, again_confidence = self.ask(requirement, context, [("crop", crop), *first_views[:1]])
                    if again == "fail":
                        return done("fail", f"{detail} / second look: {again_detail}", min(confidence, again_confidence))
                    return done("unknown", f"the two looks disagree: {detail} / {again_detail}", 0.0)
            result, detail, confidence = self.ask(requirement, context, first_views)
        except Exception as exc:  # an unanswered requirement is unknown, never a pass
            return done("unknown", f"the reviewer did not answer: {exc}", 0.0, "none")
        if result == "pass" and requirement.kind not in self.confirm_pass:
            return done(result, detail, confidence)
        second_views = pick_views(look, views, confirm=True)
        if requirement.kind == "placement" and requirement.side in {"front", "back"}:
            second_views = first_views
        elif [p for _, p in second_views] == [p for _, p in first_views]:
            second_views = list(reversed(second_views))
        try:
            again, again_detail, again_confidence = self.ask(requirement, context, second_views)
        except Exception as exc:
            return done("unknown", f"{detail} / the second look did not answer: {exc}", 0.0)
        both = f"{detail} / second look: {again_detail}"
        if again == result:
            return done(result, both, min(confidence, again_confidence))
        if result == "unknown" and again == "pass" and requirement.kind not in self.confirm_pass:
            return done("pass", both, again_confidence)  # a kind whose pass must be confirmed needs two passes
        return done("unknown", f"the two looks disagree ({result} / {again}): {both}", 0.0)

    def judge(self, requirements: list[Requirement], views: dict[str, Path], context: JudgeContext,
              folder: Path | None = None) -> list[RequirementResult]:
        if not requirements:
            return []
        context = replace(context, colored=context.colored | {item.subject for item in requirements if item.kind == "color"})
        if folder is None and views:
            folder = next(iter(views.values())).parent / "requirement_crops"
        if self.workers == 1 or len(requirements) == 1:
            return [self.judge_one(item, views, context, folder) for item in requirements]
        # Each call carries the run's trace context, so every question is recorded under this stage.
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, self.judge_one, item, views, context, folder)
                       for item in requirements]
            return [future.result() for future in futures]


# ------------------------------------------------------------------------------------------------ measured context

def color_name(red: int, green: int, blue: int) -> str:
    import colorsys

    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    if value < 0.18:
        return "black"
    if saturation < 0.14:
        return "white" if value > 0.82 else "gray"
    if 10 <= degrees < 48:
        if value < 0.72:
            return "brown"
        return "tan" if saturation < 0.55 else "orange"
    if degrees < 10 or degrees >= 340:
        return "red"
    if degrees < 68:
        return "yellow" if value >= 0.6 else "brown"
    if degrees < 170:
        return "green"
    if degrees < 258:
        return "blue"
    if degrees < 300:
        return "purple"
    return "pink"


def color_shares(image: Path, *, cutout: Path | None = None, top: int = 3) -> str:
    """"brown 62%, tan 20%": the object's main colors in a picture. The background is the cutout's transparent area,
    or else whatever matches the picture's corners."""
    from PIL import Image

    with Image.open(image) as source:
        picture = source.convert("RGB")
        picture.thumbnail((160, 160))
    pixels = list(getattr(picture, "get_flattened_data", picture.getdata)())
    mask: list[bool]
    if cutout is not None and cutout.is_file():
        with Image.open(cutout) as keyed:
            alpha = keyed.convert("RGBA").getchannel("A").resize(picture.size)
        mask = [value > 127 for value in getattr(alpha, "get_flattened_data", alpha.getdata)()]
    else:
        width, height = picture.size
        corners = [picture.getpixel(p) for p in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1))]
        mask = [min(sum(abs(a - b) for a, b in zip(pixel, corner)) for corner in corners) > 40 for pixel in pixels]
    counts: dict[str, int] = {}
    for pixel, inside in zip(pixels, mask):
        if inside:
            name = color_name(*pixel)
            counts[name] = counts.get(name, 0) + 1
    total = sum(counts.values())
    if not total:
        return ""
    ranked = sorted(counts.items(), key=lambda item: -item[1])[:top]
    return ", ".join(f"{name} {count / total:.0%}" for name, count in ranked if count / total >= 0.05)


def color_share(image: Path, colors: set[str], *, cutout: Path | None = None, central: bool = False) -> float:
    """The share of the object's pixels (``central``: of the middle of a part crop) that have one of ``colors``."""
    pixels, mask, _ = _object_pixels(image, cutout, central)
    inside = [pixel for pixel, keep in zip(pixels, mask) if keep]
    return sum(color_name(*p) in colors for p in inside) / len(inside) if inside else 0.0


_BANDS = {"top": (0.0, 0.35), "middle": (0.3, 0.7), "bottom": (0.65, 1.0)}


def _object_pixels(image: Path, cutout: Path | None, central: bool = False) -> tuple[list[tuple[int, int, int]], list[bool], int]:
    """The picture's pixels, which of them belong to the object, and the row width."""
    from PIL import Image

    with Image.open(image) as source:
        picture = source.convert("RGB")
    if central:
        width, height = picture.size
        picture = picture.crop((width // 4, height // 4, width - width // 4, height - height // 4))
    picture.thumbnail((200, 200))
    pixels = list(getattr(picture, "get_flattened_data", picture.getdata)())
    if central:
        return pixels, [True] * len(pixels), picture.width
    if cutout is not None and cutout.is_file():
        with Image.open(cutout) as keyed:
            alpha = keyed.convert("RGBA").getchannel("A").resize(picture.size)
        return pixels, [a > 127 for a in getattr(alpha, "get_flattened_data", alpha.getdata)()], picture.width
    width, height = picture.size
    corners = [picture.getpixel(p) for p in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1))]
    return pixels, [min(sum(abs(a - b) for a, b in zip(p, c)) for c in corners) > 40 for p in pixels], width


def widest_row(image: Path, colors: set[str], band: tuple[float, float], *, cutout: Path | None = None) -> float:
    """Within a height band of the object (0 top, 1 bottom), the largest share any pixel row has of ``colors``."""
    pixels, inside, width = _object_pixels(image, cutout)
    rows = []
    for start in range(0, len(pixels), width):
        row = [pixel for pixel, keep in zip(pixels[start:start + width], inside[start:start + width]) if keep]
        rows.append((len(row), sum(color_name(*pixel) in colors for pixel in row)))
    used = [index for index, (count, _) in enumerate(rows) if count]
    if not used:
        return 0.0
    top, height = used[0], max(used[-1] - used[0], 1)
    longest = max(count for count, _ in rows)
    return max((hits / count for index, (count, hits) in enumerate(rows)
                if count >= 0.4 * longest and band[0] <= (index - top) / height <= band[1]), default=0.0)


def missing_paint(requirements: list[Requirement], views: dict[str, Path], *, cutout: Path | None = None,
                  ) -> dict[str, tuple[str, str]]:
    """Stripes whose requested color covers almost none of the object: (result, detail) per requirement id. A mug with
    faint red scratches passed "has a stripe" and "the stripe is red"; real stripes measured 16-33% red, the
    scratches 1-6% (30 November). Only ever fails or leaves unknown; the model still judges a visible stripe."""
    picture = next((views[name] for name in ("concept", "front", "quarter") if name in views and views[name].is_file()),
                   None)
    found: dict[str, tuple[str, str]] = {}
    if picture is None:
        return found
    stripes = {item.subject: item for item in requirements
               if item.kind == "color" and item.subject.split()[-1] == "stripe" and item.value}
    whole = {item.value for item in requirements if item.kind == "color" and item.subject.split()[-1] != "stripe"}
    for subject, color in stripes.items():
        word = color.value.split()[-1]
        wanted = _COLOR_OK.get(word)
        if not wanted or any(value.split()[-1] == word for value in whole):
            continue  # on an object of the same color the share says nothing
        keyed = cutout if picture == views.get("concept") else None
        share = color_share(picture, wanted, cutout=keyed)
        if share >= 0.08:
            # A stripe around something shows from the side as a row of its color across the object, at that height.
            place = next((item for item in requirements if item.subject == subject and item.kind == "placement"
                          and item.side in _BANDS), None)
            if place is not None:
                widest = widest_row(picture, wanted, _BANDS[place.side], cutout=keyed)
                if widest < 0.5:
                    found[place.id] = ("fail", f"no row across the {place.side} is mostly {word} (widest {widest:.0%}): "
                                       "no stripe runs around there")
            continue
        note = f"only {share:.0%} of the object is {word}: no visible {word} stripe"
        for item in requirements:
            if item.subject == subject and item.kind in {"part", "count", "color"}:
                found[item.id] = ("fail", note)
            elif item.subject == subject:
                found[item.id] = ("unknown", note)
    return found


def mesh_facts(values: Any) -> list[str]:
    """The measured numbers a visual requirement can use, in words."""
    facts = []
    if getattr(values, "height_to_width", 0):
        facts.append(f"height is {values.height_to_width:.1f} times the width")
    if getattr(values, "supports", 0):
        facts.append(f"{values.supports} supports reach the floor")
    roundness = getattr(values, "top_roundness", None)
    if roundness is not None and getattr(values, "top_surface_ratio", 0) >= 0.6:
        facts.append(f"the top outline is {'round' if roundness < 0.9 else 'square-cornered'}")
    if getattr(values, "largest_floating_share", 0) >= 0.003:
        facts.append(f"a separate piece ({values.largest_floating_share:.1%} of the surface) floats apart")
    return facts
