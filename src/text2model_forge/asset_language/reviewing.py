"""Ask the local vision model whether a drawing shows what its program asks for, before any time goes into geometry.

A measurement cannot see that a goblin came out pink or that a person stands behind a shield. Each question is one
plain fact with a yes or no answer. Some facts hold for every drawing of a kind, others come from `must` lines for one
part or for all of them.
Only a clear no refuses a drawing. When the reviewer cannot tell, the drawing stays and the receipt says so.
"""

from __future__ import annotations

from pathlib import Path

from ..asset_judge import Check, ChecklistJudge
from .program import Piece, Program

# What every drawing of one kind has to show, whatever its words are.
ALWAYS = {
    "held": ("It shows a single piece of equipment by itself, and nobody and nothing stands behind it or carries it",),
    "surface": ("It shows one flat material only, with no pieces of armour, weapons, straps or other made objects lying on it",),
    "effect": ("It floats by itself in black emptiness, and no ground, wall, frame or person is drawn with it",),
}
# A body is drawn the way its program says it stands: on two legs from the front and the back, on four legs once.
BODY = {
    None: ("It shows the same figure twice, once from the front and once from the back, each complete from head to feet",),
    4: ("It shows one single animal by itself, standing on its four legs, complete from its nose to its tail",),
}


def facts(program: Program, piece: Piece, kind: str) -> list[str]:
    return [*(BODY[program.stands] if kind == "body" else ALWAYS.get(kind, ())), *program.facts, *piece.facts]


def reviewer(settings) -> ChecklistJudge:
    return ChecklistJudge(model=settings.get("studio.model"), base_url=settings.get("studio.localdeploy_url"), ask_twice=False,
                          subject="a drawing made for a game", doubt="the drawing")


def release(judge: ChecklistJudge, settings) -> None:
    """Give the card back. The image model does not fit beside the reviewer."""
    from ..studio_pipeline import _VramHandoff

    _VramHandoff._free_llm(settings.get("studio.localdeploy_url"), judge.model)


def ask(judge: ChecklistJudge, wanted: list[str], picture: Path) -> dict[str, dict]:
    """One answer for each fact: pass, fail or unknown, with what the reviewer saw."""
    answers = {}
    for fact in wanted:
        check = Check(id="fact", kind="visual", severity="major", description=fact[:300],
                      question=f'Is this true of the drawing? "{fact.strip().rstrip(".")}."', views=["drawing"])
        seen = judge.visual(check, {"drawing": picture})
        if seen.detail.startswith("the reviewer did not answer"):
            raise ValueError(f"{seen.detail}. Start the local reviewer or leave out --review")
        answers[fact] = {"answer": seen.result, "seen": seen.detail[:300]}
    return answers
