"""The Character Card: what a briefed character is, for every stage (docs/plan.md "Characters from words").

Before any stage runs, the 9B turns the brief ("an ice ogre with a club") into a typed card:

- the body plan (a family the skeletons know);
- size and build;
- how it gets around;
- movement qualities from a fixed list;
- what it holds, in which hand;
- the looks that do not change motion (ice, fire, colours);
- the nearest archetype in the lexicon;
- a canonical motion caption in the words the motion model was trained on.

The card extends F1's Behaviour Sheet (held items become ``rigid_held`` parts once the asset is found to hold them). It
feeds the concept and mesh prompts, the skeleton the rig stage must find, and the motion request
(:func:`motion_request`). At the end :func:`motion_checks` turns every card field into a measured check for the 9B
judge.

A word the lexicon has never seen ("cyclops") is the 9B's to place: the prompt lists the archetypes and asks for the
nearest. :func:`fallback_card` reads the brief by keywords when no model is available; it never guesses an archetype
it cannot find.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import Field

from .learn.curation import archetypes as A
from .learn.curation import taxonomy as T
from .learn.motion_qualities import froude_retime
from .schemas import StrictModel

Family = Literal["humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "kaiju", "floating"]
Build = Literal["small", "slight", "average", "stocky", "heavy", "hulking"]
Quality = Literal["heavy", "light", "slow", "quick", "smooth", "jerky", "upright", "hunched", "wide_stance",
                  "narrow_stance", "swagger", "stiff", "shambling", "graceful", "sneaky"]
Hand = Literal["l", "r", "both"]
Grip = Literal["one_hand", "two_hands", "strap", "shoulder", "hip"]
FAMILIES = Family.__args__                     # type: ignore[attr-defined]
QUALITY_WORDS = Quality.__args__               # type: ignore[attr-defined]
TYPICAL_HEIGHT_M = {"small": 1.0, "slight": 1.7, "average": 1.75, "stocky": 1.35, "heavy": 1.9, "hulking": 2.8}


class HeldItem(StrictModel):
    category: str = Field(min_length=1, max_length=24)          # sword, shield, staff, club, torch, bow
    hand: Hand
    grip: Grip
    length_m: float | None = Field(default=None, gt=0, le=20, allow_inf_nan=False)
    mass_kg: float | None = Field(default=None, gt=0, le=500, allow_inf_nan=False)


class CharacterCard(StrictModel):
    source: str = Field(max_length=200)                          # the user's words for the character, unchanged
    family: Family
    archetype: str | None = None                                 # the nearest lexicon archetype, or None
    height_m: float = Field(gt=0.05, le=200, allow_inf_nan=False)
    build: Build = "average"
    locomotion: Literal["walks", "hovers", "flies", "swims", "slithers"] = "walks"
    qualities: list[Quality] = Field(default_factory=list, max_length=8)
    held_items: list[HeldItem] = Field(default_factory=list, max_length=6)
    looks_only: list[str] = Field(default_factory=list, max_length=12)   # words that change looks, never motion
    sex: Literal["", "female", "male"] = ""                      # only when the brief says so
    motion_caption: str = Field(max_length=200)                  # in the training vocabulary: "An ogre lumbers forward."


def card_prompt(brief: str) -> str:
    """The 9B's instruction: the brief to a card, with the lexicon to choose the archetype from."""
    lines = []
    for name, entry in A.lexicon().items():
        lines.append(f"- {name} ({entry['family']}): {', '.join(entry['words'])}")
    return (
        "Describe the character in the user's brief as JSON for an animation system. Answer with one JSON object only.\n"
        "source: the user's words naming the character, copied exactly.\n"
        f"family: its body plan, one of {', '.join(FAMILIES)}. A person, elf, orc, ogre, knight or zombie is humanoid; "
        "two legs and a heavy tail (kaiju, dinosaur, lizard folk) is kaiju; a body that floats with no legs (djinn, "
        "genie, ghost, wraith) is floating.\n"
        "archetype: the closest archetype from this list, by how the character moves, or null if none fits. A creature "
        "not on the list takes the nearest one (a cyclops or a yeti moves like an ogre).\n" + "\n".join(lines) + "\n"
        f"height_m: its standing height in metres. build: one of {', '.join(Build.__args__)}.\n"   # type: ignore[attr-defined]
        "locomotion: walks, hovers, flies, swims or slithers.\n"
        f"qualities: up to four from {', '.join(QUALITY_WORDS)}, for how it moves.\n"
        "held_items: each thing it holds or wears on an arm: category (one word), hand (l, r or both), grip (one_hand, "
        "two_hands, strap, shoulder, hip). Right hand unless the user says otherwise; a shield is on the left arm.\n"
        "looks_only: words that change how it looks but not how it moves (ice, fire, colours, materials).\n"
        "sex: female or male only if the user says so, else empty.\n"
        "motion_caption: one plain sentence in this form: subject, verb, how, where, then what it holds. Use the "
        "archetype's own word as the subject (\"An ogre lumbers forward, holding a club in the right hand.\").\n\n"
        f"USER_BRIEF:\n{brief}"
    )


def parse_card(text: str) -> CharacterCard:
    """The 9B's answer as a card; the first JSON object in the text, validated strictly."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in the answer")
    data = json.loads(match.group(0))
    if data.get("archetype") not in (None, "") and data["archetype"] not in A.lexicon():
        raise ValueError(f"archetype {data['archetype']!r} is not in the lexicon")
    data["archetype"] = data.get("archetype") or None
    return CharacterCard.model_validate(data)


# --------------------------------------------------------------------------- without a model

HELD = {"sword": ("r", "one_hand"), "axe": ("r", "one_hand"), "club": ("r", "one_hand"), "mace": ("r", "one_hand"),
        "hammer": ("r", "one_hand"), "dagger": ("r", "one_hand"), "knife": ("r", "one_hand"), "torch": ("l", "one_hand"),
        "lantern": ("r", "one_hand"), "wand": ("r", "one_hand"), "scepter": ("r", "one_hand"),
        "sceptre": ("r", "one_hand"), "shield": ("l", "strap"), "bow": ("l", "one_hand"), "staff": ("both", "two_hands"),
        "spear": ("both", "two_hands"), "halberd": ("both", "two_hands"), "greatsword": ("both", "two_hands"),
        "greataxe": ("both", "two_hands"), "rifle": ("both", "two_hands"), "pistol": ("r", "one_hand")}
LOOKS = ("ice", "fire", "frost", "flame", "stone", "shadow", "golden", "silver", "crystal", "red", "blue", "green", "black",
         "white", "purple", "dark", "light", "glowing")
SIZE = {"giant": 3.5, "huge": 3.0, "towering": 4.0, "colossal": 30.0, "tiny": 0.3, "small": 1.0, "little": 1.0}


def fallback_card(brief: str) -> CharacterCard:
    """A card read from the brief's words alone: archetype words, held-item words, size and look words. No archetype
    is guessed for a word the lexicon lacks; the 9B's card replaces this one whenever the model runs."""
    words = re.findall(r"[a-z]+", brief.lower())
    text = " ".join(words)
    archetype = next((name for name, entry in A.lexicon().items()
                      if any(re.search(rf"\b{re.escape(w)}s?\b", text) for w in entry["words"] + entry.get("words_female", [])
                             + entry.get("words_male", []))), None)
    family = A.lexicon()[archetype]["family"] if archetype else "humanoid"
    body = (A.lexicon()[archetype].get("bodies") or [""])[0] if archetype else ""
    from .learn.synth.rigs import BODY_BUILD

    build = BODY_BUILD.get(body, "average")
    height = next((SIZE[w] for w in words if w in SIZE), TYPICAL_HEIGHT_M[build])
    if family == "kaiju" and not any(w in SIZE for w in words):
        height = 50.0
    held: list[HeldItem] = []
    for w in words:
        item = w[:-1] if w.endswith("s") and w[:-1] in HELD else w
        if item in HELD and not any(h.category == item for h in held):
            hand, grip = HELD[item]
            if re.search(rf"\bleft hand\b[^.]*\b{item}|\b{item}\b[^.]*\bleft hand\b", text) and hand == "r":
                hand = "l"
            held.append(HeldItem(category=item, hand=hand, grip=grip))
    sex = "female" if re.search(r"\b(female|woman|girl|queen|she|her)\b", text) else (
        "male" if re.search(r"\b(male|man|boy|king|he|his)\b", text) else "")
    locomotion = {"floating": "hovers", "marine": "swims", "serpent": "slithers", "bird": "flies"}.get(family, "walks")
    card = CharacterCard(source=brief[:200], family=family, archetype=archetype, height_m=height, build=build,
                         locomotion=locomotion, held_items=held, looks_only=[w for w in words if w in LOOKS],
                         sex=sex, motion_caption="")
    return card.model_copy(update={"motion_caption": motion_caption(card, "idle")})


# --------------------------------------------------------------------------- downstream


def motion_caption(card: CharacterCard, action: str, *, direction: str = "") -> str:
    """The canonical caption for ``action`` by this character, in the training vocabulary (persona captions' form).

    The subject is the user's own word when it is one of the archetype's ("a troll"), else a word of the archetype
    (a cyclops is captioned as an ogre: the motion model never saw "cyclops")."""
    from .learn.synth.v3 import props_phrase

    phrase = props_phrase(tuple((h.category, h.hand, h.grip) for h in card.held_items))
    if not card.archetype:
        return T.caption(card.family, action, direction=direction, phrase=phrase)
    entry = A.lexicon()[card.archetype]
    words = list(entry["words"]) + (list(entry.get(f"words_{card.sex}", [])) if card.sex else [])
    said = next((w for w in words if re.search(rf"\b{re.escape(w)}\b", card.source.lower())), None)
    word = said or A.pick_word(card.archetype, card.source, sex=card.sex)
    return T.caption(card.family, action, direction=direction, subject=A.article(word), phrase=phrase,
                     verb=entry.get("verbs", {}).get(action, ""))


def motion_request(card: CharacterCard, brief: str, action: str, *, direction: str = "") -> dict[str, Any]:
    """What the motion model is asked for: the user's words and the canonical caption, the family, the held items as
    prop tokens, and the retime for size (a giant's clip plays slower: equal Froude number)."""
    return {"texts": [brief, motion_caption(card, action, direction=direction)], "family": card.family,
            "action": action, "archetype": card.archetype,
            "props": [h.model_dump() for h in card.held_items],
            "retime": round(froude_retime(card.height_m), 3) if card.family in ("humanoid", "kaiju", "floating") else 1.0}


def motion_checks(card: CharacterCard, action: str, qualities: dict[str, float], *, family_read: str,
                  held_rigid: dict[str, bool] | None = None) -> list[dict[str, Any]]:
    """Every card field as a measured check on a generated clip, for the 9B judge: the skeleton's family, each held item
    staying rigid in its hand, and the archetype's measured signs. Looks-only words are never checked on motion."""
    out = [{"field": "family", "expected": card.family, "measured": family_read, "passed": family_read == card.family}]
    for item in card.held_items:
        rigid = (held_rigid or {}).get(item.category)
        out.append({"field": f"held:{item.category}", "expected": f"rigid in hand {item.hand}", "measured": rigid,
                    "passed": rigid})
    if card.archetype:
        fit = A.fits(card.archetype, action, qualities)
        out.append({"field": "archetype", "expected": card.archetype, "measured": {k: qualities.get(k) for k in
                    sorted(qualities)}, "passed": fit})
    return out
