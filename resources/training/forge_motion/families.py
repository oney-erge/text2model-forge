"""The skeleton families the family token distinguishes (no torch, so the data code can import it).

The list matches ``learn.curation.taxonomy.FAMILY_SUBJECT`` (a test keeps the two in step). A checkpoint's family
embedding is indexed by position, so only ever append a family; the last entry is the catch-all.
"""
from __future__ import annotations

FAMILIES = ("humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "kaiju", "floating", "other")


def family_index(family: str | None) -> int:
    """The family's token index; a family the list does not know maps to ``"other"``."""
    return FAMILIES.index(family) if family in FAMILIES else FAMILIES.index("other")


# Held items (docs/plan.md "Characters from words"; data plan 11B D7.8): what a hand holds, as tokens T2 v2 adds to its
# conditioning. Index 0 is "none" (padding); like the families, only ever append, and an unknown kind is "other".
PROP_CATEGORIES = ("none", "other", "sword", "shield", "axe", "greataxe", "club", "mace", "hammer", "dagger", "knife",
                   "spear", "polearm", "staff", "wand", "scepter", "bow", "pistol", "rifle", "torch", "lantern", "box",
                   "phone", "grenade", "book")
PROP_HANDS = ("none", "r", "l", "both")
MAX_PROPS = 3


def prop_tokens(props: list[dict] | None) -> tuple[list[int], list[int]]:
    """Up to ``MAX_PROPS`` held items as (category ids, hand ids), padded with 0."""
    categories, hands = [0] * MAX_PROPS, [0] * MAX_PROPS
    for k, prop in enumerate((props or [])[:MAX_PROPS]):
        category = prop.get("category", "")
        categories[k] = PROP_CATEGORIES.index(category) if category in PROP_CATEGORIES[2:] else 1
        hands[k] = PROP_HANDS.index(prop.get("hand")) if prop.get("hand") in PROP_HANDS[1:] else 1
    return categories, hands
