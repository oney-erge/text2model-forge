"""The skeleton families the family token distinguishes (no torch, so the data code can import it).

The list matches ``learn.curation.taxonomy.FAMILY_SUBJECT`` (a test keeps the two in step). A checkpoint's family
embedding is indexed by position, so only ever append a family; the last entry is the catch-all.
"""
from __future__ import annotations

FAMILIES = ("humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "kaiju", "other")


def family_index(family: str | None) -> int:
    """The family's token index; a family the list does not know maps to ``"other"``."""
    return FAMILIES.index(family) if family in FAMILIES else FAMILIES.index("other")
