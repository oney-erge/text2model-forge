"""The style input of T2 (docs/plan.md, "Next: trained models on Hugging Face", R2; 11 December).

Run 8 showed that character words in captions do not teach style (12.5% of pairs). The character lookup, which picks a
real 100STYLE style per character, reached 50-67% on unseen words. So the model gets style as an input of its own,
learnt from rows whose style is known:

* a row taken from a 100STYLE performance (100STYLE itself, the persona set, the kaiju walking styles) has the token
  ``100style:<name>`` (its ``performance_id`` is ``100style:100style-<Name>_<gait>``);
* any other row with a stated style other than neutral (``style``: sneaky, injured, zombie, animal:duck, ...) has that;
* every other row has none (index 0), which is also what style dropout and the unconditional pass use.

At inference a prompt's token comes from its character (``characters.archetype_of`` -> the archetype's main 100STYLE
style, the lexicon's mapping, not a learnt one) or from a style the taxonomy finds in its words; else none.
"""
from __future__ import annotations

import re
from typing import Any

NONE = "<none>"
_PERFORMANCE = re.compile(r"^100style:100style-([A-Za-z]+)_")


def row_style(row: dict[str, Any]) -> str | None:
    """A training row's style token, or None."""
    match = _PERFORMANCE.match(str(row.get("performance_id") or ""))
    if match:
        return f"100style:{match.group(1).lower()}"
    style = row.get("style")
    if isinstance(style, str) and style and style != "neutral":
        return style
    return None


def clip_style(entry: dict[str, Any]) -> str | None:
    """A cache entry's token: the ``style_token`` the cache recorded from its row, else read from the entry itself."""
    return entry["style_token"] if "style_token" in entry else row_style(entry)


def vocabulary(entries) -> list[str]:
    """Index 0 is no style; then every style the rows or cache entries carry, sorted."""
    return [NONE] + sorted({s for s in (clip_style(e) for e in entries) if s})


def index_of(vocab: list[str], style: str | None) -> int:
    return vocab.index(style) if style in vocab else 0


def prompt_style(prompt: str, family: str = "humanoid") -> str | None:
    """The token a prompt asks for: its character's main 100STYLE style, else a style the taxonomy reads in it."""
    from text2model_forge.learn.curation import archetypes as A
    from text2model_forge.learn.curation.taxonomy import detect_style

    from .characters import archetype_of
    from .ways import way_of_caption

    found = archetype_of(prompt)
    if found:
        main = A.main_style(found[0])
        if main:
            return f"100style:{main.lower()}"
    way = way_of_caption(prompt) if family == "humanoid" else ""       # a taught phrase in the sentence carries its own token
    if way:
        return f"100style:{way}"
    style = detect_style(prompt, family)
    return style if style and style != "neutral" else None
