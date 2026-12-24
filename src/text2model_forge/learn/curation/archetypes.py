"""Archetypes: the characters a brief can name, and the persona captions that teach them (data plan 11B D7.2-D7.4).

The lexicon (``resources/registry/archetypes.json``) is written by hand: an archetype's words, the body-bank bodies it
has, the verbs its captions use, and its seeds (100STYLE styles and Mesh2Motion clips that show how it moves). Its
*signs* are measured, never written: :func:`compute_signs` compares the seeds' movement qualities
(``learn.motion_qualities``) with neutral movement of the same action, and keeps each quality whose median moves by
at least half the neutral spread. ``archetype_signs.json`` holds them with the neutral medians.

A persona caption ("An ogre lumbers forward.") goes on a row only when:

- the row is one of the archetype's seeds (its 100STYLE style, or its Mesh2Motion clip), and
- its measured qualities fall on the archetype's side of the neutral median for most of its signs (:func:`fits`).

Held-out words never appear in a caption; the archetype exam asks for them.
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.paths import resource_root

from . import taxonomy as T

REGISTRY = resource_root() / "registry"
LEXICON = REGISTRY / "archetypes.json"
SIGNS = REGISTRY / "archetype_signs.json"
SIGN_EFFECT = 0.5          # a quality is a sign when the seeds' median moves by half the neutral IQR or more
SIGN_MIN_ROWS = 8          # seeds and neutral rows needed per action to measure signs
FIT_SHARE = 2 / 3          # a row fits when this share of the signs point its way
IQR_FLOOR = 0.15           # the neutral spread is at least this share of its median
SIGN_QUALITIES = ("speed_h_s", "cadence_hz", "step_h", "bob_h", "strike_h_s", "stance_h", "lean_deg", "head_height",
                  "arm_swing_h", "hands_forward_h", "hands_spread_h", "activity_h_s", "jerk_log")


@lru_cache(maxsize=1)
def lexicon() -> dict[str, dict[str, Any]]:
    """Every archetype by name."""
    data = json.loads(LEXICON.read_text(encoding="utf-8"))
    return {a["name"]: a for a in data["archetypes"]}


def signs() -> dict[str, Any]:
    """The measured signs (``archetype_signs.json``), or an empty table before they are measured."""
    return json.loads(SIGNS.read_text(encoding="utf-8")) if SIGNS.exists() else {"archetypes": {}, "neutral": {}}


def held_out_words() -> set[str]:
    return {w for a in lexicon().values() for w in a.get("held_out", [])}


def archetype_of_body(body: str) -> list[str]:
    """The archetypes a body-bank body can be (an "ogre" body is an ogre, an "elf" body an elf or an archer)."""
    return [name for name, a in lexicon().items() if body in a.get("bodies", [])]


def seeds_100style(style: str) -> list[str]:
    """The archetypes whose seeds include this 100STYLE style ("heavyset" -> ["ogre"])."""
    return [name for name, a in lexicon().items() if style in a["seeds"].get("100style", [])]


def article(word: str) -> str:
    return ("An " if word[:1].lower() in "aeiou" else "A ") + word


def pick_word(archetype: str, key: str, k: int = 0, sex: str = "") -> str:
    """A word for the archetype, the same for the same row (``key``) every time; ``k`` picks the next one.

    ``sex`` ("female" or "male") adds the archetype's gendered words, only where the body or the source records it."""
    entry = lexicon()[archetype]
    words = list(entry["words"]) + list(entry.get(f"words_{sex}", []) if sex in ("female", "male") else [])
    n = int(hashlib.sha1(f"{archetype}|{key}".encode()).hexdigest(), 16)
    return words[(n + k) % len(words)]


def persona_caption(archetype: str, family: str, action: str, *, key: str, k: int = 0, style: str = "neutral",
                    speed: str = "", direction: str = "", phrase: str = "", turn_deg: float = 0.0, sex: str = "",
                    verb: str = "", own_verb: bool = True) -> str:
    """'An ogre lumbers forward.': the canonical caption with the archetype as subject and its verb for the action.

    A persona verb already carries the manner, so the style adverb is dropped where the persona has a verb. ``verb`` is
    the clip's own verb ("cheers"), used where the archetype has none for the action. ``own_verb=False`` keeps the plain
    verb ("An ogre walks forward."), the way a brief says it."""
    entry = lexicon()[archetype]
    word = pick_word(archetype, key, k, sex)
    own = entry.get("verbs", {}).get(action, "") if own_verb else ""
    # The archetype already says what the style would ("A zombie rises ...", not "... rises like a zombie").
    named = style == archetype or style in entry["words"]
    text = T.caption(family, action, style="neutral" if own or named else style, speed=speed, direction=direction,
                     turn_deg=turn_deg, subject=article(word), phrase=phrase, verb=own or verb)
    assert not any(h in text.lower().split() for h in held_out_words()), text
    return text


# --------------------------------------------------------------------------- measured signs


def group_of(action: str) -> str:
    """The sign group an action is judged in: walking in any direction shares one set of signs."""
    return "locomotion" if action in LOCOMOTION else action


LOCOMOTION = ("walk_forward", "walk_backward", "strafe", "jog", "run")
NEUTRAL_MIN_ROWS = 6       # 100STYLE's neutral style has 7 forward, 24 backward and 24 sideways windows in D2.1
# Walking forward also has signs of its own (reviewer, 10 December): pooled with backward and sideways walks, a lean or a
# foot strike that flips with the direction gave signs that the style's own forward walks miss (Heavyset 0 of 5,
# Zombie 2 of 8 fit), and the archetype exam scores forward walks. 100STYLE has 5-13 forward windows per style.
OWN_SIGN_ACTIONS = ("walk_forward",)
OWN_SIGN_MIN_ROWS = 5


def compute_signs(rows: list[dict[str, Any]], *, seed_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Signs per style (or any named group of seed rows) and action group, from measured rows.

    ``rows`` are quality rows (``row_id``, ``action``, ``style100``, ``qualities``); neutral means 100STYLE's own
    "neutral" style, the same performer as its other styles. ``seed_rows`` gives each style's rows. Each row is scored
    against the neutral median and spread of its own action, and the scores pool over its group (walking forward,
    backward and sideways are one group), so a handful of windows per direction is enough. The spread has a floor
    (``IQR_FLOOR`` of the median), so a quality the neutral walk barely varies does not turn small shifts into signs.

    Walking forward is also scored on its own (``OWN_SIGN_ACTIONS``), from at least ``OWN_SIGN_MIN_ROWS`` windows.

    Returns ``{"neutral": {action: {quality: [median, iqr]}}, "styles": {name: {group: {quality: way}}},
    "rows": {name: {group: n}}}``.
    """
    neutral: dict[str, dict[str, list[float]]] = {}
    by_action: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("style100") == "neutral":
            by_action.setdefault(row["action"], []).append(row)
    for action, group in by_action.items():
        if len(group) < NEUTRAL_MIN_ROWS:
            continue
        neutral[action] = {}
        for q in SIGN_QUALITIES:
            values = np.array([r["qualities"][q] for r in group if _finite(r["qualities"].get(q))])
            if len(values) >= NEUTRAL_MIN_ROWS:
                low, mid, high = np.percentile(values, [25, 50, 75])
                neutral[action][q] = [float(mid), float(max(high - low, IQR_FLOOR * abs(mid), 1e-3))]
    out: dict[str, dict[str, dict[str, str]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for name, group in seed_rows.items():
        scores: dict[str, dict[str, list[float]]] = {}
        for row in group:
            reference = neutral.get(row["action"])
            if not reference:
                continue
            for q, (mid, iqr) in reference.items():
                value = row["qualities"].get(q)
                if _finite(value):
                    z = (float(value) - mid) / iqr
                    scores.setdefault(group_of(row["action"]), {}).setdefault(q, []).append(z)
                    if row["action"] in OWN_SIGN_ACTIONS:
                        scores.setdefault(row["action"], {}).setdefault(q, []).append(z)
        for key, by_quality in scores.items():
            n = max(len(v) for v in by_quality.values())
            counts.setdefault(name, {})[key] = n
            least = OWN_SIGN_MIN_ROWS if key in OWN_SIGN_ACTIONS else SIGN_MIN_ROWS
            if n < least:
                continue
            for q, z in by_quality.items():
                shift = float(np.median(z))
                if len(z) >= least and abs(shift) >= SIGN_EFFECT:
                    out.setdefault(name, {}).setdefault(key, {})[q] = "high" if shift > 0 else "low"
    return {"neutral": neutral, "styles": out, "rows": counts}


def style_marks(style: str, action: str, table: dict[str, Any] | None = None) -> dict[str, str] | None:
    """A style's signs for an action: the action's own where measured (walking forward), else its group's."""
    table = table or signs()
    styles = table.get("styles", {}).get(style, {})
    return styles.get(action) or styles.get(group_of(action))


def fits_style(style: str, action: str, qualities: dict[str, float], table: dict[str, Any] | None = None) -> bool | None:
    """Whether measured ``qualities`` show ``style``'s signs for ``action``; None when none are measured."""
    table = table or signs()
    marks = style_marks(style, action, table)
    reference = table.get("neutral", {}).get(action) or table.get("neutral", {}).get("walk_forward" if action in LOCOMOTION else action)
    if not marks or not reference:
        return None
    agree = total = 0
    for q, way in marks.items():
        value = qualities.get(q)
        if not _finite(value) or q not in reference:
            continue
        total += 1
        agree += (value > reference[q][0]) if way == "high" else (value < reference[q][0])
    return None if total == 0 else agree >= math.ceil(FIT_SHARE * total)


def main_style(archetype: str) -> str | None:
    """The archetype's main seed style: the first of its 100STYLE seeds (heavyset for the ogre)."""
    seeds = lexicon()[archetype]["seeds"].get("100style", [])
    return seeds[0] if seeds else None


def fits(archetype: str, action: str, qualities: dict[str, float], table: dict[str, Any] | None = None) -> bool | None:
    """Whether ``qualities`` move the archetype's way: its main seed style's signs (the archetype exam's test)."""
    style = main_style(archetype)
    return None if style is None else fits_style(style, action, qualities, table)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def write_signs(qualities_jsonl: Path, out: Path = SIGNS) -> dict[str, Any]:
    """Measure every 100STYLE style's signs from a quality file (one row per window: ``row_id``, ``action``,
    ``style100``, ``qualities``, as ``d7-characters/scripts/measure_qualities.py`` writes) and save the table."""
    rows = [json.loads(line) for line in Path(qualities_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    styles = sorted({r["style100"] for r in rows if r.get("style100") and r["style100"] != "neutral"})
    table = compute_signs(rows, seed_rows={s: [r for r in rows if r.get("style100") == s] for s in styles})
    table["about"] = ("Generated by learn.curation.archetypes.write_signs from measured 100STYLE windows; do not edit. "
                      "neutral: per action, the median and spread of 100STYLE's neutral style; styles: per style and "
                      "action group, the qualities that move by at least half the neutral spread, and which way.")
    table["source"] = {"file": Path(qualities_jsonl).name,
                       "sha256": hashlib.sha256(Path(qualities_jsonl).read_bytes()).hexdigest(), "rows": len(rows)}
    out.write_text(json.dumps(table, indent=1, sort_keys=True), encoding="utf-8")
    return table


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.curation.archetypes")
    parser.add_argument("command", choices=["signs"])
    parser.add_argument("qualities", type=Path, help="a measured quality file (jsonl)")
    args = parser.parse_args(argv)
    table = write_signs(args.qualities)
    print(f"{len(table['styles'])} styles with signs; neutral actions {sorted(table['neutral'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
