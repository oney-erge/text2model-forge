"""What each delivered animation is, in plain words.

A results page showed moving characters with no word on what each movement was, so the owner could not judge them
(19 December). The motion step already records it (``checked_motion/motion.json``): the user's sentence and how it was
read for a requested action, and the library clip behind each standard one."""
from __future__ import annotations

from typing import Any

_TITLES = {"idle": "Idle", "walk": "Walk", "attack": "Attack", "death": "Death"}
_SOURCES = {"character": "a library clip chosen for what the character holds", "library": "a library clip",
            "model": "the trained motion model", "capture": "a captured movement"}


def _words(value: object) -> str:
    return str(value or "").replace("_", " ").strip()


def describe(name: str, motion: dict[str, Any], seconds: float | None) -> dict[str, Any]:
    """One animation's record: ``title``, whether the user asked for it (``asked``), how the words were read
    (``read_as``), what it was made from (``made_from``) and its length (``seconds``)."""
    entry: dict[str, Any] = {"name": name, "title": _TITLES.get(name, _words(name).capitalize()), "asked": "",
                             "read_as": "", "made_from": "", "seconds": None if seconds is None else round(float(seconds), 1)}
    request = next((item for item in motion.get("requests") or [] if item.get("name") == name), None)
    if request is not None:
        entry["title"] = "Your request"
        entry["asked"] = str(request.get("text") or "")
        entry["read_as"] = ", then ".join(
            _words(step.get("action")) + (f" x{step['times']}" if int(step.get("times") or 1) > 1 else "")
            + (f" ({step['style']})" if step.get("style") not in (None, "", "neutral") else "")
            for step in request.get("read") or [])
        entry["made_from"] = ", ".join(f"{_words(step.get('recipe') or step.get('action'))} ({step.get('source') or '?'})"
                                       for step in request.get("steps") or [])
        return entry
    clip = (motion.get("clips") or {}).get(name)
    if clip is None:
        return entry
    reference = str(clip.get("reference") or "").split(":")[-1]
    source = _SOURCES.get(str(clip.get("source")), _words(clip.get("source")) or "an unknown source")
    entry["made_from"] = f"{source}: {_words(reference)}" if reference else source
    if clip.get("not_looped"):
        entry["made_from"] += " (the loop's join is not clean)"
    return entry


def caption(entry: dict[str, Any]) -> list[str]:
    """The record as short lines, for a picture's label or a report."""
    length = f", {entry['seconds']:g} s" if entry.get("seconds") else ""
    lines = [f"{entry['title']}{length}"]
    if entry.get("asked"):
        lines.append(f'Asked: "{entry["asked"]}"')
        if entry.get("read_as"):
            lines.append(f"Read as: {entry['read_as']}")
    else:
        lines.append("Standard clip, not asked for")
    if entry.get("made_from"):
        lines.append(f"Made from {entry['made_from']}")
    return lines
