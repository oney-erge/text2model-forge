"""The way a person moves, from everyday words to the phrase T2 and the stored clips carry (22 December).

T2 was taught the hundred walking styles of 100STYLE as caption phrases ("dragging the left foot") with a style token each, but the reader
kept only the taxonomy's fourteen moods, so a march or a walk with hands on the hips could not be asked for. ``way_in`` reads the way from
a request's own words, in code, whichever reader names the actions. The moods the taxonomy already reads (angry, drunk, old, proud, stiff,
zombie, robot, a limp without a side) stay with it."""
from __future__ import annotations

import re

from text2model_forge.learn.curation.taxonomy import STYLE_PHRASES_100STYLE as PHRASES

_L, _R = r"left\s+(?:foot|leg)", r"right\s+(?:foot|leg)"
_HIPS, _HEAD = r"(?:on|at)\s+(?:the\s+|his\s+|her\s+|their\s+|your\s+|its\s+)?hips?", r"(?:the\s+|his\s+|her\s+|their\s+|your\s+|its\s+)?head"
# First match wins, so the narrower way stands first.
WAYS: tuple[tuple[str, str], ...] = (
    ("dragleftleg", rf"\bdrag\w*\s+(?:\w+\s+)?{_L}"), ("dragrightleg", rf"\bdrag\w*\s+(?:\w+\s+)?{_R}"),
    ("limpleft", rf"\blimp\w*.*\b{_L}"), ("limpright", rf"\blimp\w*.*\b{_R}"),
    ("lefthop", rf"\bhop\w*\s+on\s+(?:\w+\s+)?{_L}"), ("righthop", rf"\bhop\w*\s+on\s+(?:\w+\s+)?{_R}"),
    ("ontoesbentforward", r"\btip-?\s?toe\w*.*\bbent"), ("ontoescrouched", r"\btip-?\s?toe\w*.*\bcrouch|\bcrouch\w*.*\btip-?\s?toe"),
    ("tiptoe", r"\btip-?\s?toe\w*|\bon\s+(?:\w+\s+)?toes\b"), ("onheels", r"\bon\s+(?:\w+\s+)?heels\b"),
    ("march", r"\bmarch(?:es|ing)?\b"), ("skip", r"\bskip(?:s|ping)?\b(?!\s+rope)"), ("strutting", r"\bstrut\w*|\bswagger\w*"),
    ("highknees", r"\bhigh\s+knees\b|\b(?:lift|rais)\w*\s+(?:\w+\s+)?knees\b"), ("bigsteps", r"\b(?:big|long|giant|huge)\s+(?:steps|strides)\b"),
    ("slidefeet", r"\bshuffl\w*"), ("rushed", r"\bin\s+a\s+(?:rush|hurry)\b|\bhurr(?:y|ies|ied|ying|iedly)\b"),
    ("handsinpockets", r"\bhands?\s+in\s+(?:\w+\s+)?pockets?\b"), ("akimbo", rf"\bhands\s+{_HIPS}\b"),
    ("armsbehindback", r"\b(?:hands|arms)\s+(?:clasped\s+)?behind\s+(?:\w+\s+)?back\b"),
    ("armsfolded", r"\barms\s+(?:folded|crossed)\b|\b(?:folded|crossed)\s+arms\b"),
    ("armsabovehead", rf"\b(?:arms|hands)\s+(?:raised\s+|held\s+|up\s+|high\s+)*(?:above|over)\s+{_HEAD}\b"),
    ("aeroplane", r"\blike\s+an?\s+(?:air|aero)?plane\b"), ("chicken", r"\blike\s+a\s+chicken\b"), ("penguin", r"\blike\s+a\s+penguin\b|\bwaddl\w*"),
    ("dinosaur", r"\blike\s+a\s+dinosaur\b"), ("cat", r"\blike\s+a\s+cat\b"), ("superman", r"\blike\s+(?:a\s+)?(?:super\s?man|superhero)\b"),
    ("heavyset", r"\blike\s+a\s+body\s?builder\b"), ("roadrunner", r"\blike\s+a\s+road\s?runner\b"),
    ("onphoneleft", r"\bphone\b.*\bleft\b"), ("onphoneright", r"\b(?:on|holding|with|using)\s+(?:\w+\s+)?phone\b"),
    ("walkingstickleft", r"\b(?:walking\s+stick|cane)\b.*\bleft\b"), ("walkingstickright", r"\b(?:walking\s+stick|cane)\b"),
    ("sweep", r"\bsweep(?:s|ing)?\b.*\bbroom\b|\bwith\s+a\s+broom\b"), ("inthedark", r"\bin\s+the\s+dark\b"),
    ("bentforward", r"\bbent\s+(?:forward|over)\b"), ("bentknees", r"\b(?:deeply\s+)?bent\s+knees\b"), ("leanback", r"\blean\w*\s+back(?:wards?)?\b"),
    ("crossover", r"\bcross\w*\s+(?:\w+\s+)?(?:feet|legs)\b"), ("legsapart", r"\blegs\s+(?:wide\s+)?apart\b"), ("widelegs", r"\bwide\s+legs\b"),
    ("pigeontoed", r"\bpigeon-?\s?toed\b"), ("lookup", r"\blook\w*\s+(?:straight\s+)?up\b"),
    ("followed", r"\bover\s+(?:\w+\s+)?shoulder\b|\bas\s+if\s+(?:\w+\s+)?followed\b"), ("startstop", r"\bstop\w*\s+and\s+start\w*|\bpaus\w*\s+after\s+each"),
    ("whirlarms", r"\bwindmill\w*"), ("wildarms", r"\b(?:flail|swing)\w*\s+(?:\w+\s+)?arms\s+wildly\b|\bflail\w*"),
    ("wigglehips", r"\bwiggl\w*\s+(?:\w+\s+)?hips\b"), ("depressed", r"\bdejected\w*|\bdepress\w*"),
    ("elated", r"\belated\w*|\bspring\s+in\s+(?:\w+\s+)?step\b"), ("crouched", r"\bslight\w*\s+crouch\w*"),
)
_COMPILED = tuple((name, re.compile(pattern, re.I)) for name, pattern in WAYS)
_BY_LENGTH = sorted(((phrase, name) for name, phrase in PHRASES.items() if phrase), key=lambda item: -len(item[0]))


def way_in(text: str) -> str:
    """The 100STYLE way these words name ("march" for "marching through the hall"), or ""."""
    return next((name for name, pattern in _COMPILED if pattern.search(text or "")), "")


def way_of_caption(caption: str) -> str:
    """The way whose taught phrase stands in a caption or a prompt, the longest one that fits, or ""."""
    text = (caption or "").lower()
    return next((name for phrase, name in _BY_LENGTH if phrase in text), "")
