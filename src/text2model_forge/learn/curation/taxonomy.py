"""The D2.1 profile: actions, coverage tiers, styles and captions (``docs/data-curation-plan.md`` 8.0a, 8.2, 8A).

Code proposes candidate actions and a style from a clip's text; the data AI reads the text and decides
(``caption_ai``); code then accepts the AI's action when it is a candidate or a measurement rule confirms it.
Captions are words only (8.0a step 7). Tier targets are 8A's.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TIER_TARGETS = {"A": {"windows": 1000, "groups": 20}, "B": {"windows": 300, "groups": 10}}
FAMILY_SUBJECT = {"humanoid": "A person", "quadruped": "A four-legged animal", "bird": "A bird", "dragon": "A dragon",
                  "serpent": "A snake", "arthropod": "A creature with many legs", "marine": "A fish", "other": "A creature"}


@dataclass(frozen=True)
class Action:
    name: str
    verb: str                      # caption phrase after the subject: "walks", "swings a weapon down"
    tier: dict[str, str]           # family -> "A" | "B"
    keywords: tuple[str, ...]      # regexes that propose this action from text
    locomotion: bool = False


def _all(tier: str, *families: str) -> dict[str, str]:
    return {family: tier for family in families}


CREATURES = ("quadruped", "bird", "dragon", "serpent", "arthropod")
LEGGED = ("quadruped", "bird", "dragon", "arthropod")
WINGED = ("bird", "dragon")

ACTIONS: dict[str, Action] = {a.name: a for a in (
    Action("idle", "stands idle", _all("A", "humanoid", *CREATURES), (r"\bidle\b", r"\bstand(?:s|ing)? still\b", r"\bwait\w*", r"\bbreath\w*"), False),
    Action("walk_forward", "walks", {**_all("A", "humanoid", *LEGGED)}, (r"\bwalk\w*", r"\bstroll\w*", r"\bmarch\w*", r"\bstep\w* forward"), True),
    Action("walk_backward", "walks backward", _all("A", "humanoid"), (r"\bwalk\w* back\w*", r"\bbackward\w*", r"\bback(?:s|ing)? up\b"), True),
    Action("run", "runs", {**_all("A", "humanoid"), **_all("B", "bird")}, (r"\brun\w*", r"\bsprint\w*", r"\bdash\w*"), True),
    Action("jog", "jogs", _all("A", "humanoid"), (r"\bjog\w*",), True),
    Action("trot", "trots", _all("A", "quadruped", "dragon"), (r"\btrot\w*",), True),
    Action("gallop", "gallops", _all("A", "quadruped", "dragon"), (r"\bgallop\w*", r"\bcanter\w*", r"\bbound\w*"), True),
    Action("strafe", "steps sideways", _all("A", "humanoid"), (r"\bstrafe\w*", r"\bside ?step\w*", r"\bsideways\b"), True),
    Action("turn", "turns around", _all("A", "humanoid", *CREATURES), (r"\bturn\w*", r"\bspin\w* around\b", r"\bpivot\w*"), False),
    Action("jump", "jumps", {**_all("A", "humanoid"), **_all("B", "quadruped")}, (r"\bjump\w*", r"\bhop\w*", r"\bleap\w*"), False),
    Action("attack_strike", "swings a weapon down", _all("A", "humanoid"), (r"\bswing\w*", r"\bslash\w*", r"\bsword\w*", r"\baxe\b", r"\bstrike\w*", r"\bchop\w*"), False),
    Action("attack_thrust", "thrusts a weapon forward", _all("A", "humanoid"), (r"\bthrust\w*", r"\bstab\w*", r"\bspear\b", r"\blunge\w*"), False),
    Action("punch", "throws a punch", _all("A", "humanoid"), (r"\bpunch\w*", r"\bjab\w*", r"\bbox\w*", r"\buppercut\w*"), False),
    Action("kick", "kicks", _all("A", "humanoid"), (r"\bkick\w*",), False),
    Action("block", "blocks", _all("A", "humanoid"), (r"\bblock\w*", r"\bparr\w*", r"\bguard\w*"), False),
    Action("hit_react", "is hit and flinches", _all("A", "humanoid", *CREATURES), (r"\bhit\b", r"\bflinch\w*", r"\bstagger\w*", r"\breact\w*", r"\bknocked\b"), False),
    Action("die", "collapses and dies", _all("A", "humanoid", *CREATURES), (r"\bdie\w*", r"\bdeath\b", r"\bdead\b", r"\bdying\b"), False),
    Action("fall", "falls down", _all("A", "humanoid"), (r"\bfall\w*", r"\btrip\w*", r"\bstumbl\w*", r"\bfell\b"), False),
    Action("get_up", "gets up from the ground", _all("A", "humanoid"), (r"\bget\w* up\b", r"\bgot up\b", r"\brise\w*", r"\bstand\w* up from\b"), False),
    Action("crouch", "crouches", _all("A", "humanoid"), (r"\bcrouch\w*", r"\bsquat\w*", r"\bduck\w*"), False),
    Action("bite", "lunges and bites", _all("A", *CREATURES), (r"\bbite\w*", r"\bbiting\b", r"\bsnap\w* at\b"), False),
    Action("claw", "claws", _all("B", "quadruped", "dragon", "bird"), (r"\bclaw\w*", r"\bswipe\w*", r"\bscratch\w*"), False),
    Action("fly_flap", "flies, flapping its wings", _all("A", *WINGED), (r"\bfl(?:y|ies|ying)\b", r"\bflap\w*", r"\bhover\w*"), True),
    Action("glide", "glides", _all("A", *WINGED), (r"\bglid\w*", r"\bsoar\w*"), True),
    Action("take_off", "takes off", _all("A", *WINGED), (r"\btake\w* off\b", r"\btakeoff\b", r"\blift\w* off\b"), False),
    Action("land", "lands", _all("A", *WINGED), (r"\bland(?:s|ing)?\b",), False),
    Action("slither", "slithers", _all("A", "serpent"), (r"\bslither\w*", r"\bcrawl\w* like a snake\b"), True),
    Action("strike", "coils and strikes", _all("A", "serpent"), (r"\bcoil\w*", r"\bstrike\w*"), False),
    Action("sit", "sits down", _all("B", "humanoid", "quadruped", "dragon"), (r"\bsit\w*", r"\bseated\b"), False),
    Action("stand_up", "stands up", _all("B", "humanoid", "quadruped"), (r"\bstand\w* up\b",), False),
    Action("lie", "lies down", _all("B", "humanoid", "quadruped", "dragon"), (r"\blie\b", r"\blies\b", r"\blying\b", r"\blay\b"), False),
    Action("crawl", "crawls", _all("B", "humanoid"), (r"\bcrawl\w*",), True),
    Action("climb", "climbs", _all("B", "humanoid"), (r"\bclimb\w*", r"\bladder\b"), False),
    Action("swim", "swims", _all("B", "humanoid"), (r"\bswim\w*", r"\bbreaststroke\b", r"\bfreestyle\b"), True),
    Action("wave", "waves", _all("B", "humanoid"), (r"\bwav(?:e|es|ing)\b",), False),
    Action("gesture", "gestures while talking", _all("B", "humanoid"), (r"\bgestur\w*", r"\btalk\w*", r"\bpoint\w*", r"\bclap\w*", r"\bshrug\w*",
                                                                          r"\bflap\w* (?:its |his |her |their )?arms\b"), False),
    Action("pick_up", "picks something up", _all("B", "humanoid"), (r"\bpick\w* up\b", r"\blift\w* (?:a|the|an)\b"), False),
    Action("throw", "throws", _all("B", "humanoid"), (r"\bthrow\w*", r"\btoss\w*"), False),
    # Reviewer, 5 December (the owner asked for archery; D6 has shoot_bow): a drawn or shot bow, never a bow as a
    # greeting ("bows deeply") and never an arrow that hits someone (hit_react).
    Action("shoot_bow", "draws a bow and shoots", _all("B", "humanoid"),
           (r"\barcher\w*", r"\barchery\b", r"\b(?:long|recurve |compound )bow\w*", r"\bbows? and arrows?\b",
            r"\b(?:draw\w*|drew|shoot\w*|shot|aim\w*|nock\w*|loos\w*|fir(?:e|es|ed|ing))\b[^.]{0,25}?\b(?:bow|arrow)s?\b"), False),
    # Reviewer, 5 December (D5 exam REPORT: bird and dragon dive cells had no action).
    Action("dive", "dives through the air", _all("B", *WINGED), (r"\bdiv(?:e|es|ing)\b", r"\bswoop\w*", r"\bstoop(?:s|ing)? on\b"), False),
    Action("dance", "dances", _all("B", "humanoid"), (r"\bdanc\w*", r"\bballet\b", r"\bsalsa\b", r"\bwaltz\w*", r"\bhip ?hop\b", r"\bbreak ?danc\w*"), False),
    Action("roar", "roars", _all("B", *CREATURES), (r"\broar\w*", r"\bgrowl\w*", r"\bhowl\w*", r"\bhiss\w*"), False),
    Action("eat", "eats", _all("B", *CREATURES), (r"\beat\w*", r"\bgraz\w*", r"\bdrink\w*", r"\bpeck\w*"), False),
    Action("sleep", "sleeps", _all("B", *CREATURES), (r"\bsleep\w*", r"\bnap\w*", r"\brest\w* on the ground\b"), False),
    Action("tail_swing", "swings its tail", _all("B", "dragon", "quadruped"), (r"\btail (?:swing|whip|lash)\w*",), False),
)}

STYLES: dict[str, tuple[str, str]] = {   # style -> (regex, caption adverb)
    "sneaky": (r"\bsneak\w*|\bstealth\w*|\btiptoe\w*", "sneakily"),
    "angry": (r"\bang(?:ry|er)\b|\brage\w*|\bfurious\b", "angrily"),
    "sad": (r"\bsad\b|\bdepress\w*|\bsorrow\w*|\bmope\w*", "sadly"),
    "happy": (r"\bhapp\w*|\bjoy\w*|\bcheer\w*", "happily"),
    "tired": (r"\btired\b|\bexhaust\w*|\bweary\b", "tiredly"),
    "injured": (r"\binjur\w*|\bwounded\b|\blimp\w*|\bhurt\b", "with a limp"),
    "old": (r"\bold (?:man|woman|person)\b|\belderly\b", "like an old person"),
    "drunk": (r"\bdrunk\w*", "drunkenly"),
    "proud": (r"\bproud\w*|\bconfident\w*|\bswagger\w*|\bstrut\w*", "proudly"),
    "stiff": (r"\bstiff\w*", "stiffly"),
    "careful": (r"\bcareful\w*|\bcautious\w*", "carefully"),
    "exaggerated": (r"\bexaggerat\w*|\bcartoon\w*", "in an exaggerated way"),
    "zombie": (r"\bzombie\w*", "like a zombie"),
    "robot": (r"\brobot\w*", "like a robot"),
}
ANIMAL_IMITATION = r"\b(?:like an? )?(chicken|cat|dog|monkey|dinosaur|bird|bear|duck|penguin|elephant|gorilla|horse|frog|crab|snake)\b"


def propose_actions(text: str, family: str) -> list[str]:
    """Candidate actions for a clip's text, most specific first; only actions this family has."""
    text = (text or "").lower()
    found = []
    for action in ACTIONS.values():
        if family in action.tier and any(re.search(pattern, text) for pattern in action.keywords):
            found.append(action.name)
    if "walk_backward" in found and "walk_forward" in found:
        found.remove("walk_forward")
    if "stand_up" in found and "idle" in found:
        found.remove("idle")
    return found


def detect_style(text: str, family: str) -> str:
    """The style named by a clip's text, or ``neutral``. Animal imitation by a person is ``animal:<name>``."""
    text = (text or "").lower()
    for style, (pattern, _) in STYLES.items():
        if re.search(pattern, text):
            return style
    if family == "humanoid":
        match = re.search(ANIMAL_IMITATION, text)
        if match:
            return f"animal:{match.group(1)}"
    return "neutral"


CHILD_SUBJECT = "A child"      # a child performer's takes (reviewer, 6 December: Adult2Child; D6's briefs say "a child")


def caption(family: str, action: str, *, style: str = "neutral", speed: str = "", direction: str = "",
            turn_deg: float = 0.0, subject: str | None = None) -> str:
    """The canonical caption, in words only (8.0a step 7): 'A person walks sneakily forward, turning left.'

    ``subject`` replaces the family's ("A child" for a child performer's take)."""
    subject = subject or FAMILY_SUBJECT.get(family, "A creature")
    act = ACTIONS.get(action)
    words = [subject, act.verb if act else action.replace("_", " ")]
    if style.startswith("animal:"):
        words.append(f"like a {style.split(':', 1)[1]}")
    elif style in STYLES:
        words.append(STYLES[style][1])
    if speed in ("slowly", "quickly"):
        words.append(speed)
    if direction and act and act.locomotion and direction not in act.verb:
        words.append(direction)
    text = " ".join(words)
    if abs(turn_deg) > 45:
        text += f", turning {'left' if turn_deg > 0 else 'right'}"
    return text + "."


def tier_of(family: str, action: str) -> str | None:
    act = ACTIONS.get(action)
    return act.tier.get(family) if act else None


def cells() -> list[tuple[str, str, str]]:
    """Every (family, action, tier) cell with a target."""
    return [(family, name, tier) for name, action in ACTIONS.items() for family, tier in action.tier.items()]
