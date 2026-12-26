"""Which of the sentences the motion model was taught says what a request asks for.

The model learned hundreds of sentences about people ("A person nods.", "A person throws a high roundhouse kick with the left foot."), and
the product asked for every action with one of them: a nod, a clap and a salute were all "A person gestures while talking." Here the words
that asked for a step pick the closest sentence of its action. A sentence encoder says how close; plain rules say what may not differ: the
side, the thing in the hand and how often. With nothing clearly closer than the action's plain sentence, the plain sentence stays.

A bundle carries its own list (``taught.json``), so a model is never asked for what only another one learned. On 96 requests written
before these rules (24 December) the sentence picked was right for 92, the plain sentence for 18.
"""

from __future__ import annotations

import functools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LEAST_WINDOWS = 14          # fewer examples than this and the sentence was hardly learned
MARGIN = 0.03               # how much closer than the plain sentence another has to be
NAMED = 0.15                # closer by this when request and sentence name the same thing, side or limb
RULE_READS = 0.5            # a rule that passes fewer of a sentence's own recordings than this does not judge clips of it
TURNED = re.compile(r", turning (?:left|right)\.$")
HELD_TOO = re.compile(r", holding .*$")
ALWAYS_TURNED = ("turn", "turn_side", "walk_curve", "strafe")
# Actions whose manner is already read elsewhere (``ways.py`` and the styles), and the ones a side alone tells apart.
ONWARD = ("walk_forward", "walk_backward", "run", "jog")          # go straight on, unless the request says something else
_CURVE = re.compile(r"\b(?:turn(?:s|ing)?|curv(?:e|es|ed|ing)|circl(?:e|es|ing)|arc|bend|corner|left|right|around|round)\b", re.I)
MANNERED = ("walk_forward", "walk_backward", "walk_in_place", "run", "jog", "strafe", "turn", "idle")      # styles were taught across these
ELSEWHERE = ("walk_curve", "walk_in_place", "turn", "turn_side", "strafe", "shoot")

THINGS = {name: re.compile(rf"\b(?:{words})s?\b", re.I) for name, words in {
    "two swords": r"two swords|dual[- ]wield(?:ing)?|(?:twin|both|dual) (?:swords|blades)",
    "two-handed sword": r"two-handed sword|great ?sword|long ?sword|claymore|katana|sword (?:in|with) both hands|both hands on the sword",
    "sword": r"sword|sabre|saber|blade|rapier|cutlass", "axe": r"(?:great|battle|war)?[ -]?axe|hatchet", "staff": r"(?:quarter)?staff|pole|bo staff",
    "spear": r"spear|javelin|lance|pike|halberd|polearm", "dagger": r"dagger|knife|dirk", "shield": r"shield|buckler", "grenade": r"grenade|bomb",
    "rifle": r"rifle|musket|shotgun|assault gun", "pistol": r"pistol|handgun|revolver", "box": r"box(?!er|ing)(?:es)?|crate|package|parcel|carton",
    "panel": r"panel|board|door|sheet of", "stick": r"walking stick|cane|crutch", "ball": r"(?:foot|soccer |basket)?ball|penalty|basket|hoop", "bow": r"bow(?!l)"}.items()}
# A thing that is also another one: whoever says "greatsword" has said "sword".
ALSO = {"two-handed sword": ("sword",), "two swords": ("sword",)}
COUNTS = {"two": r"\b(?:two|twice|double|2|a pair of)\b", "three": r"\b(?:three|thrice|triple|3)\b",
          "several": r"\b(?:several|many|repeated(?:ly)?|again and again|over and over|series|flurry|combo)\b"}
_LIMB = re.compile(r"\b(left|right)(?:[- ](?:hand(?:ed)?|arm|fist|foot|leg|shin|knee))\b", re.I)
_FROM = re.compile(r"\b(?:from|on) (?:the |his |her |their |your |my )?(left|right|behind|back|front)\b(?! (?:hand|foot|leg|arm|knee))", re.I)
_SIDE = re.compile(r"\b(left|right)(?:wards?)?\b(?! (?:away|now|side up))", re.I)
_FORCE = re.compile(r"\b(?:hard|strong|violent|force|fierce|mighty|slam|heav|brutal)", re.I)
_LIMBED = ("kick", "punch", "throw", "attack_strike", "attack_thrust", "wave")
# Other words people use for what a taught sentence says; compared like the sentence itself.
OTHERWISE = {"claps": ("applauds",), "cheers": ("rejoices, hooray",), "nods": ("says yes with the head",), "shakes the head": ("says no with the head", "refuses"),
             "taunts": ("mocks and provokes the enemy",), "waves for help": ("signals to be rescued",), "gestures with a hand": ("salutes",),
             "lies down on the back": ("lies face up", "sleeps"), "crouches down on one knee": ("kneels down", "takes a knee"), "rises from the ground like a zombie": ("the undead rises from the grave",),
             "blocks a front kick with the arms": ("covers up against a kick",), "raises a leg to block a low kick": ("checks a low kick with the shin",),
             "jumps up, reaching for something overhead": ("jumps up to grab a ledge",), "jumps, turning in the air": ("does a spin jump",),
             "sits down on the floor": ("sits cross-legged on the grass",), "is hit and flinches backward": ("takes a hit to the face", "is knocked back"),
             "jumps, hopping forward on one leg": ("hops on one leg",), "stands with arms folded": ("stands with the arms crossed",),
             "stands up": ("gets up from the chair",), "stands up from one knee": ("stands up from kneeling",)}


def things(text: str) -> set[str]:
    """The things in the hand (or at the foot) a text names."""
    found = {name for name, pattern in THINGS.items() if pattern.search(text)}
    return found | {more for name in found for more in ALSO.get(name, ())}


def sides(text: str, action: str) -> dict[str, str]:
    """What a text says about left and right: which limb, where a push or a blow comes from, and which way it goes."""
    out, rest = {}, text
    if action == "lie":                                          # "on the back" is how, not where from
        return out
    for slot, pattern in (("limb", _LIMB), ("from", _FROM)):
        found = pattern.search(rest)
        if found:
            out[slot] = found.group(1).lower().replace("back", "behind")
            rest = pattern.sub(" ", rest)
    bare = {m.lower() for m in _SIDE.findall(rest)}
    if len(bare) == 1:
        out.setdefault("limb" if action in _LIMBED else "to", bare.pop())
    return out


def counted(text: str) -> str:
    return next((name for name, pattern in COUNTS.items() if re.search(pattern, text, re.I)), "")


def may_say(sentence: str, request: str, action: str, plain: str, holding: tuple[str, ...] = ()) -> bool:
    """Whether the sentence says nothing the request contradicts or never mentioned: another side, a thing nobody named, two for one."""
    named = things(request) | things(" ".join(holding))
    shown = things(HELD_TOO.sub("", sentence)) if things(HELD_TOO.sub("", sentence)) & named else things(sentence)      # "with a shield, holding a sword"
    if shown - things(plain) - named:
        return False
    asked, told = sides(request, action), sides(sentence, action)
    if any(slot in told and told[slot] != value for slot, value in asked.items()):
        return False
    if told.get("from") in ("left", "right", "behind") and "from" not in asked:      # nobody said where it came from: only a push, from behind
        aside = "to" in asked or re.search(r"\bside", request, re.I)
        if not re.search(r"\b(?:push|shov|nudg)", request, re.I) or not (told["from"] == "behind" or aside):
            return False
    if action == "hit_react" and ((re.search(r"behind on the (?:left|right)", sentence) and not re.search(r"\b(?:left|right)", request, re.I))
                                  or (" hard " in sentence and not _FORCE.search(request))):
        return False
    count = counted(re.sub(r"two[- ]handed|two swords|two hands", " ", sentence))
    return not count or count == counted(re.sub(r"two[- ]handed|two swords|two hands", " ", request)) or (count == "several" and action != "block")


def closest(request: str, action: str, plain: str, taught: list[str], embed, holding: tuple[str, ...] = (), *, instead: bool = False) -> str:
    """The taught sentence of the action that says what the request asks for, or ``plain``. ``instead``: ``plain`` is no longer offered,
    so the closest of the others is taken however far it is."""
    request = request.strip()
    options = [plain, *(s for s in taught if s != plain and may_say(s, request, action, plain, holding))]
    if not request or action in ELSEWHERE or len(options) == 1:
        return plain
    asked, named = sides(request, action), things(request) | things(" ".join(holding))
    phrased = [(k, s) for k, s in enumerate(options)] + [
        (k, f"A person {other}.") for k, s in enumerate(options) for other in OTHERWISE.get(re.sub(r"^A person |\.$", "", s), ())]
    vectors = embed([request, *(text for _, text in phrased)])
    near = [-1.0] * len(options)
    for (k, _), value in zip(phrased, vectors[1:] @ vectors[0]):
        near[k] = max(near[k], float(value))
    for k, sentence in enumerate(options):
        told = sides(sentence, action)
        near[k] += NAMED * (len([1 for slot, value in asked.items() if told.get(slot) == value]) + len((things(sentence) - things("" if k == 0 else plain)) & named))
    if instead:
        near[0] = float("-inf")
    best = max(range(len(options)), key=lambda k: near[k])
    return options[best] if near[best] >= near[0] + MARGIN else plain


SECOND_OPINION = 10.0       # what a cosine of 1 adds to an action's score. From 8 to 20 the development requests answer alike


@functools.lru_cache(maxsize=4)
def _taught_vectors(sentences: tuple[str, ...]):
    from .reader_small import ENCODER, embed

    return embed(list(sentences), ENCODER)


def nearness(texts: list[str], taught: dict, actions: list[str]):
    """How close each text comes to the closest sentence each action was taught with, less the mean over the actions. The reader alone took "the baby sleeps" for getting up. With this beside it, it names 86 of 96 short requests where it
    named 77, and 101 of the 108 sealed sentences about people where it named 100 (24 December)."""
    import numpy as np

    from .direct import actions_for, known_sentence
    from .reader_small import ENCODER, embed

    asked = [a for a in actions_for("humanoid") if a in actions]
    pairs = [(a, text) for a in asked for s in dict.fromkeys([known_sentence("humanoid", a), *taught.get(a, {})])
             for text in (s, *(f"A person {o}." for o in OTHERWISE.get(re.sub(r"^A person |\.$", "", s), ())))]
    out = np.zeros((len(texts), len(actions)), np.float32)
    if pairs:
        near = embed(texts, ENCODER) @ _taught_vectors(tuple(text for _, text in pairs)).T
        own = np.array([actions.index(a) for a, _ in pairs])
        for k in sorted(set(own.tolist())):
            out[:, k] = near[:, own == k].max(1)
        named = sorted(set(own.tolist()))
        out[:, named] -= out[:, named].mean(1, keepdims=True)
    return out


def in_a_curve(sentence: str, step) -> bool:
    """Whether a step that goes straight on is asked with a sentence that was taught in a curve. The styled walks were recorded in a round
    ("walks forward, sadly, turning left"), and the rule of a walk wants a straight one: all eight tries were refused, and who asked for
    a sad, a stiff or a lunging walk got the plain one (26 December). ``portable`` takes the curve out of such a clip."""
    return bool(sentence and TURNED.search(sentence) and step.action in ONWARD and not _CURVE.search(step.words))


def offered(taught: dict, recorded: dict | None) -> dict:
    """What can be asked: the sentences the model was taught and shows (``taught.json``) and those a recording shows for certain."""
    if not recorded:
        return taught
    people = taught.get("humanoid", {})
    return {**taught, "humanoid": {action: {**recorded.get(action, {}), **people.get(action, {})} for action in (*people, *(a for a in recorded if a not in people))}}


def phrase(steps: list, family: str, taught: dict, embed=None, recorded: dict | None = None) -> None:
    """Give each step (``direct.Step``) the taught sentence that says its words, where one says them better than the plain sentence.

    ``recorded``: the sentences a recording shows (``Recordings.sentences``). One the model does not know is marked, so that the model
    is never asked it. It is asked the closest one it does know, where the recording does not come out on a body (26 December: "the woman
    kneels" was asked as "crouches", and she squatted).

    People only: a creature was taught few sentences an action. A step with a way already has its own sentence, and so has one with a
    style the action was taught in; elsewhere the style is let go ("the old man nods" was "gestures while talking like an old person",
    which nobody taught)."""
    from .direct import known_sentence
    from .reader_small import ENCODER
    from .reader_small import embed as encode

    everything = offered(taught, recorded)
    for step in steps:
        known = everything.get(family, {}).get(step.action, {})
        if family != "humanoid" or not known or step.way or not step.words:
            continue
        if step.style != "neutral":
            if step.action in MANNERED or known_sentence(family, step.action, step.style, step.direction, step.holding) in known:
                continue
            step.style = "neutral"
        plain = known_sentence(family, step.action, step.style, step.direction, step.holding, step.way)
        gone = plain not in known and plain == known_sentence(family, step.action)          # "lies asleep": looked at, and left out
        learned = taught.get(family, {}).get(step.action, {})
        pick = functools.partial(closest, step.words, step.action, plain, embed=embed or (lambda texts: encode(texts, ENCODER)), holding=step.holding)
        found = pick(taught=list(known), instead=gone)
        if found != plain:
            round_too = bool(TURNED.search(found)) and step.action in ONWARD and not in_a_curve(found, step)         # no straight walk to judge
            step.sentence, step.ruled = found, (known[found] or 0.0) >= RULE_READS and not round_too
            step.known = found in learned
            nearest = plain if step.known or not learned else pick(taught=list(learned))
            if nearest != plain:
                step.nearest, step.nearest_ruled = nearest, (learned[nearest] or 0.0) >= RULE_READS


def _passes(job: tuple) -> tuple:
    import numpy as np

    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.learn.motion_features import features_to_clip

    from .exam_rules import score

    key, skeleton, file = job
    with np.load(skeleton, allow_pickle=False) as stored:
        spec = ArticulationSpec.model_validate_json(str(stored["spec_json"]))
    return key, score(spec, key[0], key[1], features_to_clip(spec, np.load(file).astype(np.float64)))["pass"]


def lessons(cache: Path, least: int = LEAST_WINDOWS, looked_at: int = 12, workers: int = 4) -> dict[str, dict[str, dict[str, float | None]]]:
    """A bundle's ``taught.json``: family, action and sentence (most taught first) to the share of the sentence's own training windows
    that pass the product's rule for the action, or None where no rule reads them. A sentence whose real recordings fail the rule is
    not held to it."""
    from concurrent.futures import ProcessPoolExecutor

    from text2model_forge.learn.curation import taxonomy as T

    index, clips = json.loads((cache / "index.json").read_text(encoding="utf-8")), defaultdict(list)
    for clip in index["clips"]:
        subject = T.FAMILY_SUBJECT.get(clip["family"], "A creature")
        if clip["split"] == "train" and clip["caption"].startswith(f"{subject} ") and (clip["action"] in ALWAYS_TURNED or not TURNED.search(clip["caption"])):
            clips[clip["family"], clip["action"], clip["caption"]].append(clip)
    kept = {key: found for key, found in sorted(clips.items(), key=lambda item: (item[0][:2], -len(item[1]))) if len(found) >= least}
    jobs = [(key, str(cache / index["skeletons"][clip["skeleton"]]["file"]), str(cache / clip["file"]))
            for key, found in kept.items() if key[0] == "humanoid" for clip in found[:: max(1, len(found) // looked_at)][:looked_at]]
    verdicts = defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for key, passed in pool.map(_passes, jobs, chunksize=16):
            verdicts[key].append(passed)
    out: dict = {}
    for family, action, sentence in kept:
        read = [v for v in verdicts[family, action, sentence] if v is not None]
        out.setdefault(family, {}).setdefault(action, {})[sentence] = round(sum(read) / len(read), 2) if read else None
    return out
