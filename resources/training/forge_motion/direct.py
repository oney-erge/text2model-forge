"""From a request in everyday words to one animation with every step in order (plan D1, 16 December).

    python -m forge_motion.direct --rig warrior --request "Swing the sword twice, then raise the shield and block." --out OUT [--run RUN]

The motion model understands its own training sentences far better than free ones, and one action at a time. So the request
is first read by the local language model (``read_request``: which actions, in which order, how often, holding what). Each
step then gets a clip that passes its action's rule (``animate``: the library's, or the trained model's with ``--run``,
asked in a sentence it knows), trimmed to the action itself. The steps are turned to face where the last one ended, blended
together, and the whole is checked. A step no source can make is reported, never replaced in silence."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Callable

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply, quat_to_matrix
from text2model_forge.learn.curation import taxonomy as T
from text2model_forge.learn.synth import v3
from text2model_forge.learn.synth.judge import JudgeLimits, judge
from text2model_forge.learn.synth.rigs import body_scale

from .animate import MODEL_TRIES, animate, library_recipes, library_references
from .splice import LEAD_S, arm_chains, arms_alone, spliced
from .ways import PHRASES, way_in, way_of_caption
from .check import check, soundest
from .deliver import finish_for_delivery, in_place, retime
from .exam_rules import score
from .mirror import mirror_clip, partners

# What each action looks like, in the reader's words.
MEANS = {
    "idle": "stands still, waits, looks around",
    "walk_forward": "moves ahead on foot without running: walks, strolls, sneaks, tiptoes, marches, takes steps",
    "walk_in_place": "makes walking steps but stays on the same spot", "walk_backward": "steps back or walks backward, away from what it faces",
    "run": "runs, sprints, charges", "jog": "jogs", "jump": "jumps, hops, leaps", "turn": "turns or spins around on the spot",
    "strafe": "steps sideways", "crouch": "crouches, ducks", "crawl": "crawls", "attack_strike": "swings, slashes or chops with a weapon",
    "attack_thrust": "stabs or thrusts with a weapon", "block": "blocks or parries, raises a shield", "punch": "punches", "kick": "kicks",
    "throw": "throws something", "dodge": "dodges, rolls out of the way", "shoot_bow": "shoots a bow", "shoot": "fires a gun",
    "cast": "casts a spell", "hit_react": "is hit and flinches or staggers", "fall": "loses balance and falls down", "die": "dies",
    "get_up": "gets up from the ground", "lie": "lies down", "sit": "sits down", "stand_up": "stands up from sitting",
    "wave": "waves hello or goodbye", "gesture": "talks with the hands, points, cheers, nods", "pick_up": "picks something up",
    "climb": "climbs", "swim": "swims", "dance": "dances", "trot": "trots: the pace between a walk and a gallop",
    "gallop": "gallops, runs at full speed on four legs", "bite": "bites, lunges with the mouth", "claw": "claws, swipes",
    "eat": "eats, grazes, drinks", "roar": "roars, howls, barks", "sleep": "sleeps", "fly_flap": "flies, beating its wings",
    "glide": "glides or soars with still wings", "dive": "dives down through the air", "take_off": "leaves the ground and starts to fly",
    "land": "comes down from flying and stands on the ground", "breathe_fire": "breathes fire", "tail_swing": "swings its tail",
    "slither": "slithers, a snake moving along", "strike": "a snake strikes",
}
STAND_IN = {"fall": "die", "jog": "run", "lie": "sleep",  # the nearest action that shows it, offered beside its own clips
            "stand_up": "get_up", "trot": "walk_forward"}                          # (the reader says "stand up"; the captured motion is called get_up)
                                                         # (an animal's sleep lies down; there is no lie recipe for one)
STAND_IN_PENALTY = 0.5
UNCHECKED_PENALTY = 0.5       # the model's clip of an action no rule reads: a source that is known to show it comes first
WAY_MISSED_PENALTY = 1.0      # a clip that does the action but not in the way asked: taken only where nothing shows the way
LOOPS = {"idle", "walk_forward", "walk_in_place", "walk_backward", "run", "jog", "strafe", "crawl", "swim", "dance", "trot", "gallop",
         "fly_flap", "glide", "slither", "eat", "sleep"}
LOOP_S = {"idle": 1.2, "sleep": 3.0, "dance": 4.0}     # how long one pass of a repeating action lasts (others 2 s)
# What the legs or the whole body do. Two of these cannot be done at once by taking an arm from one clip (splice.py): they follow each other.
LEGS = LOOPS | {"turn", "jump", "sit", "stand_up", "get_up", "lie", "crouch", "kick", "dodge", "fall", "die", "climb", "hit_react", "take_off", "land",
                "dive"}


@dataclass
class Step:
    action: str
    times: int = 1
    holding: tuple[str, ...] = field(default_factory=tuple)
    style: str = "neutral"                    # a taxonomy style (sneaky, tired, ...), "neutral" for none
    direction: str = ""                       # "left" or "right" (the character's own) for a turn or a side step, if said
    speed: str = ""                           # "slow" or "fast", if said
    way: str = ""                             # a 100STYLE way of moving (ways.py: march, akimbo, ...), if said; it says more than the style
    meanwhile: str = ""                       # a second action the arms do at the same time ("wave while walking"), if said
    words: str = ""                           # the piece of the request that asked for this step
    sentence: str = ""                        # the taught sentence that says those words, where one is closer than the plain one (said.py)
    ruled: bool = True                        # False where the action's rule fails the sentence's own lessons too (a stagger is no flinch)
    known: bool = True                        # False where only a recording shows the sentence: the model is not asked it
    nearest: str = ""                         # then: the closest sentence the model was taught, for a body the recording does not fit
    nearest_ruled: bool = True


@dataclass
class Candidate:
    clip: MotionClip
    how: dict
    penalty: float = 0.0                      # how much worse a source is for this step, before the join is weighed


# A delivered form of an action that people ask for by its own name: the taxonomy has no entry for it, the exam and the library do.
FORMS = {"walk_in_place": "walk_forward"}


def actions_for(family: str) -> list[str]:
    names = [name for name, action in T.ACTIONS.items() if family in action.tier and name in MEANS]
    return names + [form for form, base in FORMS.items() if base in names and form in MEANS]


def style_of(text: str) -> str:
    """The taxonomy style a few words name ("sneakily", "like a zombie"), or "neutral"."""
    return next((name for name, (pattern, _) in T.STYLES.items() if text and re.search(pattern, text, re.I)), "neutral")


# Which way and how fast (21 December): both were dropped between the request and the clip, so "turn left" could turn right.
# They are read from the words in code, whichever reader names the actions.
SIDED = ("turn", "strafe")
_LEFT, _RIGHT = re.compile(r"\b(?:left(?!\s+(?:hand|arm|foot|leg|fist|side of))|leftwards?|counter-?clockwise|anti-?clockwise)\b", re.I), re.compile(
    r"(?<!counter-)(?<!anti-)\b(?:right(?!\s+(?:hand|arm|foot|leg|fist|away|now|side of))|rightwards?|clockwise)\b", re.I)
_SLOW, _FAST = re.compile(r"\b(?:slow(?:ly)?|unhurried(?:ly)?)\b", re.I), re.compile(r"\b(?:fast|quick(?:ly)?|rapid(?:ly)?|swift(?:ly)?)\b", re.I)
_PIECES = re.compile(r"\s*(?:[,;.]|\bthen\b|\band\b|\bbefore\b|\bafter that\b)\s*", re.I)
SPEED_TIME = {"slow": 1.35, "fast": 0.75}                                     # how much longer or shorter the clip lasts
OWN_PACE = ("jump", "fall", "die", "hit_react", "dive", "take_off", "land")   # gravity or a blow sets their pace
_ON_THE_SPOT = re.compile(r"\bin (?:one )?place\b|\bon the spot\b|\btread\s?mill\b|\bstationary\b|\bstay(?:s|ing)? (?:put|still|where)\b|\bwalk_in_place\b|"
                          r"\bwithout (?:\w+ )?(?:moving|going|advancing|travell?ing|leaving|gaining|progressing)\b", re.I)
WRONG_WAY_PENALTY, MIRROR_PENALTY = 2.0, 0.1


def one_of(first: re.Pattern, second: re.Pattern, words: tuple[str, str], text: str) -> str:
    """The word whose pattern ``text`` holds, or "" when it holds neither or both."""
    a, b = bool(first.search(text)), bool(second.search(text))
    return words[0] if a and not b else words[1] if b and not a else ""


def names(piece: str, action: str) -> bool:
    """Whether these words name the action (the taxonomy's own words for it, or the action's name)."""
    words = T.ACTIONS[FORMS.get(action, action)].keywords
    return any(re.search(p, piece, re.I) for p in words) or re.search(rf"\b{action.split('_')[0]}", piece, re.I) is not None


def with_way_and_speed(text: str, steps: list[Step]) -> list[Step]:
    """The steps with the direction and speed the request gives them. A piece of the request belongs to the next step whose
    action its words name; with one step, the whole request is its piece."""
    if len(steps) == 1:
        pairs = [(steps[0], text)]
    else:
        pairs, at = [], 0
        for piece in filter(None, _PIECES.split(text)):
            named = next((n for n in range(at, len(steps)) if names(piece, steps[n].action)), None)
            if named is None:
                if pairs and one_of(_LEFT, _RIGHT, ("left", "right"), piece) + one_of(_SLOW, _FAST, ("slow", "fast"), piece):
                    pairs[-1] = (pairs[-1][0], f"{pairs[-1][1]} {piece}")      # "turn, slowly, to the left"
                continue
            pairs.append((steps[named], piece))
            at = named + 1
    pieces = [piece for piece in _PIECES.split(text) if piece]
    if len(pieces) == len(steps) > len(pairs):                       # "he agrees, then salutes": one piece for each step, in their order
        for step, piece in zip(steps, pieces):
            step.words = piece
    for step, piece in pairs:
        step.words = piece
        if step.action in SIDED:
            step.direction = one_of(_LEFT, _RIGHT, ("left", "right"), piece)
        step.speed = one_of(_SLOW, _FAST, ("slow", "fast"), piece)
        step.way = way_in(piece)
    return steps


def both_ways(text: str, action: str) -> bool:
    """"Turn left, then turn right": two steps, not one step twice."""
    return action in SIDED and bool(_LEFT.search(text)) and bool(_RIGHT.search(text))


def way_of(spec: ArticulationSpec, action: str, clip: MotionClip) -> str:
    """Which way a turn or side step goes, "left" or "right" as the character sees it, or "" when it hardly does."""
    change = np.unwrap(headings(spec, clip))
    at = change[0]
    if action == "turn":
        moved, least = float(change[-1] - change[0]), np.radians(20)
    else:
        path = (clip.root_translation[-1] - clip.root_translation[0])[:2] / body_scale(spec)
        moved = float(path @ np.array([np.cos(at), np.sin(at)]))                 # its left: +x when it faces -y
        least = 0.1
    return "" if abs(moved) < least else "left" if moved > 0 else "right"


def the_way_asked(spec: ArticulationSpec, step: Step, option: Candidate) -> Candidate:
    """The option turned the way the step asks: as it is, in a mirror, or marked and held back when neither can be had."""
    if not step.direction or option.how.get("shows", step.action) not in SIDED:
        return option
    # Read on the seconds the step will use: a captured side step goes left for a while, then back.
    way = way_of(spec, option.how.get("shows", step.action), shaped(step, option.clip, spec)[0])
    if way and way != step.direction:
        pair = partners(spec)
        turned_round = mirror_clip(spec, option.clip, pair) if pair is not None else None
        if turned_round is not None and way_of(spec, step.action, shaped(step, turned_round, spec)[0]) == step.direction:
            option.clip, way = turned_round, step.direction
            option.how["mirrored"] = True
            option.penalty += MIRROR_PENALTY
    option.how["way"] = way
    if way != step.direction:
        option.penalty += WRONG_WAY_PENALTY
    return option


def ask_ollama(system: str, user: str, schema: dict, *, model: str = "qwen3.5:9b", url: str = "http://127.0.0.1:11434",
               cpu: bool = False) -> dict:
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_ctx": 4096, **({"num_gpu": 0} if cpu else {})}}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return json.loads(json.loads(reply.read())["message"]["content"])


def read_request(text: str, family: str, *, holding: tuple[str, ...] = (), ask: Callable[[str, str, dict], dict] = ask_ollama) -> list[Step]:
    """The request's actions, in order. ``holding``: what the character is known to carry, added to what the request names."""
    known = actions_for(family)
    items = ["sword", "shield", "axe", "spear", "staff", "bow", "dagger", "pistol", "rifle"]
    schema = {"type": "object", "required": ["holding", "steps"], "properties": {
        "holding": {"type": "array", "items": {"type": "string", "enum": items}},
        "steps": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "object", "required": ["action", "times"], "properties": {
            "action": {"type": "string", "enum": known}, "times": {"type": "integer", "minimum": 1, "maximum": 5},
            "manner": {"type": "string"}, "meanwhile": {"type": "string", "enum": [*known, ""]}}}}}}
    system = ("You direct an animator. Turn the request into the actions to animate, in the order they happen. Choose only from this list:\n"
              + "\n".join(f"- {name}: {MEANS[name]}" for name in known)
              + "\nOne movement is one step; a request with several movements has several steps, and one movement described in several words is "
                "one step. Add nothing that was not asked for. After turning around, 'walk back', 'go back' or 'come back' is walking "
                "forward again (the character already faces the way back); walk_backward is stepping backwards without turning. "
                "'manner' is how a step is done in one or two words when the request says so "
                "(sneakily, angrily, tired, drunk, like a zombie, proudly), else empty. 'meanwhile' is a second listed action that the "
                "arms do at the same time as the step (wave while walking: action walk_forward, meanwhile wave), else empty; two movements "
                "one after the other are two steps. 'holding' lists the items the character has in hand. "
                "Answer with JSON.")
    answer = ask(system, f"Body: {family}. Request: {text}", schema)
    held = tuple(dict.fromkeys([*holding, *answer.get("holding", [])]))
    steps: list[Step] = []
    for s in answer["steps"]:
        if s["action"] not in known:
            continue
        step = Step(s["action"], max(1, int(s.get("times", 1))), held, style_of(s.get("manner", "")))
        also = s.get("meanwhile") or ""
        also = also if also in known and also != step.action else ""
        if also and step.action not in LEGS and also in LEGS:
            step.action, also = also, step.action                     # "wave while walking": the walk carries the wave, however it was read
        last = steps[-1] if steps else None
        if last is not None and (last.action, last.style) == (step.action, step.style) and not (also or last.meanwhile) \
                and not both_ways(text, step.action):
            steps[-1] = Step(last.action, min(5, last.times + step.times), held, last.style)    # "punch twice" read as two punches
        elif also and also in LEGS:
            steps += [step, Step(also, 1, held, step.style)]         # two things the legs do ("kick while turning") follow each other
        else:
            step.meanwhile = also
            steps.append(step)
    if not steps:
        raise ValueError(f"no action found in {text!r}")
    # "Wave while walking" goes somewhere: nobody said on the spot. A reader that is sure of it stands ("march but stay put", 24 December:
    # the words alone overruled it in 862 of 1,230 such requests).
    if not (_ON_THE_SPOT.search(text) or answer.get("on_the_spot")):
        for step in steps:
            step.action = FORMS.get(step.action, step.action)
            step.meanwhile = FORMS.get(step.meanwhile, step.meanwhile)
    steps = with_way_and_speed(text, steps)
    if family != "humanoid":                                          # the ways are a person's
        for step in steps:
            step.way = ""
    return steps


# Where the action's plain sentence is not one the model was taught (21 December, three versions of T2, 36 or 9 tries a sentence): "steps
# sideways forward" passed 9 of 36, "to the left" and "to the right" 25 and 26; "lies down" 5, "lies asleep" 25. No creature was ever
# captioned as turning without its side: "turns around" passed 2 of 9 for a four-legged animal and 4 for a snake, with a side 8 and 9. Nine
# of ten captions of a turning person name the side too: "turns around" passed 16 of 32, to the left 25, to the right 26 (23 December).
TAUGHT = {("humanoid", "lie"): "lies asleep", ("humanoid", "stand_up"): "stands up from the ground", ("humanoid", "swim"): "swims"}
GUNS = ("pistol", "rifle")


def known_sentence(family: str, action: str, style: str = "neutral", direction: str = "", holding: tuple[str, ...] = (), way: str = "") -> str:
    """The sentence the motion model learned for the action. ``direction``: "left" or "right" for a turn or a side step; where the
    model only knows the action with a side and none is asked, it is the left."""
    if action == "walk_in_place":
        if family != "humanoid":                              # no creature was taught it: its walk is asked for (``as_asked``)
            return known_sentence(family, "walk_forward", style)
        return f"{T.FAMILY_SUBJECT.get(family, 'A creature')} walks in place."          # the caption the training data has
    if action == "strafe":
        return T.caption(family, action, style=style, phrase=PHRASES.get(way, ""), direction=f"to the {direction or 'left'}")
    if action == "turn":
        return T.caption(family, action, style=style, phrase=PHRASES.get(way, ""), turn_deg=-90.0 if direction == "right" else 90.0)
    if action == "shoot":
        return T.caption(family, action, style=style, verb=f"aims and fires a {next((g for g in GUNS if g in holding), GUNS[0])}")
    if (family, action) in TAUGHT:
        return T.caption(family, action, style=style, verb=TAUGHT[family, action])
    moves = T.ACTIONS[action].locomotion
    return T.caption(family, action, style=style, phrase=PHRASES.get(way, ""), direction="" if action == "walk_backward" or not moves else "forward")


def as_asked(family: str, action: str, clip: MotionClip) -> MotionClip:
    """The model's clip for ``known_sentence`` as the action asks for it: a creature's walk on the spot is its walk forward with the
    travel taken out (asked for in words, it stood still on every body; the walk forward passes 12 of 12)."""
    return in_place(clip) if action == "walk_in_place" and family != "humanoid" else clip


# What counts as the same thing in the hand: a dagger's stab is a sword's stab; a club swings like an axe.
ITEM_NAMES = {"sword": "blade", "dagger": "blade", "knife": "blade", "greataxe": "axe", "club": "axe", "lantern": "", "box": "", "phone": "",
              "grenade": ""}


def recipes_holding(family: str, action: str, holding: tuple[str, ...], style: str = "neutral") -> list[tuple[object, float]]:
    """The library's recipes for the action, each with a penalty: what it holds against what the character holds, its manner
    against the one asked, and a character it plays (a ninja's run, a zombie's walk) that nobody asked for."""
    found = [r for r in v3.RECIPES.get(family, {}).values() if r.action == action and not r.bodies and not r.persona_any_body]
    for plain in library_recipes(family, action):
        if plain not in found:
            found.append(plain)
    from collections import Counter

    held = Counter(ITEM_NAMES.get(i, i) for i in holding)
    del held[""]
    out = []
    for recipe in found:
        has = Counter(ITEM_NAMES.get(item[0], item[0]) for item in recipe.props)
        del has[""]
        penalty = 0.6 * sum((has - held).values()) + (0.4 * sum((held - has).values()) if held and action in WEAPON_ACTIONS else 0.0)
        penalty += 0.0 if recipe.style == style else 0.5
        penalty += 0.4 if recipe.personas and style == "neutral" and not has else 0.0
        out.append((recipe, round(penalty, 2)))
    return sorted(out, key=lambda item: item[1])


WEAPON_ACTIONS = {"attack_strike", "attack_thrust", "block", "shoot_bow", "shoot", "throw", "cast"}
CAPTURED_ACTIONS = {"idle", "walk_forward", "walk_backward", "walk_in_place", "run", "jog", "strafe", "jump", "turn", "crouch", "crawl",
                    "fall", "get_up", "wave", "gesture", "kick", "punch", "dance", "sit", "lie", "pick_up", "climb", "throw", "hit_react", "dodge",
                    "swim"}
_CAPTURED: list[dict] | None = None


def captured_rows() -> list[dict]:
    """Every person window of the release selection made from real capture (data root): file, action, caption, credit."""
    global _CAPTURED
    if _CAPTURED is None:
        from .manifest import data_root

        path = data_root() / "train/releases/t2-any-relabel/manifest.jsonl"
        _CAPTURED = []
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if '"humanoid"' not in line[:4000]:
                        continue
                    row = json.loads(line)
                    if row["family"] != "humanoid" or row["window"]["frames"] != 120 or row["rights"]["source_id"] in ("d6-v3",):
                        continue
                    caption = row["text"]["caption_canonical"]
                    if caption.startswith(T.CHILD_SUBJECT):
                        continue
                    action = "walk_in_place" if row.get("compat_action") == "walk_in_place" else row["action"]
                    _CAPTURED.append({"file": row["file"], "action": action, "caption": caption,
                                      "credit": row["rights"].get("attribution") or row["rights"]["source_id"],
                                      "licence": row["rights"].get("licence", "")})
    return _CAPTURED


def arm_part(spec: ArticulationSpec, step: Step, *, references: dict, rng: np.random.Generator, on_rig: dict, sample=None,
             critic=None, captured: bool = True, recorded=None) -> tuple[MotionClip | None, dict]:
    """The clip whose arms do ``step.meanwhile``, trimmed to the action, and where it came from; None with the reason where no source's
    arms show the action on a still body (a sword swing lives in the trunk) or the body has no arms."""
    if not arm_chains(spec):
        return None, {"why": "the body has no arms"}
    for option in candidates(spec, Step(step.meanwhile, 1, step.holding, step.style), references=references, rng=rng, on_rig=on_rig,
                             sample=sample, critic=critic, captured=captured, recorded=recorded):
        part = active_part(spec, option.clip)
        if score(spec, spec.family, step.meanwhile, arms_alone(spec, part))["pass"] is not False:      # passes, or no rule reads the action
            return part, {"source": option.how.get("source")}
    return None, {"why": "no clip's arms alone show it"}


def end_pose_cost(spec: ArticulationSpec, before: MotionClip | None, part: MotionClip) -> float:
    """How far apart the last pose and the next first pose are: mean joint turn (radians) plus twice the hips' height change in body
    heights. Facing and place are not counted: the join turns and moves the next step to fit."""
    if before is None:
        return 0.0
    columns = [part.joint_ids.index(j) for j in before.joint_ids if j in part.joint_ids]
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    a, b = before.rotations[-1].copy(), part.rotations[0, columns].copy()
    a[root] = b[root] = (0.0, 0.0, 0.0, 1.0)
    pitch_a, pitch_b = (quat_to_matrix(c.rotations[i, root])[2] for c, i in ((before, -1), (part, 0)))
    turn = 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)).mean() + float(np.arccos(np.clip(pitch_a @ pitch_b, -1, 1)))
    h = body_scale(spec)
    return float(turn + 2 * abs(before.root_translation[-1, 2] - part.root_translation[0, 2]) / h)


def candidates(spec: ArticulationSpec, step: Step, *, references: dict, rng: np.random.Generator, on_rig: dict, sample=None,
               per_source: int = 3, critic=None, captured: bool = True, recorded=None) -> list[Candidate]:
    """Clips that pass the step's rule (or the generator's checks where no rule reads the action), from every source.

    ``recorded(spec, action, sentence)``: a bundle's recordings (``Recordings.on``). A detail that one of them shows is taken from
    there: the model shows few of them, and nothing here can tell whether it did. A plain action is the model's, unless none of its
    tries came out without a fault."""
    family, out = spec.family, []
    plain = known_sentence(family, step.action, step.style, step.direction, step.holding, step.way)
    from_recordings = lambda: ([] if recorded is None or family != "humanoid" else      # noqa: E731
                               [Candidate(clip, how) for clip, how in islice(recorded(spec, step.action, step.sentence or plain), per_source)])
    if (step.sentence or plain) != known_sentence(family, step.action):
        shown = from_recordings()
        if shown:
            return shown
    rule_ok = lambda clip: score(spec, family, step.action, clip)["pass"] is not False      # noqa: E731
    # A rule is written for the plain action (an upright walk); a sneaking or limping one is held to the generator's checks.
    library_ok = rule_ok if step.style == "neutral" else (lambda clip: True)
    offered = [(recipe, penalty, False) for recipe, penalty in recipes_holding(family, step.action, step.holding, step.style)[:per_source + 1]]
    if step.action == "walk_in_place":
        # A cycle authored on the spot can shuffle without lifting a foot (the dragon's did, on every body). The forward walk
        # has its steps planted and lifted; with its travel taken out it is the same walk on the spot (21 December).
        offered += [(recipe, penalty + 0.1, True) for recipe, penalty in recipes_holding(family, "walk_forward", step.holding, step.style)[:per_source]]
    for recipe, penalty, on_the_spot in offered:
        kept = None
        for _ in range(VARIANT_TRIES):          # a variant whose wrist or foot flips in one frame is passed over for another
            try:
                clip, params = v3.make_variant(recipe, references, spec, family, rng, on_rig, allow_mirror=False)
                ok, _, _ = v3.accept(recipe, spec, clip, family, params)
                clip = in_place(clip) if on_the_spot else clip
            except Exception:  # noqa: BLE001  (a reference this rig cannot take)
                break
            if ok and library_ok(clip):
                kept = clip
                if not rough(spec, clip, step.action, jerk=False):
                    break
        if kept is not None:
            out.append(Candidate(kept, {"source": "library", "recipe": recipe.key + (" on the spot" if on_the_spot else ""), "credit": "Mesh2Motion (CC0)"}, penalty))
    if captured and family == "humanoid" and step.action in CAPTURED_ACTIONS:
        from .manifest import _load_window, data_root, retarget_window

        adverb = T.STYLES[step.style][1] if step.style in T.STYLES else ""
        travels = step.action not in FORMS and T.ACTIONS[step.action].locomotion
        shows = (lambda r: way_of_caption(r["caption"]) == step.way) if step.way else (lambda r: not adverb or adverb in r["caption"])
        pool = [r for r in captured_rows() if r["action"] == step.action and shows(r)
                and not (travels and " in place" in r["caption"])]          # a run asked for goes somewhere
        pool = [r for r in pool if step.sentence and r["caption"] == step.sentence] or pool      # recordings of the very sentence, where there are some
        tried = 0
        for k in rng.permutation(len(pool))[:4 * per_source]:
            row = pool[int(k)]
            tried += 1
            try:
                source, clip = _load_window(data_root() / row["file"])
                moved, _ = retarget_window(source, clip, spec, by_leg=True)
            except Exception:  # noqa: BLE001
                continue
            said = bool(step.sentence) and row["caption"] == step.sentence
            if moved is not None and ((said and not step.ruled) or rule_ok(moved)):
                held = 0.4 if step.holding and step.action in WEAPON_ACTIONS else 0.0
                extra = 0.15 if step.style == "neutral" and not step.way and ("," in row["caption"] or way_of_caption(row["caption"])) else 0.0       # a manner nobody asked for
                out.append(Candidate(moved, {"source": "capture", "caption": row["caption"], "credit": row["credit"], "licence": row["licence"],
                                             **({"way_shown": True} if step.way or said else {})},
                                     held + (0.0 if said else extra)))
                if sum(c.how["source"] == "capture" for c in out) >= per_source:
                    break
    if sample is not None:
        ask, sample = sample, lambda spec, sentence, seed: as_asked(family, step.action, ask(spec, sentence, seed))
        closest = (step.sentence, step.ruled) if step.known else (step.nearest, step.nearest_ruled)
        for sentence, ruled in ([closest] if closest[0] else []) + [(plain, True)]:
            got = animate(spec, family, step.action, sentence, sample=sample, ruled=ruled,
                          seeds=tuple(range(1, MODEL_TRIES + 1)), character=False, finish=finish_for_delivery, use_library=False,
                          judge=critic or soundest)                   # the try with the fewest measured faults, not the first
            if got["clip"] is None:
                continue                                              # no try of the closer sentence passed: the plain one is asked
            # Until 24 December a clip no rule could read was thrown away here, so a bundle made no nod, throw, dodge or block at all.
            shown = {"way_shown": "asked"} if step.way or sentence == step.sentence else {}      # asked of the model, not checked by a rule
            if check(spec, got["clip"], step.action)["faults"]:
                instead = from_recordings()
                if instead:
                    out += instead
                    break
            out.append(Candidate(got["clip"], {"source": "model", "seed": got.get("seed"), "sentence": sentence, "checked": bool(got.get("checked")),
                                                "credit": "Forge Text to Motion", **shown}, 0.1 if got.get("checked") else UNCHECKED_PENALTY))
            break
    if not any(option.how["source"] in ("model", "recording") for option in out):
        out += from_recordings()
    if step.way or step.sentence:
        for option in out:
            if not option.how.get("way_shown"):
                option.how["way_shown"] = False
                option.penalty += WAY_MISSED_PENALTY
    return out


def active_frames(spec: ArticulationSpec, clip: MotionClip, *, margin_s: float = 0.15, quiet: float = 0.12) -> tuple[int, int]:
    """The first frame of a clip's action and the one after its last: a joint moves against the hips (or the hips move) at more than
    ``quiet`` of the clip's fastest, and a little around it."""
    world = clip_world(spec, clip)[..., :3, 3] / body_scale(spec)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    speed = np.linalg.norm(np.diff(world - world[:, [root]], axis=0), axis=2).max(axis=1) + np.linalg.norm(np.diff(world[:, root], axis=0), axis=1)
    speed = np.convolve(speed, np.ones(5) / 5, mode="same")
    busy = np.flatnonzero(speed > quiet * max(float(speed.max()), 1e-9))
    if not len(busy):
        return 0, clip.frames
    margin = round(margin_s * clip.fps)
    return max(0, int(busy[0]) - margin), min(clip.frames, int(busy[-1]) + 2 + margin)


def active_part(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """The clip without the standing still before and after its action."""
    return cut(clip, *active_frames(spec, clip))


def cut(clip: MotionClip, start: int, stop: int) -> MotionClip:
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[start:stop].copy(),
                      root_translation=clip.root_translation[start:stop].copy(), name=clip.name, source=clip.source, licence=clip.licence)


def hips_frame(spec: ArticulationSpec, clip: MotionClip) -> tuple[np.ndarray, np.ndarray, int]:
    """The hips' world orientation before their own turn at every frame (T, 3, 3), their orientation at rest, and their place in
    the clip. A rig with no joint named so uses its first."""
    index = {j.joint_id: n for n, j in enumerate(spec.joints)}
    hips = next((n for n, j in enumerate(spec.joints) if (j.semantic or j.joint_id) in ("pelvis", "hips") and j.joint_id in clip.joint_ids), None)
    if hips is None:
        hips = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    chain = [hips]
    while spec.joints[chain[0]].parent_id is not None:
        chain.insert(0, index[spec.joints[chain[0]].parent_id])
    world, rest = np.tile(np.eye(3), (clip.frames, 1, 1)), np.eye(3)
    for n in chain:
        bind = quat_to_matrix(np.asarray(spec.joints[n].rotation_xyzw, dtype=float))
        rest, world = rest @ bind, world @ bind
        if n != hips and spec.joints[n].joint_id in clip.joint_ids:
            world = world @ quat_to_matrix(clip.rotations[:, clip.joint_ids.index(spec.joints[n].joint_id)])
    return world, rest, clip.joint_ids.index(spec.joints[hips].joint_id)


def headings(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """Heading of the body (radians about z, 0 = -y) at every frame, from its hips' rotation in the world. The hips, not the
    first bone: a game rig's first bone lies on the floor and never turns, so after "turn around" the next step set off the old
    way (21 December).

    Read from the line across the hips: a body that leans keeps it level, while what is ahead of the hips tips over. An orc that rests
    bent forward leaned into a jog, was read as facing backward, and stopped with its back to where it had come from (26 December).
    Only a body that lies on its side is read from what is ahead."""
    before, rest, at = hips_frame(spec, clip)
    moved = before @ quat_to_matrix(clip.rotations[:, at]) @ rest.T
    left, ahead = moved @ np.array([1.0, 0.0, 0.0]), moved @ np.array([0.0, -1.0, 0.0])
    level = np.hypot(left[:, 0], left[:, 1]) > 0.5
    return np.where(level, np.arctan2(left[:, 1], left[:, 0]), np.arctan2(ahead[:, 0], -ahead[:, 1]))


def facing(spec: ArticulationSpec, clip: MotionClip, frame: int) -> float:
    return float(headings(spec, clip)[frame])


def turned(spec: ArticulationSpec, clip: MotionClip, angle: float) -> MotionClip:
    """The whole clip turned about the vertical through where the body starts. The hips take the turn, as they do in the motion
    itself: put on a floor bone above them, a join would blend two bones that each hold half of it."""
    out = cut(clip, 0, clip.frames)
    before, _, at = hips_frame(spec, clip)
    axis = np.swapaxes(before, 1, 2) @ np.array([0.0, 0.0, 1.0])                # the vertical, as the hips' parent sees it
    out.rotations[:, at] = quat_multiply(axis_angle_to_quat(axis, np.full(clip.frames, angle)), clip.rotations[:, at])
    c, s = np.cos(angle), np.sin(angle)
    start = clip.root_translation[0, :2]
    out.root_translation[:, :2] = (clip.root_translation[:, :2] - start) @ np.array([[c, s], [-s, c]]) + start
    return out


def ground_speed(clip: MotionClip, at_end: bool, frames: int = 6) -> np.ndarray:
    """The hips' horizontal velocity (m/s) over the first or last few frames."""
    path = clip.root_translation[-frames:, :2] if at_end else clip.root_translation[:frames, :2]
    return (path[-1] - path[0]) * clip.fps / max(len(path) - 1, 1)


def eased(part: MotionClip, carry: np.ndarray, settle_s: float = 0.5) -> MotionClip:
    """``part`` with ``carry`` (m/s) added to its start and faded out over ``settle_s``: a run slows into the next step instead of
    stopping in one frame, and a standing body speeds up into a run."""
    out = cut(part, 0, part.frames)
    t = np.arange(part.frames) / part.fps
    span = min(settle_s, max(t[-1], 1e-6))
    travel = np.where(t < span, t - t * t / (2 * span), span / 2)
    out.root_translation[:, :2] += travel[:, None] * carry[None, :]
    return out


def join(spec: ArticulationSpec, parts: list[MotionClip], *, fade_s: float = 0.25) -> MotionClip:
    """One clip: each part faces the way the last one ended, starts where it stopped, takes over its speed, the poses blended."""
    whole = parts[0]
    for part in parts[1:]:
        part = turned(spec, part, facing(spec, whole, -1) - facing(spec, part, 0))
        carry = ground_speed(whole, True) - ground_speed(part, False)
        if np.linalg.norm(carry) > 0.2:
            part = eased(part, carry)
        whole = v3.chain(whole, part, fade_s)
    return whole


def shaped(step: Step, clip: MotionClip, spec: ArticulationSpec, *, alone: bool = False) -> list[MotionClip]:
    """The step's frames: a repeating action as long as asked, a one-off action without its standing around, times over.

    ``alone``: the request is this one step. A walk then keeps every second that was made and checked: cut to two like the walk inside
    a sequence, a slow one was a step and a half. A step to a side stays short: only those seconds are known to go there. A fall keeps
    its standing start and a moment of lying still: cut like a blow it was over in a second, the blow of the ground filled the whole
    clip, and the checker called it shaking (both 26 December)."""
    if step.action in LOOPS:
        if alone and step.times == 1 and not step.direction:
            return [clip]
        return [cut(clip, 0, min(clip.frames, round(LOOP_S.get(step.action, 2.0) * step.times * clip.fps)))]
    if alone and step.times == 1 and step.action in ("fall", "die"):
        return [cut(clip, 0, min(clip.frames, active_frames(spec, clip)[1] + round(LIES_S * clip.fps)))]
    return [active_part(spec, clip)] * step.times


LIES_S = 0.8          # how long a fall that is the whole request lies still at its end
ROUGH = 1.0           # a candidate whose own frames, or whose join with the last step, glitches or jerks
VARIANT_TRIES = 4     # library variants tried per recipe before one that glitches is offered anyway
SEAM_S = 1.0          # how much of each side of a join is judged


def rough(spec: ArticulationSpec, clip: MotionClip, action: str, *, jerk: bool = True) -> bool:
    """The judge's glitch test (a joint turning more than it can in one frame), or with ``jerk`` its jerk test, fails on ``clip``.
    The jerk limit was set on walks, so a fast swing fails it by nature; a glitch is a glitch in any clip."""
    checks = judge(spec, clip, action=action, in_place=False).checks
    return not (checks.get("no_glitch", True) and (not jerk or checks.get("smooth", True)))


def fastest_turn(spec: ArticulationSpec, clip: MotionClip, action: str) -> float:
    """The fastest any joint turns in the clip, radians a second."""
    return float(judge(spec, clip, action=action, in_place=False).numbers.get("angular_speed_max", 0.0))


SEAM_FASTER = 1.25    # a join that turns a joint this much faster than either side does has added a glitch


def seam_rough(spec: ArticulationSpec, before: MotionClip, part: MotionClip, action: str) -> bool:
    """The join of ``before`` into ``part`` glitches or jerks where neither side does on its own, or turns a joint clearly
    faster than either side (a gallop's own feet pass the glitch limit every stride, so the limit alone cannot see its joins)."""
    k = round(SEAM_S * part.fps)
    tail, head = cut(before, max(0, before.frames - k), before.frames), cut(part, 0, min(part.frames, k))
    joined = join(spec, [tail, head])
    if rough(spec, joined, action) and not (rough(spec, tail, action) or rough(spec, head, action)):
        return True
    turn = fastest_turn(spec, joined, action)
    return turn > JudgeLimits().angular_speed and turn > SEAM_FASTER * max(fastest_turn(spec, tail, action), fastest_turn(spec, head, action))


def roughness(spec: ArticulationSpec, before: MotionClip | None, part: MotionClip, action: str, *, own: bool = True) -> float:
    """``ROUGH`` for each of: the part's own frames glitch, or jerk (``own``; a library clip was already held to its reference's
    own smoothness, and a sword's swing is jerky by nature); its join with ``before`` jerks where neither side does. (A captured fall that
    spins as it drops, 16 December.)"""
    cost = ROUGH if rough(spec, part, action, jerk=own) else 0.0
    if not judge(spec, part, action=action, in_place=False).checks.get("no_penetration", True):
        cost += ROUGH                   # toes through the floor: a captured foot keeps its own angle while the ankles are grounded
    if before is not None and seam_rough(spec, before, part, action):
        cost += ROUGH
    return cost


def direct(spec: ArticulationSpec, steps: list[Step], *, sample=None, references: dict | None = None, seed: int = 0,
           critic=None, captured: bool = True, recordings=None) -> dict[str, Any]:
    """The joined clip and what happened at each step. ``sample(spec, sentence, seed)`` is the trained model. For each step every
    source offers clips that pass the step's rule, and the one that continues best from where the last step ended is taken.
    ``captured`` False leaves out the stored captures: a person who has only the model's bundle has none of them. ``recordings``
    (``recordings.Recordings``) are the few that a bundle brings along."""
    family = spec.family
    references = references if references is not None else library_references(family)
    rng = np.random.default_rng(seed)
    recorded = partial(recordings.on, seed=max(seed, 1)) if recordings is not None else None
    parts, record, on_rig = [], [], {}
    for step in steps:
        whole = len(steps) == 1 and not step.meanwhile
        options, arm, arm_how, asked_times = [], None, {}, step.times
        if step.meanwhile:
            arm, arm_how = arm_part(spec, step, references=references, rng=rng, on_rig=on_rig, sample=sample, critic=critic, captured=captured,
                                    recorded=recorded)
            if arm is not None and step.action in LOOPS:          # the repeating action runs as long as the arm needs
                need = math.ceil((arm.frames / arm.fps + 2 * LEAD_S) / LOOP_S.get(step.action, 2.0))
                step = replace(step, times=max(step.times, need))
        for action, extra in ((step.action, 0.0), (STAND_IN.get(step.action), STAND_IN_PENALTY)):
            if action:                       # the stand-in competes: a clean death beats a fall that spins as it drops
                said = ({name: getattr(step, name) for name in ("sentence", "ruled", "known", "nearest", "nearest_ruled")}
                        if action == step.action else {})
                for option in candidates(spec, Step(action, step.times, step.holding, step.style, step.direction, way=step.way, **said),
                                         references=references, rng=rng, on_rig=on_rig, sample=sample, critic=critic, captured=captured,
                                         recorded=recorded):
                    option.penalty += extra
                    option.how["shows"] = action
                    option = the_way_asked(spec, step, option)
                    if step.speed and action not in OWN_PACE:
                        option.clip = retime(option.clip, SPEED_TIME[step.speed])
                    options.append(option)
        if not options:
            record.append({"action": step.action, "times": asked_times, "made": False})
            continue
        before = parts[-1] if parts else None
        scored = []
        for option in options:
            part = shaped(step, option.clip, spec, alone=whole)[0]
            own = option.how.get("source") != "library"
            scored.append((option.penalty + end_pose_cost(spec, before, part) + roughness(spec, before, part, step.action, own=own), option))
        cost, best = min(scored, key=lambda item: item[0])
        pieces = shaped(step, best.clip, spec, alone=whole)
        if arm is not None:
            pieces = [spliced(spec, pieces[0], arm), *pieces[1:]]
        own_smooth = best.how.get("source") == "library" or not rough(spec, pieces[0], step.action)
        # A library gait was accepted with its own fast feet (a 9-frame gallop turns a foot over a radian a frame, every stride):
        # that is the gait, not a glitch. Anything else that passes the limit on its own frames is one.
        own_clean = (best.how.get("source") == "library" and step.action in LOOPS) or not rough(spec, pieces[0], step.action, jerk=False)
        joins = ([(before, pieces[0])] if before is not None else []) + list(zip(pieces, pieces[1:]))
        record.append({"action": step.action, "times": asked_times, "style": step.style, "made": True,
                       **({"meanwhile": step.meanwhile, "meanwhile_made": arm is not None, **{f"meanwhile_{k}": v for k, v in arm_how.items()}}
                          if step.meanwhile else {}),
                       **({"direction": step.direction, "right_way": best.how.get("way") == step.direction} if step.direction else {}),
                       **({"speed": step.speed} if step.speed else {}), **({"way_asked": step.way} if step.way else {}),
                       **({"sentence_asked": step.sentence} if step.sentence else {}),
                       "seconds": round(sum(p.frames for p in pieces) / best.clip.fps, 2), "choices": len(options), "cost": round(cost, 3),
                       "smooth_alone": bool(own_smooth), "glitch_free_alone": bool(own_clean),
                       "joins_smooth": not any(seam_rough(spec, x, y, step.action) for x, y in joins), **best.how})
        parts += pieces
    if not parts:
        return {"clip": None, "steps": record, "complete": False, "checks": {}}
    clip = join(spec, parts)
    verdict = judge(spec, clip, action=steps[0].action, in_place=False)
    checks = {k: bool(verdict.checks.get(k, True)) for k in ("no_glitch", "smooth", "no_penetration")}
    # The judge's jerk limit was set on walks: a sword swing fails it by nature. The clip is smooth when each part is smooth for what
    # it is (a library clip was held to its own reference) and no join adds jerk that neither side has.
    made = [r for r in record if r.get("made")]
    checks["smooth"] = checks["smooth"] or all(r["smooth_alone"] and r["joins_smooth"] for r in made)
    checks["no_glitch"] = checks["no_glitch"] or all(r["glitch_free_alone"] and r["joins_smooth"] for r in made)
    credits = sorted({r["credit"] for r in record if r.get("made") and r.get("credit")})
    return {"clip": clip, "steps": record, "complete": all(r["made"] and r.get("meanwhile_made", True) for r in record), "checks": checks,
            "credits": credits}


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.direct", description=__doc__.split("\n\n")[0])
    parser.add_argument("--rig", required=True, help="a frozen exam rig's id, a spec JSON or a Blender file")
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holding", default="", help="comma-separated items the character carries (sword,shield)")
    parser.add_argument("--run", type=Path, help="a trained model's run folder")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reader-cpu", action="store_true", help="run the language model on the CPU")
    parser.add_argument("--reader-model", type=Path, help="a folder made by reader_fit: read the request without the 9B")
    parser.add_argument("--critic", type=Path, help="a motion critic's run folder: it chooses among the model's tries")
    args = parser.parse_args()
    from .make_motion import load_rig, model_sampler

    from text2model_forge.learn.synth.render import contact_sheet, gif

    began = time.monotonic()
    spec = load_rig(args.rig)
    if args.reader_model:
        from .reader_small import SmallReader

        reader = SmallReader.load(args.reader_model)
        if args.run and (args.run / "taught.json").exists():
            reader.taught = json.loads((args.run / "taught.json").read_text(encoding="utf-8"))
        ask = reader.ask
    else:
        ask = lambda s, u, schema: ask_ollama(s, u, schema, cpu=args.reader_cpu)          # noqa: E731
    steps = read_request(args.request, spec.family, holding=tuple(i for i in args.holding.split(",") if i), ask=ask)
    if args.run and (args.run / "taught.json").exists():             # a bundle knows which sentences its model was taught
        from .said import phrase

        phrase(steps, spec.family, json.loads((args.run / "taught.json").read_text(encoding="utf-8")))
    read_s = time.monotonic() - began
    sample = None
    if args.run:
        inner = model_sampler(args.run, args.device)
        sample = lambda s, sentence, seed: inner(s, sentence, seed, "")  # noqa: E731
    critic = None
    if args.critic:
        from .t3_d3 import critic_judge

        critic = critic_judge(args.critic, device=args.device)
    result = direct(spec, steps, sample=sample, critic=critic)
    args.out.mkdir(parents=True, exist_ok=True)
    clip = result.pop("clip")
    if clip is not None:
        clip.save(args.out / "motion.npz")
        contact_sheet(spec, clip, args.out / "motion.png", title=args.request)
        gif(spec, clip, args.out / "motion.gif", title=args.request)
        result["seconds_of_motion"] = round(clip.frames / clip.fps, 1)
    result.update(request=args.request, read=[s.__dict__ for s in steps], reading_s=round(read_s, 1), total_s=round(time.monotonic() - began, 1))
    (args.out / "motion.json").write_text(json.dumps(result, indent=1, default=list), encoding="utf-8")
    print(json.dumps(result, default=list))


if __name__ == "__main__":
    main()
