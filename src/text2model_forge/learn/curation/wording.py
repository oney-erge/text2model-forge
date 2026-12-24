"""Many natural wordings for one canonical caption (plan step A1, 15 December).

T2's training captions were templates: 1,706 canonical sentences, 392 different words, and every horse, dog and wolf
"a four-legged animal". The model learned sentences, not requests. This module rewrites a canonical caption's subject,
verb and sentence form, and leaves what the clip measured (style, speed, direction, held items) as the caption says it.

Rules for the bank:

- a wording may not claim something the clip may not show ("strolls" implies slow, "sprints" implies fast);
- animals are named at random, because the skeleton, not the noun, says what body it is;
- ``HELD_OUT_WORDS`` never enter the bank: the wording exam uses them to measure words training never saw.
"""
from __future__ import annotations

import random
import re

from .taxonomy import ACTIONS, CHILD_SUBJECT, FAMILY_SUBJECT, FAMILY_VERBS

HELD_OUT_WORDS = frozenset("""lion pony cat hawk wyvern viper ant pigeon gull falcon cobra python villager barbarian boxer athlete
shopkeeper traveller thief knight""".split())

SUBJECTS: dict[str, tuple[str, ...]] = {
    "A person": ("A person", "Someone", "Somebody", "A man", "A woman", "The character", "The figure", "The hero", "A human",
                 "The player"),
    "A child": ("A child", "A kid", "A boy", "A girl", "The child", "A small child"),
    "A four-legged animal": ("A four-legged animal", "A dog", "A wolf", "A horse", "A fox", "A bear", "A deer", "The animal",
                             "A beast on four legs", "A four-legged creature", "The beast"),
    "A bird": ("A bird", "The bird", "An eagle", "A crow", "A large bird", "A raven", "An owl"),
    "A dragon": ("A dragon", "The dragon", "A winged dragon", "A huge dragon", "A winged beast", "The beast"),
    "A snake": ("A snake", "The snake", "A serpent", "A giant snake", "A long snake"),
    "A creature with many legs": ("A creature with many legs", "A spider", "An insect", "A beetle", "A giant insect", "A scorpion",
                                  "The bug"),
    "A fish": ("A fish", "The fish", "A shark", "A big fish", "A sea creature"),
    "A kaiju": ("A kaiju", "A giant monster", "The monster", "A huge reptile", "A towering beast", "The kaiju"),
    "A floating spirit": ("A floating spirit", "A ghost", "A spirit", "The spirit", "A djinn", "A phantom"),
}

# Base forms. The first word is inflected, and so is every word marked "~" ("collapse and ~die").
VERBS: dict[str, tuple[str, ...]] = {
    "idle": ("stand idle", "stand still", "stand in place", "wait", "stay put", "stand around", "keep still", "stand at rest",
             "hold still", "wait in place"),
    "walk_in_place": ("walk in place", "step in place", "walk on the spot", "step on the spot", "take steps in place",
                      "walk without moving from the spot", "walk but stay in one place"),
    "walk_forward": ("walk", "go on foot", "take steps", "step along", "move at a walk", "keep walking"),
    "walk_backward": ("walk backward", "step backward", "back up", "back away", "walk in reverse", "take steps backward",
                      "move backward on foot", "retreat a few steps"),
    "run": ("run", "go at a run", "race", "keep running", "move at a run", "rush"),
    "jog": ("jog", "go at a jog", "keep jogging", "run lightly"),
    "trot": ("trot", "go at a trot", "keep trotting", "move at a trot"),
    "gallop": ("gallop", "go at a gallop", "run at a gallop", "race", "keep galloping"),
    "strafe": ("step sideways", "sidestep", "move sideways", "shuffle to the side", "step to the side"),
    "turn": ("turn around", "turn back around", "turn to face the other way", "spin around", "swing around", "rotate to face backward",
             "face about", "turn to look behind"),
    "jump": ("jump", "leap", "jump up", "hop", "jump into the air", "leap up", "take a jump", "do a jump"),
    "attack_strike": ("swing a weapon down", "strike down with a weapon", "bring a weapon down", "slash downward", "chop with a weapon",
                      "attack with a downward swing", "swing a sword", "cut down with a blade", "strike an enemy with a weapon"),
    "attack_thrust": ("thrust a weapon forward", "stab forward with a weapon", "lunge with a weapon", "jab with a spear",
                      "stab at an enemy", "drive a weapon forward"),
    "punch": ("throw a punch", "punch", "strike with a fist", "hit out with a fist", "box", "jab with a fist"),
    "kick": ("kick", "kick out", "lash out with a kick", "throw a kick", "strike with a foot", "swing a leg to kick"),
    "block": ("block", "block an attack", "raise a guard", "defend against a hit", "put up a guard"),
    "hit_react": ("flinch from a hit", "take a hit", "get hit and ~flinch", "recoil from a blow", "react to being hit",
                  "jerk back after a hit"),
    "die": ("collapse and ~die", "die", "fall dead", "drop dead", "sink down and ~die", "die on the spot"),
    "fall": ("fall down", "fall over", "topple over", "fall to the ground", "tumble down", "go down hard", "stumble and ~fall"),
    "get_up": ("get up from the ground", "stand back up", "rise from the ground", "get back up", "climb to its feet",
               "stand up from the floor"),
    "stand_up": ("stand up", "rise", "get up", "stand up tall"),
    "crouch": ("crouch", "crouch down", "squat down", "duck down", "bend the knees and ~get low"),
    "bite": ("lunge and ~bite", "bite", "snap at something", "attack with a bite", "lunge with open jaws", "bite an enemy",
             "strike with the teeth"),
    "claw": ("claw", "swipe with a claw", "slash with claws", "scratch at an enemy", "rake with the claws"),
    "fly_flap": ("fly", "flap through the air", "fly along", "keep flying", "fly through the air", "travel through the air"),
    "glide": ("glide", "soar", "glide on open wings", "glide without flapping", "ride the air on open wings", "drift on the wind",
              "keep gliding", "soar with wings out"),
    "take_off": ("take off", "lift off", "launch into the air", "take to the air", "fly up from the ground", "take flight",
                 "rise into the air", "spring into flight", "lift from the ground"),
    "land": ("land", "touch down", "come in to land", "land on the ground", "fly down and ~land", "set down on the ground",
             "alight", "return to the ground"),
    "dive": ("dive through the air", "swoop down", "dive down", "dive", "dive toward the ground", "fall into a dive",
             "nosedive", "go into a steep dive"),
    "slither": ("slither", "slide along the ground", "slither along", "wriggle along", "wind along the ground", "glide along the ground",
                "creep on its belly"),
    "strike": ("coil and ~strike", "strike", "coil up and ~strike", "lash out from a coil", "dart out to bite"),
    "sit": ("sit down", "sit", "take a seat", "go into a sit", "settle into a sit", "sit on the ground"),
    "lie": ("lie down", "lie flat on the ground", "lie on the ground", "stretch out on the ground"),
    "crawl": ("crawl", "crawl along the ground", "crawl on hands and knees", "creep along the floor"),
    "climb": ("climb", "climb up", "climb a ladder", "climb something"),
    "swim": ("swim", "swim along", "move through the water", "keep swimming"),
    "wave": ("wave", "wave a hand", "wave hello", "wave to someone", "wave goodbye", "give a wave", "greet someone with a wave"),
    "gesture": ("gesture while talking", "talk with the hands", "make gestures", "gesture with the hands"),
    "pick_up": ("pick something up", "pick up an object", "lift something from the ground", "bend and ~pick something up"),
    "throw": ("throw", "throw something", "toss something", "make a throw", "hurl something"),
    "shoot_bow": ("draw a bow and ~shoot", "shoot an arrow", "fire a bow", "aim and ~shoot a bow", "loose an arrow"),
    "cast": ("cast a spell", "cast magic", "conjure a spell", "use magic", "work a spell"),
    "shoot": ("aim and ~fire a gun", "fire a gun", "shoot a gun", "aim a gun and ~shoot"),
    "dodge": ("dodge", "dodge an attack", "duck out of the way", "jump aside", "evade a hit"),
    "dance": ("dance", "do a dance", "move to the music", "keep dancing"),
    "roar": ("roar", "let out a roar", "bellow", "growl loudly", "roar at an enemy"),
    "breathe_fire": ("breathe fire", "spew fire", "breathe out flames", "spit fire", "attack with fire breath"),
    "eat": ("eat", "feed", "eat from the ground", "have a meal", "munch on food"),
    "sleep": ("sleep", "nap", "lie asleep", "rest asleep", "keep sleeping"),
    "tail_swing": ("swing its tail", "lash its tail", "whip its tail", "attack with its tail", "swipe with its tail"),
}
FAMILY_BANK: dict[tuple[str, str], tuple[str, ...]] = {
    ("marine", "idle"): ("hover in place", "float in place", "stay in one spot", "hang in the water"),
    ("marine", "die"): ("die and ~roll belly up", "die and ~float upside down"),
    ("floating", "idle"): ("hover in place", "float in place", "hang in the air", "hover"),
    ("floating", "walk_forward"): ("drift", "float", "glide above the ground", "float along"),
    ("floating", "roar"): ("shriek", "scream", "wail", "let out a shriek"),
    ("floating", "die"): ("sink to the ground and ~die", "fade to the ground and ~die"),
}
_DOUBLED = frozenset("run jog trot sit get swim hop step hit nap flap drop put stab spin slip skip wrap cut let set snap whip spit jab grab".split())
_FRAMES = (("third", 0.45), ("progressive", 0.25), ("command", 0.15), ("gerund", 0.15))


def _third(verb: str) -> str:
    if verb in ("do", "go") or re.search(r"(s|x|z|ch|sh)$", verb):
        return verb + "es"
    return verb[:-1] + "ies" if re.search(r"[^aeiou]y$", verb) else verb + "s"


def _ing(verb: str) -> str:
    if verb.endswith("ie"):
        return verb[:-2] + "ying"
    if verb in _DOUBLED:
        return verb + verb[-1] + "ing"
    return (verb[:-1] if re.search(r"[^eyo]e$", verb) else verb) + "ing"


def _inflect(phrase: str, form) -> str:
    first, _, rest = phrase.partition(" ")
    return " ".join([form(first), *(form(w[1:]) if w.startswith("~") else w for w in rest.split())]).strip()


def _split(caption: str, family: str, action: str) -> tuple[str, str] | None:
    """(subject, what follows the verb) of a canonical caption, or None where it does not say the action's own verb."""
    subject = next((s for s in (CHILD_SUBJECT, FAMILY_SUBJECT.get(family, "")) if s and caption.startswith(s + " ")), None)
    if subject is None or subject not in SUBJECTS:
        return None
    if action == "walk_in_place":
        verb = "walks in place"
    else:
        verb = FAMILY_VERBS.get((family, action)) or (ACTIONS[action].verb if action in ACTIONS else "")
    verb = verb.partition(", ")[0]
    body = caption[len(subject) + 1:].rstrip(".")
    if not verb or not re.match(re.escape(verb) + r"(?![\w-])", body):
        return None
    return subject, body[len(verb):]


def _tail(tail: str, rng: random.Random) -> str:
    """The measured words after the verb, said another way. Nothing is dropped or added."""
    if rng.random() < 0.5:
        tail = re.sub(r"^ (slowly|quickly) (forward|backward)\b",
                      lambda m: f" {m[2]} {'at a slow pace' if m[1] == 'slowly' else 'at a fast pace'}", tail)
    if rng.random() < 0.4:
        tail = re.sub(r"\bforward\b", "ahead", tail, count=1)
    if rng.random() < 0.4:
        tail = re.sub(r", turning (left|right)$", r" while turning \1", tail)
    return tail


def wordings(caption: str, family: str, action: str, count: int, *, seed: int = 0,
             subjects: tuple[str, ...] = ()) -> list[str]:
    """At most ``count`` distinct wordings of ``caption``, never the caption itself. Deterministic for a seed; empty where the
    caption does not use its action's own verb (a persona's "lumbers", a clip's "salutes"). ``subjects`` names who moves
    ("A wolf", on a wolf's own skeleton) instead of the family's bank."""
    parts = _split(caption, family, action)
    bank = FAMILY_BANK.get((family, action)) or VERBS.get(action)
    if parts is None or not bank:
        return []
    subject, tail = parts
    rng = random.Random(f"{seed}|{family}|{action}|{caption}")
    found: dict[str, None] = {}
    for _ in range(count * 12):
        verb, form = rng.choice(bank), rng.choices([f for f, _ in _FRAMES], [w for _, w in _FRAMES])[0]
        if verb.startswith("keep ") and verb.endswith("ing"):
            form = "command" if form == "gerund" else "third"                   # never "is keeping walking"
        who, rest = rng.choice(subjects or SUBJECTS[subject]), _tail(tail, rng)
        if form == "third":
            text = f"{who} {_inflect(verb, _third)}{rest}"
        elif form == "progressive":
            text = f"{who} is {_inflect(verb, _ing)}{rest}"
        elif form == "command":
            text = _inflect(verb, str)
            text = text[0].upper() + text[1:] + rest
        else:
            text = _inflect(verb, _ing)
            text = text[0].upper() + text[1:] + rest
        text += "."
        if text != caption:
            found.setdefault(text)
        if len(found) == count:
            break
    return list(found)
