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
                  "serpent": "A snake", "arthropod": "A creature with many legs", "marine": "A fish", "kaiju": "A kaiju",
                  "floating": "A floating spirit",
                  "other": "A creature"}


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
MARINE = ("marine",)          # fish and sharks (D6 v3, 7 December): no roar, sleep or legged actions
KAIJU = ("kaiju",)            # two legs and a heavy tail (7 December): Mesh2Motion's kaiju and raptor-like rigs
FLOATING = ("floating",)      # a humanoid above the hips and smoke below (djinn, ghost, wraith; 7 December)

ACTIONS: dict[str, Action] = {a.name: a for a in (
    Action("idle", "stands idle", _all("A", "humanoid", *CREATURES, *MARINE, *KAIJU, *FLOATING), (r"\bidle\b", r"\bstand(?:s|ing)? still\b", r"\bwait\w*", r"\bbreath\w*"), False),
    Action("walk_forward", "walks", {**_all("A", "humanoid", *LEGGED, *KAIJU, *FLOATING)}, (r"\bwalk\w*", r"\bstroll\w*", r"\bmarch\w*", r"\bstep\w* forward"), True),
    Action("walk_backward", "walks backward", _all("A", "humanoid"), (r"\bwalk\w* back\w*", r"\bbackward\w*", r"\bback(?:s|ing)? up\b"), True),
    Action("run", "runs", {**_all("A", "humanoid"), **_all("B", "bird", *KAIJU)}, (r"\brun\w*", r"\bsprint\w*", r"\bdash\w*"), True),
    Action("jog", "jogs", _all("A", "humanoid"), (r"\bjog\w*",), True),
    Action("trot", "trots", _all("A", "quadruped", "dragon"), (r"\btrot\w*",), True),
    Action("gallop", "gallops", _all("A", "quadruped", "dragon"), (r"\bgallop\w*", r"\bcanter\w*", r"\bbound\w*"), True),
    Action("strafe", "steps sideways", _all("A", "humanoid"), (r"\bstrafe\w*", r"\bside ?step\w*", r"\bsideways\b"), True),
    Action("turn", "turns around", _all("A", "humanoid", *CREATURES, *MARINE, *KAIJU, *FLOATING), (r"\bturn\w*", r"\bspin\w* around\b", r"\bpivot\w*"), False),
    Action("jump", "jumps", {**_all("A", "humanoid"), **_all("B", "quadruped")}, (r"\bjump\w*", r"\bhop\w*", r"\bleap\w*"), False),
    Action("attack_strike", "swings a weapon down", _all("A", "humanoid"), (r"\bswing\w*", r"\bslash\w*", r"\bsword\w*", r"\baxe\b", r"\bstrike\w*", r"\bchop\w*"), False),
    Action("attack_thrust", "thrusts a weapon forward", _all("A", "humanoid"), (r"\bthrust\w*", r"\bstab\w*", r"\bspear\b", r"\blunge\w*"), False),
    Action("punch", "throws a punch", {**_all("A", "humanoid"), **_all("B", *FLOATING)}, (r"\bpunch\w*", r"\bjab\w*", r"\bbox\w*", r"\buppercut\w*"), False),
    Action("kick", "kicks", _all("A", "humanoid"), (r"\bkick\w*",), False),
    Action("block", "blocks", _all("A", "humanoid"), (r"\bblock\w*", r"\bparr\w*", r"\bguard\w*"), False),
    Action("hit_react", "is hit and flinches", _all("A", "humanoid", *CREATURES, *MARINE, *KAIJU, *FLOATING), (r"\bhit\b", r"\bflinch\w*", r"\bstagger\w*", r"\breact\w*", r"\bknocked\b"), False),
    Action("die", "collapses and dies", _all("A", "humanoid", *CREATURES, *MARINE, *KAIJU, *FLOATING), (r"\bdie\w*", r"\bdeath\b", r"\bdead\b", r"\bdying\b"), False),
    Action("fall", "falls down", _all("A", "humanoid"), (r"\bfall\w*", r"\btrip\w*", r"\bstumbl\w*", r"\bfell\b"), False),
    Action("get_up", "gets up from the ground", _all("A", "humanoid"), (r"\bget\w* up\b", r"\bgot up\b", r"\brise\w*", r"\bstand\w* up from\b"), False),
    Action("crouch", "crouches", {**_all("A", "humanoid"), **_all("B", *KAIJU)}, (r"\bcrouch\w*", r"\bsquat\w*", r"\bduck\w*"), False),
    Action("bite", "lunges and bites", _all("A", *CREATURES, *MARINE, *KAIJU), (r"\bbite\w*", r"\bbiting\b", r"\bsnap\w* at\b"), False),
    Action("claw", "claws", _all("B", "humanoid", "quadruped", "dragon", "bird", *KAIJU), (r"\bclaw\w*", r"\bswipe\w*", r"\bscratch\w*"), False),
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
    Action("swim", "swims", {**_all("B", "humanoid", *KAIJU), **_all("A", *MARINE)}, (r"\bswim\w*", r"\bbreaststroke\b", r"\bfreestyle\b"), True),
    Action("wave", "waves", _all("B", "humanoid"), (r"\bwav(?:e|es|ing)\b",), False),
    Action("gesture", "gestures while talking", _all("B", "humanoid", *FLOATING), (r"\bgestur\w*", r"\btalk\w*", r"\bpoint\w*", r"\bclap\w*", r"\bshrug\w*",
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
    # Characters (7 December, D7): a wizard's spell, a gunman's shot and a rogue's dodge, from Mesh2Motion's library.
    Action("cast", "casts a spell", {**_all("B", "humanoid"), **_all("A", *FLOATING)}, (r"\bcast\w* (?:a )?spell\w*", r"\bspell\w*", r"\bmagic\b",
                                                            r"\bsorcer\w*"), False),
    Action("shoot", "aims and fires a gun", _all("B", "humanoid"), (r"\b(?:pistol|rifle|gun|handgun|shotgun)s?\b",), False),
    Action("dodge", "dodges", _all("B", "humanoid"), (r"\bdodg\w*", r"\bevad\w*"), False),
    Action("dance", "dances", _all("B", "humanoid"), (r"\bdanc\w*", r"\bballet\b", r"\bsalsa\b", r"\bwaltz\w*", r"\bhip ?hop\b", r"\bbreak ?danc\w*"), False),
    Action("roar", "roars", _all("B", "humanoid", *CREATURES, *KAIJU, *FLOATING), (r"\broar\w*", r"\bgrowl\w*", r"\bhowl\w*", r"\bhiss\w*"), False),
    # Reviewer, 7 December (data-curation-plan 11A item 13): the dragon's signature attack, from Mesh2Motion's dragon.
    Action("breathe_fire", "breathes fire", _all("B", "dragon"), (r"\bbreath\w* fire\b", r"\bfire ?breath\w*", r"\bflame\w*"), False),
    Action("eat", "eats", _all("B", *CREATURES, *MARINE), (r"\beat\w*", r"\bgraz\w*", r"\bdrink\w*", r"\bpeck\w*"), False),
    Action("sleep", "sleeps", _all("B", *CREATURES), (r"\bsleep\w*", r"\bnap\w*", r"\brest\w* on the ground\b"), False),
    Action("tail_swing", "swings its tail", _all("B", "dragon", "quadruped", *KAIJU), (r"\btail (?:swing|whip|lash)\w*",), False),
)}

STYLES: dict[str, tuple[str, str]] = {   # style -> (regex, caption adverb)
    "sneaky": (r"\bsneak\w*|\bstealth\w*|\btiptoe\w*", "sneakily"),
    "angry": (r"\bang(?:ry|er)\b|\brage\w*|\bfurious\b", "angrily"),
    "sad": (r"\bsad\b|\bdepress\w*|\bsorrow\w*|\bmope\w*", "sadly"),
    "happy": (r"\bhapp\w*|\bjoy\w*|\bcheer\w*", "happily"),
    "tired": (r"\btired(?:ly)?\b|\bexhaust\w*|\bwear(?:y|ily)\b", "tiredly"),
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

# 100STYLE's 100 styles as caption phrases (reviewer, 7 December; data-curation-plan 8.0a item 9, "100STYLE's styles").
# The closed style list above names only a few of them, so 674 of 810 takes were captioned as plain walks. Written
# from each style's own description in Dataset_List.csv (where a name and its description disagree, as LeanLeft, the
# description wins: it is what the performer was asked to do). Keyed by the style name in lower case without spaces.
STYLE_PHRASES_100STYLE: dict[str, str] = {
    "aeroplane": "with both arms out like wings, tilting side to side", "akimbo": "with hands on hips",
    "angry": "angrily, swinging clenched fists", "armsabovehead": "with both arms raised straight above the head",
    "armsbehindback": "with hands clasped behind the back", "armsbyside": "with the arms held still at the sides",
    "armsfolded": "with arms folded", "balance": "with arms out to the sides for balance, tilting side to side",
    "beatchest": "beating the chest", "bentforward": "bent forward at the waist", "bentknees": "with deeply bent knees",
    "bigsteps": "with very long strides", "bouncyleft": "springing off the left foot",
    "bouncyright": "springing off the right foot", "cat": "pawing with the hands like a cat",
    "chicken": "like a chicken, bobbing the head with the arms as wings",
    "crossover": "crossing each foot in front of the other", "crouched": "in a slight crouch, leaning back",
    "crowdavoidance": "turning the shoulders now and then as if avoiding people",
    "depressed": "dejectedly, with the head bowed", "dinosaur": "like a dinosaur, with the arms held close to the body",
    "dragleftleg": "dragging the left foot", "dragrightleg": "dragging the right foot",
    "drunk": "drunkenly, stumbling", "duckfoot": "with the toes turned in",
    "elated": "elatedly, swinging the arms with a spring in the step",
    "fairysteps": "placing one foot right in front of the other", "flapping": "on tiptoe, flapping the arms like wings",
    "flicklegs": "with the knees together, flicking the lower legs out",
    "followed": "glancing back over the shoulder now and then",
    "gracefularms": "gracefully, with one arm across the chest and the other held out",
    "handsbetweenlegs": "bent over with the legs wide, swinging the hands between them",
    "handsinpockets": "with hands in the pockets", "heavyset": "like a bodybuilder, with the biceps tensed",
    "highknees": "lifting the knees high", "inthedark": "feeling around as if in the dark",
    "karatechop": "making a karate chop with each step", "kick": "kicking with each step",
    "lawnmower": "rolling the hands over each other and rocking the torso", "leanback": "leaning back",
    "leanleft": "with the upper body tilted to the right", "leanright": "with the upper body tilted to the left",
    "lefthop": "hopping on the left foot", "legsapart": "with straight legs wide apart",
    "limpleft": "with a limp, keeping the left leg straight", "limpright": "with a limp, keeping the right leg straight",
    "lookup": "looking straight up", "lunge": "lunging with each step",
    "march": "marching, with high knees and swinging arms",
    "monk": "with the hands clasped in front and the head slightly bowed",
    "morris": "with bouncy, skipping steps, swinging the hands side to side", "neutral": "",
    "old": "like an old person, hunched over", "onheels": "on the heels with the toes raised",
    "onphoneleft": "holding a phone in the left hand", "onphoneright": "holding a phone in the right hand",
    "ontoesbentforward": "on tiptoe, bent forward", "ontoescrouched": "on tiptoe in a slight crouch",
    "pendulumhands": "in a slight squat, swinging the hands loosely from bent elbows",
    "penguin": "waddling like a penguin with the feet close together", "pigeontoed": "pigeon-toed",
    "proud": "proudly, with a straight back", "punch": "punching with each step",
    "quail": "with tiny quick steps and the arms straight at the sides",
    "raisedleftarm": "with the left arm held out to the side", "raisedrightarm": "with the right arm held out to the side",
    "righthop": "hopping on the right foot", "roadrunner": "like a roadrunner, with the arms back as wings and the knees high",
    "robot": "like a robot, with stiff movements", "rocket": "bent flat with the hands behind like thrusters",
    "rushed": "in a rush, swinging the arms", "shieldedleft": "crouched behind a raised left arm as if holding a shield",
    "shieldedright": "crouched behind a raised right arm as if holding a shield", "skip": "skipping like a child",
    "slidefeet": "shuffling, barely lifting the feet", "spinanticlock": "spinning anticlockwise",
    "spinclock": "spinning clockwise", "star": "with the arms and legs spread wide", "startstop": "pausing after each step",
    "stiff": "stiffly, with straight arms", "strutting": "strutting, leaning back with a swagger",
    "superman": "with the right arm raised like a flying superhero", "swat": "as if holding a rifle and raiding a building",
    "sweep": "sweeping with a broom", "swimming": "making breaststroke movements with the arms",
    "swingarmsround": "swinging the arms around the body", "swingshoulders": "twisting the torso and shoulders side to side",
    "teapot": "with one hand on the hip and the other arm raised", "tiptoe": "on tiptoe",
    "togetherstep": "bringing the feet together after each step", "twofootjump": "jumping with both feet together",
    "walkingstickleft": "with a walking stick in the left hand", "walkingstickright": "with a walking stick in the right hand",
    "waving": "waving at someone now and then", "whirlarms": "windmilling the arms", "widelegs": "with the legs wide apart",
    "wigglehips": "wiggling the hips with the hands raised in front", "wildarms": "swinging the arms wildly",
    "wildlegs": "kicking the legs high with each step", "zombie": "like a zombie, with the arms held out in front",
}


def style_phrase_100style(caption_original: str) -> str | None:
    """The caption phrase of a 100STYLE take, from its original caption ("left hop style: ..."), or None."""
    match = re.match(r"\s*([a-z ]+?) style\b", (caption_original or "").lower())
    if not match:
        return None
    return STYLE_PHRASES_100STYLE.get(re.sub(r"[^a-z]", "", match.group(1)))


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


# A verb that reads wrong for a body plan: a fish does not stand, and it does not collapse.
FAMILY_VERBS = {("marine", "idle"): "hovers in place", ("marine", "die"): "dies and rolls belly up",
                ("floating", "idle"): "hovers in place", ("floating", "walk_forward"): "drifts",
                ("floating", "roar"): "shrieks", ("floating", "die"): "sinks to the ground and dies"}


def caption(family: str, action: str, *, style: str = "neutral", speed: str = "", direction: str = "",
            turn_deg: float = 0.0, subject: str | None = None, phrase: str = "", verb: str = "") -> str:
    """The canonical caption, in words only (8.0a step 7): 'A person walks sneakily forward, turning left.'

    ``subject`` replaces the family's ("A child" for a child performer's take). ``phrase`` describes how the body moves
    (a 100STYLE style, ``STYLE_PHRASES_100STYLE``) and replaces the style adverb: 'A person walks forward with hands on
    hips.' ``verb`` replaces the action's verb (a persona's: "An ogre lumbers forward.")."""
    subject = subject or FAMILY_SUBJECT.get(family, "A creature")
    act = ACTIONS.get(action)
    verb = verb or FAMILY_VERBS.get((family, action)) or (act.verb if act else action.replace("_", " "))
    # A verb with a clause ("flies, flapping its wings"): how and where go with the main verb, before the clause.
    verb, _, clause = verb.partition(", ")
    words = [subject, verb]
    manner = ""
    if phrase:
        pass                                                    # the phrase says more than an adverb would
    elif style.startswith("animal:"):
        manner = f"like a {style.split(':', 1)[1]}"
    elif style in STYLES:
        manner = STYLES[style][1]
    # An adverb goes before speed and direction ("walks sneakily forward"); a "like ..." or "with ..." phrase after them
    # ("walks forward like a zombie", not "walks like a zombie forward"; 7 December).
    trailing = manner.startswith(("like ", "with "))
    if manner and not trailing:
        words.append(manner)
    if speed in ("slowly", "quickly"):
        words.append(speed)
    if direction and act and act.locomotion and direction not in act.verb:
        words.append(direction)
    if manner and trailing:
        words.append(manner)
    text = " ".join(words) + (f", {clause}" if clause else "")
    if phrase:
        # "with ...", "like ...", "on tiptoe": straight on; a participle or an adverb ("hopping ...", "angrily, ..."):
        # after a comma.
        joins_directly = phrase.startswith(("with ", "like ", "on ", "in ", "as ", "bent ", "crouched ", "pigeon"))
        text += (" " if joins_directly else ", ") + phrase
    if abs(turn_deg) > 45:
        text += f", turning {'left' if turn_deg > 0 else 'right'}"
    return text + "."


# Other wordings of an action's own verb (reviewer, 11 December). M4's selection had one wording per motion, and run 7,
# unchanged, stood idle for "stands idle" (3 of 3 seeds) but not for "stands still" (0 of 3). Each swaps only the verb
# phrase, so a clip's style, speed and direction stay as its caption says them; none implies a speed or a manner the
# clip may not have ("strolls", "sprints"). "walk_in_place" is a walk_forward row that steps in place.
VERB_PARAPHRASES: dict[str, tuple[str, ...]] = {
    "idle": ("stands still", "stands in place", "waits"),
    "walk_in_place": ("steps in place", "marches in place", "walks on the spot"),
    "walk_forward": ("is walking",),
    "walk_backward": ("steps backward", "backs up", "is walking backward"),
    "run": ("is running",), "jog": ("is jogging",), "trot": ("is trotting",), "gallop": ("is galloping",),
    "strafe": ("sidesteps", "moves sideways"),
    "turn": ("turns back around", "turns to face the other way"),
    "jump": ("leaps", "jumps up"),
    "attack_strike": ("strikes down with a weapon", "brings a weapon down"),
    "attack_thrust": ("stabs forward with a weapon", "lunges with a weapon"),
    "punch": ("punches", "strikes with a fist"),
    "kick": ("kicks out", "lashes out with a kick"),
    "block": ("blocks an attack", "raises a guard"),
    "hit_react": ("flinches from a hit", "takes a hit"),
    "die": ("dies", "falls dead"),
    "fall": ("falls over", "topples over"),
    "get_up": ("stands back up", "rises from the ground"),
    "crouch": ("crouches down", "squats down"),
    "fly_flap": ("is flying",),
    "glide": ("soars", "glides on open wings"),
    "take_off": ("lifts off", "launches into the air"),
    "land": ("touches down", "comes in to land"),
    "dive": ("swoops down", "dives down"),
    "sit": ("sits", "takes a seat"),
    "lie": ("lies flat on the ground",),
    "wave": ("waves a hand", "waves hello"),
    "dance": ("is dancing",),
    "roar": ("bellows", "lets out a roar"),
    "sleep": ("is sleeping", "naps"),
    "swim": ("is swimming",), "crawl": ("is crawling",), "slither": ("is slithering",),
    "eat": ("is eating", "feeds"),
    "breathe_fire": ("spews fire", "breathes out flames"),
    "tail_swing": ("lashes its tail", "whips its tail"),
    "cast": ("casts magic", "conjures a spell"),
}


def verb_paraphrases(caption: str, family: str, action: str) -> list[str]:
    """Other wordings of a canonical caption: the action's own verb phrase swapped for each of ``VERB_PARAPHRASES``.
    None where the caption does not say the action's own verb: a family's ("drifts"), a persona's ("lumbers") or a
    clip's ("salutes")."""
    if action == "walk_in_place":
        main = "walks in place"
    else:
        act = ACTIONS.get(action)
        if act is None or (family, action) in FAMILY_VERBS:
            return []
        main = act.verb.partition(", ")[0]
    if f" {main}" not in caption:
        return []
    return [caption.replace(f" {main}", f" {alt}", 1) for alt in VERB_PARAPHRASES.get(action, ()) if alt != main]


def tier_of(family: str, action: str) -> str | None:
    act = ACTIONS.get(action)
    return act.tier.get(family) if act else None


def cells() -> list[tuple[str, str, str]]:
    """Every (family, action, tier) cell with a target."""
    return [(family, name, tier) for name, action in ACTIONS.items() for family, tier in action.tier.items()]
