"""Briefs for the D6 loop: what to make, from 8A's gap list, plus worked example programs per family.

A brief names a family, an action, a subject, a style, a speed and a duration; its text is what the
generator and the judge read. Briefs are seeded, so a run can be resumed and repeated.
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import asdict, dataclass

SUBJECTS = {
    "humanoid": ["a person", "a knight", "a soldier", "an old man", "a child", "a warrior", "a woman", "a robot"],
    "quadruped": ["a dog", "a fox", "a wolf", "a horse", "a cat", "a deer", "a bear", "a lion"],
    "bird": ["a crow", "an eagle", "a pigeon", "a parrot", "a hawk", "a chicken"],
    "dragon": ["a dragon", "a wyvern", "a young dragon"],
    "serpent": ["a snake", "a cobra", "a python", "a viper"],
    "arthropod": ["a spider", "a beetle", "a scorpion", "a crab", "an ant"],
}
STYLES = ["", "", "", "slowly", "quickly", "tiredly", "angrily", "cautiously", "proudly", "happily", "sneakily"]

# Styles (proposed by the builder after the owner's board of 5 December; the reviewer rules on STYLE_FIT and
# STYLE_LOOK). The owner turned down three "sneakily" strikes and an "angrily" trot, and the visual judge never
# checked a style. Now:
# - a brief only asks for a style that fits its kind of action (STYLE_FIT);
# - the generator gets concrete program cues for the style (STYLE_PROGRAM);
# - the visual judge picks the style blind from three looks of different kinds (STYLE_LOOK, style_choices), and a
#   miss rejects the clip like a wrong action.
STYLE_KIND = {"slowly": "slow", "tiredly": "slow", "cautiously": "slow", "sneakily": "slow",
              "quickly": "fast", "angrily": "fast", "proudly": "bright", "happily": "bright"}
STYLE_LOOK = {
    "slowly": "slow: long, unhurried timing",
    "tiredly": "tired: head and shoulders sagging, heavy, low, slow movements",
    "cautiously": "cautious: slow, small movements, body held back, head turning to look around",
    "sneakily": "sneaky: body crouched low, slow, careful movements",
    "quickly": "quick: short, fast timing",
    "angrily": "angry: sharp, fast, forceful movements, head pushed forward",
    "proudly": "proud: chest up, head high, upright, large movements",
    "happily": "happy: bouncy, light, lively movements",
}
STYLE_PROGRAM = {
    "slowly": "style 'slowly': stretch the timing (a long wind-up and recovery, or a speed from the slow end)",
    "tiredly": "style 'tiredly': spine and neck pitched forward-down 10-20 deg all through (a constant keys layer), "
               "arms hanging low, low steps or a weak follow-through, slow timing",
    "cautiously": "style 'cautiously': slow, small movements, spine pitched back about 5 deg, the head turning to look "
                  "around (a slow head or neck yaw noise layer, 15-25 deg)",
    "sneakily": "style 'sneakily': body low all through (root.height_h -0.05 to -0.12), slow, small, careful "
                "movements, head low",
    "quickly": "style 'quickly': compress the timing (a short wind-up and a fast action, or a speed from the fast end)",
    "angrily": "style 'angrily': a sharp, fast action phase (0.1-0.15 s), large amplitudes, neck pitched forward "
               "about 10 deg",
    "proudly": "style 'proudly': chest up and head high all through (spine and neck pitched back 5-10 deg), large, "
               "deliberate movements",
    "happily": "style 'happily': bouncy (root.bob_h 0.02-0.03, or a small root height sine), light, quick timing, "
               "head up",
}
STYLE_WORDS = list(STYLE_KIND)
TIMING_STYLES = {"slowly", "quickly"}
# Which styles a kind of action may ask for. A gait shows "angry" only as speed ("quickly" covers it); a strike
# cannot be sneaky or happy on a skeleton; a fall or a flight shows only its timing.
STYLE_FIT = {
    "gait": [s for s in STYLE_WORDS if s != "angrily"],
    "fast_gait": [s for s in STYLE_WORDS if s not in ("angrily", "sneakily")],
    "strike": [s for s in STYLE_WORDS if s not in ("sneakily", "happily")],
    "flight": ["slowly", "quickly", "tiredly"],
    "fall": ["slowly", "quickly"],
    "other": STYLE_WORDS,
}
NO_STYLE = "none of these, or I cannot tell"
ACTION_TEXT = {
    "walk": "walks forward", "run": "runs forward", "trot": "trots forward", "gallop": "gallops forward",
    "idle": "stands idle, breathing", "turn": "turns around on the spot", "jump": "jumps up and lands",
    "attack_strike": "swings a weapon down in a strike", "attack_thrust": "thrusts a weapon forward",
    "punch": "throws a punch", "kick": "kicks forward", "block": "raises an arm to block", "hit_react": "is hit and flinches",
    "die": "is hit, collapses and dies", "fall": "falls to the ground", "get_up": "gets up from the ground",
    "crouch": "crouches down", "sit": "sits down", "lie": "lies down", "bite": "lunges and bites",
    "roar": "rears its head and roars", "fly_flap": "flies, flapping its wings", "glide": "glides with wings spread",
    "take_off": "takes off into the air", "land": "lands from the air", "slither": "slithers forward",
    "strike": "coils and strikes", "scuttle": "scuttles forward", "tail_swing": "swings its tail", "wave": "waves",
    "peck": "pecks at the ground", "sniff": "sniffs the ground", "rear_up": "rears up on its hind legs",
    "shoot_bow": "draws a bow, aims and shoots",
}
# Weapon actions get a grip (owner's board, 5 December: every strike was one-handed). One-handed keeps the plain
# phrase; two-handed says so in the text, so the caption names what the motion shows.
WEAPON_ACTIONS = {"attack_strike", "attack_thrust"}
TWO_HANDED_TEXT = {"attack_strike": "swings a two-handed weapon down in a strike",
                   "attack_thrust": "thrusts a two-handed weapon forward"}
GRIP = {"one": "one-handed: the weapon in hand_r leads; the left arm guards or counterbalances",
        "two": "two-handed: both hands together on the weapon all through (start and end in guard_2h; poses "
               "wind_up_overhead_2h, strike_down_2h, thrust_2h; or targets on hand_l and hand_r at the same point)"}
IN_PLACE = {"idle", "turn", "attack_strike", "attack_thrust", "punch", "kick", "block", "hit_react", "bite", "roar",
            "crouch", "sit", "wave", "peck", "sniff", "rear_up", "strike", "tail_swing", "fly_flap", "glide", "shoot_bow"}
LOOPING = {"walk", "run", "trot", "gallop", "idle", "fly_flap", "glide", "slither", "scuttle"}
PILOT_CELLS = [("quadruped", "trot"), ("humanoid", "attack_strike")]

# The visual judge picks what it sees from the brief's action and three others (11A, forced choice): a judge that
# reads the brief tends to agree with it. Distractors are actions this family can do that a contact sheet can tell
# apart from the brief's action, so never two from one confusable group.
FAMILY_ACTIONS = {
    "humanoid": ["walk", "run", "idle", "jump", "attack_strike", "punch", "kick", "wave", "crouch", "sit", "die", "turn",
                 "shoot_bow"],
    "quadruped": ["walk", "trot", "gallop", "idle", "bite", "sit", "lie", "jump", "rear_up", "sniff", "die"],
    "bird": ["walk", "fly_flap", "glide", "peck", "take_off", "idle"],
    "dragon": ["walk", "fly_flap", "roar", "bite", "idle", "tail_swing", "lie"],
    "serpent": ["slither", "strike", "idle", "turn"],
    "arthropod": ["scuttle", "rear_up", "idle", "turn", "die"],
}
CONFUSABLE = [{"walk", "run", "trot", "gallop", "scuttle", "slither"},
              {"attack_strike", "attack_thrust", "punch", "block", "shoot_bow"},
              {"fall", "die", "hit_react", "lie"}, {"sit", "crouch", "lie"}, {"fly_flap", "glide", "take_off", "land"},
              {"strike", "bite"}, {"rear_up", "roar"}, {"sniff", "peck"}]
NONE_OF_THESE = "none of these, or I cannot tell"


@dataclass(frozen=True)
class Brief:
    id: str
    family: str
    action: str
    text: str
    rig_seed: int
    duration_s: float
    loop: bool
    in_place: bool
    subject: str = ""                  # shapes the rig (rigs.SUBJECT_BODY, HUMAN_BODY): a fox is not built like a bear
    variation: tuple[str, ...] = ()    # concrete choices the generator must follow, so clips differ
    style: str = ""                    # the style word in the text, checked blind by the visual judge
    grip: str = ""                     # "one" or "two" for weapon actions

    def as_dict(self) -> dict:
        return asdict(self)


# Variation (pilot, 5 December: accepted clips sat at the duplicate limit, the strikes shared one core). Each brief
# draws one option per knob; the options name program fields, so the generator can follow them. Speeds are body
# sizes per second; a style word ("slowly", "quickly") picks from the matching end of the range.
GAIT_SPEED = {"walk": (0.5, 1.1), "run": (1.8, 3.2), "trot": (1.0, 2.6), "gallop": (2.6, 5.0), "slither": (0.3, 0.9),
              "scuttle": (0.6, 1.6), "fly_flap": (1.5, 4.0)}
GAIT_CYCLE = {"walk": (0.8, 1.4), "run": (0.5, 0.8), "trot": (0.35, 0.7), "gallop": (0.3, 0.55), "slither": (0.8, 1.6),
              "scuttle": (0.3, 0.6), "fly_flap": (0.25, 0.6)}
HEAD = ["head held high (neck pitched up 10-20 deg with a keys layer)", "head level with the back",
        "head held low (neck pitched down 10-20 deg with a keys layer)", "head bobbing with each step (a small neck pitch sine)"]
TAIL = ["tail swaying side to side (physics.secondary on tail_*)", "tail held up (tail pitched up 15-30 deg)",
        "tail low and still", "tail swishing slowly (a slow tail yaw sine)"]
STEPS = ["low, gliding steps (gait.lift_h about 0.03)", "normal steps", "high steps (gait.lift_h about 0.10)"]
STRIKE = {
    "wind-up": ["a quick wind-up (about 0.2 s)", "a medium wind-up (about 0.35 s)", "a long, slow wind-up (about 0.6 s)"],
    "feet": ["feet planted", "one short step in (root.path line at a slow speed: at most 0.4 h of travel in all)"],
    "body": ["lean into the strike (spine pitch forward 8-15 deg at the hit)", "stay upright",
             "twist the chest toward the strike (spine yaw 10-20 deg)"],
    "end": ["return to guard", "settle into neutral", "hold the final pose for about 0.3 s, then recover"],
}
GENERIC = {"tempo": ["brisk", "measured", "slow and deliberate"],
           "size": ["small, contained movements", "natural movements", "large, expressive movements"]}
STRIKE_ACTIONS = {"attack_strike", "attack_thrust", "punch", "kick", "bite", "strike", "tail_swing", "claw", "peck"}
ARCHERY = {
    "draw": ["a quick draw (about 0.4 s, pose bow_draw)", "a slow, full draw (about 0.8 s, pose bow_draw)"],
    "aim": ["hold the aim about 0.3 s", "hold the aim about 0.8 s, very still"],
    "target": ["aim level", "aim up at a high target (spine and both arms pitched back 10-20 deg with a keys layer)",
               "aim down at a low target (spine pitched forward 10-15 deg with a keys layer)"],
    "after": ["release (pose bow_release), then lower the bow to neutral",
              "release (pose bow_release), hold the follow-through about 0.4 s, then lower the bow"],
}
GAIT_KINDS = {"walk", "trot", "scuttle", "slither", "crawl"}
FAST_GAITS = {"run", "gallop"}
FLIGHT_KINDS = {"fly_flap", "glide", "take_off", "land"}
FALL_KINDS = {"die", "fall", "hit_react"}


def style_kind(action: str) -> str:
    """The STYLE_FIT row an action uses."""
    if action in GAIT_KINDS:
        return "gait"
    if action in FAST_GAITS:
        return "fast_gait"
    if action in STRIKE_ACTIONS or action == "shoot_bow":
        return "strike"
    if action in FLIGHT_KINDS:
        return "flight"
    if action in FALL_KINDS:
        return "fall"
    return "other"


def styles_for(action: str) -> list[str]:
    return STYLE_FIT[style_kind(action)]


def variation(family: str, action: str, style: str, rng: random.Random, *, grip: str = "") -> tuple[str, ...]:
    """One seeded choice per knob for this brief, as lines for the generator; then the grip and the style cues."""
    lines: list[str] = []
    if action in GAIT_SPEED:
        low, high = GAIT_SPEED[action]
        third = (high - low) / 3
        if style == "slowly":
            high = low + third
        elif style == "quickly":
            low = high - third
        lines.append(f"root speed about {rng.uniform(low, high):.1f} h/s")
        lines.append(f"gait.cycle_s about {rng.uniform(*GAIT_CYCLE[action]):.2f}")
        if family in ("humanoid", "quadruped", "bird", "dragon", "arthropod"):
            lines.append(rng.choice(STEPS))
        if family in ("quadruped", "dragon", "bird"):
            lines.append(rng.choice(HEAD))
        if family in ("quadruped", "dragon"):
            lines.append(rng.choice(TAIL))
    elif action in STRIKE_ACTIONS:
        lines += [rng.choice(options) for options in STRIKE.values()]
        if family in ("quadruped", "dragon"):
            lines.append(rng.choice(TAIL))
    elif action == "shoot_bow":
        lines += [rng.choice(options) for options in ARCHERY.values()]
    else:
        lines += [rng.choice(options) for options in GENERIC.values()]
    if grip:
        lines.append(GRIP[grip])
    if style:
        lines.append(STYLE_PROGRAM[style])
    return tuple(lines)


def make_brief(family: str, action: str, seed: int, *, styles: bool = True) -> Brief:
    """One seeded brief. ``styles=False`` (the loop's ``--no-styles``, 11A item 10 ruling 4) drops the style word,
    its cue and its judge question, and keeps the brief's id, subject, rig seed and every other draw."""
    rng = random.Random(f"{family}:{action}:{seed}")
    subject = rng.choice(SUBJECTS[family])
    style = rng.choice(STYLES)
    duration = round(rng.uniform(1.5, 3.0) if action not in ("die", "get_up", "take_off", "land") else rng.uniform(2.0, 3.5), 1)
    digest = hashlib.sha1(f"{family}|{action}|{seed}".encode()).hexdigest()[:10]
    rig_seed = rng.randrange(10_000)
    # Everything below draws after the rig seed, or from its own seeded stream, so a brief whose style fits keeps
    # the id, text and rig seed it had in earlier runs. A style that does not fit the action is redrawn from the
    # fitting ones; a weapon action draws its grip.
    if style and style not in styles_for(action):
        style = random.Random(f"{family}:{action}:{seed}:style").choice(styles_for(action))
    if not styles:
        style = ""
    grip = random.Random(f"{family}:{action}:{seed}:grip").choice(["one", "two"]) if action in WEAPON_ACTIONS else ""
    phrase = TWO_HANDED_TEXT[action] if grip == "two" else ACTION_TEXT.get(action, action.replace("_", " "))
    text = f"{subject} {phrase}" + (f", {style}" if style else "")
    return Brief(id=f"{family}-{action}-{digest}", family=family, action=action, text=text, rig_seed=rig_seed,
                 duration_s=duration, loop=action in LOOPING, in_place=action in IN_PLACE, subject=subject,
                 variation=variation(family, action, style, rng, grip=grip), style=style, grip=grip)


def sample_briefs(cells: list[tuple[str, str]], per_cell: int, *, seed: int = 1729, styles: bool = True) -> list[Brief]:
    return [make_brief(family, action, seed * 100_000 + n, styles=styles) for family, action in cells for n in range(per_cell)]


def _confusable(a: str, b: str) -> bool:
    return a == b or any(a in group and b in group for group in CONFUSABLE)


def choices(brief: Brief, salt: str = "") -> tuple[list[str], str]:
    """Options for the visual judge (lettered A, B, ...) and the letter of the brief's action.

    The brief's own option is its action phrase without the style, like the distractors, so the wording does not
    give it away; the last option is always "none of these"."""
    rng = random.Random(f"{brief.id}:{salt}")
    subject = next((s for s in SUBJECTS.get(brief.family, []) if brief.text.startswith(s + " ")), None)
    truth = f"{subject} {ACTION_TEXT[brief.action]}" if subject and brief.action in ACTION_TEXT else brief.text
    subject = subject or "it"
    pool = [a for a in FAMILY_ACTIONS.get(brief.family, []) if not _confusable(a, brief.action)]
    picked: list[str] = []
    for action in rng.sample(pool, len(pool)):
        if len(picked) == 3:
            break
        if not any(_confusable(action, other) for other in picked):
            picked.append(action)
    options = [truth] + [f"{subject} {ACTION_TEXT[a]}" for a in picked]
    rng.shuffle(options)
    options.append(NONE_OF_THESE)
    return options, "ABCDEFG"[options.index(truth)]


def style_choices(brief: Brief, salt: str = "") -> tuple[list[str], str | None]:
    """The blind style question: the brief's style look and two of other kinds, then "none of these".

    Distractors come from the other two kinds (slow, fast, bright), so the three looks differ on a contact sheet:
    "tired" is never set against "slow". Returns ``([], None)`` for a brief without a style, and for the timing
    styles (slowly, quickly), which a contact sheet cannot show: the code judge checks a gait's speed instead
    (reviewer, 11A item 10). They stay among the distractors."""
    if not brief.style or brief.style not in STYLE_LOOK or brief.style in TIMING_STYLES:
        return [], None
    rng = random.Random(f"{brief.id}:style:{salt}")
    kinds = sorted({k for k in STYLE_KIND.values() if k != STYLE_KIND[brief.style]})
    picked = [rng.choice(sorted(s for s, k in STYLE_KIND.items() if k == kind)) for kind in kinds]
    options = [STYLE_LOOK[brief.style]] + [STYLE_LOOK[s] for s in picked]
    rng.shuffle(options)
    options.append(NO_STYLE)
    return options, "ABCDEFG"[options.index(STYLE_LOOK[brief.style])]


_STOP = {"a", "an", "the", "and", "in", "on", "its", "it", "forward", "down", "up"}


def examples_for(brief: Brief, limit: int = 3) -> list[dict]:
    """The family's worked examples, the ones sharing most words with the brief first (an archery brief sees the
    archery example; a two-handed strike the two-handed one)."""
    words = set(re.findall(r"[a-z]+", brief.text.lower())) - _STOP
    ranked = sorted(EXAMPLES.get(brief.family, []),
                    key=lambda example: -len(words & set(re.findall(r"[a-z]+", example["brief"].lower()))))
    return ranked[:limit]


EXAMPLES: dict[str, list[dict]] = {
    "humanoid": [
        {"brief": "a person walks forward", "rig": "template:humanoid", "duration_s": 2.0, "loop": True,
         "root": {"path": "line", "speed_h_s": 0.75, "bob_h": 0.01},
         "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.06},
         "layers": [{"joints": "upper_arm_?", "curve": "sine", "axis": "pitch", "amp_deg": 18, "period_s": 1.0, "lag_per_joint": 0.5},
                    {"joints": "spine_02", "curve": "sine", "axis": "yaw", "amp_deg": 4, "period_s": 1.0}]},
        {"brief": "a knight swings a sword down", "rig": "template:humanoid", "duration_s": 1.6,
         "poses": [{"t": 0.0, "pose": "guard"}, {"t": 0.45, "pose": "wind_up_overhead"}, {"t": 0.62, "pose": "strike_down"},
                   {"t": 1.6, "pose": "guard"}],
         "layers": [{"joints": "head", "curve": "keys", "axis": "pitch", "keys": [[0.0, 0], [0.62, 12], [1.6, 0]]}]},
        {"brief": "a person is hit and collapses", "rig": "template:humanoid", "duration_s": 2.4,
         "poses": [{"t": 0.0, "pose": "neutral"}, {"t": 0.2, "pose": "hit_back"}, {"t": 0.9, "pose": "fall_back"},
                   {"t": 1.5, "pose": "lie_back"}, {"t": 2.4, "pose": "lie_back"}]},
        # Appended (5 December), so calibrate's examples by index are unchanged; examples_for puts them first
        # for the briefs they match.
        {"brief": "a warrior swings a two-handed axe down", "rig": "template:humanoid", "duration_s": 1.8,
         "poses": [{"t": 0.0, "pose": "guard_2h"}, {"t": 0.55, "pose": "wind_up_overhead_2h"},
                   {"t": 0.75, "pose": "strike_down_2h"}, {"t": 1.8, "pose": "guard_2h"}]},
        {"brief": "an archer draws a bow, aims and shoots", "rig": "template:humanoid", "duration_s": 2.6,
         "poses": [{"t": 0.0, "pose": "neutral"}, {"t": 0.8, "pose": "bow_draw"}, {"t": 1.5, "pose": "bow_draw"},
                   {"t": 1.6, "pose": "bow_release"}, {"t": 2.0, "pose": "bow_release"}, {"t": 2.6, "pose": "neutral"}],
         "layers": [{"joints": "head", "curve": "keys", "axis": "pitch", "keys": [[0.0, 0], [0.8, -3], [1.6, -3], [2.6, 0]]}]},
    ],
    "quadruped": [
        {"brief": "a fox trots forward, tail swaying", "rig": "template:quadruped", "duration_s": 2.0, "loop": True,
         "root": {"path": "line", "speed_h_s": 1.3, "bob_h": 0.01},
         "gait": {"pattern": "trot", "cycle_s": 0.5, "duty": 0.45, "lift_h": 0.07},
         "layers": [{"joints": "tail_*", "curve": "sine", "axis": "yaw", "amp_deg": 12, "period_s": 0.5, "lag_per_joint": 0.08},
                    {"joints": "neck_*", "curve": "sine", "axis": "pitch", "amp_deg": 3, "period_s": 0.25}],
         "physics": {"secondary": ["ear_?"]}},
        {"brief": "a wolf crouches, then lunges and bites", "rig": "template:quadruped", "duration_s": 1.8,
         "poses": [{"t": 0.0, "pose": "neutral"}, {"t": 0.6, "pose": "pounce_ready"}, {"t": 0.8, "pose": "bite"},
                   {"t": 1.1, "pose": "bite"}, {"t": 1.8, "pose": "neutral"}],
         "layers": [{"joints": "tail_*", "curve": "keys", "axis": "pitch", "keys": [[0.0, 0], [0.6, -15], [1.1, 5], [1.8, 0]]}]},
        {"brief": "a dog stands idle, breathing", "rig": "template:quadruped", "duration_s": 3.0, "loop": True,
         "layers": [{"joints": "spine_0?", "curve": "sine", "axis": "pitch", "amp_deg": 2, "period_s": 1.5},
                    {"joints": "tail_*", "curve": "noise", "axis": "yaw", "amp_deg": 8, "period_s": 1.5, "seed": 3},
                    {"joints": "head", "curve": "noise", "axis": "yaw", "amp_deg": 10, "period_s": 3.0, "seed": 4}]},
    ],
    "bird": [
        {"brief": "a crow flies, flapping its wings", "rig": "template:bird", "duration_s": 1.6, "loop": True,
         "root": {"height_h": 1.5, "bob_h": 0.0}, "poses": [{"t": 0, "pose": "wings_spread"}],
         "gait": {"pattern": "flap", "cycle_s": 0.4, "amplitude_deg": 45},
         "layers": [{"joints": "tail_*", "curve": "sine", "axis": "pitch", "amp_deg": 6, "period_s": 0.4}]},
        {"brief": "a pigeon walks forward, head bobbing", "rig": "template:bird", "duration_s": 2.0, "loop": True,
         "root": {"path": "line", "speed_h_s": 0.8}, "gait": {"pattern": "walk", "cycle_s": 0.5, "duty": 0.6, "lift_h": 0.08},
         "layers": [{"joints": "neck_*", "curve": "sine", "axis": "pitch", "amp_deg": 10, "period_s": 0.5}]},
    ],
    "dragon": [
        {"brief": "a dragon rears up and roars", "rig": "template:dragon", "duration_s": 2.6,
         "poses": [{"t": 0, "pose": "neutral"}, {"t": 0.8, "pose": "rear_up"}, {"t": 1.3, "pose": "roar"},
                   {"t": 2.0, "pose": "roar"}, {"t": 2.6, "pose": "neutral"}],
         "layers": [{"joints": "tail_*", "curve": "sine", "axis": "yaw", "amp_deg": 6, "period_s": 1.3, "lag_per_joint": 0.05}]},
        {"brief": "a dragon walks forward", "rig": "template:dragon", "duration_s": 2.4, "loop": True,
         "root": {"path": "line", "speed_h_s": 0.5, "bob_h": 0.01},
         "gait": {"pattern": "walk", "cycle_s": 1.2, "duty": 0.7, "lift_h": 0.05},
         "layers": [{"joints": "tail_*", "curve": "sine", "axis": "yaw", "amp_deg": 8, "period_s": 1.2, "lag_per_joint": 0.06}]},
    ],
    "serpent": [
        {"brief": "a snake slithers forward", "rig": "template:serpent", "duration_s": 2.0, "loop": True,
         "root": {"path": "line", "speed_h_s": 0.3}, "gait": {"pattern": "slither", "cycle_s": 1.0, "amplitude_deg": 40}},
        {"brief": "a cobra raises its head and strikes", "rig": "template:serpent", "duration_s": 1.5,
         "poses": [{"t": 0, "pose": "coiled"}, {"t": 0.6, "pose": "strike_ready"}, {"t": 0.8, "pose": "strike"},
                   {"t": 1.5, "pose": "raised"}]},
    ],
    "arthropod": [
        {"brief": "a spider scuttles forward", "rig": "template:arthropod", "duration_s": 1.5, "loop": True,
         "root": {"path": "line", "speed_h_s": 1.2}, "gait": {"pattern": "tripod", "cycle_s": 0.4, "duty": 0.5, "lift_h": 0.08}},
        {"brief": "a beetle rears up in threat", "rig": "template:arthropod", "duration_s": 1.5,
         "poses": [{"t": 0, "pose": "neutral"}, {"t": 0.6, "pose": "rear_up"}, {"t": 1.5, "pose": "rear_up"}]},
    ],
}
