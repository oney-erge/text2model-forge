"""D6 v3: synthetic motion from reference animation, accepted by measurement (``data-curation-plan.md`` 11A item 13).

    python -m text2model_forge.learn.synth.v3 --out RUN --family dragon [--rigs 30] [--per-rig 2] [--seed 7]

For each action of the family, a ``Recipe`` names its reference clip and how it may vary. Each variant:

1. moves the reference clip onto a rig of the family (``synth.reference.to_rig``: roles, grounding, planted feet);
2. varies it in code: retime, mirror, tail sway, travel speed (walks: from the stance feet; flight: sampled),
   altitude for flight, and an idle lead-in or lead-out so every clip is one 4 s window (120 frames at 30 fps);
3. is measured: the D6 code judge's physics checks, the exam's action rule where one exists
   (``forge_motion.exam_rules`` is not imported here; ``profile_d21.rule_passes`` and ``creature_numbers`` are the
   same rules), and the reference envelope (its body motion stays within 0.6-1.7x the unvaried clip's);
4. gets its caption from its own parameters (``taxonomy.caption``), so the text matches the motion by construction.

No vision model decides anything. The reviewer looks at rendered samples per recipe (``review/``) and the owner at
the board. Output: ``accepted/<family>/<action>/<id>.npz`` (+ ``.json``), ``manifest.jsonl`` and ``splits.json`` in
the D2.1 row format (training reads them through ``forge_motion.manifest``), ``rejected.jsonl``, ``summary.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.ik import detect_contacts, plant_contacts
from ...articulation.motion import MotionClip, clip_world, joint_positions
from ..curation import profile_d21 as P
from ..curation import taxonomy as T
from . import creature_edits as E
from . import reference as R
from .engine import Builder, apply_layer, clamp_limits, mirror, resample
from .judge import judge
from .program import Layer
from .rigs import body_scale, make_rig

WINDOW = 120
FPS = 30.0
BLEND_DEG_S = 300.0                               # fastest mean joint turn a blend between two clips may ask for


@dataclass(frozen=True)
class Recipe:
    action: str
    source: str | tuple[str, ...]                # reference clip(s): "Clip" (the family's first rig) or "rig:Clip"
    airborne: bool = False                       # flies the whole clip: no ground, altitude added
    loop: bool = False                           # tile to the window
    walk: bool = False                           # travel from the stance feet, then plant
    travel: tuple[float, float] | None = None    # forward speed range, body heights a second
    ramp: str = ""                               # "up": travel grows with the lift (take-off); "down": shrinks (landing)
    altitude: tuple[float, float] | None = None  # lowest foot this many body heights above the ground (flight)
    retime: tuple[float, float] = (0.85, 1.2)    # >1 slower
    lead: str = "both"                           # idle lead-in/out to fill the window: both, in, out, none
    then: str = ""                               # a clip chained after the action (take-off -> flap)
    checks: tuple[str, ...] = ("no_glitch", "smooth")
    speed_words: bool = False                    # caption says slowly / quickly by tercile of the sampled travel
    anchor: str = "middle"                       # what a 4 s cut keeps: "start" (take-off), "end" (landing), "middle"
    style: str = "neutral"                       # a taxonomy style the reference itself shows (a fox's sneak)
    fade_s: float = 0.3                          # blend into and out of the action (longer into a held pose: sit)
    envelope: bool = True                        # compare with the reference's motion (not for a blend we build: sit)
    name: str = ""                               # recipe id when one action has several recipes
    # Characters (D7, 7 December; data plan 11B):
    idle: str = ""                               # the lead-in and lead-out idle ("human:Idle_Sword" before a sword attack)
    props: tuple[tuple[str, str, str], ...] = ()  # held items: (category, hand "l" | "r" | "both", grip)
    verb: str = ""                               # replaces the action's verb ("cheers", "salutes")
    subject: str = ""                            # replaces the family's subject ("A woman" for walk-female)
    personas: tuple[str, ...] = ()               # archetypes whose bodies may say who moves so ("An ogre lumbers ...")
    bodies: tuple[str, ...] = ()                 # body-bank bodies this recipe may go on; empty: any
    source_style: str = "keyframed"              # mocap or keyframed, as the reference clip was made
    hold: str = ""                               # D7.5: arms from this idle ("human:Idle_Sword"), legs and body from the source
    hold_arms: str = "r"                         # which arms the hold gives: "l", "r" or "both"
    edit: str = ""                               # a procedural edit (creature_edits): turn, flinch, belly_up, fade
    curve_speed: tuple[float, float] | None = None  # body lengths a second travelled along a turning path (snake, fish)
    turn_walks: bool = False                     # a legged turn walks a tight arc at the walk's own speed (reviewer, 8 Dec)
    source_turn: tuple[tuple[str, float], ...] = ()  # the yaw a source's footwork is made for: (("Turn_Left", 90.0), ...)
    short_clip: bool = False                     # under 0.5 s of action: judged by its action rule, not the envelope (11D)
    damp: float = 1.0                            # the pelvis's rotation, scaled toward rest (a legless body's tail hangs from it)
    levels: tuple[str, ...] = ()                 # rig detail levels this recipe may go on ("L2", "L3"); empty: any
    # Persona style (10 December): the persona is the motion's, said on any body it goes on ("An ogre walks forward." on
    # the base body, as the archetype exam asks), once with the archetype's verb and once with the plain verb.
    persona_any_body: bool = False
    # An in-place cycle drawn cleanly needs no foot planting once its travel matches its stance (packs.py, 15 December: on
    # Quaternius's walks the contact test read 75-100% stance, and planting pinned each foot across several steps).
    plant: bool = True

    @property
    def key(self) -> str:
        return self.name or self.action

    def sources(self) -> tuple[str, ...]:
        return (self.source,) if isinstance(self.source, str) else tuple(self.source)


GROUND = ("no_glitch", "smooth", "no_penetration")
STANDING = GROUND + ("feet_planted",)
FALLING = ("no_glitch", "smooth")

# D7.1 (7 December): Mesh2Motion's human library (CC0; 87 clips by Quaternius), with what each clip holds and who
# moves so. Hands were read from the clips themselves: the forward or raised hand holds the shield, torch, bow and
# spell; the sword, dagger, lantern, phone and thrown things are right-handed. Activities with no taxonomy action
# (farming, fishing, golf, music) and ones needing scenery (ladders, ledges, ropes, chairs) are left out for now.
SWORD, SHIELD, DAGGER = ("sword", "r", "one_hand"), ("shield", "l", "strap"), ("dagger", "r", "one_hand")
GREATAXE, SPEAR, STAFF = ("greataxe", "both", "two_hands"), ("spear", "both", "two_hands"), ("staff", "both", "two_hands")
BOW, PISTOL, RIFLE = ("bow", "l", "one_hand"), ("pistol", "both", "two_hands"), ("rifle", "both", "two_hands")
FIGHTERS = ("warrior", "knight", "orc", "dwarf")
H = "human:"


def _h(*clips: str) -> tuple[str, ...]:
    return tuple(H + c for c in clips)


# Rule 1.3 (reviewer, 8 December): the 42 clips Mesh2Motion shares with benchmark rig 2 (Quaternius's Universal
# Animation Library, volume 1) are evaluation-only and appear in no recipe, lead-in or hold (curation.benchmarks).
HUMAN_RECIPES = (
    # Walking and running (in-place loops; travel from the stance feet, as every family's walk).
    Recipe("walk_forward", _h("Walk_Relaxed"), loop=True, walk=True, lead="none", checks=STANDING, speed_words=True),
    Recipe("walk_forward", _h("Walk_Happy"), loop=True, walk=True, lead="none", checks=STANDING, style="happy", name="walk_happy"),
    Recipe("walk_forward", _h("Walk_Cautious"), loop=True, walk=True, lead="none", checks=STANDING, style="careful",
           name="walk_cautious"),
    Recipe("walk_forward", _h("Walk Injured"), loop=True, walk=True, lead="none", checks=GROUND, style="injured",
           name="walk_injured"),
    Recipe("walk_forward", _h("Drunk Walk"), loop=True, walk=True, lead="none", checks=GROUND, style="drunk", name="walk_drunk"),
    Recipe("walk_forward", _h("Walk_Stealth"), loop=True, walk=True, lead="none", checks=GROUND,
           style="sneaky", personas=("rogue",), name="walk_stealth"),
    Recipe("walk_forward", _h("Walk_Large"), loop=True, walk=True, lead="none", checks=STANDING,
           personas=("ogre", "orc"), bodies=("ogre", "troll", "orc", "warrior"), name="walk_large"),
    Recipe("walk_forward", _h("Walk_Female"), loop=True, walk=True, lead="none", checks=STANDING, subject="A woman",
           bodies=("woman",), name="walk_female"),
    Recipe("walk_forward", _h("Walk_Carry"), loop=True, walk=True, lead="none", checks=STANDING,
           props=(("box", "both", "two_hands"),), name="walk_carry"),
    Recipe("walk_forward", _h("Walk_Texting"), loop=True, walk=True, lead="none", checks=STANDING,
           props=(("phone", "r", "one_hand"),), name="walk_texting"),
    Recipe("walk_forward", _h("Zombie_Walk", "Zombie_Walk_2", "Zombie_Walk_3"), loop=True, walk=True, lead="none",
           checks=GROUND, style="zombie", personas=("zombie",), name="walk_zombie"),
    Recipe("walk_forward", _h("Pistol Walk"), loop=True, walk=True, lead="none", checks=STANDING,
           props=(("pistol", "r", "one_hand"),), name="walk_pistol"),         # held low in one hand, unlike the aim idles
    Recipe("walk_forward", _h("Rifle_Walk"), loop=True, walk=True, lead="none", checks=STANDING, props=(RIFLE,),
           name="walk_rifle"),
    # D7.5: held-item locomotion by layering (arms from the item's idle, the rest from the walk or run, the torso
    # steadied). Validated against native clips (d7-characters/layering/validation.json): a two-handed grip's spacing
    # varies by 0.01 h at most, and on a polearm run the hands' spacing is 0.598 h against the native 0.583 h.
    Recipe("walk_forward", _h("Walk_Relaxed"), loop=True, walk=True, lead="none", checks=STANDING,
           hold=H + "One Hand Weapon Idle", hold_arms="r", props=(SWORD,), personas=FIGHTERS, name="walk_sword"),
    Recipe("walk_forward", _h("Walk_Relaxed"), loop=True, walk=True, lead="none", checks=STANDING,
           hold=H + "Idle_Shield", hold_arms="both", props=(SWORD, SHIELD), personas=("knight", "warrior"),
           name="walk_sword_shield"),
    Recipe("walk_forward", _h("Walk_Relaxed"), loop=True, walk=True, lead="none", checks=STANDING,
           hold=H + "Idle_Lantern", hold_arms="r", props=(("lantern", "r", "one_hand"),), name="walk_lantern"),
    Recipe("walk_forward", _h("Walk_Relaxed"), loop=True, walk=True, lead="none", checks=STANDING,
           hold=H + "Polearm Idle", hold_arms="both", props=(SPEAR,), personas=("knight", "warrior"), name="walk_spear"),
    Recipe("walk_forward", _h("Walk_Large"), loop=True, walk=True, lead="none", checks=STANDING,
           hold=H + "One Hand Weapon Idle", hold_arms="r", props=(("club", "r", "one_hand"),), personas=("ogre", "orc"),
           bodies=("ogre", "troll", "orc", "warrior"), name="walk_large_club"),
    Recipe("run", _h("Run_Anime"), loop=True, walk=True, lead="none", checks=FALLING, personas=("rogue",), name="run_ninja"),
    Recipe("run", _h("Run_Female"), loop=True, walk=True, lead="none", checks=FALLING, subject="A woman", bodies=("woman",),
           name="run_female"),
    Recipe("run", _h("Run_Stealth"), loop=True, walk=True, lead="none", checks=FALLING, style="sneaky", personas=("rogue",),
           name="run_stealth"),
    Recipe("run", _h("Zombie Run"), loop=True, walk=True, lead="none", checks=FALLING, style="zombie", personas=("zombie",),
           name="run_zombie"),
    Recipe("run", _h("Rifle_Run"), loop=True, walk=True, lead="none", checks=FALLING, props=(RIFLE,), name="run_rifle"),
    Recipe("run", _h("Polearm_Run"), loop=True, walk=True, lead="none", checks=FALLING, props=(SPEAR,),
           personas=("knight", "warrior"), name="run_spear"),
    Recipe("jump", _h("Jump_2"), checks=FALLING),
    Recipe("dodge", _h("Dodge_back", "Dodge_left", "Dodge_right"), checks=FALLING, personas=("rogue",)),
    Recipe("turn", _h("Turn_Left_90", "Turn_Left_180", "Turn_Right_90", "Turn_Right_180"), lead="none", checks=GROUND,
           source_style="mocap"),
    # Standing, with what is held.
    Recipe("idle", _h("Idle_Subtle", "Idle Listening"), loop=True, lead="none", checks=STANDING),
    Recipe("idle", _h("Idle_FoldArms"), loop=True, lead="none", checks=STANDING, verb="stands with arms folded",
           name="idle_folded"),
    Recipe("idle", _h("Idle Hurt"), lead="none", checks=STANDING, style="injured", name="idle_hurt"),
    Recipe("idle", _h("Tired Hunched"), loop=True, lead="none", checks=STANDING, style="tired", name="idle_tired"),
    Recipe("idle", _h("One Hand Weapon Idle"), loop=True, lead="none", checks=STANDING, props=(SWORD,), personas=FIGHTERS,
           name="idle_sword"),
    Recipe("idle", _h("Idle_Shield"), loop=True, lead="none", checks=STANDING, props=(SWORD, SHIELD),
           personas=("knight", "warrior"), name="idle_shield"),
    Recipe("idle", _h("Polearm Idle"), loop=True, lead="none", checks=STANDING, props=(SPEAR,), personas=("knight", "warrior"),
           name="idle_spear"),
    Recipe("idle", _h("Idle_Lantern"), loop=True, lead="none", checks=STANDING, props=(("lantern", "r", "one_hand"),),
           name="idle_lantern"),
    Recipe("idle", _h("Pistol_Idle_Aim"), loop=True, lead="none", checks=STANDING, props=(PISTOL,),
           name="idle_pistol"),
    Recipe("idle", _h("Rifle_Idle"), loop=True, lead="none", checks=STANDING, props=(RIFLE,), name="idle_rifle"),
    Recipe("idle", _h("Fighting Idle"), lead="none", checks=STANDING, verb="stands with fists raised", personas=("brawler",),
           name="idle_fists"),
    Recipe("idle", _h("Zombie_Idle"), loop=True, lead="none", checks=STANDING, style="zombie", personas=("zombie",),
           name="idle_zombie"),
    Recipe("sit", _h("Sit_Ground_Idle"), loop=True, lead="none", checks=GROUND, verb="sits on the ground"),
    Recipe("lie", _h("Sleeping"), loop=True, lead="none", checks=GROUND, verb="lies asleep"),
    # Fighting: a weapon's attack starts from and returns to that weapon's idle.
    Recipe("attack_strike", _h("Sword_Regular_A", "Sword_Regular_B", "Sword_Regular_C", "Sword_Regular_Combo",
                               "One_Hand_Slash_Combo"), idle=H + "One Hand Weapon Idle", checks=GROUND, props=(SWORD,), personas=FIGHTERS,
           verb="swings a sword", name="strike_sword"),
    Recipe("attack_strike", _h("Dual_Wield_Combo", "Dual_Wield_Cross_Slash"), checks=GROUND,
           props=(("sword", "r", "one_hand"), ("sword", "l", "one_hand")), personas=("warrior", "rogue"),
           verb="slashes with two swords", name="strike_dual"),
    Recipe("attack_strike", _h("Two_Handed_Horizontal_Swing", "Two_Handed_Overhead_Slam"), checks=GROUND, props=(GREATAXE,),
           personas=("orc", "ogre", "dwarf", "warrior"), verb="swings a heavy axe", name="strike_greataxe"),
    Recipe("attack_strike", _h("Staff_Combo"), checks=GROUND, props=(STAFF,), personas=("wizard", "brawler"),
           verb="strikes with a staff", name="strike_staff"),
    Recipe("attack_thrust", _h("Dagger Stab"), checks=GROUND, props=(DAGGER,), personas=("rogue",), verb="stabs with a dagger",
           name="thrust_dagger"),
    Recipe("attack_thrust", _h("Spear_Thrust"), idle=H + "Polearm Idle", checks=GROUND, props=(SPEAR,),
           personas=("knight", "warrior"), verb="thrusts a spear forward", name="thrust_spear"),
    Recipe("block", _h("Sword_Block"), idle=H + "One Hand Weapon Idle", checks=GROUND, props=(SWORD,), personas=FIGHTERS,
           verb="blocks with a sword", name="block_sword"),
    Recipe("block", _h("Defend", "Shield_OneShot"), idle=H + "Idle_Shield", checks=GROUND, props=(SWORD, SHIELD),
           personas=("knight", "warrior"), verb="blocks with a shield", name="block_shield"),
    Recipe("hit_react", _h("Idle_Shield_Break"), idle=H + "Idle_Shield", checks=GROUND, props=(SWORD, SHIELD),
           personas=("knight",), verb="takes a blow on the shield", name="hit_shield"),
    Recipe("punch", _h("Fighting Left Jab", "Fighting Right Jab", "Melee_Hook"), checks=GROUND,
           personas=("brawler",)),
    Recipe("kick", _h("Kick Front", "Kick Roundhouse", "Kick Side", "Kick_Spin"), checks=FALLING, personas=("brawler",)),
    Recipe("kick", _h("Kick_Breach"), checks=FALLING, personas=("brawler",), source_style="mocap", name="kick_mocap"),
    # "Bow Pull Hold" is left out: a still drawn bow, not a shot (reviewer, 8 December).
    Recipe("shoot_bow", _h("Bow Pull Back", "Bow Release", "Bow"), checks=GROUND, props=(BOW,),
           personas=("archer", "elf")),
    Recipe("shoot", _h("Pistol Fire"), idle=H + "Pistol_Idle_Aim", checks=GROUND, props=(PISTOL,),
           verb="aims and fires a pistol", name="shoot_pistol"),
    Recipe("shoot", _h("Rifle_Fire"), idle=H + "Rifle_Idle", checks=GROUND, props=(RIFLE,), verb="aims and fires a rifle",
           name="shoot_rifle"),
    Recipe("throw", _h("Grenade_Throw"), checks=GROUND, props=(("grenade", "r", "one_hand"),), verb="throws a grenade",
           name="throw_grenade"),
    Recipe("throw", _h("Knife_Throw"), checks=GROUND, props=(("knife", "r", "one_hand"),), personas=("rogue",),
           verb="throws a knife", name="throw_knife"),
    Recipe("throw", _h("OverhandThrow"), checks=GROUND, verb="throws overhand"),
    Recipe("throw", _h("Spear_Throw"), checks=GROUND, props=(("spear", "r", "one_hand"),), personas=("warrior",),
           verb="throws a spear", name="throw_spear"),
    Recipe("cast", _h("Two-hand Blast", "Power_Burst"), checks=GROUND, personas=("wizard",)),
    # Reactions.
    Recipe("hit_react", _h("Hit_Knockback"), checks=GROUND),
    Recipe("die", _h("Death_A", "Death_B", "Death_C"), lead="in", retime=(0.9, 1.15), checks=FALLING),
    Recipe("get_up", _h("LayToIdle"), lead="out", anchor="end", checks=FALLING),
    Recipe("get_up", _h("Zombie_Rise"), lead="out", anchor="end", checks=FALLING, style="zombie", personas=("zombie",),
           verb="rises from the ground", name="get_up_zombie"),
    Recipe("roar", _h("Zombie Yell"), checks=GROUND, personas=("zombie",)),
    Recipe("claw", _h("Zombie_Scratch"), checks=GROUND, personas=("zombie",)),
    # Gestures and dances.
    Recipe("wave", _h("Greeting")),
    Recipe("gesture", _h("Clapping"), loop=True, lead="none", verb="claps", name="gesture_clap"),
    Recipe("gesture", _h("Head Nod", "Yes"), verb="nods", name="gesture_nod"),
    Recipe("gesture", _h("Reject"), verb="shakes the head and waves the idea away", name="gesture_reject"),
    Recipe("gesture", _h("Confused"), loop=True, lead="none", verb="looks around, confused", name="gesture_confused"),
    Recipe("gesture", _h("Victory", "Victory Fist Pump"), verb="celebrates, pumping a fist", name="gesture_victory"),
    Recipe("gesture", _h("Cheer_One_arm", "Cheering_Two_Hands"), verb="cheers", source_style="mocap", name="gesture_cheer"),
    Recipe("gesture", _h("Salute"), verb="salutes", source_style="mocap", personas=("knight",), name="gesture_salute"),
    Recipe("gesture", _h("Help_One_Arm", "Help_Two_Arms"), verb="waves for help", source_style="mocap", name="gesture_help"),
    Recipe("gesture", _h("Insult"), verb="taunts", source_style="mocap", name="gesture_taunt"),
    Recipe("dance", _h("Dance_Arm_Pump", "Dance Body Roll", "Dance Charleston", "Dance Reach Hip"),
           lead="none", checks=GROUND),
)
RECIPES: dict[str, dict[str, Recipe]] = {
    "dragon": {r.key: r for r in (
        Recipe("walk_forward", "Walk", loop=True, walk=True, retime=(0.85, 1.3), lead="none", checks=STANDING,
               speed_words=True),
        Recipe("idle", "Idle", loop=True, retime=(0.85, 1.25), lead="none", checks=STANDING),
        Recipe("fly_flap", "Fly Flap", airborne=True, loop=True, travel=(1.0, 2.5), altitude=(0.8, 2.0), lead="none",
               speed_words=True),
        Recipe("glide", "Fly Glide", airborne=True, loop=True, travel=(1.5, 3.0), altitude=(1.0, 2.5), lead="none",
               retime=(0.9, 1.15), speed_words=True),
        Recipe("take_off", "Take_Off", travel=(0.5, 1.5), ramp="up", lead="in", then="Fly Flap", retime=(0.9, 1.15),
               anchor="start"),
        Recipe("land", "Land", travel=(0.5, 1.5), ramp="down", lead="out", retime=(0.85, 1.05), anchor="end"),
        Recipe("roar", "Roar", retime=(0.85, 1.15), checks=GROUND),
        Recipe("bite", "Attack", retime=(0.85, 1.15), checks=GROUND),
        Recipe("hit_react", "Hurt", retime=(0.85, 1.2), checks=GROUND),
        Recipe("die", "Death", retime=(0.9, 1.15), lead="in", checks=("no_glitch", "smooth")),
        Recipe("breathe_fire", "Fire_Breath", retime=(0.85, 1.2), checks=GROUND),
    )},
    # Mesh2Motion's fox (its cat, dog and panda share the rig) and horse: two body plans for one family.
    "quadruped": {r.key: r for r in (
        Recipe("walk_forward", ("fox:Walk", "horse:Walk"), loop=True, walk=True, lead="none", checks=STANDING,
               speed_words=True),
        Recipe("walk_forward", ("fox:Sneak",), loop=True, walk=True, lead="none", checks=STANDING, style="sneaky",
               name="walk_forward_sneaky"),
        # The fox's Trot only: the horse's "Trot" moves the same side's legs together (reviewer, 11 December).
        Recipe("trot", ("fox:Trot",), loop=True, walk=True, lead="none", retime=(0.9, 1.15), checks=GROUND),
        Recipe("gallop", ("fox:Run", "horse:Run"), loop=True, walk=True, lead="none", retime=(0.9, 1.1),
               checks=("no_glitch", "smooth")),
        Recipe("idle", ("fox:Idle", "fox:Idle Alert", "horse:Idle"), loop=True, lead="none", checks=STANDING),
        Recipe("bite", ("fox:Bite",), checks=GROUND),
        Recipe("die", ("fox:Death", "horse:Death"), lead="in", retime=(0.9, 1.15), checks=("no_glitch", "smooth")),
        Recipe("jump", ("fox:Jump",), retime=(0.9, 1.1), checks=("no_glitch", "smooth")),
        Recipe("sit", ("fox:Sit",), lead="in", retime=(0.9, 1.15), checks=GROUND, fade_s=0.9, envelope=False),  # held pose
        Recipe("sleep", ("fox:Sleep", "horse:Sleep"), lead="none", retime=(0.9, 1.15), checks=GROUND),
        Recipe("stand_up", ("horse:lay_to_idle",), lead="out", retime=(0.9, 1.1), anchor="end", checks=GROUND),
        Recipe("roar", ("fox:Howl", "fox:Bark"), retime=(0.9, 1.15), checks=GROUND),
        Recipe("eat", ("horse:Eating",), retime=(0.9, 1.15), checks=GROUND),
        # Reviewer, 8 December: Mesh2Motion's horse turn clips step round but never rotate the body (the game engine
        # is meant to turn the character), so these rows did not turn. The body now yaws 90 degrees the way the
        # footwork goes, over the clip; nothing random is drawn, so every other row comes back the same.
        Recipe("turn", ("horse:Turn_Left", "horse:Turn_Right"), lead="none", retime=(0.85, 1.0), checks=GROUND,
               edit="turn", source_turn=(("Turn_Left", 90.0), ("Turn_Right", -90.0))),
    )},
    "bird": {r.key: r for r in (
        Recipe("walk_forward", ("bird:Walk",), loop=True, walk=True, lead="none", checks=STANDING, speed_words=True),
        Recipe("idle", ("bird:Idle",), loop=True, lead="none", checks=STANDING),
        Recipe("fly_flap", ("bird:Flap",), airborne=True, loop=True, travel=(1.5, 3.5), altitude=(1.0, 3.0), lead="none",
               speed_words=True),
        Recipe("glide", ("bird:Glide",), airborne=True, loop=True, travel=(2.0, 4.0), altitude=(1.5, 3.5), lead="none",
               speed_words=True),
        Recipe("take_off", ("bird:Take_Off",), travel=(0.8, 2.0), ramp="up", lead="in", then="Flap", retime=(0.9, 1.15),
               anchor="start"),
        Recipe("land", ("bird:Land",), travel=(0.8, 2.0), ramp="down", lead="out", retime=(0.9, 1.1), anchor="end"),
        Recipe("die", ("bird:Death",), lead="in", checks=("no_glitch", "smooth")),
    )},
    "serpent": {r.key: r for r in (
        Recipe("slither", ("snake:Side winding",), loop=True, travel=(0.2, 0.6), lead="none", checks=GROUND,
               speed_words=True),
        Recipe("idle", ("snake:Idle", "snake:Coiled"), loop=True, lead="none", checks=GROUND),
        Recipe("strike", ("snake:Bite",), retime=(0.9, 1.15), checks=GROUND),
        Recipe("hit_react", ("snake:Hit",), checks=GROUND),
        Recipe("die", ("snake:Death",), lead="in", checks=("no_glitch", "smooth")),
    )},
    "arthropod": {r.key: r for r in (
        # Not on L1: its legs end at the tibia, with no ankle on the ground (rigs.DEFAULT_LEVEL), and planting those
        # tips splayed every L1 walk flat (board review, 9 December).
        Recipe("walk_forward", ("spider:Walk",), loop=True, walk=True, lead="none", checks=STANDING, speed_words=True,
               levels=("L2", "L3")),
        Recipe("idle", ("spider:Idle",), loop=True, lead="none", checks=GROUND),
        Recipe("bite", ("spider:Bite", "spider:Attack"), checks=GROUND),
        Recipe("hit_react", ("spider:Hit",), checks=GROUND),
        Recipe("eat", ("spider:Eating",), checks=GROUND),
        Recipe("roar", ("spider:Threat",), checks=GROUND),                 # the rearing threat display
        Recipe("die", ("spider:Death", "spider:Death 2"), lead="in", checks=("no_glitch", "smooth")),
    )},
    # Mesh2Motion's shark. Every clip happens in open water, so every recipe is airborne (no ground, no planted
    # feet), its lowest point 0.3-1.0 body lengths above the floor; lead-ins hover at the same depth.
    "marine": {r.key: r for r in (
        Recipe("swim", ("shark:Swim Horizontal",), airborne=True, loop=True, travel=(0.4, 1.2), altitude=(0.3, 1.0),
               lead="none", speed_words=True),
        Recipe("idle", ("shark:Idle",), airborne=True, loop=True, altitude=(0.3, 1.0), lead="none"),
        Recipe("hit_react", ("shark:Hit",), airborne=True, altitude=(0.3, 1.0)),
        # Not used: "Bite" snaps the jaw with no lunge (it fails the bite rule, rightly), and "Dead Floating" is belly
        # up from its first frame, a dead fish rather than a dying one.
    )},
    # Mesh2Motion's kaiju (7 December): a slow, heavy walk (3.9 s a cycle at its own size), a roar, a lunging bite,
    # a full-turn tail attack and a swim with the legs trailing, at depth as the fish's.
    "kaiju": {r.key: r for r in (
        Recipe("walk_forward", ("kaiju:Walk",), loop=True, walk=True, lead="none", checks=STANDING, speed_words=True),
        Recipe("idle", ("kaiju:Idle",), loop=True, lead="none", checks=STANDING),
        Recipe("roar", ("kaiju:Roar",), retime=(0.85, 1.15), checks=GROUND),
        Recipe("bite", ("kaiju:Attack",), retime=(0.85, 1.15), checks=GROUND),
        Recipe("tail_swing", ("kaiju:Tail Attack",), retime=(0.85, 1.15), checks=GROUND),
        Recipe("hit_react", ("kaiju:Hit",), retime=(0.85, 1.2), checks=GROUND),
        Recipe("die", ("kaiju:Death",), lead="in", retime=(0.9, 1.15), checks=("no_glitch", "smooth")),
        Recipe("swim", ("kaiju:Swim",), airborne=True, loop=True, travel=(0.3, 0.9), altitude=(0.3, 1.0), lead="none",
               speed_words=True),
    )},
    "humanoid": {r.key: r for r in HUMAN_RECIPES},
    # A floating humanoid (djinn, ghost, wraith) moved by the human library's upper body: the legs have no joint to go
    # to, the tail of smoke sways, and every clip hovers 0.15-0.45 body heights over the floor.
    "floating": {r.key: r for r in (
        Recipe("idle", _h("Levitate Idle"), airborne=True, loop=True, altitude=(0.15, 0.45), lead="none",
               personas=("spirit",)),
        Recipe("walk_forward", _h("Levitate Idle"), airborne=True, loop=True, travel=(0.2, 0.7), altitude=(0.15, 0.45),
               lead="none", speed_words=True, personas=("spirit",), name="drift"),
        Recipe("cast", _h("Two-hand Blast", "Power_Burst"), airborne=True, altitude=(0.15, 0.45),
               idle=H + "Levitate Idle", personas=("spirit",)),
        # Punches (reviewer, 8 December: held back; builder, 9 December: back with the pelvis twist damped to 0.3). The old
        # source (Punch_Jab) was a benchmark clip anyway. Undamped, the punch's hip twist swung the legless body's smoke tail
        # through a wide arc and the "strike" the rule measured was the tail, not the fist. Hit reactions come from the
        # fills' flinch (d6-v3-fills/floating).
        Recipe("punch", _h("Fighting Left Jab", "Fighting Right Jab", "Melee_Hook"), airborne=True, altitude=(0.15, 0.45),
               idle=H + "Levitate Idle", personas=("spirit",), damp=0.3, short_clip=True),
        # The talking clip was a benchmark clip (rule 1.3); what is left is a shrug and a wave-away, each with its own words.
        Recipe("gesture", _h("Confused"), airborne=True, loop=True, altitude=(0.15, 0.45), lead="none",
               personas=("spirit",), verb="looks around, confused", name="gesture_confused"),
        Recipe("gesture", _h("Reject"), airborne=True, loop=True, altitude=(0.15, 0.45), lead="none",
               personas=("spirit",), verb="shakes the head and waves the idea away", name="gesture_reject"),
        Recipe("roar", _h("Zombie Yell"), airborne=True, altitude=(0.15, 0.45), idle=H + "Levitate Idle",
               personas=("spirit",)),
    )},
}
# Procedural fills (data plan 11C, P1; creature_edits): the cells no reference clip covers. Kept apart from RECIPES and
# written to their own dataset folders (d6-v3-fills/<family>), so the reviewed sets stay byte-for-byte as reviewed.
def _fill(action: str, source: str, edit: str, **kw) -> Recipe:
    kw.setdefault("checks", ("no_glitch", "smooth", "no_penetration"))
    return Recipe(action, source, loop=True, lead="none", edit=edit, envelope=False, **kw)


FILL_RECIPES: dict[str, dict[str, Recipe]] = {
    "quadruped": {r.key: r for r in (
        _fill("hit_react", "fox:Idle", "flinch", name="hit_react"),
        _fill("hit_react", "horse:Idle", "flinch", name="hit_react_horse"),
    )},
    "bird": {r.key: r for r in (
        _fill("turn", "bird:Walk", "turn", turn_walks=True),
        _fill("hit_react", "bird:Idle", "flinch"),
    )},
    "dragon": {r.key: r for r in (_fill("turn", "Walk", "turn", turn_walks=True),)},
    "serpent": {r.key: r for r in (_fill("turn", "snake:Side winding", "turn", curve_speed=(0.2, 0.5)),)},
    # Not arthropods (reviewer, 8 December): a spider's eight wide legs skate when its body turns (1.15 h/s at the
    # median, walking or not), and two-bone IK flips their knees (jerk x5). The turn waits for a leg solver that can
    # step them. The lizard turn is left out for the same reason (LIZARD_RECIPES).
    "marine": {r.key: r for r in (
        _fill("turn", "shark:Swim Horizontal", "turn", airborne=True, altitude=(0.3, 1.0), curve_speed=(0.3, 0.8),
              checks=("no_glitch", "smooth")),
        _fill("die", "shark:Swim Horizontal", "belly_up", airborne=True, altitude=(0.6, 1.4), checks=("no_glitch", "smooth")),
    )},
    "kaiju": {r.key: r for r in (_fill("turn", "kaiju:Walk", "turn", turn_walks=True),)},
    "floating": {r.key: r for r in (
        _fill("turn", H + "Levitate Idle", "turn", airborne=True, altitude=(0.15, 0.45), personas=("spirit",),
              checks=("no_glitch", "smooth")),
        _fill("hit_react", H + "Levitate Idle", "flinch", airborne=True, altitude=(0.15, 0.45), personas=("spirit",),
              checks=("no_glitch", "smooth")),
        _fill("die", H + "Levitate Idle", "fade", airborne=True, altitude=(0.5, 1.0), personas=("spirit",),
              checks=("no_glitch", "smooth")),
    )},
}
# The iguana (data plan 11C, P1): lizards and crocodiles, a set of the four-legged type with its own reference.
LIZARD_RECIPES: dict[str, Recipe] = {r.key: r for r in (
    Recipe("walk_forward", "iguana:Walk", loop=True, walk=True, lead="none", checks=("no_glitch", "smooth", "no_penetration"),
           speed_words=True),
    Recipe("idle", "iguana:Idle", loop=True, lead="none", checks=("no_glitch", "smooth", "no_penetration")),
    _fill("hit_react", "iguana:Idle", "flinch"),
)}

# family -> [(rig key, Mesh2Motion rig folder)]; a recipe source "fox:Walk" names the folder.
REFERENCES = {"dragon": [("mesh2motion/dragon", "dragon")],
              "quadruped": [("mesh2motion/fox", "fox"), ("mesh2motion/horse", "horse")],
              "bird": [("mesh2motion/bird", "bird")], "serpent": [("mesh2motion/snake", "snake")],
              "arthropod": [("mesh2motion/spider", "spider")], "marine": [("mesh2motion/shark", "shark")],
              "kaiju": [("mesh2motion/kaiju", "kaiju")], "humanoid": [("mesh2motion/human", "human")],
              "floating": [("mesh2motion/human", "human")], "lizard": [("mesh2motion/iguana", "iguana")]}
MESH2MOTION = Path.home() / "t2mf-native/data/mesh2motion/assets/rigs"
LICENCE = "CC0 1.0 (Mesh2Motion, github.com/Mesh2Motion/mesh2motion-assets)"
ENVELOPE = (0.6, 1.7)                 # a variant's body motion against its unvaried reference, over the action's frames
# Joint limits are recorded, not enforced (reviewer, 7 December): retargeting copies the reference's posture, so angles
# against the template's rest pose are large even when every joint angle is the reference's own (idle included).
LIMIT_GROSS_DEG, LIMIT_GROSS_SHARE = 30.0, 0.10
JERK_RATIO_MAX = 1.5                   # a variant may be at most this much jerkier than its unvaried reference
GLITCH_DEG, GLITCH_RATIO_MAX = 57.0, 1.3      # a one-frame turn above both this and 1.3x the reference's fastest
QUIET_H_S, QUIET_TOLERANCE_H_S = 0.08, 0.08   # below this the reference is nearly still: compare absolutely instead


def load_family_reference(family: str, workdir: Path) -> dict:
    """The family's first reference rig (kept for callers that use one)."""
    return load_family_references(family, workdir)[REFERENCES[family][0][1]]


def load_family_references(family: str, workdir: Path) -> dict[str, dict]:
    """Every reference rig of the family, by Mesh2Motion folder name ("fox", "horse")."""
    out = {}
    for rig, folder in REFERENCES[family]:
        exports = sorted(Path(workdir).glob(f"{folder}-*.deform.npz"))
        if folder == "human":
            # 250 clips over several folders, exported in batches beforehand (d7-characters/scripts/export_human.py).
            if not exports:
                raise FileNotFoundError(f"no {folder}-*.deform.npz exports in {workdir}")
            out[folder] = R.load_reference_exports(exports, rig=rig, family=family, licence=LICENCE)
            continue
        animations = [b for b in sorted((MESH2MOTION / folder).glob(f"animation-{folder}-*.blend")) if "rest-pose" not in b.name]
        out[folder] = R.load_reference(MESH2MOTION / f"rig-{folder}.blend", rig=rig, family=family, licence=LICENCE,
                                       workdir=workdir, animations=animations)
    return out


# --------------------------------------------------------------------------- clip operations


def _clip(like: MotionClip, rotations: np.ndarray, root: np.ndarray) -> MotionClip:
    return MotionClip(fps=like.fps, joint_ids=list(like.joint_ids), rotations=rotations, root_translation=root,
                      name=like.name, source=like.source, licence=like.licence)


def _reference_span(reference: MotionClip, head: int, tail: int) -> MotionClip:
    """The reference over the action's own frames (no blend in, no blend out). A body energy needs 3 frames: when a short
    reference leaves fewer (8 December: "Bow Pull Hold" gave NaN and refused 6 variants), the whole reference is used."""
    stop = max(head + 3, reference.frames - tail)
    if reference.frames - head < 3:
        return reference
    return _clip(reference, reference.rotations[head:stop], reference.root_translation[head:stop])


def _is_loop(clip: MotionClip) -> bool:
    first, last = clip.rotations[0], clip.rotations[-1]
    return float(np.max(2 * np.arccos(np.clip(np.abs(np.sum(first * last, axis=1)), 0, 1)))) < 0.05


def tile(clip: MotionClip, frames: int) -> MotionClip:
    """Repeat a cycle to ``frames``; the closing frame of a seamless loop is not doubled, and the root carries on
    over the ground. Its height does not carry: a cycle that ends a little higher than it starts climbed with every
    repeat (reviewer's board pass, 9 December: the quadruped gallop rose 0.17 h in 4 s, run_ninja sank 0.14 h)."""
    cycle = clip
    if _is_loop(clip) and clip.frames > 2:
        cycle = _clip(clip, clip.rotations[:-1], clip.root_translation[:-1])
    step = clip.root_translation[-1] - clip.root_translation[0]
    step[2] = 0.0
    rotations, roots, k = [], [], 0
    while sum(len(r) for r in rotations) < frames:
        rotations.append(cycle.rotations)
        roots.append(cycle.root_translation + step * k)
        k += 1
    return _clip(clip, np.concatenate(rotations)[:frames], np.concatenate(roots)[:frames])


def chain(a: MotionClip, b: MotionClip, fade_s: float = 0.3, *, carry_height: bool = False) -> MotionClip:
    """``a`` then ``b``, blended over ``fade_s`` (the engine's chain edit, without a program).

    ``b`` continues from ``a`` horizontally; its height stays its own (both are grounded), unless ``carry_height``
    (flight after a take-off). Matching heights too put a grounded attack 0.05-0.09 h under the floor after an
    idle lead-in whose hips stood a little higher."""
    from ...articulation.motion import quat_slerp

    # A large pose change gets a longer blend: no joint turns faster than BLEND_DEG_S on average (board review,
    # 9 December: Help_Two_Arms ends with both arms overhead, and the 0.3 s fade to idle dropped them 150 degrees in
    # 9 frames). A blend never runs past 1 s, so the action keeps its frames.
    gap = float(np.degrees(2 * np.arccos(np.abs(np.sum(a.rotations[-1] * b.rotations[0], axis=-1)).clip(0, 1))).max())
    fade = max(round(fade_s * a.fps), min(int(np.ceil(gap / BLEND_DEG_S * a.fps)), round(a.fps)))
    fade = min(max(1, fade), a.frames - 1, b.frames - 1)
    w = np.linspace(0, 1, fade)
    w = w * w * (3 - 2 * w)
    head, tail = a.rotations[-fade:], b.rotations[:fade]
    blend = np.stack([quat_slerp(head[:, j], tail[:, j], w) for j in range(head.shape[1])], axis=1)
    shift = a.root_translation[-fade] - b.root_translation[0]
    if not carry_height:
        shift[2] = 0.0
    other = b.root_translation + shift
    root = np.concatenate([a.root_translation[:-fade], a.root_translation[-fade:] * (1 - w[:, None]) + other[:fade] * w[:, None],
                           other[fade:]])
    return _clip(a, np.concatenate([a.rotations[:-fade], blend, b.rotations[fade:]]), root)


def stance_speed(spec: ArticulationSpec, clip: MotionClip, family: str) -> float:
    """Forward speed an in-place walk implies: how fast planted feet slide backward (+Y; the rigs face -Y)."""
    feet = R.feet_of(spec, family)
    if not feet:
        return 0.0
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    world = clip_world(spec, clip)
    y = world[:, [index[f] for f in feet], 1, 3]
    z = world[:, [index[f] for f in feet], 2, 3]
    # Stance by height, not by speed: in an in-place walk the planted feet slide back at walking speed, so a speed
    # test (ik.detect_contacts) keeps only the turnarounds and reads almost no speed.
    low, high = z.min(axis=0), z.max(axis=0)
    stance = z <= low + 0.25 * np.maximum(high - low, 1e-9)
    velocity = np.gradient(y, axis=0) * clip.fps
    slide = velocity[stance]
    return float(np.median(slide)) if slide.size else 0.0


def add_travel(clip: MotionClip, speed: np.ndarray | float) -> MotionClip:
    """Move the root forward (-Y) at ``speed`` (length units a second, per frame or constant)."""
    speed = np.broadcast_to(np.asarray(speed, dtype=np.float64), (clip.frames,))
    distance = np.concatenate([[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2) / clip.fps])
    root = clip.root_translation.copy()
    root[:, 1] -= distance
    return _clip(clip, clip.rotations, root)


def lift_progress(clip: MotionClip) -> np.ndarray:
    z = clip.root_translation[:, 2]
    span = float(z.max() - z.min())
    p = (z - z.min()) / span if span > 1e-6 else np.zeros_like(z)
    return p * p * (3 - 2 * p)


def to_window(core: MotionClip, before: MotionClip | None, after: MotionClip | None, rng: np.random.Generator,
              anchor: str = "middle", fade_s: float = 0.3) -> tuple[MotionClip, int]:
    """Fill or cut ``core`` to exactly ``WINDOW`` frames with idle lead-in/out; returns the clip and where the action starts."""
    clip, start = core, 0
    room = WINDOW - core.frames
    if room > 0 and before is not None:
        lead = int(rng.integers(room // 3, room + 1)) if after is not None else room
        if lead >= 10:
            pre = tile(before, lead + 10)
            clip = chain(pre, clip, fade_s)
            start = clip.frames - core.frames
    if clip.frames < WINDOW and after is not None:
        clip = chain(clip, tile(after, WINDOW - clip.frames + 12), fade_s)
    if clip.frames < WINDOW:                                    # hold the last pose (a body at rest after dying)
        pad = WINDOW - clip.frames
        clip = _clip(clip, np.concatenate([clip.rotations, np.repeat(clip.rotations[-1:], pad, 0)]),
                     np.concatenate([clip.root_translation, np.repeat(clip.root_translation[-1:], pad, 0)]))
    if clip.frames > WINDOW:                                    # keep the action: its start, its end or its middle
        middle = start + core.frames // 2
        first = {"start": max(0, start - 6), "end": start + core.frames - WINDOW + 12}.get(anchor, middle - WINDOW // 2)
        first = int(np.clip(first, 0, clip.frames - WINDOW))
        clip = _clip(clip, clip.rotations[first:first + WINDOW], clip.root_translation[first:first + WINDOW])
        start = max(0, start - first)
    return clip, start


def sway(spec: ArticulationSpec, clip: MotionClip, amp_deg: float, period_s: float) -> MotionClip:
    if amp_deg <= 0 or not any(j.joint_id.startswith("tail_") for j in spec.joints):
        return clip
    builder = Builder(spec, clip.frames, clip.fps)
    builder.load(clip)
    apply_layer(builder, Layer(joints="tail_*", curve="sine", axis="yaw", amp_deg=amp_deg, period_s=period_s,
                               lag_per_joint=0.06))
    out = builder.clip(clip.name)
    out.source, out.licence = clip.source, clip.licence
    return out


def limit_excess(spec: ArticulationSpec, clip: MotionClip) -> dict[str, dict[str, float]]:
    """How far each joint goes past its template limits (degrees, and the share of frames beyond 3 degrees).

    Measured, not applied (reviewer, 7 December): projecting a retargeted hinge onto its axis reshaped whole wings
    (a glide's spread fell from 0.91 to 0.75). Reference motion is hand-made, so only gross excess rejects a variant."""
    from .engine import Report

    builder = Builder(spec, clip.frames, clip.fps)
    builder.load(clip)
    report = Report()
    clamp_limits(builder, report)
    out = {}
    if report.clamps:
        before = clip_world(spec, clip)[:, :, :3, :3]
        after = clip_world(spec, builder.clip())[:, :, :3, :3]
        index = {j.joint_id: i for i, j in enumerate(spec.joints)}
        for joint, frames in report.clamps.items():
            k = index[joint]
            rel = np.einsum("tij,tkj->tik", before[:, k], after[:, k])
            angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            out[joint] = {"max_deg": round(float(angle.max()), 1), "share": round(frames / clip.frames, 3),
                          "p90_deg": round(float(np.percentile(angle, 90)), 1)}
    return out


def max_step_deg(clip: MotionClip) -> float:
    """The largest turn any joint makes between two frames, in degrees."""
    dots = np.abs(np.sum(clip.rotations[1:] * clip.rotations[:-1], axis=-1)).clip(0, 1)
    return float(np.degrees(2 * np.arccos(dots)).max()) if clip.frames > 1 else 0.0


def _sliding_max(values: np.ndarray, half: int) -> np.ndarray:
    padded = np.pad(values, half, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1).max(axis=1)


def lift_to_ground(spec: ArticulationSpec, clip: MotionClip, family: str, *, settle: bool = False) -> MotionClip:
    """Keep the clip out of the ground: the frames that go under it are raised, eased in and out over 0.2 s, and only
    those frames. Raising the whole clip by its deepest frame left a body floating once one frame dipped: a hand
    pushing through the floor while getting up, a fold of the horse's legs while lying (reviewer's board pass,
    9 December: D7 get_up stood 0.11 h above the floor, the quadruped stand-up 0.12 h).

    ``settle`` (grounded recipes): a clip whose lowest point stays off the ground is first set down on it, at the
    10th percentile of its lowest point. Without it the clip is only ever raised, never lowered."""
    low = clip_world(spec, clip)[:, :, 2, 3].min(axis=1)
    root = clip.root_translation.copy()
    changed = False
    if settle:
        base = float(np.percentile(low, 10))
        if base > 0.02 * body_scale(spec):
            root[:, 2] -= base
            low = low - base
            changed = True
    need = np.maximum(-low, 0.0)
    if need.max() > 0.0:
        half = max(1, round(0.2 * clip.fps))
        window = np.hanning(2 * half + 3)[1:-1]
        window /= window.sum()
        # The widest need within reach of each frame, smoothed: never below the need of any frame it covers.
        root[:, 2] += np.convolve(np.pad(_sliding_max(need, half), half, mode="edge"), window, mode="valid")
        changed = True
    return _clip(clip, clip.rotations, root) if changed else clip


def damp_rotations(spec: ArticulationSpec, clip: MotionClip, factor: float, semantics: tuple[str, ...] = ("pelvis",)) -> MotionClip:
    """The named joints' rotations scaled toward rest by ``factor`` (1 keeps them, 0 removes them): the axis stays, the
    angle shrinks. A floating body has no legs to plant, so the pelvis twist of a punch only whips its smoke tail."""
    rotations = clip.rotations.copy()
    for index, joint in enumerate(spec.joints):
        if joint.semantic not in semantics and joint.parent_id is not None:
            continue
        q = rotations[:, index]
        q = np.where(q[:, 3:4] < 0, -q, q)                                  # the short way round
        angle = 2.0 * np.arccos(np.clip(q[:, 3], -1.0, 1.0))
        sine = np.sin(angle / 2.0)
        axis = np.divide(q[:, :3], sine[:, None], out=np.zeros_like(q[:, :3]), where=sine[:, None] > 1e-9)
        rotations[:, index] = np.concatenate([axis * np.sin(angle * factor / 2.0)[:, None],
                                              np.cos(angle * factor / 2.0)[:, None]], axis=1)
    return _clip(clip, rotations, clip.root_translation)


def body_energy(spec: ArticulationSpec, clip: MotionClip) -> float:
    """Mean speed of the joints relative to the root, body heights a second: motion without travel."""
    p = joint_positions(clip_world(spec, clip)) / body_scale(spec)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    relative = p - p[:, [root]]
    return float(np.linalg.norm(np.diff(relative, axis=0), axis=-1).mean() * clip.fps)


# --------------------------------------------------------------------------- variants and acceptance


def make_variant(recipe: Recipe, references: dict | dict[str, dict], spec: ArticulationSpec, family: str,
                 rng: np.random.Generator, on_rig: dict[str, MotionClip],
                 allow_mirror: bool = True) -> tuple[MotionClip, dict]:
    """One variant of ``recipe`` on ``spec``; ``on_rig`` caches the reference clips already moved onto this rig.

    ``allow_mirror=False`` keeps the source's own sides (an asset's weapon hand is fixed); the random draw is made
    either way, so a data build's variants do not change.

    ``references`` is the family's reference rigs by folder (``load_family_references``), or one reference rig."""
    h = body_scale(spec)
    if "clips" in references:                                   # one reference rig
        references = {references["rig"].split("/")[-1]: references}
    choice = str(rng.choice(recipe.sources()))
    folder, source = choice.split(":", 1) if ":" in choice else (next(iter(references)), choice)
    reference = references[folder]

    def moved(name: str, airborne: bool = False, plant: bool | None = None) -> MotionClip:
        plant = (not airborne and name not in ("Take_Off", "Land", "Death")) if plant is None else plant
        key = f"{folder}:{name}|{airborne}|{plant}"
        if key not in on_rig and spec is reference["spec"]:             # an imported animal on its own skeleton (packs.py)
            own = R.ground(spec, reference["clips"][name.split(":")[-1]], family, airborne=airborne)
            feet = R.feet_of(spec, family) if plant and not airborne else []
            on_rig[key] = plant_contacts(own, spec, feet, detect_contacts(spec, own, feet)) if feet else own
        if key not in on_rig and "move" in reference:                   # an imported creature brings its own (packs.py)
            on_rig[key] = reference["move"](reference, reference["clips"][name.split(":")[-1]], spec, family, airborne, plant)
        if key not in on_rig:
            on_rig[key] = R.to_rig(reference, reference["clips"][name.split(":")[-1]], spec, family, airborne=airborne,
                                   plant=plant)[0]
        return on_rig[key]

    params: dict = {"recipe": recipe.key, "reference": f"{reference['rig']}:{source}", "style": recipe.style}
    lift = 0.0
    factor = float(rng.uniform(*recipe.retime))
    params["retime"] = round(factor, 3)
    # An in-place walk is measured unplanted: planting first locks the stance feet, and no slide means no speed.
    core = moved(source, airborne=recipe.airborne, plant=False if (recipe.walk or recipe.turn_walks) else None)
    core = resample(core, max(2, round(core.frames * factor)))
    if recipe.damp != 1.0:
        params["damp"] = recipe.damp
        core = damp_rotations(spec, core, recipe.damp)
    if recipe.hold:                                           # layered first, so the envelope compares like with like
        params["hold"] = recipe.hold
        core = layer_hold(spec, core, moved(recipe.hold.split(":")[-1]), recipe.hold_arms)
    reference_core = core                                     # unvaried, for the envelope (measured like the variant)
    params["reference_jerk_p95"] = round(float(judge(spec, core, action=recipe.action).numbers.get("jerk_p95", 0.0)), 2)
    params["reference_max_step_deg"] = round(max_step_deg(core), 1)
    if recipe.loop:
        core = tile(core, WINDOW)
    if recipe.walk:
        speed = stance_speed(spec, core, family)
        params["travel_h_s"] = round(speed / h, 3)
        core = add_travel(core, max(speed, 0.0))
        if recipe.plant:
            feet = R.feet_of(spec, family)
            core = plant_contacts(core, spec, feet, detect_contacts(spec, core, feet))
            core = R.repair_snaps(core, R.leg_joints(spec, family))      # a knee the planting straightened in a frame
    elif recipe.travel:
        v = float(rng.uniform(*recipe.travel))
        params["travel_h_s"] = round(v, 3)
        if recipe.ramp == "up":
            core = add_travel(core, v * h * lift_progress(core))
        elif recipe.ramp == "down":
            core = add_travel(core, v * h * lift_progress(core))       # fast while high, slowing as it comes down
        else:
            core = add_travel(core, v * h)
    if recipe.altitude:
        a = float(rng.uniform(*recipe.altitude))
        params["altitude_h"] = round(a, 3)
        feet = R.feet_of(spec, family)
        index = {j.joint_id: i for i, j in enumerate(spec.joints)}
        world = clip_world(spec, core)[..., 2, 3]
        lowest = float(world[:, [index[f] for f in feet]].min() if feet else world.min())   # no feet: the lowest joint
        lift = a * h - lowest
        root = core.root_translation.copy()
        root[:, 2] += lift
        core = _clip(core, core.rotations, root)
    if recipe.then:
        follow = resample(moved(recipe.then, airborne=True), max(2, round(moved(recipe.then, True).frames * factor)))
        end = core.root_translation[-1]
        follow = _clip(follow, follow.rotations, follow.root_translation - follow.root_translation[0] + end)
        if recipe.travel:
            follow = add_travel(follow, params["travel_h_s"] * h)
        follow = tile(follow, WINDOW)
        core = chain(core, follow, carry_height=True)
    idle = recipe.idle.split(":")[-1] if recipe.idle else next(
        (name for name in ("Idle", "Idle Alert", "Coiled", "Idle_Subtle") if name in reference["clips"]), None)
    hover = recipe.airborne and recipe.lead != "none"

    def lead_clip() -> MotionClip:
        clip = moved(idle, airborne=hover)
        if not hover:
            return clip
        root = clip.root_translation.copy()
        root[:, 2] += lift
        return _clip(clip, clip.rotations, root)

    before = lead_clip() if idle and recipe.lead in ("both", "in") else None
    after = lead_clip() if idle and recipe.lead in ("both", "out") else None
    if before is not None or after is not None:
        params["lead_idle"] = f"{reference['rig']}:{idle}"   # recorded so verify can audit every clip a row is made from
    core_frames = core.frames
    clip, start = to_window(core, before, after, rng, recipe.anchor, recipe.fade_s)
    params["action_start_frame"] = start
    if recipe.lead == "out" and after is not None:
        pass
    # The action's own frames: not the lead-in, nor the blends into the action and back to idle.
    fade = round(recipe.fade_s * FPS)
    head = fade if before is not None and start > 0 else 0
    span = core_frames - (fade if after is not None else 0)
    action = _clip(clip, clip.rotations[start + head:start + span], clip.root_translation[start + head:start + span])
    energy = body_energy(spec, action) if action.frames > 2 else body_energy(spec, clip)
    # The reference over the same frames of the action: without the blend into it and the blend out of it.
    tail = fade if after is not None else 0
    base_energy = body_energy(spec, _reference_span(reference_core, head, tail))
    base_energy = base_energy if math.isfinite(base_energy) else 0.0     # a one- or two-frame pose is still
    params["energy_h_s"], params["reference_energy_h_s"] = round(energy, 4), round(base_energy, 4)
    params["energy_ratio"] = round(energy / max(base_energy, 1e-9), 3)
    if recipe.edit:
        speed = recipe.curve_speed
        if recipe.turn_walks:
            # Reviewer, 8 December: an in-place walk is a treadmill; turned on the spot its stance feet slide (a spider
            # 1.0 h/s) or, planted, stretch the legs. Walking the turn at the walk's own speed keeps each stance foot
            # still in the world, as in the reviewed walks.
            walk = stance_speed(spec, reference_core, family) / max(h, 1e-9)
            speed = (walk, walk)
        turn_deg = next((deg for name, deg in recipe.source_turn if name in source), None)
        clip, asked = E.apply(recipe.edit, spec, clip, family, rng, speed=speed, turn_deg=turn_deg)
        params.update(asked)
        params["edit"] = recipe.edit
    if rng.random() < 0.5 and allow_mirror:
        clip = mirror(clip, spec)
        params["mirrored"] = True
        if recipe.props:
            params["prop_hands_mirrored"] = True
        if recipe.edit:
            params.update(E.mirrored(params))
    amp = float(rng.uniform(0.0, 6.0))
    if amp > 1.0 and recipe.edit not in ("belly_up", "fade"):             # a dying body does not wag its tail
        params["tail_sway_deg"] = round(amp, 2)
        clip = sway(spec, clip, amp, float(rng.uniform(1.2, 2.4)))
    # Ease one-frame flips that planting (two-bone IK) or a loop seam can leave, then stand the clip on the ground:
    # a blend between two grounded poses can dip a foot below it. Only the frames under the ground are raised.
    clip = R.repair_pops(clip, max_deg=50.0)
    if not recipe.airborne:
        # A take-off or landing spends most of its window in the air: raised where it dips, never set down.
        clip = lift_to_ground(spec, clip, family, settle=not (recipe.ramp or recipe.then))
    excess = limit_excess(spec, clip)
    gross = {j: v for j, v in excess.items() if v["p90_deg"] > LIMIT_GROSS_DEG and v["share"] > LIMIT_GROSS_SHARE}
    params["limit_excess"] = {"joints": len(excess), "gross": gross,
                              "max_deg": max((v["max_deg"] for v in excess.values()), default=0.0)}
    if not (recipe.walk or recipe.travel or recipe.edit) and T.ACTIONS[recipe.action].locomotion:
        # A mocap source that travels (a 100STYLE walk) keeps its own root path. Its travel is recorded, so the caption
        # says "forward" and the row is not in place, by D2.1's in-place rule (reviewer, 10 December: the kaiju styles
        # walked forward under "A kaiju walks.", D2.1's wording for a walk in place).
        root = clip.root_translation[:, :2]
        if float(np.ptp(root, axis=0).max()) / h > P.IN_PLACE_RANGE_H:
            seconds = max(clip.frames - 1, 1) / FPS
            params["source_travel_h_s"] = round(float(np.linalg.norm(root[-1] - root[0])) / h / seconds, 3)
    clip.name = f"{family}:{recipe.action}"
    return clip, params


def accept(recipe: Recipe, spec: ArticulationSpec, clip: MotionClip, family: str, params: dict) -> tuple[bool, list[str], dict]:
    """Measurement only: physics checks, the action rule where one exists, and the reference envelope."""
    reasons, numbers = [], {}
    verdict = judge(spec, clip, action=recipe.action, in_place=not (recipe.walk or recipe.travel))
    for check in recipe.checks:
        if check == "smooth" and "reference_jerk_p95" in params:
            # Smoothness against the reference itself: a landing's impact is jerky by nature, and an absolute limit
            # made for keyframed programs rejected every hand-made landing.
            if (verdict.numbers.get("jerk_p95", 0.0) > JERK_RATIO_MAX * params["reference_jerk_p95"] + 1.0
                    and not verdict.checks.get("smooth", True)):
                reasons.append(f"jerkier than its reference ({verdict.numbers['jerk_p95']:.0f} against "
                               f"{params['reference_jerk_p95']:.0f})")
            continue
        if check == "no_glitch" and not verdict.checks.get(check, True) and "reference_max_step_deg" in params:
            # A real fast gait turns a paw faster than keyframed programs do: compare with the reference's own fastest
            # step, and still reject a root jump.
            step = max_step_deg(clip)
            if (step > max(GLITCH_DEG, GLITCH_RATIO_MAX * params["reference_max_step_deg"])
                    or verdict.numbers.get("root_jump_h", 0.0) > 0.25):
                reasons.append(f"glitch: a joint turns {step:.0f} deg in one frame (reference {params['reference_max_step_deg']:.0f})")
            continue
        if not verdict.checks.get(check, True):
            reasons.append(f"code judge: {check}")
    numbers.update({k: round(float(v), 4) for k, v in verdict.numbers.items() if isinstance(v, (int, float))})
    h = body_scale(spec)
    positions = joint_positions(clip_world(spec, clip))
    m = P.measure(spec, positions, h, clip.fps)
    rule = P.rule_passes(recipe.action, m)
    numbers.update({k: (round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                    for k, v in m.items()})
    if rule is False:
        reasons.append(f"fails the {recipe.action} rule (8.3)")
    if recipe.action in ("glide", "land", "dive"):
        creature = _creature_rule(spec, family, recipe.action, clip)
        if creature is False:
            reasons.append(f"fails the creature-v2 {recipe.action} rule")
    if recipe.edit and recipe.action in ("turn", "hit_react"):
        # Reviewer, 8 December: a made-up turn or flinch must also pass the rule measured on hand-made ones (11D).
        ruled = _turn_hit_rule(spec, family, recipe.action, clip)
        if ruled is False:
            reasons.append(f"fails the {recipe.action} rule (11D)")
    if recipe.edit:
        passed, why, measured = E.measure_edit(recipe.edit, spec, clip, params)
        numbers.update(measured)
        if not passed:
            reasons.append(f"{recipe.edit}: {why}")
    if recipe.short_clip:
        # Reviewer, 8 December (11D): a 10-26 frame punch or hit leaves a few frames of action between the blends, and
        # the envelope's energy ratio read 0.1x and 4x there. Such a clip must pass its action's own rule instead.
        if rule is None:
            reasons.append(f"short clip with no {recipe.action} rule to judge it")
        return not reasons, reasons, numbers
    low, high = ENVELOPE
    if not recipe.envelope:
        return not reasons, reasons, numbers
    quiet = params.get("reference_energy_h_s", 1.0) < QUIET_H_S      # a near-still reference: compare absolutely
    if quiet and abs(params["energy_h_s"] - params["reference_energy_h_s"]) > QUIET_TOLERANCE_H_S:
        reasons.append(f"outside the reference envelope (body motion {params['energy_h_s']:.3f} h/s against "
                       f"{params['reference_energy_h_s']:.3f})")
    elif not quiet and not low <= params["energy_ratio"] <= high:
        reasons.append(f"outside the reference envelope (body motion {params['energy_ratio']:.2f}x the reference)")
    return not reasons, reasons, numbers


def _creature_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> bool | None:
    """forge_motion.exam_rules' creature rule, imported lazily (it lives with the training code)."""
    import sys

    training = R.REPO / "resources" / "training"
    if str(training) not in sys.path:
        sys.path.insert(0, str(training))
    from forge_motion.exam_rules import creature_rule

    verdict = creature_rule(spec, family, action, clip)
    return None if verdict is None else bool(verdict["pass"])


def _turn_hit_rule(spec: ArticulationSpec, family: str, action: str, clip: MotionClip) -> bool | None:
    """forge_motion.exam_rules' turn or hit rule, imported lazily (it lives with the training code)."""
    import sys

    training = R.REPO / "resources" / "training"
    if str(training) not in sys.path:
        sys.path.insert(0, str(training))
    from forge_motion.exam_rules import hit_rule, turn_rule

    verdict = turn_rule(spec, family, action, clip) or hit_rule(spec, family, action, clip)
    return None if verdict is None else bool(verdict["pass"])


def caption(family: str, recipe: Recipe, params: dict) -> str:
    speed = ""
    if recipe.speed_words and "travel_h_s" in params and recipe.travel:
        low, high = recipe.travel
        third = (high - low) / 3
        speed = "slowly" if params["travel_h_s"] < low + third else "quickly" if params["travel_h_s"] > high - third else ""
    # A clip that travels says so, as D2.1's captions do: there "A person walks." is a walk in place.
    travels = travels_in_world(recipe, params)
    verb, turned = turn_words(recipe, params)
    return T.caption(family, recipe.action, style=recipe.style, speed=speed, direction="forward" if travels else "",
                     subject=recipe.subject or None, phrase=props_phrase(props_for_clip(recipe, params), recipe.verb), verb=verb,
                     turn_deg=turned)


def travels_in_world(recipe: Recipe, params: dict) -> bool:
    """Whether a locomotion clip moves through the world: travel the recipe adds, or the source's own (a mocap walk)."""
    moves = bool(recipe.walk or recipe.travel or params.get("source_travel_h_s"))
    return moves and T.ACTIONS[recipe.action].locomotion


TURN_AROUND_DEG = 135.0       # "turns around" is a half turn: the humanoid exam's turn rule asks 135 degrees for it


def turn_words(recipe: Recipe, params: dict) -> tuple[str, float]:
    """(verb, angle for the caption's "turning left") of an edited turn: "turns around, turning left" from 135 degrees,
    "turns left" below. Other recipes keep their own verb."""
    if recipe.edit != "turn" or "turn_deg" not in params:
        return recipe.verb, 0.0
    angle = float(params["turn_deg"])
    if abs(angle) >= TURN_AROUND_DEG:
        return recipe.verb, angle
    return f"turns {'left' if angle > 0 else 'right'}", 0.0


HANDS = {"r": "in the right hand", "l": "in the left hand", "both": "in both hands"}
ARMS = {"r": "on the right arm", "l": "on the left arm"}


def props_for_clip(recipe: Recipe, params: dict) -> tuple[tuple[str, str, str], ...]:
    """Held items after the same left-right reflection as the rig's motion."""
    if not params.get("mirrored"):
        return recipe.props
    other_hand = {"l": "r", "r": "l", "both": "both"}
    return tuple((category, other_hand[hand], grip) for category, hand, grip in recipe.props)


def props_phrase(props: tuple[tuple[str, str, str], ...], verb: str = "") -> str:
    """'holding a sword in the right hand and a shield on the left arm' (empty without props). An item the verb already
    names ("blocks with a shield", "slashes with two swords") is left out."""
    parts = []
    for category, hand, _ in props:
        if category in verb:
            continue
        where = ARMS.get(hand, HANDS[hand]) if category == "shield" else HANDS[hand]
        parts.append(f"{T_article(category)} {where}")
    if not parts:
        return ""
    return "holding " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1])


def T_article(noun: str) -> str:
    return ("an " if noun[:1] in "aeiou" else "a ") + noun


CHARACTER_FAMILIES = ("humanoid", "floating")


def character_fields(family: str, recipe: Recipe, params: dict, body: str, spec: ArticulationSpec, clip: MotionClip,
                     key: str) -> dict:
    """A D7 row's character fields (data plan 11B D7.8): held items, source style, body, persona captions and
    movement qualities. A family outside the human body bank is its own body ("floating")."""
    from ..motion_qualities import measure as measure_qualities
    from .rigs import BODY_BUILD, BODY_SEX

    q = measure_qualities(spec, clip)
    return {"props": [{"category": c, "hand": h, "grip": g} for c, h, g in props_for_clip(recipe, params)],
            "source_style": recipe.source_style,
            "body": {"bank_id": body or family, "build": BODY_BUILD.get(body, "average"), "sex": BODY_SEX.get(body, ""),
                     "height_m": round(float(body_scale(spec)), 3)},
            "persona_captions": persona_captions(family, recipe, params, body, key),
            "qualities": {k: (round(v, 4) if v == v else None) for k, v in q.items()}}


def arm_joints(spec: ArticulationSpec, sides: str) -> list[int]:
    """Indices of each chosen arm, from the collarbone down to the fingertips ("l", "r" or "both")."""
    children = spec.children()
    by_semantic = {j.semantic: j.joint_id for j in spec.joints if j.semantic}
    index = {j.joint_id: n for n, j in enumerate(spec.joints)}
    out: list[int] = []
    for side in ("l", "r") if sides == "both" else (sides,):
        start = by_semantic.get(f"clavicle_{side}") or by_semantic.get(f"upper_arm_{side}")
        stack = [start] if start else []
        while stack:
            joint = stack.pop()
            out.append(index[joint])
            stack.extend(children.get(joint, []))
    return sorted(out)


def layer_hold(spec: ArticulationSpec, body: MotionClip, hold: MotionClip, sides: str) -> MotionClip:
    """D7.5, as games build weapon locomotion: the holding arms take the hold idle's local rotations, frame by frame
    (the idle's own sway cycled to the clip's length), and every other joint keeps the body clip's. Both arms hang from
    the chest, so a two-handed grip keeps its hands' spacing exactly, and the item moves with the body."""
    arms = arm_joints(spec, sides)
    if not arms:
        return body
    frames = np.arange(body.frames) % hold.frames
    rotations = body.rotations.copy()
    rotations[:, arms] = hold.rotations[frames][:, arms]
    # A body carrying something steadies its torso: keep the spine's average lean and HOLD_SPINE_SWING of its twist
    # and sway around it (data plan 11B D7.5; a native rifle run's hands move 0.01 h against its chest, a run with
    # the full twist 0.3 h).
    from ...articulation.motion import quat_normalize, quat_slerp

    spine = [n for n, j in enumerate(spec.joints) if (j.semantic or "") in HOLD_SPINE]
    for joint in spine:
        q = rotations[:, joint]
        q = np.where((q @ q[0])[:, None] < 0, -q, q)
        mean = quat_normalize(q.mean(axis=0))
        rotations[:, joint] = quat_slerp(np.repeat(mean[None], len(q), axis=0), q, HOLD_SPINE_SWING)
    return _clip(body, rotations, body.root_translation)


HOLD_SPINE = ("spine_01", "spine_02", "chest", "neck", "head")
HOLD_SPINE_SWING = 0.3


def subject_caption(word: str, family: str, recipe: Recipe, params: dict) -> str:
    """The canonical caption with the body's own word as subject ("A crocodile turns around, turning left.")."""
    text = caption(family, recipe, params)
    subject = recipe.subject or T.FAMILY_SUBJECT.get(family, "A creature")
    article = "An " if word[:1] in "aeiou" else "A "
    return text.replace(subject, article + word, 1)


def persona_captions(family: str, recipe: Recipe, params: dict, body: str, key: str) -> list[str]:
    """Who moves so (data plan 11B D7.4): the archetypes this rig's body can be, among the recipe's personas, at most
    two. "An ogre lumbers forward." Gendered words only on a woman's body."""
    from ..curation import archetypes as A
    from .rigs import BODY_SEX

    if not recipe.personas:
        return []
    if family == "humanoid" and recipe.persona_any_body:   # the motion says who moves so, whatever the body
        names = list(recipe.personas[:2])
        names = names * 2 if len(names) == 1 else names
    elif family == "humanoid":                     # the body says which of the recipe's personas it can be
        if not body:
            return []
        names = [n for n in A.archetype_of_body(body) if n in recipe.personas][:2]
    else:                                          # the whole family is the persona (a floating humanoid is a spirit)
        names = [n for n in recipe.personas if A.lexicon()[n]["family"] == family][:2]
        names = names * 2 if len(names) == 1 else names          # one archetype: two of its words
    speed = ""
    if recipe.speed_words and "travel_h_s" in params and recipe.travel:
        low, high = recipe.travel
        third = (high - low) / 3
        speed = "slowly" if params["travel_h_s"] < low + third else "quickly" if params["travel_h_s"] > high - third else ""
    travels = travels_in_world(recipe, params)
    out = []
    for k, name in enumerate(names):
        verb, turned = turn_words(recipe, params)
        out.append(A.persona_caption(name, family, recipe.action, key=key, k=k, style=recipe.style, speed=speed,
                                     direction="forward" if travels else "", phrase=props_phrase(props_for_clip(recipe, params), recipe.verb),
                                     sex=BODY_SEX.get(body, ""), verb=verb, turn_deg=turned,
                                     own_verb=not (recipe.persona_any_body and k == 1)))
    return out


# --------------------------------------------------------------------------- the run


def rigs_for(family: str, count: int, first_seed: int = 100,
             subjects: tuple[str, ...] = ()) -> list[tuple[str, str, ArticulationSpec]]:
    """(rig id, split, spec): seeds from ``first_seed``, levels L1-L3 in turn; the last tenth each go to val and test."""
    levels = ("L1", "L2", "L3")
    out = []
    for n in range(count):
        seed = first_seed + n
        split = "test" if n >= count - max(1, count // 10) else "val" if n >= count - 2 * max(1, count // 10) else "train"
        if subjects:                                    # a named body per rig (a lizard, a crocodile)
            subject = subjects[n % len(subjects)]
            out.append((f"{family}-s{seed}-{levels[n % 3]}-{subject}", split,
                        make_rig(family, levels[n % 3], seed=seed, subject=subject)))
            continue
        if family == "humanoid":                        # D7: the body bank, so personas land on bodies that fit them
            from .rigs import BODY_BANK

            body = BODY_BANK[n % len(BODY_BANK)]
            out.append((f"{family}-s{seed}-{levels[n % 3]}-{body}", split,
                        make_rig(family, levels[n % 3], seed=seed, subject=body)))
            continue
        out.append((f"{family}-s{seed}-{levels[n % 3]}", split, make_rig(family, levels[n % 3], seed=seed)))
    return out


def body_of(rig_id: str) -> str:
    """The body-bank body in a humanoid rig id ("humanoid-s104-L2-ogre" -> "ogre"); "" for other families."""
    parts = rig_id.split("-")
    return parts[3] if len(parts) > 3 and parts[0] == "humanoid" else ""


def level_of(rig_id: str) -> str:
    """The rig's detail level ("arthropod-s112-L1" -> "L1")."""
    return next((part for part in rig_id.split("-") if len(part) == 2 and part[0] == "L" and part[1].isdigit()), "")


def cap_rows(out: Path, manifest: list[dict], rejected: list[dict]) -> list[dict]:
    """D2.1's action cap (8.7, ``profile_d21.cap_actions``, the same rule and order) on the train rows: a cut row's
    files are deleted and it is recorded as a rejection, so the set passes the shared verifier."""
    from types import SimpleNamespace

    proxies = [SimpleNamespace(split=r["split"], action=r["action"], row_id=r["row_id"], take=SimpleNamespace(take_id=r["take_id"]),
                               row=r) for r in manifest]
    kept, cut = P.cap_actions(proxies)
    by_id = {r["row_id"]: r for r in manifest}
    for item in cut:
        path = out / by_id[item["row_id"]]["file"]
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
        rejected.append({"id": item["row_id"], "action": item["action"], "rig": by_id[item["row_id"]]["rig_id"],
                         "reasons": [item["reason"]], "params": by_id[item["row_id"]]["lineage"]["params"]})
    order = {r["row_id"]: n for n, r in enumerate(manifest)}
    return sorted((p.row for p in kept), key=lambda r: order[r["row_id"]])


def motion_fingerprint(clip: MotionClip) -> str:
    """A hash of a window's motion (rotations and root path, to 4 decimals): two variants with the same one are one clip."""
    digest = hashlib.sha256()
    digest.update(np.round(clip.rotations.astype(np.float64), 4).astype(np.float32).tobytes())
    digest.update(np.round(clip.root_translation.astype(np.float64), 4).astype(np.float32).tobytes())
    return digest.hexdigest()


def run(out: Path, family: str, *, rigs: int = 30, per_rig: int = 2, seed: int = 7, actions: list[str] | None = None,
        reference_dir: Path | None = None, log=print, recipes: dict[str, Recipe] | None = None,
        reference_key: str | None = None, subjects: tuple[str, ...] = (), first_seed: int = 100,
        references: dict[str, dict] | None = None, rights: dict | None = None) -> dict:
    """``references``: reference rigs built by the caller (100STYLE crops for the kaiju's styles) instead of the
    family's Mesh2Motion exports. ``rights``: the rows' rights when the motion is not Mesh2Motion's (source id,
    licence, terms and attribution of the reference data; the item id is the row's)."""
    import shutil

    out = Path(out)
    stale = out / "accepted" / family
    if stale.exists():                                          # a run replaces the family's earlier accepted clips
        shutil.rmtree(stale)
    if references is None:
        references = load_family_references(reference_key or family, Path(reference_dir) if reference_dir else out / "reference")
    chosen = recipes if recipes is not None else RECIPES[family]
    recipes = {k: r for k, r in chosen.items() if not actions or k in actions or r.action in actions}
    rng = np.random.default_rng(seed)
    manifest, rejected, counts = [], [], {}
    seen_motion: dict[tuple[str, str], str] = {}                # (rig, motion hash) -> the row that has it (9 December)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for rig_id, split, spec in rigs_for(family, rigs, first_seed, subjects):
        splits[split].append(f"d6-v3:{rig_id}")
        on_rig: dict[str, MotionClip] = {}
        body = body_of(rig_id)
        for key, recipe in recipes.items():
            action = recipe.action
            if recipe.bodies and body not in recipe.bodies:
                continue
            if recipe.levels and level_of(rig_id) not in recipe.levels:
                continue
            for k in range(per_rig):
                clip_id = f"{rig_id}-{key}-{k}"
                try:
                    clip, params = make_variant(recipe, references, spec, family, rng, on_rig)
                    ok, reasons, numbers = accept(recipe, spec, clip, family, params)
                except Exception as error:                      # a failed variant is a rejection with its reason
                    ok, reasons, numbers, params = False, [f"error: {type(error).__name__}: {str(error)[:160]}"], {}, {}
                cell = counts.setdefault(key, {"accepted": 0, "rejected": 0})
                fingerprint = motion_fingerprint(clip) if ok else ""
                if ok and (rig_id, fingerprint) in seen_motion:
                    # The data audit, 9 December: two retimes that round to the same frame count, with a tail sway that a
                    # tail-less rig ignores, were the same clip twice (5 pairs). A repeat is not a variant.
                    ok, reasons = False, [f"same motion as {seen_motion[rig_id, fingerprint]}"]
                if not ok:
                    cell["rejected"] += 1
                    rejected.append({"id": clip_id, "action": action, "rig": rig_id, "reasons": reasons, "params": params})
                    continue
                cell["accepted"] += 1
                seen_motion[rig_id, fingerprint] = clip_id
                text = caption(family, recipe, params)
                path = out / "accepted" / family / action / f"{clip_id}.npz"
                sha = _write(path, spec, clip, family, action, clip_id, rig_id, split, text)
                meta = {"id": clip_id, "family": family, "action": action, "rig": rig_id, "split": split, "caption": text,
                        "params": params, "measurements": numbers, "recipe": asdict(recipe),
                        "licence": (rights or {}).get("licence", LICENCE),
                        "reference_source_sha256": {k: r["source_sha256"] for k, r in references.items()}}
                path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
                row = _row(out, path, sha, family, action, clip_id, rig_id, split, text, params, numbers)
                if rights:
                    row["rights"] = {**rights, "item_id": clip_id}
                row["motion_sha256"] = fingerprint
                if subjects:                               # the named body is also said: "A lizard walks forward."
                    word = rig_id.rsplit("-", 1)[-1]
                    row["text"]["persona_captions"] = [subject_caption(word, family, recipe, params)]
                if family in CHARACTER_FAMILIES:            # D7's character fields (data plan 11B D7.8)
                    fields = character_fields(family, recipe, params, body, spec, clip, clip_id)
                    row["text"]["persona_captions"] = fields.pop("persona_captions")
                    row["measurements"]["qualities"] = fields.pop("qualities")
                    row.update(fields)
                manifest.append(row)
        log(f"{rig_id} ({split}): {sum(c['accepted'] for c in counts.values())} accepted so far")
    manifest = cap_rows(out, manifest, rejected)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest), encoding="utf-8")
    (out / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejected), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps({**splits, "version": "d6-v3-rig-holdout"}, indent=1), encoding="utf-8")
    reasons: dict[str, int] = {}
    for r in rejected:
        for reason in r["reasons"]:
            key = reason.split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    summary = {"family": family, "rigs": rigs, "per_rig": per_rig, "seed": seed, "counts": counts,
               "accepted": len(manifest), "rejected": len(rejected), "rejection_reasons": reasons,
               "references": [r["rig"] for r in references.values()], "licence": LICENCE}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    status = out / "status.json"
    if not status.exists():
        status.write_text(json.dumps({"status": "needs_curation", "dataset_version": "d6-v3",
                                      "open_items": ["reviewer look at review/", "owner board"]}, indent=1), encoding="utf-8")
    return summary


def at_origin(spec: ArticulationSpec, clip: MotionClip) -> tuple[MotionClip, np.ndarray]:
    """The window moved so its root is over the origin at frame 0, as every D2.1 window is; and that move as a 4x4.

    The heading is kept: Forge rigs face -Y at rest and every recipe starts from that heading. D2.1's creature facing
    (head minus root) would turn a window whose head is turned or whose body is coiled at frame 0."""
    root = next(n for n, j in enumerate(spec.joints) if j.parent_id is None)
    first = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[:1],
                       root_translation=clip.root_translation[:1])
    shift = joint_positions(clip_world(spec, first))[0, root, :2].copy()
    root_t = clip.root_translation.copy()
    root_t[:, :2] -= shift
    transform = np.eye(4)
    transform[:2, 3] = -shift
    return _clip(clip, clip.rotations, root_t), transform


def _write(path: Path, spec: ArticulationSpec, clip: MotionClip, family: str, action: str, clip_id: str, rig_id: str,
           split: str, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    clip, transform = at_origin(spec, clip)
    np.savez_compressed(path, spec_json=np.array(spec.model_dump_json()), joint_ids=np.array(clip.joint_ids),
                        rotations=clip.rotations.astype(np.float32), root_translation=clip.root_translation.astype(np.float32),
                        fps=np.array(FPS, np.float32), start_frame=np.array(0, np.int32), end_frame=np.array(clip.frames, np.int32),
                        rest_height=np.array(body_scale(spec), np.float32), action=np.array(action), family=np.array(family),
                        row_id=np.array(clip_id), group_id=np.array(f"d6-v3:{rig_id}"), split=np.array(split),
                        source_id=np.array("d6-v3"), take_id=np.array(clip_id), caption=np.array(text),
                        transform=transform.astype(np.float32))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(out: Path, path: Path, sha: str, family: str, action: str, clip_id: str, rig_id: str, split: str, text: str,
         params: dict, numbers: dict) -> dict:
    return {
        "profile": "d6-v3", "row_id": clip_id, "window_id": clip_id, "action": action, "compat_action": action,
        "secondary": [], "style": params.get("style", "neutral"), "family": family,
        "in_place": not (params.get("travel_h_s") or params.get("source_travel_h_s")),
        "tier": T.tier_of(family, action), "source_id": "d6-v3", "take_id": clip_id, "performer_id": rig_id,
        "rig_id": rig_id, "group_id": f"d6-v3:{rig_id}", "split": split, "subset": "standard",
        "rights": {"source_id": "d6-v3", "licence": LICENCE, "bucket": "commercial",
                   "terms_url": "https://github.com/Mesh2Motion/mesh2motion-assets/blob/main/LICENSE",
                   "attribution": "Motion derived from Mesh2Motion (CC0)", "item_id": clip_id},
        "text": {"caption_canonical": text, "caption_original": text, "caption_detailed": None, "caption_ai": None},
        "measurements": numbers, "flags": {"visual_required": True, "review": [], "derived": True, "synthetic": True},
        "lineage": {"derived": True, "parent_row_id": None, "reference": params.get("reference"), "params": params,
                    "generator": "synth.v3"},
        "window": {"start_frame": 0, "end_frame": WINDOW, "frames": WINDOW, "fps": FPS},
        "file": path.relative_to(out).as_posix(), "file_sha256": sha,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.synth.v3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", default="dragon", choices=sorted(RECIPES))
    parser.add_argument("--rigs", type=int, default=30)
    parser.add_argument("--per-rig", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--actions", default="")
    parser.add_argument("--reference-dir", type=Path, help="where the Blender exports of the reference rigs are kept")
    args = parser.parse_args(argv)
    summary = run(args.out, args.family, rigs=args.rigs, per_rig=args.per_rig, seed=args.seed,
                  actions=[a for a in args.actions.split(",") if a] or None, reference_dir=args.reference_dir)
    print(json.dumps({k: summary[k] for k in ("accepted", "rejected", "counts", "rejection_reasons")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
