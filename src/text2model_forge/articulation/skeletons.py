"""Named skeleton vocabulary and family templates at three detail levels (plan §4 F2).

Every joint has a semantic name and a short description so a request ("open three fingers",
"flap the left wing") can be mapped to joints, and so learned models can embed the names.

* L1 — coarse limbs.
* L2 — game standard: fingers, toes, jaw, ears.
* L3 — fine: twist bones, metacarpals, eyes, longer chains.

Coordinates follow Blender's convention: +Z up, the character faces -Y, its left side is +X.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .contracts import ArticulationSpec, Joint

LEVELS = ("L1", "L2", "L3")
FAMILIES = ("humanoid", "quadruped", "dragon", "bird", "serpent", "arthropod", "marine", "kaiju", "floating",
            "mechanical")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class JointDef:
    name: str
    parent: str | None
    description: str
    group: str
    side: str = "c"
    level: str = "L1"
    kind: str = "ball"                   # ball | revolute | fixed
    hinge: str | None = None             # how a revolute axis is derived at fit time
    swing_deg: float = 60.0
    twist_deg: tuple[float, float] = (-30.0, 30.0)
    hinge_deg: tuple[float, float] = (0.0, 150.0)
    effector: str | None = None          # foot | hand | head | wing_tip | tail_tip | paw | digit_tip
    mass: float = 0.0                    # share of body mass, for centre-of-mass estimates


def _level_rank(level: str) -> int:
    return LEVELS.index(level)


def _sided(defs: list[JointDef], side: str) -> list[JointDef]:
    out = []
    for d in defs:
        name = f"{d.name}_{side}"
        parent = d.parent if d.parent is None or not d.parent.endswith("_X") else f"{d.parent[:-2]}_{side}"
        out.append(JointDef(name=name, parent=parent, description=d.description.replace("{side}", "left" if side == "l" else "right"),
                            group=f"{d.group}_{side}", side=side, level=d.level, kind=d.kind, hinge=d.hinge,
                            swing_deg=d.swing_deg, twist_deg=d.twist_deg, hinge_deg=d.hinge_deg, effector=d.effector,
                            mass=d.mass))
    return out


def _chain(prefix: str, parent: str, count: int, group: str, description: str, level: str = "L1",
           swing: float = 25.0, effector: str | None = None, mass: float = 0.0) -> list[JointDef]:
    defs = []
    previous = parent
    for index in range(1, count + 1):
        name = f"{prefix}_{index:02d}"
        defs.append(JointDef(name=name, parent=previous, description=f"{description}, segment {index} of {count}",
                             group=group, level=level, swing_deg=swing, twist_deg=(-15, 15),
                             effector=effector if index == count else None, mass=mass / count))
        previous = name
    return defs


def _hand(parent_name: str, level: str) -> list[JointDef]:
    """Finger chains for one hand template (names end in _X, replaced per side)."""
    defs: list[JointDef] = []
    for finger in FINGERS:
        root = parent_name
        if level == "L3" and finger != "thumb":
            meta = f"{finger}_meta_X"
            defs.append(JointDef(name=f"{finger}_meta", parent=parent_name, description=f"{{side}} hand, {finger} metacarpal",
                                 group="hand", level="L3", swing_deg=8, twist_deg=(-5, 5)))
            root = meta
        for segment in (1, 2, 3):
            hinge = segment > 1 or finger != "thumb"
            defs.append(JointDef(
                name=f"{finger}_{segment:02d}", parent=root if segment == 1 else f"{finger}_{segment - 1:02d}_X",
                description=f"{{side}} hand, {finger} finger, {('base', 'middle', 'tip')[segment - 1]} joint",
                group="hand", level="L2", kind="revolute" if hinge and segment > 1 else "ball",
                hinge="finger" if hinge and segment > 1 else None, swing_deg=50 if segment == 1 else 0,
                twist_deg=(-10, 10), hinge_deg=(-10.0, 100.0), effector="digit_tip" if segment == 3 else None))
    return defs


def _humanoid(level: str) -> list[JointDef]:
    defs = [
        JointDef("pelvis", None, "hips, root of the body", "spine", mass=0.14),
        JointDef("spine_01", "pelvis", "lower back", "spine", swing_deg=30, mass=0.08),
        JointDef("spine_02", "spine_01", "middle back", "spine", swing_deg=25, mass=0.1),
        JointDef("chest", "spine_02", "upper back and chest", "spine", swing_deg=25, mass=0.12),
        JointDef("neck", "chest", "neck", "head", swing_deg=45, mass=0.02),
        JointDef("head", "neck", "head", "head", swing_deg=45, effector="head", mass=0.07),
        JointDef("jaw", "head", "lower jaw", "head", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 35.0)),
        JointDef("eye_l", "head", "left eye", "head", side="l", level="L3", swing_deg=35),
        JointDef("eye_r", "head", "right eye", "head", side="r", level="L3", swing_deg=35),
    ]
    arm = [
        JointDef("clavicle", "chest", "{side} collarbone", "arm", swing_deg=20, mass=0.01),
        JointDef("upper_arm", "clavicle_X", "{side} shoulder and upper arm", "arm", swing_deg=110, twist_deg=(-80, 80), mass=0.028),
        JointDef("upper_arm_twist", "upper_arm_X", "{side} upper arm twist", "arm", level="L3", swing_deg=1, twist_deg=(-60, 60)),
        JointDef("lower_arm", "upper_arm_X", "{side} elbow and forearm", "arm", kind="revolute", hinge="limb", hinge_deg=(0.0, 150.0), mass=0.016),
        JointDef("lower_arm_twist", "lower_arm_X", "{side} forearm twist", "arm", level="L3", swing_deg=1, twist_deg=(-80, 80)),
        JointDef("hand", "lower_arm_X", "{side} wrist and hand", "arm", swing_deg=70, twist_deg=(-40, 40), effector="hand", mass=0.006),
    ]
    leg = [
        JointDef("thigh", "pelvis", "{side} hip and thigh", "leg", swing_deg=100, twist_deg=(-45, 45), mass=0.1),
        JointDef("thigh_twist", "thigh_X", "{side} thigh twist", "leg", level="L3", swing_deg=1, twist_deg=(-40, 40)),
        JointDef("calf", "thigh_X", "{side} knee and shin", "leg", kind="revolute", hinge="knee", hinge_deg=(0.0, 150.0), mass=0.045),
        JointDef("foot", "calf_X", "{side} ankle and foot", "leg", swing_deg=45, twist_deg=(-25, 25), effector="foot", mass=0.015),
        JointDef("toe", "foot_X", "{side} toes", "leg", level="L2", kind="revolute", hinge="lateral", hinge_deg=(-40.0, 60.0)),
    ]
    hand = _hand("hand_X", level)
    for side in ("l", "r"):
        defs += _sided(arm, side) + _sided(leg, side) + _sided(hand, side)
    return defs


def _quadruped(level: str, *, tail: int, neck: int, ears: bool = True) -> list[JointDef]:
    defs = [
        JointDef("pelvis", None, "hips, root of the body", "spine", mass=0.15),
        JointDef("spine_01", "pelvis", "lower back", "spine", swing_deg=20, mass=0.12),
        JointDef("spine_02", "spine_01", "middle back", "spine", swing_deg=20, mass=0.12),
        JointDef("chest", "spine_02", "chest and shoulders", "spine", swing_deg=20, mass=0.15),
    ]
    defs += _chain("neck", "chest", neck, "neck", "neck", swing=30, mass=0.05)
    defs += [JointDef("head", f"neck_{neck:02d}", "head", "head", swing_deg=40, effector="head", mass=0.06),
             JointDef("jaw", "head", "lower jaw", "head", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 50.0))]
    if ears:
        defs += [JointDef("ear_l", "head", "left ear", "head", side="l", level="L2", swing_deg=40),
                 JointDef("ear_r", "head", "right ear", "head", side="r", level="L2", swing_deg=40)]
    defs += _chain("tail", "pelvis", tail, "tail", "tail", swing=30, effector="tail_tip", mass=0.03)
    # Zigzag leg hinges (reviewer, 5 December, data-curation-plan 11A item 10): a hinge's angle turns the bone below
    # it backward when positive (about +X for a standing leg). Stifle flexion is positive (the hock moves back and
    # up), hock and front-elbow flexion negative (the paw folds forward). The ranges were reversed before: 10 degrees
    # of natural flexion and up to 140 the other way. Values from canine goniometry against the rest pose.
    front = [
        JointDef("front_shoulder", "chest", "{side} front shoulder blade", "front_leg", swing_deg=25, mass=0.02),
        JointDef("front_upper_leg", "front_shoulder_X", "{side} front upper leg", "front_leg", swing_deg=70, mass=0.03),
        JointDef("front_lower_leg", "front_upper_leg_X", "{side} front elbow and forearm", "front_leg", kind="revolute", hinge="knee", hinge_deg=(-140.0, 10.0), mass=0.015),
        JointDef("front_foot", "front_lower_leg_X", "{side} front wrist and paw", "front_leg", swing_deg=50, effector="paw", mass=0.005),
        JointDef("front_toe", "front_foot_X", "{side} front toes or claws", "front_leg", level="L2", kind="revolute", hinge="lateral", hinge_deg=(-40.0, 60.0)),
    ]
    back = [
        JointDef("back_thigh", "pelvis", "{side} hind hip and thigh", "back_leg", swing_deg=70, mass=0.04),
        JointDef("back_calf", "back_thigh_X", "{side} hind knee and shin", "back_leg", kind="revolute", hinge="knee", hinge_deg=(-20.0, 100.0), mass=0.02),
        JointDef("back_foot", "back_calf_X", "{side} hind hock and foot", "back_leg", kind="revolute", hinge="knee", hinge_deg=(-95.0, 30.0), effector="paw", mass=0.008),
        JointDef("back_toe", "back_foot_X", "{side} hind toes or claws", "back_leg", level="L2", kind="revolute", hinge="lateral", hinge_deg=(-40.0, 60.0)),
    ]
    for side in ("l", "r"):
        defs += _sided(front, side) + _sided(back, side)
    return defs


def _wing(level: str, digits: int, membrane: bool) -> list[JointDef]:
    defs = [
        JointDef("wing_shoulder", "chest", "{side} wing shoulder", "wing", swing_deg=40, mass=0.01),
        JointDef("wing_upper", "wing_shoulder_X", "{side} wing upper arm", "wing", swing_deg=110, twist_deg=(-60, 60), mass=0.02),
        JointDef("wing_fore", "wing_upper_X", "{side} wing elbow and forearm", "wing", kind="revolute", hinge="limb", hinge_deg=(0.0, 150.0), mass=0.01),
        JointDef("wing_hand", "wing_fore_X", "{side} wing wrist", "wing", swing_deg=80, effector="wing_tip" if not membrane else None, mass=0.004),
    ]
    if membrane:
        for digit in range(1, digits + 1):
            defs.append(JointDef(f"wing_digit_{digit}_01", "wing_hand_X", f"{{side}} wing finger {digit}, base (holds the membrane)",
                                 "wing", level="L1", swing_deg=40))
            defs.append(JointDef(f"wing_digit_{digit}_02", f"wing_digit_{digit}_01_X", f"{{side}} wing finger {digit}, tip",
                                 "wing", level="L2", kind="revolute", hinge="finger", hinge_deg=(-20.0, 80.0),
                                 effector="wing_tip" if digit == 1 else None))
    elif level != "L1":
        defs.append(JointDef("wing_tip", "wing_hand_X", "{side} wing tip feathers", "wing", level="L2", swing_deg=30, effector="wing_tip"))
    return defs


def template(family: str, level: str = "L2", *, tail_segments: int | None = None, neck_segments: int | None = None,
             spine_segments: int = 16, leg_pairs: int = 4, wing_digits: int = 4) -> list[JointDef]:
    """Joint definitions for a family at a detail level, parents before children."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; use one of {FAMILIES} or a discovered skeleton")
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    if family == "humanoid":
        defs = _humanoid(level)
    elif family == "quadruped":
        defs = _quadruped(level, tail=tail_segments or (4 if level == "L1" else 6), neck=neck_segments or 2)
    elif family == "dragon":
        defs = _quadruped(level, tail=tail_segments or (6 if level == "L1" else 10), neck=neck_segments or 4, ears=False)
        for side in ("l", "r"):
            defs += _sided(_wing(level, wing_digits, membrane=True), side)
    elif family == "bird":
        defs = [
            JointDef("pelvis", None, "hips, root of the body", "spine", mass=0.3),
            JointDef("chest", "pelvis", "chest", "spine", swing_deg=15, mass=0.3),
        ]
        defs += _chain("neck", "chest", neck_segments or 4, "neck", "neck", swing=35, mass=0.05)
        defs += [JointDef("head", f"neck_{(neck_segments or 4):02d}", "head", "head", swing_deg=50, effector="head", mass=0.05),
                 JointDef("jaw", "head", "lower beak", "head", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 40.0))]
        defs += _chain("tail", "pelvis", tail_segments or 2, "tail", "tail feathers", swing=30, effector="tail_tip", mass=0.02)
        leg = [
            JointDef("thigh", "pelvis", "{side} thigh", "leg", swing_deg=60, mass=0.05),
            # Knee flexion positive, intertarsal flexion negative (a perched bird folds it almost flat); see _quadruped.
            JointDef("calf", "thigh_X", "{side} knee and drumstick", "leg", kind="revolute", hinge="knee", hinge_deg=(-20.0, 110.0), mass=0.02),
            JointDef("foot", "calf_X", "{side} ankle and foot", "leg", kind="revolute", hinge="knee", hinge_deg=(-120.0, 30.0), effector="foot", mass=0.005),
            JointDef("toe", "foot_X", "{side} toes", "leg", level="L2", kind="revolute", hinge="lateral", hinge_deg=(-60.0, 60.0)),
        ]
        for side in ("l", "r"):
            defs += _sided(_wing(level, 0, membrane=False), side) + _sided(leg, side)
    elif family == "serpent":
        defs = [JointDef("pelvis", None, "body root, mid-body", "spine", mass=0.0)]
        count = spine_segments if level != "L1" else max(spine_segments // 2, 6)
        defs += _chain("spine", "pelvis", count, "spine", "body", swing=25, effector="tail_tip", mass=0.9)
        defs += _chain("neck", "pelvis", 3, "neck", "front body", swing=30, mass=0.05)
        defs += [JointDef("head", "neck_03", "head", "head", swing_deg=40, effector="head", mass=0.05),
                 JointDef("jaw", "head", "lower jaw", "head", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 90.0))]
    elif family == "arthropod":
        defs = [JointDef("pelvis", None, "body root, thorax", "spine", mass=0.5),
                JointDef("head", "pelvis", "head", "head", swing_deg=25, effector="head", mass=0.1),
                JointDef("abdomen", "pelvis", "abdomen", "spine", swing_deg=25, mass=0.3),
                JointDef("mandible_l", "head", "left mandible or fang", "head", side="l", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 45.0)),
                JointDef("mandible_r", "head", "right mandible or fang", "head", side="r", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 45.0))]
        segments = ("coxa", "femur", "tibia", "tarsus")
        for pair in range(1, leg_pairs + 1):
            leg = []
            for index, segment in enumerate(segments):
                if segment == "tarsus" and level == "L1":
                    continue
                leg.append(JointDef(f"leg_{pair}_{segment}", "pelvis" if index == 0 else f"leg_{pair}_{segments[index - 1]}_X",
                                    f"{{side}} leg {pair}, {segment}", f"leg_{pair}", swing_deg=50 if index == 0 else 0,
                                    kind="ball" if index == 0 else "revolute", hinge=None if index == 0 else "knee",
                                    hinge_deg=(-90.0, 90.0), effector="foot" if segment == ("tibia" if level == "L1" else "tarsus") else None,
                                    mass=0.1 / leg_pairs / 4))
            for side in ("l", "r"):
                defs += _sided(leg, side)
    elif family == "marine":
        # A fish or shark: the root sits behind the head, and one body-and-tail chain runs back to the tail fin. It
        # has the same segments at every level, since the chain is most of the body. Pectoral fins hang from the
        # first segment; pelvic fins (L2) hang from the middle.
        count = tail_segments or 8
        defs = [JointDef("pelvis", None, "body root, behind the head", "spine", mass=0.3),
                JointDef("head", "pelvis", "head", "head", swing_deg=20, effector="head", mass=0.15),
                JointDef("jaw", "head", "lower jaw", "head", level="L2", kind="revolute", hinge="lateral", hinge_deg=(0.0, 60.0))]
        defs += _chain("tail", "pelvis", count, "tail", "body and tail", swing=25, effector="tail_tip", mass=0.55)
        fins = [JointDef("fin_front", "tail_01", "{side} pectoral fin", "fin", swing_deg=50, mass=0.01),
                JointDef("fin_front_tip", "fin_front_X", "{side} pectoral fin tip", "fin", level="L2", swing_deg=40),
                JointDef("fin_back", f"tail_{max(count // 2, 1):02d}", "{side} pelvic fin", "fin", level="L2", swing_deg=40),
                JointDef("fin_back_tip", "fin_back_X", "{side} pelvic fin tip", "fin", level="L3", swing_deg=30)]
        for side in ("l", "r"):
            defs += _sided(fins, side)
    elif family == "kaiju":
        # Two legs and a heavy tail (kaiju, lizardfolk, raptor-like monsters; 7 December): the spine leans forward
        # over the hips and the tail balances it. The legs fold as a bird's do, knee forward and hock back, with a long
        # foot bone between the hock and the foot that stands on the ground.
        neck = neck_segments or 2
        defs = [JointDef("pelvis", None, "hips, root of the body", "spine", mass=0.16),
                JointDef("spine_01", "pelvis", "lower back", "spine", swing_deg=25, mass=0.1),
                JointDef("spine_02", "spine_01", "middle back", "spine", swing_deg=25, mass=0.1),
                JointDef("chest", "spine_02", "upper back and chest", "spine", swing_deg=25, mass=0.12)]
        defs += _chain("neck", "chest", neck, "neck", "neck", swing=35, mass=0.04)
        defs += [JointDef("head", f"neck_{neck:02d}", "head", "head", swing_deg=45, effector="head", mass=0.06),
                 JointDef("jaw", "head", "lower jaw", "head", level="L2", kind="revolute", hinge="lateral",
                          hinge_deg=(0.0, 50.0))]
        defs += _chain("tail", "pelvis", tail_segments or (6 if level == "L1" else 8), "tail", "tail", swing=30,
                       effector="tail_tip", mass=0.2)
        arm = [JointDef("clavicle", "chest", "{side} shoulder", "arm", swing_deg=20, mass=0.01),
               JointDef("upper_arm", "clavicle_X", "{side} upper arm", "arm", swing_deg=100, twist_deg=(-70, 70), mass=0.02),
               JointDef("lower_arm", "upper_arm_X", "{side} elbow and forearm", "arm", kind="revolute", hinge="limb",
                        hinge_deg=(0.0, 150.0), mass=0.01),
               JointDef("hand", "lower_arm_X", "{side} wrist and claws", "arm", swing_deg=60, effector="hand", mass=0.004)]
        # Hinge signs as _quadruped's hind leg: knee flexion positive, hock flexion negative.
        leg = [JointDef("thigh", "pelvis", "{side} hip and thigh", "leg", swing_deg=80, twist_deg=(-35, 35), mass=0.08),
               JointDef("calf", "thigh_X", "{side} knee and shin", "leg", kind="revolute", hinge="knee",
                        hinge_deg=(-30.0, 130.0), mass=0.035),
               JointDef("ankle", "calf_X", "{side} hock and long foot bone", "leg", kind="revolute", hinge="knee",
                        hinge_deg=(-130.0, 40.0), mass=0.015),
               JointDef("foot", "ankle_X", "{side} foot", "leg", swing_deg=45, effector="foot", mass=0.008),
               JointDef("toe", "foot_X", "{side} toes and claws", "leg", level="L2", kind="revolute", hinge="lateral",
                        hinge_deg=(-40.0, 60.0))]
        for side in ("l", "r"):
            defs += _sided(arm, side) + _sided(leg, side)
    elif family == "floating":
        # A floating humanoid (djinn, genie, ghost, wraith; 7 December): a humanoid from the hips up, and below the hips a
        # tail of smoke or cloth instead of legs.
        defs = [d for d in _humanoid(level) if d.group not in ("leg_l", "leg_r")]
        defs += _chain("tail", "pelvis", tail_segments or 6, "tail", "lower body of smoke or cloth", swing=35,
                       effector="tail_tip", mass=0.1)
    else:  # mechanical: a base only; parts are discovered
        defs = [JointDef("base", None, "fixed base of the object", "base", kind="fixed", mass=1.0)]
    rank = _level_rank(level)
    keep = [d for d in defs if _level_rank(d.level) <= rank]
    names = {d.name for d in keep}
    return [d for d in keep if d.parent is None or d.parent in names]


def vocabulary() -> dict[str, str]:
    """Every semantic joint name known to the templates, with its description."""
    names: dict[str, str] = {}
    for family in FAMILIES:
        for d in template(family, "L3"):
            names.setdefault(re.sub(r"_\d\d$", "_NN", d.name) if family in {"serpent"} else d.name, d.description)
    return names


# ---------------------------------------------------------------------------------------------
# Detail level from the request


_L3_WORDS = re.compile(r"\b(knuckles?|phalan\w*|metacarp\w*|eyes?|eyeballs?|blink\w*|forearm twist|wrist roll|"
                       r"individual toes?|lips?)\b", re.I)
_L2_WORDS = re.compile(r"\b(fingers?|thumbs?|index|pinky|pinkie|fists?|grips?|gripping|claws?|toes?|jaws?|bites?|biting|"
                       r"mouth|ears?|open (the |its |his |her |their )?hands?|point(s|ing)?)\b", re.I)


def required_level(request: str) -> str:
    """The lowest detail level that can satisfy a request's words."""
    if _L3_WORDS.search(request):
        return "L3"
    if _L2_WORDS.search(request):
        return "L2"
    return "L1"


# ---------------------------------------------------------------------------------------------
# Normalising bone names of existing rigs (data pipeline and imported assets)


_PREFIX = re.compile(r"^(mixamorig\d*|def|org|mch|bip0?1|cc_base|valvebiped\.bip01|valvebiped|bone)[_:.\s-]*", re.I)

# Rule 1.1 (no Mixamo data) read from bone names. A "mixamo" substring is not enough: many rigs keep Mixamo's bone names
# with the prefix stripped and an export suffix added ("Hips_01", "LeftHandThumb4_017"); 2,452 Articulation-XL items in
# D4 (10 December) and more without the prefix. A rig is Mixamo-type when, after its namespace and trailing export
# suffixes are stripped, it has the HumanIK core and a name only Mixamo's skeleton adds to it. CMU-skeleton rigs
# (LHipJoint, LowerBack, LeftFingerBase) share the core but none of those names. HumanIK rigs made by hand with Mixamo's
# full naming are refused too: the rule errs towards leaving data out.
_EXPORT_SUFFIX = re.compile(r"(_\d+)+$|_armature$|_cop_rig$|\.\d+$", re.I)
_HUMANIK_CORE = frozenset({"hips", "leftupleg", "leftforearm"})
_MIXAMO_ONLY = frozenset({"headtop_end", "lefttoe_end", "righttoe_end", "lefthandmiddle1", "righthandmiddle1",
                          "lefthandthumb4", "lefthandindex4", "lefteye", "righteye"})


def _bare_bone_name(name: str) -> str:
    name = str(name).split(":")[-1].split("|")[-1]
    for _ in range(3):
        name = _EXPORT_SUFFIX.sub("", name)
    return name.lower()


def mixamo_skeleton(names) -> bool:
    """Whether bone names show a Mixamo rig: the word itself, or Mixamo's own naming with the prefix stripped."""
    names = [str(n) for n in names]
    if any("mixamo" in n.lower() for n in names):
        return True
    bare = {_bare_bone_name(n) for n in names}
    if not _HUMANIK_CORE <= bare:
        return False
    if bare & _MIXAMO_ONLY:
        return True
    return "spine2" in bare and any(b.startswith(("lefthandthumb", "lefthandindex")) for b in bare)


_BONE_RULES: list[tuple[re.Pattern, str, bool]] = [
    (re.compile(r"hips?|pelvis|root_?hip", re.I), "pelvis", False),
    (re.compile(r"^spine$|spine_0?1$|lowerback|abdomen", re.I), "spine_01", False),
    (re.compile(r"spine1$|spine_0?2$|middleback", re.I), "spine_02", False),
    (re.compile(r"spine2$|spine3$|spine_0?3$|chest|upperchest|upperback|thorax", re.I), "chest", False),
    (re.compile(r"neck", re.I), "neck", False),
    (re.compile(r"head(?!.*(end|top))", re.I), "head", False),
    (re.compile(r"jaw", re.I), "jaw", False),
    (re.compile(r"eye", re.I), "eye", True),
    (re.compile(r"clavicle|collar|shoulder(?!.*blade)", re.I), "clavicle", True),
    (re.compile(r"fore_?arm|lower_?arm|elbow|radius|ulna", re.I), "lower_arm", True),
    (re.compile(r"upper_?arm|^arm$|^arm\d*$|humerus", re.I), "upper_arm", True),
    (re.compile(r"thumb_?0?1|thumb1|thumbproximal", re.I), "thumb_01", True),
    (re.compile(r"thumb_?0?2|thumb2|thumbintermediate", re.I), "thumb_02", True),
    (re.compile(r"thumb_?0?3|thumb3|thumbdistal", re.I), "thumb_03", True),
    (re.compile(r"index_?0?1|index1|indexproximal", re.I), "index_01", True),
    (re.compile(r"index_?0?2|index2|indexintermediate", re.I), "index_02", True),
    (re.compile(r"index_?0?3|index3|indexdistal", re.I), "index_03", True),
    (re.compile(r"middle_?0?1|middle1|middleproximal", re.I), "middle_01", True),
    (re.compile(r"middle_?0?2|middle2|middleintermediate", re.I), "middle_02", True),
    (re.compile(r"middle_?0?3|middle3|middledistal", re.I), "middle_03", True),
    (re.compile(r"ring_?0?1|ring1|ringproximal", re.I), "ring_01", True),
    (re.compile(r"ring_?0?2|ring2|ringintermediate", re.I), "ring_02", True),
    (re.compile(r"ring_?0?3|ring3|ringdistal", re.I), "ring_03", True),
    (re.compile(r"(pinky|little)_?0?1|(pinky|little)1|(pinky|little)proximal", re.I), "pinky_01", True),
    (re.compile(r"(pinky|little)_?0?2|(pinky|little)2|(pinky|little)intermediate", re.I), "pinky_02", True),
    (re.compile(r"(pinky|little)_?0?3|(pinky|little)3|(pinky|little)distal", re.I), "pinky_03", True),
    (re.compile(r"hand|wrist", re.I), "hand", True),
    (re.compile(r"up_?leg|thigh|femur|upperleg", re.I), "thigh", True),
    (re.compile(r"calf|shin|knee|lower_?leg|(?<!up)leg$|tibia|lowerleg", re.I), "calf", True),
    (re.compile(r"toe|ball", re.I), "toe", True),
    (re.compile(r"foot|ankle", re.I), "foot", True),
    (re.compile(r"tail", re.I), "tail", False),
    (re.compile(r"wing", re.I), "wing", True),
    (re.compile(r"(?<![a-z])ear", re.I), "ear", True),
]

# Secondary chains that indicate cloth, hair or strands rather than body.
AUX_CHAIN = re.compile(r"cape|cloak|robe|skirt|coat|scarf|cloth|banner|flag|tabard|loincloth|apron|sleeve|"
                       r"hair|ponytail|braid|tassel|ribbon|strap|rope|chain|whip|tentacle|feather|fur|beard|mane", re.I)


def bone_side(name: str) -> str:
    stripped = _PREFIX.sub("", name)
    low = stripped.lower()
    for word, side in (("left", "l"), ("right", "r")):
        if word in low:
            return side
    for letter, side in (("l", "l"), ("r", "r")):
        if re.search(rf"(^|[_.\s:-]){letter}($|[_.\s:-])", low) or re.search(rf"[._]{letter}$", low):
            return side
        if re.match(rf"{letter.upper()}(?=[A-Z])", stripped):
            return side
    return "c"


def normalize_bone_name(name: str) -> str | None:
    """Map a bone name from a common rig convention to the vocabulary, or None when unsure.

    Handles Mixamo, Unreal mannequin, Rigify DEF bones, Unity humanoid and CMU-style names.
    Ambiguous names return None; the data pipeline then asks the 9B as a text-only task.
    """
    if AUX_CHAIN.search(name):
        return None
    stripped = _PREFIX.sub("", name)
    side = bone_side(name)
    core = re.sub(r"left|right", "", stripped, flags=re.I)
    core = re.sub(r"(^|[_.\s:-])[lrLR]($|[_.\s:-])", "_", core)
    core = re.sub(r"^[LR](?=[A-Z])", "", core)
    core = re.sub(r"[._][lrLR]$", "", core).strip("_ .:-")
    for pattern, semantic, sided in _BONE_RULES:
        if pattern.search(core):
            if sided:
                return f"{semantic}_{side}" if side in {"l", "r"} else None
            return semantic
    return None


# ---------------------------------------------------------------------------------------------
# Fitting a template to landmark positions


@dataclass
class FitReport:
    placed: dict[str, str] = field(default_factory=dict)      # joint -> observed | interpolated | default
    missing_required: list[str] = field(default_factory=list)
    level: str = "L1"
    notes: list[str] = field(default_factory=list)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def fit_template(defs: list[JointDef], landmarks: dict[str, np.ndarray], *, source_sha256: str, family: str,
                 level: str, confidences: dict[str, float] | None = None,
                 forward: tuple[float, float, float] = (0.0, -1.0, 0.0),
                 evidence: dict[str, list[str]] | None = None) -> tuple[ArticulationSpec, FitReport]:
    """Build an ArticulationSpec whose joints sit at the given world positions.

    Joints without a landmark are interpolated along their chain (spine, neck, tail, fingers) or
    placed at their parent with a small default offset and low confidence. Bind rotations are
    identity (world-aligned frames), so a revolute axis is expressed in world coordinates.
    """
    report = FitReport(level=level)
    confidences = confidences or {}
    positions: dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float64) for k, v in landmarks.items()}
    by_name = {d.name: d for d in defs}
    children: dict[str, list[str]] = {d.name: [] for d in defs}
    for d in defs:
        if d.parent:
            children[d.parent].append(d.name)
    root = next(d.name for d in defs if d.parent is None)
    if root not in positions:
        raise ValueError(f"the root joint {root!r} needs an observed position")
    for name in positions:
        if name in by_name:
            report.placed[name] = "observed"

    # Interpolate interior chain joints between observed ancestors and descendants.
    def descend(name: str) -> list[str]:
        chain = [name]
        while len(children[chain[-1]]) == 1:
            chain.append(children[chain[-1]][0])
        return chain

    for d in defs:
        if d.name in positions:
            continue
        ancestor = d.parent
        path = [d.name]
        while ancestor is not None and ancestor not in positions:
            path.insert(0, ancestor)
            ancestor = by_name[ancestor].parent
        chain = descend(d.name)
        below = next((c for c in chain[1:] if c in positions), None)
        if ancestor is not None and below is not None:
            segment = [ancestor, *path[:-1], *chain[: chain.index(below)], below]
            segment = list(dict.fromkeys(segment))
            start, end = positions[ancestor], positions[below]
            for i, name in enumerate(segment[1:-1], start=1):
                if name not in positions:
                    positions[name] = start + (end - start) * i / (len(segment) - 1)
                    report.placed[name] = "interpolated"
    scale = float(np.ptp(np.stack(list(positions.values())), axis=0).max()) if len(positions) > 1 else 1.0
    for d in defs:
        if d.name not in positions:
            parent = positions[d.parent]
            grandparent = positions.get(by_name[d.parent].parent) if by_name[d.parent].parent else None
            direction = _unit(parent - grandparent) if grandparent is not None else np.array([0, 0, 1.0])
            positions[d.name] = parent + direction * 0.05 * scale
            report.placed[d.name] = "default"
            report.notes.append(f"{d.name}: no observation, placed after its parent")
    fwd = _unit(np.asarray(forward, dtype=np.float64))
    joints: list[Joint] = []
    for d in defs:
        world = positions[d.name]
        translation = world - (positions[d.parent] if d.parent else np.zeros(3))
        placed = report.placed.get(d.name, "default")
        confidence = float(confidences.get(d.name, {"observed": 0.8, "interpolated": 0.5, "default": 0.15}[placed]))
        kwargs: dict = dict(joint_id=d.name, parent_id=d.parent, translation=tuple(float(x) for x in translation),
                            rotation_xyzw=(0.0, 0.0, 0.0, 1.0), semantic=d.name, group=d.group, side=d.side,
                            description=d.description[:200], confidence=min(max(confidence, 0.0), 1.0),
                            evidence_ids=list((evidence or {}).get(d.name, [])))
        bone = None
        kids = children[d.name]
        if kids:
            bone = _unit(np.mean([positions[k] for k in kids], axis=0) - world)
        elif d.parent:
            bone = _unit(world - positions[d.parent])
        if d.kind == "revolute":
            if d.hinge in {"lateral"} or bone is None or np.linalg.norm(bone) < 1e-9:
                axis = np.array([1.0, 0.0, 0.0])
            else:
                axis = np.cross(bone, fwd)
                if np.linalg.norm(axis) < 1e-6:
                    axis = np.cross(bone, np.array([0, 0, 1.0]))
                axis = _unit(axis)
                if d.hinge == "knee":
                    axis = -axis
            kwargs.update(kind="revolute", axis=tuple(float(x) for x in axis),
                          lower=math.radians(d.hinge_deg[0]), upper=math.radians(d.hinge_deg[1]))
        elif d.kind == "fixed":
            kwargs.update(kind="fixed")
        else:
            twist_axis = bone if bone is not None and np.linalg.norm(bone) > 1e-9 else np.array([0, 0, 1.0])
            kwargs.update(kind="ball", axis=tuple(float(x) for x in _unit(twist_axis)),
                          swing_limit=math.radians(max(d.swing_deg, 0.5)),
                          twist_lower=math.radians(d.twist_deg[0]), twist_upper=math.radians(d.twist_deg[1]))
        joints.append(Joint(**kwargs))
    spec = ArticulationSpec(source_sha256=source_sha256, family=family, coordinate_system="right-handed z-up metres, front -y",
                            joints=joints, detail_level=level)
    return spec, report


def joint_defs_by_name(defs: list[JointDef]) -> dict[str, JointDef]:
    return {d.name: d for d in defs}


def effectors(spec: ArticulationSpec, role: str) -> list[str]:
    """Joint IDs whose template effector role matches (feet, hands, wing tips...)."""
    roles: dict[str, str | None] = {}
    for family in FAMILIES:
        for d in template(family, "L3"):
            roles.setdefault(d.name, d.effector)
    return [j.joint_id for j in spec.joints if roles.get(j.semantic or j.joint_id) == role]


def group_joints(spec: ArticulationSpec, group: str) -> list[str]:
    """Joints in a body group; ``arm`` matches ``arm_l`` and ``arm_r``."""
    return [j.joint_id for j in spec.joints if j.group and (j.group == group or j.group.rsplit("_", 1)[0] == group)]


# ---------------------------------------------------------------------------------------------
# Can the mesh support individual fingers?


def finger_support(vertices: np.ndarray, faces: np.ndarray, wrist: np.ndarray, hand_tip: np.ndarray, *,
                   radius_scale: float = 0.9) -> dict:
    """Count separate finger branches beyond the palm of one hand.

    Takes the vertices inside a sphere around the hand, keeps those past 55% of the wrist-to-tip
    distance, and counts connected components of the mesh restricted to them. Four or five
    components mean individually riggable fingers; one means a mitten or a fused grip.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    wrist = np.asarray(wrist, dtype=np.float64)
    hand_tip = np.asarray(hand_tip, dtype=np.float64)
    axis = hand_tip - wrist
    length = float(np.linalg.norm(axis))
    if length <= 0:
        raise ValueError("wrist and hand tip must differ")
    axis /= length
    relative = vertices - wrist
    along = relative @ axis
    radial = np.linalg.norm(relative - np.outer(along, axis), axis=1)
    near = (along > 0.55 * length) & (along < 1.15 * length) & (radial < radius_scale * length)
    selected = faces[near[faces].all(axis=1)]
    if not len(selected):
        return {"fingers": 0, "status": "unknown", "reason": "no geometry beyond the palm"}
    parent = {int(v): int(v) for v in np.unique(selected)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in selected.tolist():
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    roots: dict[int, int] = {}
    for v in parent:
        r = find(v)
        roots[r] = roots.get(r, 0) + 1
    sizes = sorted(roots.values(), reverse=True)
    significant = [s for s in sizes if s >= max(6, 0.02 * sum(sizes))]
    count = len(significant)
    status = "separable" if count >= 4 else "fused" if count <= 1 else "partial"
    return {"fingers": count, "status": status, "component_sizes": significant[:8]}
