"""Family from anatomy (``docs/data-curation-plan.md`` rule 1.12 and 8.0a step 3).

Code assigns a rig's family from its skeleton, never from the action or the caption:

- two legs, two arms and a head: ``humanoid``;
- four legs: ``quadruped``;
- wings: ``bird``, or ``dragon`` with four legs;
- no limbs: ``serpent``;
- fins and no legs: ``marine``;
- six or more legs: ``arthropod``;
- two legs and a tail at least ``KAIJU_TAIL_SHARE`` of the rig's height long: ``kaiju`` (7 December);
- no legs, two arms and a head: ``floating`` (a djinn or a ghost, 7 December);
- otherwise ``other``.

Joint names decide first: Forge semantics and common names (``thigh``, ``front_*_leg``, ``leg_3_*``, ``wing``,
``fin``). A rig whose names say nothing is counted by shape instead: side chains whose tips reach the ground are
legs, and other side chains are arms or wings. A shape-only answer is ``confident=False``, so the row goes to the
review queue with a skeleton overlay (8.0a step 3). A dataset's own category (UniML3D's) is only a hint, compared
by :func:`agrees_with_hint`.

Reviewer rulings (5 December): six or more legs comes before wings (a winged insect is an arthropod), and four
legs with wings is ``dragon``; rule 1.12 in the plan says so. The shape thresholds below are first values.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.motion import joint_positions, rest_world

GROUND_SHARE = 0.15     # a leg's tip is within this share of the rig's height from its lowest point
CENTRE_SHARE = 0.12     # a chain whose tip is this close to the middle (share of the rig's width) is head or tail
ARM_AS_LEG_SHARE = 0.25  # a named arm whose lowest joint is this low is a front leg (quadrupeds on biped skeletons)
FLAT_SHARE = 0.2        # a rig lower than this share of its length lies flat (a snake): its middle chains are body
# A tail this long against the rig's height balances the body (a kaiju or a raptor); a shorter one is decoration on
# a humanoid (a monkey or a fox person). D2.1's tailed rigs read 0.85-1.21 for raptor-like bodies that lunge with
# their jaws, and 0.47-0.52 for people with tails who walk and gesture (7 December).
KAIJU_TAIL_SHARE = 0.7
HINTS = {"bipedal": "humanoid", "quadrupedal": "quadruped", "avian": "bird", "insectoid": "arthropod",
         "serpentine": "serpent", "marine": "marine"}

_TAIL = re.compile(r"(?<![a-z])tail")
_FIN = re.compile(r"(?<![a-z])(?:fin(?!ger)|flipper)")
_WING = re.compile(r"wing")
# A leg or arm is counted where its chain starts: a joint with a leg (arm) word whose parent has none. UniML3D repeats
# a segment's name down a chain ("Left_Thigh" three times on a scorpion), so distinct names would undercount.
_LEG = re.compile(r"thigh|up_?leg|femur|coxa|leg|hip(?!s)")
_ARM = re.compile(r"upper_?arm|humerus|(?:^|_|left|right)arm(?![a-z])")


@dataclass
class Anatomy:
    family: str
    legs: int
    arms: int
    wings: bool
    fins: bool
    head: bool
    confident: bool
    evidence: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"family": self.family, "legs": self.legs, "arms": self.arms, "wings": self.wings, "fins": self.fins,
                "head": self.head, "confident": self.confident, "evidence": self.evidence}


def _side(name: str) -> str:
    low = name.lower()
    if re.search(r"(?:^|[_.\s-])(?:l|left)(?:$|[_.\s-])|left", low):
        return "l"
    if re.search(r"(?:^|[_.\s-])(?:r|right)(?:$|[_.\s-])|right", low):
        return "r"
    return "c"


def _rule(legs: int, arms: int, wings: bool, fins: bool, head: bool, long_tail: bool = False) -> str:
    # Six or more legs comes first: a winged insect is an arthropod, not a bird (the rule's list leaves the order open).
    if legs >= 6:
        return "arthropod"
    if wings:   # reviewer, 5 December: four legs and wings is a dragon (the taxonomy has dragon cells)
        return "dragon" if legs == 4 else "bird"
    if fins and legs == 0:
        return "marine"
    if legs == 4:
        return "quadruped"
    if legs == 2 and long_tail and head:
        return "kaiju"
    if legs == 2 and arms == 2 and head:
        return "humanoid"
    if legs == 0 and arms == 2 and head:
        return "floating"
    if legs == 0 and arms == 0:
        return "serpent"
    return "other"


def _chain_starts(spec: ArticulationSpec, names: list[str], pattern: re.Pattern) -> list[int]:
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    starts = []
    for n, joint in enumerate(spec.joints):
        if not pattern.search(names[n]):
            continue
        parent = index.get(joint.parent_id) if joint.parent_id is not None else None
        if parent is None or not pattern.search(names[parent]):
            starts.append(n)
    return starts


def _from_names(spec: ArticulationSpec, rest: np.ndarray) -> Anatomy | None:
    names = [((joint.semantic or "") + " " + joint.joint_id).lower().replace(" ", "_") for joint in spec.joints]
    text = " ".join(names)
    wings = bool(_WING.search(text))
    fins = bool(_FIN.search(text))
    head = any("head" in name for name in names)
    leg_starts = _chain_starts(spec, names, _LEG)
    arm_starts = [n for n in _chain_starts(spec, names, _ARM) if not _WING.search(names[n])]
    legs, arms = len(leg_starts), set(arm_starts)
    evidence = [f"{legs} leg chains by name"] if legs else []
    if not (legs or arms or wings or fins):
        # A named body chain and no limb of any kind is a serpent by name; a rig whose names say nothing goes to shape.
        body = sum(1 for name in names if re.search(r"spine|body|segment|tail|neck", name))
        if body >= 4 and not re.search(r"arm|hand|foot|toe|knee|elbow|paw|claw", text):
            return Anatomy("serpent", 0, 0, False, False, head, True, [f"{body} named body joints, no limbs"])
        return None
    # Many game quadrupeds use a biped skeleton: their "arms" reach the ground and are front legs.
    low, height = float(rest[:, 2].min()), float(np.ptp(rest[:, 2])) or 1.0
    children: dict[int, list[int]] = {}
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    for n, joint in enumerate(spec.joints):
        if joint.parent_id is not None:
            children.setdefault(index[joint.parent_id], []).append(n)

    def lowest(n: int) -> float:
        return min([rest[n, 2]] + [lowest(c) for c in children.get(n, [])])

    grounded = {n for n in arms if lowest(n) - low <= ARM_AS_LEG_SHARE * height}
    if grounded and legs == 2 and not wings:   # a winged rig's "arms" are its wings, folded low at rest
        legs, arms = legs + len(grounded), arms - grounded
        evidence.append(f"{len(grounded)} named arms reach the ground: front legs")
    evidence += [f"{len(arms)} arms by name"] if arms else []
    evidence += ["wings by name"] if wings else []
    evidence += ["fins by name"] if fins else []
    tail = _tail_share(spec, names, rest)
    evidence += [f"tail {tail:.2f} of the height by name"] if tail else []
    family = _rule(legs, len(arms), wings, fins, head, long_tail=tail >= KAIJU_TAIL_SHARE)
    return Anatomy(family, legs, len(arms), wings, fins, head, True, evidence)


def _tail_share(spec: ArticulationSpec, names: list[str], rest: np.ndarray) -> float:
    """The length of the joints named tail (each one's bone from its parent), as a share of the rig's height."""
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    length = sum(float(np.linalg.norm(rest[n] - rest[index[joint.parent_id]]))
                 for n, joint in enumerate(spec.joints) if _TAIL.search(names[n]) and joint.parent_id is not None)
    height = float(np.ptp(rest[:, 2])) or 1.0
    return length / height


def _from_shape(spec: ArticulationSpec, rest: np.ndarray) -> Anatomy:
    ids = [joint.joint_id for joint in spec.joints]
    children: dict[str, list[str]] = {joint_id: [] for joint_id in ids}
    parent = {joint.joint_id: joint.parent_id for joint in spec.joints}
    for joint in spec.joints:
        if joint.parent_id is not None:
            children[joint.parent_id].append(joint.joint_id)
    low, height = float(rest[:, 2].min()), float(np.ptp(rest[:, 2])) or 1.0
    width = float(np.ptp(rest[:, 0])) or 1.0
    centre_x = float(np.median(rest[:, 0]))
    flat = height < FLAT_SHARE * max(float(np.ptp(rest[:, 0])), float(np.ptp(rest[:, 1])))
    legs = arms = 0
    central = 0
    for leaf in (joint_id for joint_id in ids if not children[joint_id]):
        chain, node = [leaf], parent[leaf]
        while node is not None and len(children[node]) < 2:
            chain.append(node)
            node = parent[node]
        if len(chain) < 2:
            continue
        tip = rest[ids.index(leaf)]
        middle = abs(tip[0] - centre_x) <= CENTRE_SHARE * width
        if tip[2] - low <= GROUND_SHARE * height and not (flat and middle):
            legs += 1
        elif middle:
            central += 1
        else:
            arms += 1
    head = central > 0
    family = _rule(legs, arms, False, False, head)
    evidence = [f"by shape: {legs} chains reach the ground, {arms} side chains, {central} middle chains"]
    return Anatomy(family, legs, arms, False, False, head, False, evidence)


def family_from_anatomy(spec: ArticulationSpec) -> Anatomy:
    """The rig's family by rule 1.12, with the evidence; names first, shape when names say nothing."""
    rest = joint_positions(rest_world(spec))
    return _from_names(spec, rest) or _from_shape(spec, rest)


def agrees_with_hint(anatomy: Anatomy, category: str | None) -> bool | None:
    """Whether a dataset's category agrees with the anatomy; None when there is no usable hint."""
    hint = HINTS.get((category or "").lower())
    return None if hint is None else hint == anatomy.family
