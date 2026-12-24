"""Default rigs for every family, for synthetic motion (``docs/data-curation-plan.md`` 11A).

Each family has a standing landmark set in the Forge convention (Z up, facing -Y, left on +X, metres)
that ``articulation.skeletons.fit_template`` turns into an ``ArticulationSpec``. A seed varies the
proportions, so D6 clips are not all made on one body.
"""
from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.skeletons import fit_template, template
from ...articulation.synthetic import LANDMARKS as HUMANOID

SYNTH_FAMILIES = ("humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod", "marine", "kaiju", "floating")
# Detail level per family: enough joints for the motion that matters (ears and tails for quadrupeds; an ankle on
# the ground for arthropods, which L1 lacks).
DEFAULT_LEVEL = {"humanoid": "L1", "quadruped": "L2", "bird": "L2", "dragon": "L1", "serpent": "L1", "arthropod": "L2",
                 "marine": "L2", "kaiju": "L2", "floating": "L1"}


def _quadruped(scale: float = 1.0) -> dict[str, tuple[float, float, float]]:
    """A dog-sized quadruped: shoulders 0.5 m high, head forward (-Y), tail back (+Y)."""
    s = scale
    points = {
        "pelvis": (0, 0.30, 0.52), "spine_01": (0, 0.15, 0.54), "spine_02": (0, 0.0, 0.55), "chest": (0, -0.18, 0.55),
        "neck_01": (0, -0.30, 0.62), "neck_02": (0, -0.36, 0.70), "head": (0, -0.44, 0.76), "jaw": (0, -0.52, 0.72),
        "ear_l": (0.05, -0.42, 0.84), "ear_r": (-0.05, -0.42, 0.84),
        "tail_01": (0, 0.38, 0.52), "tail_02": (0, 0.46, 0.48), "tail_03": (0, 0.53, 0.44), "tail_04": (0, 0.60, 0.40),
        "tail_05": (0, 0.66, 0.36), "tail_06": (0, 0.72, 0.33),
    }
    for side, x in (("l", 0.09), ("r", -0.09)):
        points |= {
            f"front_shoulder_{side}": (x * 0.8, -0.20, 0.50), f"front_upper_leg_{side}": (x, -0.20, 0.42),
            f"front_lower_leg_{side}": (x, -0.21, 0.24), f"front_foot_{side}": (x, -0.21, 0.05),
            f"front_toe_{side}": (x, -0.25, 0.015),
            f"back_thigh_{side}": (x, 0.30, 0.45), f"back_calf_{side}": (x, 0.24, 0.27),
            f"back_foot_{side}": (x, 0.31, 0.10), f"back_toe_{side}": (x, 0.27, 0.015),
        }
    return {k: (v[0] * s, v[1] * s, v[2] * s) for k, v in points.items()}


def _bird(scale: float = 1.0) -> dict[str, tuple[float, float, float]]:
    """A crow-sized bird standing, wings folded along the body."""
    s = scale
    points = {"pelvis": (0, 0.03, 0.16), "chest": (0, -0.04, 0.18), "head": (0, -0.12, 0.30), "jaw": (0, -0.16, 0.29),
              "neck_01": (0, -0.06, 0.21), "neck_02": (0, -0.08, 0.24), "neck_03": (0, -0.10, 0.26),
              "neck_04": (0, -0.11, 0.28), "tail_01": (0, 0.09, 0.15), "tail_02": (0, 0.16, 0.13)}
    for side, x in (("l", 0.035), ("r", -0.035)):
        points |= {f"wing_shoulder_{side}": (x, -0.04, 0.20), f"wing_upper_{side}": (x * 1.5, -0.03, 0.20),
                   f"wing_fore_{side}": (x * 1.7, 0.04, 0.19), f"wing_hand_{side}": (x * 1.7, 0.10, 0.18),
                   f"wing_tip_{side}": (x * 1.5, 0.17, 0.17),
                   f"thigh_{side}": (x * 0.7, 0.02, 0.13), f"calf_{side}": (x * 0.7, -0.01, 0.08),
                   f"foot_{side}": (x * 0.7, 0.01, 0.03), f"toe_{side}": (x * 0.7, -0.03, 0.005)}
    return {k: (v[0] * s, v[1] * s, v[2] * s) for k, v in points.items()}


def _dragon(scale: float = 1.0) -> dict[str, tuple[float, float, float]]:
    """A horse-sized dragon: a quadruped body with membrane wings folded back and a long tail."""
    points = {k: (v[0] * 2.4, v[1] * 2.4, v[2] * 2.4) for k, v in _quadruped().items()}
    for k in [k for k in points if k.startswith("tail_")]:
        points.pop(k)
    for i in range(1, 11):
        points[f"tail_{i:02d}"] = (0, 0.72 + 0.2 * i, 1.25 - 0.1 * i)
    for i in range(1, 5):
        points[f"neck_{i:02d}"] = (0, -0.72 - 0.08 * i, 1.48 + 0.12 * i)
    points["head"] = (0, -1.12, 2.0)
    points["jaw"] = (0, -1.3, 1.92)
    for side, x in (("l", 0.25), ("r", -0.25)):
        points |= {f"wing_shoulder_{side}": (x, -0.4, 1.4), f"wing_upper_{side}": (x * 1.6, -0.35, 1.5),
                   f"wing_fore_{side}": (x * 2.6, -0.1, 1.6), f"wing_hand_{side}": (x * 3.2, 0.2, 1.55)}
        for d in range(1, 5):
            points[f"wing_digit_{d}_01_{side}"] = (x * (3.4 + 0.2 * d), 0.25 + 0.15 * d, 1.5 - 0.05 * d)
            points[f"wing_digit_{d}_02_{side}"] = (x * (3.8 + 0.3 * d), 0.4 + 0.25 * d, 1.4 - 0.1 * d)
    return {k: (v[0] * scale, v[1] * scale, v[2] * scale) for k, v in points.items()}


def _serpent(scale: float = 1.0) -> dict[str, tuple[float, float, float]]:
    """A 2 m snake lying straight along +Y, head at -Y, body on the ground."""
    points = {"pelvis": (0, 0.0, 0.04)}
    for i in range(1, 17):
        points[f"spine_{i:02d}"] = (0, 0.075 * i, 0.04)
    for i in range(1, 4):
        points[f"neck_{i:02d}"] = (0, -0.07 * i, 0.04 + 0.01 * i)
    points["head"] = (0, -0.26, 0.08)
    points["jaw"] = (0, -0.32, 0.06)
    return {k: (v[0] * scale, v[1] * scale, v[2] * scale) for k, v in points.items()}


def _arthropod(scale: float = 1.0, pairs: int = 4) -> dict[str, tuple[float, float, float]]:
    """A spider-like body with legs splayed out to the sides; the tarsus joint (L2's ankle) is on the ground."""
    points = {"pelvis": (0, 0.0, 0.08), "head": (0, -0.06, 0.08), "abdomen": (0, 0.08, 0.09),
              "mandible_l": (0.01, -0.09, 0.06), "mandible_r": (-0.01, -0.09, 0.06)}
    for pair in range(1, pairs + 1):
        y = -0.04 + 0.027 * (pair - 1)
        splay = -0.02 + 0.013 * (pair - 1)
        for side, x in (("l", 1.0), ("r", -1.0)):
            points[f"leg_{pair}_coxa_{side}"] = (x * 0.02, y, 0.08)
            points[f"leg_{pair}_femur_{side}"] = (x * 0.05, y + splay * 0.5, 0.12)
            points[f"leg_{pair}_tibia_{side}"] = (x * 0.10, y + splay, 0.06)
            points[f"leg_{pair}_tarsus_{side}"] = (x * 0.13, y + splay * 1.4, 0.005)
    return {k: (v[0] * scale, v[1] * scale, v[2] * scale) for k, v in points.items()}


def _marine(scale: float = 1.0, segments: int = 8) -> dict[str, tuple[float, float, float]]:
    """A 1.5 m shark-like fish level along +Y, head at -Y, its fin tips just clear of the ground.

    Laid out as Mesh2Motion's shark is, because a joint's direction is the mean of its children's positions
    (``retarget._bone_direction``): the root sits near the front with the head ahead of it and the body behind, each
    fin starts at the next body joint (so the joint it hangs from still points along the body), and the head and
    jaw sit as the shark's do: a joint with two or more mapped children is aligned by where they are."""
    points = {"pelvis": (0, -0.55, 0.38), "head": (0, -0.612, 0.423), "jaw": (0, -0.646, 0.323)}
    for i in range(1, segments + 1):
        t = (i - 1) / max(segments - 1, 1)
        points[f"tail_{i:02d}"] = (0, -0.15 + 0.90 * t, 0.40 - 0.05 * t)
    front = points["tail_02"]
    back = points[f"tail_{min(max(segments // 2, 1) + 1, segments):02d}"]
    for side, x in (("l", 1.0), ("r", -1.0)):
        points[f"fin_front_{side}"] = front
        points[f"fin_front_tip_{side}"] = (x * 0.36, front[1] + 0.06, 0.14)
        points[f"fin_back_{side}"] = back
        points[f"fin_back_tip_{side}"] = (x * 0.16, back[1] + 0.08, back[2] - 0.20)
    return {k: (v[0] * scale, v[1] * scale, v[2] * scale) for k, v in points.items()}


def _kaiju(scale: float = 1.0, tail: int = 8) -> dict[str, tuple[float, float, float]]:
    """A 2 m two-legged monster with a 3 m tail, facing -Y, laid out as Mesh2Motion's kaiju.

    Every joint sits where the kaiju's bone of the same role starts, because the retargeter aims a joint by its
    children's positions (``retarget._bone_direction``): with the same layout the rest alignments are close to zero.
    The tail joints share out the kaiju's tail polyline evenly, as ``reference.CHAINS`` shares out its bones."""
    points = {"pelvis": (0, 0.386, 0.802), "spine_01": (0, 0.135, 0.927), "spine_02": (0, -0.157, 1.129),
              "chest": (0, -0.309, 1.365), "neck_01": (0, -0.388, 1.597), "neck_02": (0, -0.433, 1.796),
              "head": (0, -0.461, 2.002), "jaw": (0, -0.595, 1.879)}
    for side, x in (("l", 1.0), ("r", -1.0)):
        points |= {f"clavicle_{side}": (x * 0.051, -0.494, 1.287), f"upper_arm_{side}": (x * 0.195, -0.293, 1.399),
                   f"lower_arm_{side}": (x * 0.438, -0.298, 1.413), f"hand_{side}": (x * 0.635, -0.339, 1.423),
                   f"thigh_{side}": (x * 0.249, 0.36, 0.988), f"calf_{side}": (x * 0.33, 0.08, 0.636),
                   f"ankle_{side}": (x * 0.361, 0.335, 0.444), f"foot_{side}": (x * 0.38, 0.22, 0.202),
                   f"toe_{side}": (x * 0.394, 0.177, 0.086)}
    polyline = np.array([(0, 0.544, 0.674), (0, 0.957, 0.611), (0, 1.503, 0.512), (0, 2.044, 0.428),
                         (0, 2.66, 0.36), (0, 3.218, 0.312)])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))])
    for i in range(1, tail + 1):
        at = arc[-1] * (i - 1) / max(tail - 1, 1)
        points[f"tail_{i:02d}"] = tuple(np.interp(at, arc, polyline[:, k]) for k in range(3))
    return {k: (v[0] * scale, v[1] * scale, v[2] * scale) for k, v in points.items()}


def _floating(scale: float = 1.0, tail: int = 6) -> dict[str, tuple[float, float, float]]:
    """A floating humanoid: the base humanoid from the hips up, hips 1 m up, and a tail curling down and back to 0.25 m."""
    points = {k: v for k, v in HUMANOID.items() if not k.startswith(("thigh", "calf", "foot", "toe"))}
    for i in range(1, tail + 1):
        t = i / tail
        points[f"tail_{i:02d}"] = (0.0, 0.18 * t * t, 1.0 - 0.75 * t)
    return {k: (v[0] * scale, v[1] * scale, v[2] * scale) for k, v in points.items()}


_LANDMARKS = {"humanoid": lambda s: {k: (v[0] * s, v[1] * s, v[2] * s) for k, v in HUMANOID.items()},
              "quadruped": _quadruped, "bird": _bird, "dragon": _dragon, "serpent": _serpent, "arthropod": _arthropod,
              "marine": _marine, "kaiju": _kaiju, "floating": _floating}

# Body shape per brief subject (the pilot of 5 December gave a lion, a fox, a cat and a bear one set of proportions).
# size scales the whole body; legs, length, neck, tail and width scale those parts of the dog-sized base.
SUBJECT_BODY: dict[str, dict[str, float]] = {
    "dog": {}, "wolf": {"size": 1.15, "legs": 1.1, "length": 1.05, "tail": 1.1},
    "fox": {"size": 0.7, "legs": 0.85, "neck": 0.9, "tail": 1.4},
    "cat": {"size": 0.55, "legs": 0.85, "length": 0.95, "neck": 0.8, "tail": 1.4},
    "lion": {"size": 1.5, "legs": 1.05, "length": 1.1, "neck": 0.9, "tail": 1.2, "width": 1.2},
    "bear": {"size": 1.6, "legs": 0.8, "length": 1.15, "neck": 0.7, "tail": 0.2, "width": 1.4},
    "deer": {"size": 1.5, "legs": 1.4, "length": 0.95, "neck": 1.4, "tail": 0.3},
    "horse": {"size": 2.2, "legs": 1.35, "length": 1.15, "neck": 1.6, "tail": 0.9, "width": 1.1},
}
# Humanoid bodies per subject (owner's board, 5 December: every human was one body). legs, shoulders, hips, arms and
# head scale those parts of the base body; "an old man" is keyed by "old". A stoop or a limp is motion, not shape.
HUMAN_BODY: dict[str, dict[str, float]] = {
    "child": {"size": 0.65, "legs": 0.85, "head": 1.3, "shoulders": 0.85, "hips": 0.9},
    "woman": {"size": 0.93, "shoulders": 0.85, "hips": 1.15},
    "knight": {"size": 1.05, "shoulders": 1.2, "hips": 1.05},
    "warrior": {"size": 1.08, "shoulders": 1.25, "hips": 1.05, "arms": 1.05},
    "soldier": {"shoulders": 1.1},
    "old": {"size": 0.96, "legs": 0.95, "shoulders": 0.95},
    "robot": {"shoulders": 1.3, "hips": 1.15, "arms": 1.1, "head": 0.8, "legs": 1.05},
    # The body bank's fantasy bodies (data plan 11B D7.3, 7 December): a persona's rows go onto bodies it allows.
    "ogre": {"size": 1.35, "legs": 0.85, "shoulders": 1.45, "hips": 1.3, "arms": 1.15, "head": 0.85},
    "troll": {"size": 1.5, "legs": 0.9, "shoulders": 1.35, "hips": 1.2, "arms": 1.25, "head": 0.9},
    "orc": {"size": 1.1, "shoulders": 1.3, "hips": 1.1, "arms": 1.08, "head": 0.95},
    "dwarf": {"size": 0.75, "legs": 0.7, "shoulders": 1.25, "hips": 1.15, "head": 1.1},
    "goblin": {"size": 0.65, "legs": 0.8, "shoulders": 0.85, "hips": 0.9, "arms": 1.15, "head": 1.35},
    "elf": {"size": 1.03, "legs": 1.1, "shoulders": 0.85, "hips": 0.9, "head": 0.95},
}
# Each body's build (the Character Card's word) and, where the body says it, its sex: a persona's gendered words
# ("queen", "sorceress") go only on a body that is a woman's.
BODY_BUILD = {"base": "average", "woman": "average", "child": "small", "knight": "average", "warrior": "heavy",
              "soldier": "average", "old": "slight", "robot": "heavy", "ogre": "hulking", "troll": "hulking",
              "orc": "heavy", "dwarf": "stocky", "goblin": "small", "elf": "slight"}
BODY_SEX = {"woman": "female"}
# The bodies D7's humanoid rigs cycle through, so every body has rigs in train, val and test.
BODY_BANK = ("base", "woman", "warrior", "elf", "ogre", "dwarf", "goblin", "orc", "knight", "troll", "old", "robot",
             "soldier")
# Sprawling reptiles (8 December): low, long and long-tailed; their splayed gait comes from the iguana reference. Kept
# apart from SUBJECT_BODY, whose animals must be able to take the dog-built quadruped poses (a lizard cannot sit).
REPTILE_BODY: dict[str, dict[str, float]] = {
    "lizard": {"size": 0.8, "legs": 0.55, "length": 1.15, "neck": 0.7, "tail": 2.4, "width": 1.2},
    "crocodile": {"size": 2.0, "legs": 0.45, "length": 1.35, "neck": 0.55, "tail": 2.2, "width": 1.5},
}
_BODIES = {"quadruped": {**SUBJECT_BODY, **REPTILE_BODY}, "humanoid": HUMAN_BODY}
_LEG_TOP = 0.45  # the base quadruped's hip height: below it is leg, above it is body
_HIP_TOP = 0.95  # the base humanoid's hip-joint height


def _shape_humanoid(points: dict[str, tuple], body: dict[str, float]) -> dict[str, np.ndarray]:
    """The base humanoid reshaped by ``body`` (legs, shoulders, hips, arms, head), before any size scaling."""
    legs_, shoulders, hips = body.get("legs", 1.0), body.get("shoulders", 1.0), body.get("hips", 1.0)
    arms, head = body.get("arms", 1.0), body.get("head", 1.0)
    out = {}
    for name, (x, y, z) in points.items():
        z = z * legs_ if z <= _HIP_TOP else z + _HIP_TOP * (legs_ - 1.0)  # feet stay on z = 0
        out[name] = np.array([x, y, z], dtype=np.float64)
    for side in ("l", "r"):
        for part in ("thigh", "calf", "foot"):
            out[f"{part}_{side}"][0] *= hips
        out[f"clavicle_{side}"][0] *= shoulders
        shoulder = out[f"upper_arm_{side}"].copy()
        moved = shoulder * np.array([shoulders, 1.0, 1.0])
        for part in ("lower_arm", "hand"):
            out[f"{part}_{side}"] = moved + (out[f"{part}_{side}"] - shoulder) * arms
        out[f"upper_arm_{side}"] = moved
    chest = out["chest"].copy()
    for name in ("neck", "head"):
        out[name] = chest + (out[name] - chest) * head
    return out


def _shape_quadruped(points: dict[str, tuple], body: dict[str, float]) -> dict[str, np.ndarray]:
    """The base quadruped reshaped by ``body`` (legs, length, neck, tail, width), before any size scaling."""
    legs_, length, neck = body.get("legs", 1.0), body.get("length", 1.0), body.get("neck", 1.0)
    tail, width = body.get("tail", 1.0), body.get("width", 1.0)
    out = {}
    for name, (x, y, z) in points.items():
        # Longer legs stretch everything below the hips and lift everything above them, so the feet stay on z = 0.
        z = z * legs_ if z <= _LEG_TOP else z + _LEG_TOP * (legs_ - 1.0)
        out[name] = np.array([x * width, y * length, z])
    chest, pelvis = out["chest"].copy(), out["pelvis"].copy()
    for name in out:
        if name.startswith(("neck_", "ear_")) or name in ("head", "jaw"):
            out[name] = chest + (out[name] - chest) * neck
        elif name.startswith("tail_"):
            out[name] = pelvis + (out[name] - pelvis) * tail
            out[name][2] = max(out[name][2], 0.015)     # a long, low tail rests on the floor, never under it
    return out


def subject_key(subject: str) -> str | None:
    """The body entry a brief's subject names ("a young fox" -> "fox", "an old man" -> "old"), or None."""
    words = subject.lower().split()
    return next((word for word in reversed(words) if word in _BODIES["quadruped"] or word in HUMAN_BODY), None)


def make_rig(family: str, level: str | None = None, *, seed: int | None = None, subject: str | None = None) -> ArticulationSpec:
    """A standing rig of ``family``. ``seed`` varies body size (±15%) and its height, length and width (±12%).

    ``subject`` (a brief's subject, "a fox") shapes the body first, from ``SUBJECT_BODY`` (quadrupeds) or
    ``HUMAN_BODY``: a fox gets short legs and a long tail, a deer long legs and neck, a woman narrower shoulders and
    wider hips, a warrior broad shoulders. Without it, or for a subject not listed, the rig is the family's base
    shape, as before.
    """
    if family not in _LANDMARKS:
        raise ValueError(f"no synthetic rig for {family!r}; use one of {SYNTH_FAMILIES}")
    level = level or DEFAULT_LEVEL[family]
    defs = template(family, level)
    # A kaiju's tail joints share out one tail, whatever their count at this level.
    extra = {"tail": sum(1 for d in defs if d.name.startswith("tail_"))} if family in ("kaiju", "floating") else {}
    rng = np.random.default_rng(seed) if seed is not None else None
    scale = float(rng.uniform(0.85, 1.15)) if rng is not None else 1.0
    body = _BODIES.get(family, {}).get(subject_key(subject)) if subject else None
    if body is not None:
        size = scale * body.get("size", 1.0)
        base = (_shape_quadruped(_quadruped(), body) if family == "quadruped"
                else _shape_humanoid(HUMANOID, body) if family == "humanoid"
                else {k: np.asarray(v, dtype=np.float64) for k, v in _LANDMARKS[family](1.0, **extra).items()})
        points = {k: np.asarray(v, dtype=np.float64) * size for k, v in base.items()}
    else:
        points = {k: np.asarray(v, dtype=np.float64) for k, v in _LANDMARKS[family](scale, **extra).items()}
    if rng is not None:
        # Stretch about the point on the ground under the root, so the ground stays at z = 0.
        anchor = np.array([points["pelvis"][0], points["pelvis"][1], 0.0])
        stretch = rng.uniform(0.88, 1.12, size=3)
        for name, value in points.items():
            points[name] = anchor + (value - anchor) * stretch
    names = {d.name for d in defs}
    landmarks = {k: v for k, v in points.items() if k in names}
    digest = hashlib.sha256(np.stack([landmarks[k] for k in sorted(landmarks)]).tobytes()).hexdigest()
    spec, _ = fit_template(defs, landmarks, source_sha256=digest, family=family, level=level)
    return spec


def body_scale(spec: ArticulationSpec) -> float:
    """The length ``h`` that D6 programs and judges measure in.

    Standing height for families that stand up (humanoid, bird, quadruped, dragon). Body length for
    serpents, arthropods and fish, whose height says nothing about their size.
    """
    from ...articulation.motion import joint_positions, rest_world, standing_height

    if spec.family in ("serpent", "arthropod", "marine"):
        rest = joint_positions(rest_world(spec))
        return float(max(np.ptp(rest[:, 0]), np.ptp(rest[:, 1]))) or 1.0
    return standing_height(spec)


@dataclass(frozen=True)
class Leg:
    """A leg as two-bone IK sees it: the effector and the two joints above it."""

    effector: str
    middle: str
    upper: str
    side: str
    group: str  # front_leg, back_leg, leg, leg_N


def legs(spec: ArticulationSpec) -> list[Leg]:
    """Every ground-contact leg: effectors named foot or paw (bird and humanoid feet, quadruped paws, arthropod tips)."""
    by_id = {j.joint_id: j for j in spec.joints}
    result = []
    for joint in spec.joints:
        semantic = joint.semantic or joint.joint_id
        is_foot = semantic in ("foot_l", "foot_r") or semantic.startswith(("front_foot_", "back_foot_"))
        tip = semantic.startswith("leg_") and not any(c.parent_id == joint.joint_id for c in spec.joints)
        if not (is_foot or tip) or joint.parent_id is None:
            continue
        middle = by_id[joint.parent_id]
        if middle.parent_id is None:
            continue
        upper = by_id[middle.parent_id]
        result.append(Leg(effector=joint.joint_id, middle=middle.joint_id, upper=upper.joint_id,
                          side=joint.side or "c", group=(joint.group or "leg")))
    return result


def match_joints(spec: ArticulationSpec, patterns: str | list[str]) -> list[str]:
    """Joint ids whose id or semantic name matches any glob (``tail_*``, ``wing_upper_?``)."""
    patterns = [patterns] if isinstance(patterns, str) else list(patterns)
    out = []
    for joint in spec.joints:
        names = {joint.joint_id, joint.semantic or ""}
        if any(fnmatch.fnmatchcase(name, pattern) for name in names for pattern in patterns):
            out.append(joint.joint_id)
    return out


def rig_summary(spec: ArticulationSpec) -> str:
    """The rig as the generator sees it: joints, kinds, limits, effectors, legs. Short enough for a prompt."""
    lines = [f"family: {spec.family}; body size h = {body_scale(spec):.2f} m (distances in programs are in h); "
             "Z up, facing -Y, left is +X",
             "joint (parent) kind limits:"]
    for joint in spec.joints:
        if joint.kind == "revolute":
            limits = f"hinge {np.degrees(joint.lower or 0):.0f}..{np.degrees(joint.upper or 0):.0f} deg"
        elif joint.kind == "ball":
            limits = f"swing <= {np.degrees(joint.swing_limit or np.pi):.0f} deg"
        else:
            limits = "fixed"
        lines.append(f"  {joint.joint_id} ({joint.parent_id or '-'}) {joint.kind} {limits}")
    lines.append("legs (effector <- middle <- upper): " + "; ".join(f"{g.effector} <- {g.middle} <- {g.upper}" for g in legs(spec)))
    return "\n".join(lines)
