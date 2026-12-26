"""Fingers that nobody animated are closed a little, and to a fist for a blow (26 December).

T2 says how a hand turns and nothing about its fingers. On a character with finger bones they stayed as the artist left them, mostly stretched out
flat: it walked with boards for hands and punched with an open palm. The way a finger bends is read from the hand itself: the knuckles of the
first and the last finger and the side of the body tell where the palm is. Fingers that move in the clip, that are bent at rest (around a
handle), or whose hand does not tell its palm stay as they are."""

from __future__ import annotations

import re

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, rest_world

FIST = {"punch", "attack_strike", "attack_thrust", "climb"}
# Degrees about the finger's own bend for its first, second and third bone. A hand that hangs loose is bent by about so much.
LOOSE, CLOSED = (14.0, 24.0, 16.0), (72.0, 88.0, 52.0)
THUMB_LOOSE, THUMB_CLOSED = (0.0, 8.0, 10.0), (15.0, 20.0, 60.0)      # of 768 ways tried, the thumb lay closest on the closed fingers
BENT_AT_REST = np.radians(35.0)               # a finger whose bones lie so far out of line holds something already
STILL = np.radians(0.5)
_NAME = re.compile(r"^(thumb|index|middle|ring|pinky)_0?1_([lr])$")
LONG = ("index", "middle", "ring", "pinky")


def _fingers(spec: ArticulationSpec, side: str, place: np.ndarray) -> dict[str, list[int]]:
    """Each finger's bones from the knuckle on. Some skeletons count the bones inside the palm as the first ones: those all begin at the
    wrist, and the knuckles are where the second ones begin."""
    index, children = {joint.joint_id: n for n, joint in enumerate(spec.joints)}, spec.children()
    found = {}
    for n, joint in enumerate(spec.joints):
        named = _NAME.match(joint.semantic or "")
        if named and named.group(2) == side:
            found[named.group(1)] = chain = [n]
            while len(below := children[spec.joints[chain[-1]].joint_id]) == 1:
                chain.append(index[below[0]])
    starts = np.array([place[chain[0]] for name, chain in found.items() if name in LONG])
    if len(starts) > 1 and np.ptp(starts, axis=0).max() < 1e-3 * np.ptp(place, axis=0).max():
        found = {name: chain[1:] for name, chain in found.items()}
    return {name: chain[:3] for name, chain in found.items() if len(chain) >= 2}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def bends(spec: ArticulationSpec) -> dict[int, tuple[np.ndarray, bool, int]]:
    """``{joint index: (the axis it bends about towards the palm, in its own frame; a thumb; which bone of the finger)}``."""
    rest = rest_world(spec)
    place, out = rest[:, :3, 3], {}
    for side in "lr":
        fingers = _fingers(spec, side, place)
        long = [fingers[name] for name in LONG if name in fingers]
        if len(long) < 2:
            continue                                                  # one finger does not say where the palm is
        ahead = _unit(sum((place[chain[1]] - place[chain[0]] for chain in long), np.zeros(3)))
        across = place[long[0][0]] - place[long[-1][0]]
        across = across - (across @ ahead) * ahead
        if np.linalg.norm(across) < 1e-6:
            continue
        palm = np.cross(_unit(across) * (1.0 if side == "r" else -1.0), ahead)
        for name, chain in fingers.items():
            lines = [_unit(place[b] - place[a]) for a, b in zip(chain, chain[1:]) if np.linalg.norm(place[b] - place[a]) > 1e-9]
            if not lines or any(np.arccos(np.clip(a @ b, -1, 1)) > BENT_AT_REST for a, b in zip(lines, lines[1:])):
                continue
            for number, n in enumerate(chain, 1):
                # A thumb is laid along the hand by its first bone and folds over the fingers, towards the last one, by the others.
                to = palm if name != "thumb" else ahead if number == 1 else -across
                axis = np.cross(lines[min(number, len(lines)) - 1], to)
                if np.linalg.norm(axis) > 0.2:
                    out[n] = (rest[n, :3, :3].T @ _unit(axis), name == "thumb", number)
    return out


def close_hands(spec: ArticulationSpec, action: str | None, clip: MotionClip) -> MotionClip:
    """``clip`` with a person's still fingers loosely bent, or closed to a fist for a blow."""
    if spec.family != "humanoid":
        return clip
    order = {name: n for n, name in enumerate(clip.joint_ids)}
    rotations = None
    for n, (axis, thumb, number) in bends(spec).items():
        at = order.get(spec.joints[n].joint_id)
        if at is None or 2 * np.arccos(np.abs(clip.rotations[:, at, 3]).clip(0, 1)).max() > STILL:
            continue
        rotations = clip.rotations.copy() if rotations is None else rotations
        angles = (THUMB_CLOSED if thumb else CLOSED) if action in FIST else (THUMB_LOOSE if thumb else LOOSE)
        rotations[:, at] = axis_angle_to_quat(axis, np.asarray(np.radians(angles[number - 1])))
    if rotations is None:
        return clip
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=clip.root_translation, translations=clip.translations,
                      contacts=clip.contacts, contact_ids=list(clip.contact_ids), name=clip.name, source=clip.source, licence=clip.licence)
