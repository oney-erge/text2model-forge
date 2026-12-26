"""A person's legs do not pass through each other (26 December).

A walk is made on the model's own body and moved onto the character by the turns of its bones. A character with narrower hips then sets its
feet closer together: between the model's body and a common game character that takes 4% of the height, and the feet of a recorded walk are
6 to 8% apart. In the first walk of the release every foot came down on the far side of the other one, and the shins went through each
other. No rule looked at it, and in the exam by eye I had passed those walks; the owner saw it in the first seconds of the video.

``apart`` moves both feet sideways, each by half, by no more than it takes, and slowly: over a stride and not within a step. The knees
follow (``ik.two_bone_ik``), and the feet are planted afterwards as in any clip. ``crossing`` measures it, for the checker and for the choice
among the tries."""
from __future__ import annotations

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.ik import two_bone_ik
from text2model_forge.articulation.motion import MotionClip, clip_world, standing_height

APART_H = 0.085              # between the middle lines of two shins, in body heights. Shins of characters are 0.035 to 0.045 thick from bone to skin
THROUGH_H = 0.045            # closer than this, two shins of any character go through each other
STRIDE_S = 0.6               # a correction comes and goes over this time on either side
MOST_H = 0.12                # a leg that would have to move further than this is meant to be there (crossed legs), or broken
UPRIGHT = 0.6                # only while the shins hang: this share of their length is height. A sitting, kneeling or lying person may cross them


def _legs(spec: ArticulationSpec) -> dict[str, int] | None:
    part = {joint.semantic: n for n, joint in reversed(list(enumerate(spec.joints)))}
    names = [f"{bone}_{side}" for side in "lr" for bone in ("thigh", "calf", "foot")]
    if spec.family != "humanoid" or not set(names) <= set(part):
        return None
    parent = [None if joint.parent_id is None else next(n for n, other in enumerate(spec.joints) if other.joint_id == joint.parent_id) for joint in spec.joints]
    if any(parent[part[f"foot_{side}"]] != part[f"calf_{side}"] or parent[part[f"calf_{side}"]] != part[f"thigh_{side}"] for side in "lr"):
        return None                                                     # a helper bone in the leg: the solver moves legs of two bones
    return {name: part[name] for name in names}


def _between(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the segments a-b and c-d (T, 3) are closest: the vector from the second to the first (T, 3), and how far down they are (T,), 0 to 1."""
    along, other, start = b - a, d - c, a - c
    aa, bb, ab = (along * along).sum(-1), (other * other).sum(-1), (along * other).sum(-1)
    af, bf = (along * start).sum(-1), (other * start).sum(-1)
    flat = aa * bb - ab * ab
    s = np.clip(np.where(flat > 1e-12, (ab * bf - af * bb) / np.maximum(flat, 1e-12), 0.0), 0.0, 1.0)
    t = np.clip((ab * s + bf) / np.maximum(bb, 1e-12), 0.0, 1.0)
    s = np.clip((ab * t - af) / np.maximum(aa, 1e-12), 0.0, 1.0)
    return start + s[:, None] * along - t[:, None] * other, (s + t) / 2


def _measured(spec: ArticulationSpec, clip: MotionClip, part: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    places, height = clip_world(spec, clip)[..., :3, 3], standing_height(spec) or 1.0
    aside = (places[:, part["thigh_l"]] - places[:, part["thigh_r"]]) * [1.0, 1.0, 0.0]
    aside /= np.maximum(np.linalg.norm(aside, axis=1, keepdims=True), 1e-9)
    shin = [places[:, part[f"calf_{side}"]] - places[:, part[f"foot_{side}"]] for side in "lr"]
    hangs = np.min([s[:, 2] / np.maximum(np.linalg.norm(s, axis=1), 1e-9) for s in shin], axis=0) > UPRIGHT
    gap, down = _between(places[:, part["calf_l"]], places[:, part["foot_l"]], places[:, part["calf_r"]], places[:, part["foot_r"]])
    return places, aside, gap, down, hangs, height


def crossing(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """The frames (T,) in which the shins of a standing person go through each other."""
    part = _legs(spec)
    if part is None or clip.frames < 2:
        return np.zeros(clip.frames, dtype=bool)
    _, _, gap, _, hangs, height = _measured(spec, clip, part)
    return hangs & (np.linalg.norm(gap, axis=1) < THROUGH_H * height)


def apart(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """``clip`` with the legs so far apart that the shins pass beside each other. A clip whose legs already do comes back unchanged."""
    from .floor import _eased

    part = _legs(spec)
    if part is None or clip.frames < 2 or clip.translations is not None or not {spec.joints[n].joint_id for n in part.values()} <= set(clip.joint_ids):
        return clip
    ease = max(1, round(STRIDE_S * clip.fps / 2))
    whole = np.zeros(clip.frames)
    result = clip
    for _ in range(4):                                                  # a push at the ankle moves the place where the shins meet by less
        places, aside, gap, down, hangs, height = _measured(spec, result, part)
        side = (gap * aside).sum(1)                                     # the left shin's place to the left of the right one, there
        rest = np.linalg.norm(gap - side[:, None] * aside, axis=1)      # ahead or behind, and above
        lacks = np.sqrt(np.maximum((APART_H * height) ** 2 - rest ** 2, 0.0)) - side
        lacks = np.where(hangs & (rest < APART_H * height), np.maximum(lacks, 0.0), 0.0)
        if lacks.max() < 1e-3 * height:
            break
        whole = whole + lacks / np.maximum(down, 0.5)
        if whole.max() > 2 * MOST_H * height:
            return clip
        push = _eased(whole, ease)
        start = clip_world(spec, clip)[..., :3, 3]
        result = clip
        for sign, foot in ((0.5, "foot_l"), (-0.5, "foot_r")):
            result = two_bone_ik(result, spec, spec.joints[part[foot]].joint_id, start[:, part[foot]] + sign * push[:, None] * aside,
                                 (push > 1e-6).astype(float))
    if result is clip:
        return clip
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=result.rotations, root_translation=clip.root_translation.copy(),
                      contacts=clip.contacts, contact_ids=list(clip.contact_ids), name=clip.name, source=clip.source, licence=clip.licence)
