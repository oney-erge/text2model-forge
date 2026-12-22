"""Two things at once: the acting arm of one clip on the legs, trunk and path of another (21 December).

"Wave while walking" is a walk and a wave. No source holds the pair, and the reader used to return one of the two. Here
the walk keeps its legs, trunk and path, and the arm that acts in the wave replaces the walk's arm, faded in and out.
Only an arm is taken: a sword swing lives in the trunk, and a trunk cannot be taken from one clip while the legs of
another carry it. So the arm action is judged on a still body that carries only the arms (``arms_alone``): a wave shows
there, a sword swing does not, and the director then reports the second action as not made.

First cut on ten open requests (``t2mf-p5/open-requests/splice.py``): seven can be served this way, and five or six of
them show what was asked when looked at."""
from __future__ import annotations

import dataclasses

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, quat_slerp, standing_height

FADE_S = 0.2        # the arm is blended in and out over this long
LEAD_S = 0.3        # the base runs this long before the arm starts, where it is long enough
ACTIVE = 0.10       # an arm acts when its hand travels this share of the standing height against the chest


def arm_chains(spec: ArticulationSpec) -> dict[str, list[int]]:
    """Each arm's joint indices by side ("l", "r"), from the collar (or the upper arm) to the fingers. Empty for a body without arms."""
    ids = [joint.joint_id for joint in spec.joints]
    parent = {joint.joint_id: joint.parent_id for joint in spec.joints}
    named = {joint.semantic: joint.joint_id for joint in spec.joints if joint.semantic}

    def under(joint: str | None, top: str) -> bool:
        while joint is not None:
            if joint == top:
                return True
            joint = parent[joint]
        return False

    out = {}
    for side in "lr":
        top = named.get(f"clavicle_{side}") or named.get(f"upper_arm_{side}")
        if top is not None and f"hand_{side}" in named:
            out[side] = [n for n, joint in enumerate(ids) if under(joint, top)]
    return out


def hand_travel(spec: ArticulationSpec, clip: MotionClip) -> dict[str, float]:
    """How far each hand moves against the chest over the clip, in standing heights."""
    named = {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    chest = named.get("chest", named.get("spine_02", named.get("spine_01", named.get("pelvis", 0))))
    positions = joint_positions(clip_world(spec, clip))
    height = standing_height(spec)
    out = {}
    for side in arm_chains(spec):
        offset = positions[:, named[f"hand_{side}"]] - positions[:, chest]
        out[side] = float(np.linalg.norm(offset - offset[0], axis=-1).max()) / height
    return out


def acting_arms(spec: ArticulationSpec, clip: MotionClip) -> list[str]:
    """The sides whose arm acts in the clip; both where neither hand travels (an arm held still in a pose is the action)."""
    travel = hand_travel(spec, clip)
    return [side for side, far in travel.items() if far >= ACTIVE] or list(travel)


def spliced(spec: ArticulationSpec, base: MotionClip, upper: MotionClip, arms: list[str] | None = None) -> MotionClip:
    """``base`` with the acting arms of ``upper``. The arm starts LEAD_S in, or in the middle of a base too short for that; an
    ``upper`` longer than the base is cut. Legs, trunk, head and path are the base's in every frame."""
    chains = arm_chains(spec)
    if not chains:
        raise ValueError("the body has no arms to act with")
    arms = acting_arms(spec, upper) if arms is None else arms
    upper = upper.resampled(base.fps) if abs(upper.fps - base.fps) > 1e-6 else upper
    frames = min(upper.frames, base.frames)
    lead = round(LEAD_S * base.fps)
    start = lead if base.frames - frames >= 2 * lead else (base.frames - frames) // 2
    inside = np.arange(frames)
    weight = np.zeros(base.frames)
    weight[start:start + frames] = np.minimum(1.0, np.minimum(inside, frames - 1 - inside) / max(1, round(FADE_S * base.fps)))
    joints = sorted(n for side in arms for n in chains[side])
    source = base.rotations.copy()
    source[start:start + frames] = upper.rotations[:frames]
    rotations = base.rotations.copy()
    rotations[:, joints] = quat_slerp(base.rotations[:, joints], source[:, joints], weight[:, None])
    return dataclasses.replace(base, rotations=rotations, name=f"{base.name}+{upper.name}")


def arms_alone(spec: ArticulationSpec, upper: MotionClip) -> MotionClip:
    """A still, standing body that carries only the arms of ``upper``: what an arm action is judged on before it is spliced."""
    still = MotionClip.rest(spec, frames=upper.frames, fps=upper.fps)
    joints = sorted(n for chain in arm_chains(spec).values() for n in chain)
    rotations = still.rotations.copy()
    rotations[:, joints] = upper.rotations[:, joints]
    return dataclasses.replace(still, rotations=rotations, name=f"{upper.name}-arms")
