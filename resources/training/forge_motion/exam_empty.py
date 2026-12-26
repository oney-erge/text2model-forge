"""Clips that show nothing, for testing an exam rule before it judges (reviewer, 22 December).

Every rule was written on real clips: how often it takes its own action, how often it takes the others. Nobody had asked whether
it takes a clip with no action in it. A body that never moved passed a creature's walk forward, and one degree of noise a frame
passed a thrust, a punch, a kick and a claw, while T2's samples shake. Each rule must refuse all of these; standing idle may
pass on a body that stands, with or without the slightest shake."""
from __future__ import annotations

import dataclasses

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.learn.synth.rigs import body_scale

FRAMES, FPS = 120, 30.0
# What an action may look like without its rule being wrong. A shake or a pop while standing is a fault of the movement, and the
# movement band and T3 look for those.
STANDING = {"idle": ("still", "shake1", "shake4", "pop")}


def empty_clips(spec: ArticulationSpec, seed: int = 0) -> dict[str, MotionClip]:
    """``still``: the rest pose. ``shake1``, ``shake4``: it with 1 or 4 degrees of noise a joint and frame. ``slide``: it carried
    2.4 body heights forward. ``spin``: it turned half round on the spot. ``pop``: its neck out of place for two frames."""
    joints = len(spec.joints)
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    neck = next((n for n, joint in enumerate(spec.joints) if (joint.semantic or "").startswith("neck")), None)
    rest = np.zeros((FRAMES, joints, 4))
    rest[..., 3] = 1.0
    here = np.zeros((FRAMES, 3))
    rng = np.random.default_rng(seed)

    def shaken(degrees: float) -> np.ndarray:
        q = rest.copy()
        q[..., :3] = rng.normal(size=(FRAMES, joints, 3)) * np.radians(degrees) / 2
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    slide = here.copy()
    slide[:, 1] = -np.linspace(0.0, 2.4 * body_scale(spec), FRAMES)          # rigs face -Y
    spin, half = rest.copy(), np.linspace(0.0, np.pi, FRAMES) / 2
    spin[:, root, 2], spin[:, root, 3] = np.sin(half), np.cos(half)
    clip = MotionClip(fps=FPS, joint_ids=[joint.joint_id for joint in spec.joints], rotations=rest, root_translation=here,
                      name="empty", source="exam_empty", licence="Apache-2.0")
    out = {"still": clip, "shake1": dataclasses.replace(clip, rotations=shaken(1.0)),
           "shake4": dataclasses.replace(clip, rotations=shaken(4.0)), "slide": dataclasses.replace(clip, root_translation=slide),
           "spin": dataclasses.replace(clip, rotations=spin)}
    if neck is not None:
        pop = rest.copy()
        pop[60:62, neck, 0], pop[60:62, neck, 3] = np.sin(np.radians(20.0)), np.cos(np.radians(20.0))
        out["pop"] = dataclasses.replace(clip, rotations=pop)
    return out


def wrongly_passed(spec: ArticulationSpec, family: str, actions, score) -> dict[str, list[str]]:
    """{action: the empty clips its rule takes}, only where there are any."""
    clips, out = empty_clips(spec), {}
    for action in actions:
        taken = [name for name, clip in clips.items() if name not in STANDING.get(action, ())
                 and score(spec, family, action, clip)["pass"]]
        if taken:
            out[action] = taken
    return out
