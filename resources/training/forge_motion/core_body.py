"""T2 moves the body; fingers and a bone on the floor ride along (22 December).

On a 65-joint skeleton with five fingers a hand and a root bone on the floor T2 answered 48 of 69 requests, and 63 on the same
body without them: in the training data a skeleton with fingers mostly stands or turns, so the model had learned that such a
body stands. A person's own skeleton has both more often than not. So the model is asked about the core of the skeleton, and
its answer is carried back: every kept joint moves as the model says, the fingers keep their rest pose, and the floor bone
carries the travel. A skeleton without them goes through unchanged."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, quat_multiply, quat_to_matrix

HANDS = ("hand_l", "hand_r")
PELVIS = ("pelvis", "hips")


@dataclass(frozen=True)
class Core:
    whole: ArticulationSpec
    spec: ArticulationSpec               # what the model is asked about
    floor: str | None                    # the root bone that was folded into the pelvis
    lift: np.ndarray                     # from the floor bone to the pelvis, at rest, in the world

    @property
    def same(self) -> bool:
        return self.spec is self.whole


def core_of(spec: ArticulationSpec) -> Core:
    """The skeleton without its fingers and floor bone. Only for people: a creature's toes and tail are part of its movement."""
    if spec.family != "humanoid":
        return Core(spec, spec, None, np.zeros(3))
    children = spec.children()
    dropped: set[str] = set()
    for joint in spec.joints:
        if joint.semantic in HANDS:                               # a hand with one tip keeps it: it tells the hand's length
            below = children.get(joint.joint_id, [])
            if len(below) > 1:
                stack = list(below)
                while stack:
                    name = stack.pop()
                    dropped.add(name)
                    stack += children.get(name, [])
    root = next(joint for joint in spec.joints if joint.parent_id is None)
    under = children.get(root.joint_id, [])
    pelvis = next((joint for joint in spec.joints if joint.joint_id in under and joint.semantic in PELVIS), None)
    fold = pelvis is not None and len(under) == 1 and root.semantic not in PELVIS
    held = {part.owner_joint_id for part in spec.parts}
    if dropped & held:                                            # something is fixed to a finger: leave this body as it is
        dropped = set()
    if fold and root.joint_id in held:
        fold = False
    if not dropped and not fold:
        return Core(spec, spec, None, np.zeros(3))
    turn, lift, joints = np.asarray(root.rotation_xyzw, float), np.zeros(3), []
    for joint in spec.joints:
        if joint.joint_id in dropped or (fold and joint is root):
            continue
        data = joint.model_dump()
        if fold and joint is pelvis:
            lift = quat_to_matrix(turn) @ np.asarray(joint.translation, float)
            data["parent_id"] = None
            data["translation"] = (np.asarray(root.translation, float) + lift).tolist()
            quat = quat_multiply(turn, np.asarray(joint.rotation_xyzw, float))
            data["rotation_xyzw"] = (quat / np.linalg.norm(quat)).tolist()
        joints.append(data)
    core = ArticulationSpec.model_validate({**spec.model_dump(), "joints": joints})
    return Core(spec, core, root.joint_id if fold else None, lift)


def widen(core: Core, clip: MotionClip) -> MotionClip:
    """The core's clip on the whole skeleton."""
    if core.same:
        return clip
    place = {name: n for n, name in enumerate(clip.joint_ids)}
    rotations = np.zeros((clip.frames, len(core.whole.joints), 4))
    rotations[..., 3] = 1.0
    for n, joint in enumerate(core.whole.joints):
        if joint.joint_id in place:
            rotations[:, n] = clip.rotations[:, place[joint.joint_id]]
    return MotionClip(fps=clip.fps, joint_ids=[joint.joint_id for joint in core.whole.joints], rotations=rotations,
                      root_translation=clip.root_translation, name=clip.name, source=clip.source, licence=clip.licence)


def sample_clips(model, meta: dict, stats: dict, requests: list[dict], *, source: str, **settings) -> list[MotionClip]:
    """T2's clips for ``requests`` (``train.generate_batch``), each asked on the core of its skeleton and carried back."""
    from .features import features_to_clip
    from .train import generate_batch

    cores: dict[int, Core] = {}
    asked = []
    for request in requests:
        core = cores.setdefault(id(request["spec"]), core_of(request["spec"]))
        asked.append({**request, "spec": core.spec})
    features = generate_batch(model, meta, stats, asked, **settings)
    return [widen(cores[id(request["spec"])], features_to_clip(ask["spec"], feature, name=request["prompt"], source=source,
                                                               licence=meta["licence"]["use"]))
            for request, ask, feature in zip(requests, asked, features, strict=True)]
