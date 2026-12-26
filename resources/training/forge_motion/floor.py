"""Nothing of a body goes through the floor (24 December).

The model says how every joint turns and where the hips are; a foot that keeps its angle while the knee bends pushes its toes into the
ground. Of the release's clips of people as delivered 21% had the toes more than 3% of the height under the floor, and lying,
crawling or falling bodies sank whole; so did 48% of the creatures' (every spider stood a little too deep, sleeping snakes a third of their length).
Three small corrections, all without a jump in time: a person's hand is raised by the elbow, the body is lifted by as much as the rest of it
sinks, and a person's foot is tilted about its own side-to-side axis until its toes lie on the floor. A clip that stays above the floor comes
back unchanged.
"""

from __future__ import annotations

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.ik import two_bone_ik
from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_to_matrix, rest_world, standing_height

from text2model_forge.learn.synth.judge import body_scale
from text2model_forge.learn.synth.rigs import legs

from .check import AIR_H, AIR_S, UNDER_H, _runs, in_the_air, no_body_part

ON_THE_GROUND = {"humanoid", "kaiju", "quadruped", "arthropod", "serpent", "dragon", "bird"}      # a fish and a floating thing have no floor
EASE = 8                            # frames over which a correction comes and goes on either side (a quarter of a second)
LEFT_H = 0.02                       # so little under the floor (body heights) is left alone; half of it for the toes
MOST_TILT, LEVEL = np.radians(60.0), 0.5      # a foot is tilted no further, and only while its side-to-side axis lies fairly level
# A body under the floor together with its feet is a sound pose at a wrong height, and is lifted however deep it is. One that sinks this much
# deeper than its own feet is broken: ten "falls" of the release passed their rule with the hips or a limb 0.3 to 0.7 body heights under
# the floor. Lifting those would only hide it, so they stay as they are and ``check``, which measures from the feet too, names them.
APART_H = UNDER_H


def _eased(need: np.ndarray, ease: int = EASE) -> np.ndarray:
    """The smallest smooth curve that is never less than ``need``: its running maximum, averaged over as wide a window."""
    wide = np.pad(need, 2 * ease, mode="edge")
    top = np.lib.stride_tricks.sliding_window_view(wide, 2 * ease + 1).max(axis=1)
    weights = np.hanning(2 * ease + 3)[1:-1]
    return np.convolve(top, weights / weights.sum(), mode="valid")


def down_to_the_floor(spec: ArticulationSpec, clip: MotionClip, action: str | None = None) -> MotionClip:
    """A body that hangs in the air (``check``: over ``AIR_H`` for longer than any jump lasts) let down until its lowest joint is on the
    floor. A clip that only hovers a little is left alone: its feet slide once they touch (24 December)."""
    most = AIR_S.get(action, AIR_S[None])
    if spec.family not in ON_THE_GROUND or most is None or clip.frames < 2:
        return clip
    gap = in_the_air(spec, clip_world(spec, clip)[..., 2, 3]) * (standing_height(spec) or 1.0)
    hangs = np.zeros(clip.frames)
    for start, end in _runs(gap > LEFT_H * (standing_height(spec) or 1.0)):
        if any((stop - at) / clip.fps > most for at, stop in _runs(gap[start:end] > AIR_H * (standing_height(spec) or 1.0))):
            hangs[start:end] = gap[start:end]
    if hangs.max() <= 0.0:
        return clip
    # The gap closes by itself at both ends, where the body comes down, so it is taken out as it is, only its corners rounded.
    weights = np.hanning(EASE + 3)[1:-1]
    travel = clip.root_translation.copy()
    travel[:, 2] -= np.minimum(np.convolve(np.pad(hangs, len(weights) // 2, mode="edge"), weights / weights.sum(), mode="valid"), gap.clip(0.0))
    return MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=travel, translations=clip.translations,
                      name=clip.name, source=clip.source, licence=clip.licence)


def _parts(spec: ArticulationSpec) -> tuple[list[int], dict[int, list[int]]]:
    """The joints of the body that must stay above the floor, and each foot with its toes: the joints below it, if they lie ahead of the
    ankle. A made-up skeleton with its toe right under the ankle has no foot to tilt; there the toe is one more joint of the body."""
    rest = rest_world(spec)[:, :3, 3]
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    feet: dict[int, list[int]] = {n: [] for n, joint in enumerate(spec.joints) if (joint.semantic or "") in ("foot_l", "foot_r")
                                  and spec.family == "humanoid"}      # a paw, a claw or a talon stands on its toes: only a person's foot is tilted
    body, aside = [], no_body_part(spec)
    for n in range(len(spec.joints)):
        if n in aside:
            continue
        above = n
        while above not in feet and spec.joints[above].parent_id is not None:
            above = index[spec.joints[above].parent_id]
        (feet[above] if above in feet and above != n else body).append(n)
    for foot, toes in feet.items():
        ahead = rest[toes].mean(axis=0) - rest[foot] if toes else np.zeros(3)
        if toes and np.hypot(ahead[0], ahead[1]) < 0.5 * abs(ahead[2]):
            body, feet[foot] = body + toes, []
    return body, feet


def _hands(spec: ArticulationSpec) -> dict[int, list[int]]:
    """A person's hands, each with everything its forearm carries: the fingers, which on some characters hang on the forearm itself, and
    the bone of a held thing. Only where an arm of two bones carries the hand."""
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    above = [index[joint.parent_id] if joint.parent_id is not None else None for joint in spec.joints]
    forearms = {above[n]: n for n, joint in enumerate(spec.joints) if spec.family == "humanoid" and joint.semantic in ("hand_l", "hand_r")
                and above[n] is not None and above[above[n]] is not None and above[above[above[n]]] is not None}
    hands: dict[int, list[int]] = {hand: [] for hand in forearms.values()}
    for n in range(len(spec.joints)):
        at = above[n]
        while at is not None and at not in forearms:
            at = above[at]
        if at is not None:
            hands[forearms[at]].append(n)
    return hands


def _tilts(low: np.ndarray, room: np.ndarray, aside: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far a foot has to turn about its own side-to-side axis (T, 3) until its lowest toe, at ``low`` from the ankle (T, 3), is no
    deeper than ``room`` (T,): signed radians (up is toes up, down is the instep laid flat), the level axis, and the frames that it cannot help.

    One contact is turned one way, the one that takes less: toes that pass the vertical under a kneeling foot would flip it otherwise."""
    level = aside * [1.0, 1.0, 0.0]
    size = np.linalg.norm(level, axis=1)
    axis = level / np.maximum(size, 1e-9)[:, None]
    ahead, up = (low * np.cross([0.0, 0.0, 1.0], axis)).sum(axis=1), low[:, 2]
    goal = np.arcsin(np.clip(room / np.maximum(np.hypot(ahead, up), 1e-9), -1.0, 1.0))
    now = np.arctan2(up, ahead)
    now = np.where(now > np.pi / 2, now - 2 * np.pi, now)
    needs, tilt, lost = up < room, np.zeros(len(low)), np.zeros(len(low), dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.convolve(needs, np.ones(4 * EASE + 1), mode="same") > 0, [0]])))
    for start, end in zip(edges[::2], edges[1::2]):
        here = np.arange(start, end)[needs[start:end]]
        raised, laid = goal[here] - now[here], now[here] + np.pi + goal[here]
        turn = raised if raised.max() <= laid.max() else -laid
        if np.abs(turn).max() > MOST_TILT or size[here].min() < LEVEL * np.linalg.norm(aside[0]):
            lost[here] = True
        else:
            tilt[here] = turn
    return _eased(np.maximum(tilt, 0.0)) - _eased(np.maximum(-tilt, 0.0)), axis, lost


def above_the_floor(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """``clip`` with the body lifted where it sinks and the feet tilted where their toes do."""
    if spec.family not in ON_THE_GROUND or list(clip.joint_ids) != [joint.joint_id for joint in spec.joints] or clip.translations is not None:
        return clip
    body, feet = _parts(spec)
    rest = rest_world(spec)
    person = spec.family == "humanoid"
    floor = float(rest[body + [n for toes in feet.values() for n in toes], 2, 3].min())
    left = LEFT_H * (float(np.ptp(rest[body, 2, 3])) if person else body_scale(spec))
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    ankles, feet = list(feet) or [index[leg.effector] for leg in legs(spec)], {foot: toes for foot, toes in feet.items() if toes}

    def with_body(moved: np.ndarray, turned: np.ndarray) -> MotionClip:
        return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=turned, root_translation=moved, name=clip.name, source=clip.source,
                          licence=clip.licence, contacts=clip.contacts, contact_ids=list(clip.contact_ids))

    def reach(world: np.ndarray, foot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        away = world[..., :3, 3][:, feet[foot]] - world[:, foot, None, :3, 3]
        aside = np.cross(rest[feet[foot], :3, 3].mean(axis=0) - rest[foot, :3, 3], [0.0, 0.0, 1.0])
        return (away[np.arange(len(away)), away[..., 2].argmin(axis=1)], floor - left / 2 - world[:, foot, 2, 3],
                world[:, foot, :3, :3] @ rest[foot, :3, :3].T @ aside)

    travel, rotations = clip.root_translation.copy(), clip.rotations.copy()
    world = clip_world(spec, clip)
    sinks = np.maximum(floor - left - world[:, body, 2, 3].min(axis=1), 0.0)
    most = APART_H * ((standing_height(spec) or 1.0) if person else body_scale(spec))
    hands = _hands(spec) if sinks.max() > 0.0 else {}
    trunk = [n for n in body if not any(n in held for held in hands.values())]
    first = np.maximum(floor - left - world[:, trunk, 2, 3].min(axis=1), 0.0)
    apart = world[:, ankles, 2, 3].min(axis=1) - world[:, trunk, 2, 3].min(axis=1) if ankles else sinks * person      # a snake has no feet to be under
    if np.minimum(first, apart).max() > most:
        return clip
    # An orc whose arms reach the ground walked 5% of its height above it: its fingers dipped under the floor, and the whole body was
    # lifted by them (26 December). The body is lifted by what is no hand, and a hand by its own arm; what the arm cannot do, the body does.
    if hands:
        if first.max() > 0.0:
            travel[:, 2] += _eased(first)
        world = clip_world(spec, with_body(travel, rotations))
        for hand, held in hands.items():
            for _ in range(3):                                        # fingers on the forearm itself turn with it
                deep = np.maximum(floor - left - world[:, held, 2, 3].min(axis=1), 0.0)
                if deep.max() < 1e-4:
                    break
                up = _eased(deep)
                rotations = two_bone_ik(with_body(travel, rotations), spec, spec.joints[hand].joint_id,
                                        world[:, hand, :3, 3] + up[:, None] * [0.0, 0.0, 1.0], (up > 0.0).astype(float)).rotations
                world = clip_world(spec, with_body(travel, rotations))
        sinks = np.maximum(floor - left - world[:, body, 2, 3].min(axis=1), 0.0)
        sinks = np.where(sinks > 1e-3 * (standing_height(spec) or 1.0), sinks, 0.0)
        if sinks.max() > most:                                        # no arm could do it: ``check`` names it
            return clip
    if sinks.max() > 0.0:
        travel[:, 2] += _eased(sinks)
        world = clip_world(spec, with_body(travel, rotations))
    deeper = np.zeros(clip.frames)                                    # toes that a tilt cannot bring up: the body is lifted by them too
    for foot in feet:
        low, room, aside = reach(world, foot)
        lost = _tilts(low, room, aside)[2]
        deeper = np.maximum(deeper, np.where(lost, room - left / 2 - low[:, 2], 0.0))
    if deeper.max() > most:
        return clip
    if deeper.max() > 0.0:
        travel[:, 2] += _eased(deeper)
        world = clip_world(spec, with_body(travel, rotations))
    for foot in feet:
        for _ in range(3):                                            # the lowest toe can change once the foot is tilted
            low, room, aside = reach(world, foot)
            tilt, axis, _ = _tilts(low, room, aside)
            if np.abs(tilt).max() < 1e-4:
                break
            tilted = quat_to_matrix(np.concatenate([axis * np.sin(tilt / 2)[:, None], np.cos(tilt / 2)[:, None]], axis=1)) @ world[:, foot, :3, :3]
            above = index[spec.joints[foot].parent_id]
            bind = rest[above, :3, :3].T @ rest[foot, :3, :3]
            rotations[:, foot] = matrix_to_quat(np.swapaxes(world[:, above, :3, :3] @ bind, -1, -2) @ tilted)
            world = clip_world(spec, with_body(travel, rotations))
    unchanged = np.array_equal(travel, clip.root_translation) and np.array_equal(rotations, clip.rotations)
    return clip if unchanged else with_body(travel, rotations)
