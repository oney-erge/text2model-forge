"""Limbs whose twist jumps from one frame to the next, made continuous (23 December).

Motion fitted to joint positions does not know how a limb is turned about its own length: with the knee or the elbow nearly
straight the answer flips by up to 180 degrees within a frame. 1,771 of 27,185 training windows had such a flip, 1,032 of the 1,247
of one dance source, and T2 learned it (41 of its 48 dance clips). No test saw it, because every joint stays where it is; a
character's skin is wrung. Here the turn about the bone is followed from frame to frame, and what jumps is taken out. Only a
hand's or a foot's own tip can move with it; every other joint stays where it was, so the rules' verdicts hold."""
from __future__ import annotations

import math

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_multiply, quat_to_matrix

JUMP_DEG = 45.0             # a turn about the bone in one frame (at 30 a second) that no limb makes
LIMBS = ("clavicle", "upper_arm", "lower_arm", "thigh", "calf")
ENDS = ("hand", "foot")


def _about(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(T, 3, 3) turns by ``angle`` about the unit ``axis`` of each frame."""
    x, y, z = axis.T
    zero = np.zeros_like(x)
    k = np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _carried(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """(T, 3, 3) the shortest turn that takes each unit vector of ``first`` to the one of ``second``."""
    axis = np.cross(first, second)
    size = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(size, (first * second).sum(axis=1))
    unit = np.where(size[:, None] > 1e-9, axis / np.maximum(size, 1e-12)[:, None], np.array([1.0, 0.0, 0.0]))
    return _about(unit, np.where(size > 1e-9, angle, 0.0))


def _roughness(turns: np.ndarray) -> float:
    """The largest turn from one frame to the next, in radians."""
    trace = np.einsum("tij,tij->t", turns[1:], turns[:-1])
    return float(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)).max())


def twist_steps(turns: np.ndarray, bone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For a joint's world turns (T, 3, 3) and its bone in its own frame: the bone's direction (T, 3), and how far the joint turns
    about it from each frame to the next (T - 1, radians), what the bone's own swing explains left out."""
    along = turns @ bone
    along = along / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    side = np.cross(bone, np.eye(3)[int(np.abs(bone).argmin())])
    side = side / np.linalg.norm(side)
    before = np.einsum("tij,tjk,k->ti", _carried(along[:-1], along[1:]), turns[:-1], side)
    after = turns[1:] @ side
    return along, np.arctan2((np.cross(before, after) * along[1:]).sum(axis=1), (before * after).sum(axis=1))


def without_flips(spec: ArticulationSpec, clip: MotionClip) -> tuple[MotionClip, int]:
    """The clip with every limb's twist continuous, and how many jumps were taken out (0: the clip itself)."""
    if clip.frames < 3 or spec.family != "humanoid":
        return clip, 0
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    order = [clip.joint_ids.index(joint.joint_id) for joint in spec.joints]
    children = spec.children()
    turns = clip_world(spec, clip)[..., :3, :3].copy()
    limit, jumps = np.radians(JUMP_DEG * 30.0 / max(clip.fps, 30.0)), 0
    for n, joint in enumerate(spec.joints):
        below = children.get(joint.joint_id, [])
        if not (joint.semantic or "").startswith(LIMBS) or not below:
            continue
        bone = np.asarray(max((spec.joints[index[name]].translation for name in below), key=lambda t: float(np.dot(t, t))), float)
        if np.linalg.norm(bone) < 1e-6:
            continue
        along, step = twist_steps(turns[:, n], bone / np.linalg.norm(bone))
        jump = np.abs(step) > limit
        if not jump.any():
            continue
        jumps += int(jump.sum())
        calm = np.flatnonzero(~jump)                                                # across a jump the limb goes on turning as it did around it
        goes_on = np.interp(np.arange(len(step)), calm, step[calm]) if len(calm) else np.zeros(len(step))
        back = np.concatenate([[0.0], -np.cumsum(np.where(jump, step - goes_on, 0.0))])       # what each stretch between jumps must be turned by
        stretch = np.concatenate([[0], np.cumsum(jump)])
        longest = int(np.bincount(stretch).argmax())                                # the longest stretch is taken to be right
        turned = _about(along, back - back[int(np.flatnonzero(stretch == longest)[0])])
        turns[:, n] = turned @ turns[:, n]
        # A hand or a foot that jumped with its limb goes back with it; one that did not keeps its own way.
        for name in below:
            m = index[name]
            if (spec.joints[m].semantic or "").startswith(ENDS):
                with_it = turned @ turns[:, m]
                if _roughness(with_it) < _roughness(turns[:, m]):
                    turns[:, m] = with_it
    if not jumps:
        return clip, 0
    rotations = clip.rotations.copy()
    for n, joint in enumerate(spec.joints):
        bind = quat_to_matrix(np.asarray(joint.rotation_xyzw, float))
        above = np.broadcast_to(bind, (clip.frames, 3, 3)) if joint.parent_id is None else turns[:, index[joint.parent_id]] @ bind
        rotations[:, order[n]] = matrix_to_quat(np.swapaxes(above, -1, -2) @ turns[:, n])
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=clip.root_translation,
                      translations=clip.translations, name=clip.name, source=clip.source, licence=clip.licence), jumps


CUT_DEG, CUT_TIMES, CUT_HALF = 60.0, 10.0, 3       # a turn in one frame, how many times its neighbours', and the frames eased each side
STEP_DEG, STEP_TIMES = 30.0, 4.0                   # a smaller step, looked for once the tremble is out of the frames beside it


def _slerp(first: np.ndarray, second: np.ndarray, share: float) -> np.ndarray:
    dot = float(first @ second)
    if dot < 0.0:
        second, dot = -second, -dot
    angle = float(np.arccos(min(dot, 1.0)))
    if angle < 1e-6:
        return first
    out = (np.sin((1.0 - share) * angle) * first + np.sin(share * angle) * second) / np.sin(angle)
    return out / np.linalg.norm(out)


def without_cuts(clip: MotionClip, deg: float = CUT_DEG, times: float = CUT_TIMES) -> tuple[MotionClip, int]:
    """A joint that is thrown round in one frame is carried there over a few, and how many joints were (23 December).

    A sampled motion can hold a cut: a limb is in one pose and in another the next frame (118 of T2's 1,320 people's clips,
    most of them in dance, learned from the flips of the dance source). The frames ``CUT_HALF`` to each side of the cut are
    written again between the poses that frame them, so the limb gets there in a fifth of a second. A real turn is
    never 60 degrees in one frame and ten times what it is around it. ``deg`` and ``times``: other lines (``STEP_DEG``)."""
    rotations, eased = clip.rotations.copy(), 0
    last = len(rotations) - 1
    for n in range(rotations.shape[1]):
        for _ in range(4):
            dot = np.abs((rotations[1:, n] * rotations[:-1, n]).sum(axis=-1)).clip(0.0, 1.0)
            turned = np.degrees(2.0 * np.arccos(dot))
            if turned.max(initial=0.0) <= deg:
                break
            frame = int(turned.argmax())
            near = np.concatenate([turned[max(0, frame - 4):max(0, frame - 1)], turned[frame + 2:frame + 5]])
            if not len(near) or turned[frame] <= times * max(float(np.median(near)), 1.0):
                break
            begin, end = max(0, frame - CUT_HALF), min(last, frame + CUT_HALF + 1)      # these two frames stay as they are
            for t in range(begin + 1, end):
                share = (t - begin) / (end - begin)
                rotations[t, n] = _slerp(rotations[begin, n], rotations[end, n], share * share * (3.0 - 2.0 * share))
            eased += 1
    if not eased:
        return clip, 0
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=clip.root_translation,
                      translations=clip.translations, name=clip.name, source=clip.source, licence=clip.licence), eased


def limbs_turned_back(spec: ArticulationSpec, clip: MotionClip) -> tuple[MotionClip, int]:
    """A leg or an arm that is stored half a turn round for the whole clip, turned back; and how many were (23 December).

    A thigh turned 180 degrees about its length with its knee bent backwards puts every joint where the right leg puts it, so no
    picture of the skeleton shows it, but the skin is wrung and foot planting throws the knee. The dance source stores 1,235 of its
    1,247 training windows with a hinged knee this way, each such leg in all of its bent frames and none in some, and T2 learned it (36
    of 48 dance samples). One turn for the whole clip is exact, no joint of the limb moves, and nothing jumps. A limb with bent frames of both
    kinds is left as it is."""
    where = {joint_id: n for n, joint_id in enumerate(clip.joint_ids)}
    rotations, turned = clip.rotations.copy(), 0
    for joint in spec.joints:
        hinge = joint.kind == "revolute" and joint.axis is not None and joint.lower is not None and joint.upper is not None
        if not hinge or not joint.parent_id or not (joint.semantic or joint.joint_id).startswith(("calf", "lower_arm")):
            continue
        upper = spec.joint(joint.parent_id)
        ends = [other for other in spec.joints if other.parent_id == joint.joint_id]
        beside = [other for other in spec.joints if other.parent_id == upper.joint_id]
        if len(ends) != 1 or len(beside) != 1 or any(j.joint_id not in where for j in (upper, joint, ends[0])):
            continue                                                       # twist bones or two ends: left as it is
        a, b, c = where[upper.joint_id], where[joint.joint_id], where[ends[0].joint_id]
        axis = np.asarray(joint.axis, float) / max(float(np.linalg.norm(joint.axis)), 1e-12)
        q = rotations[:, b] * np.where(rotations[:, b, 3:4] >= 0, 1.0, -1.0)
        bend = np.degrees(2.0 * np.arctan2(q[:, :3] @ axis, q[:, 3]))
        low, high = math.degrees(joint.lower), math.degrees(joint.upper)
        wrong = ((bend < low - WRONG_DEG) | (bend > high + WRONG_DEG)) & (-bend >= low - 1.0) & (-bend <= high + 1.0)
        right = (bend >= low) & (bend <= high) & (np.abs(bend) > WRONG_DEG)
        about_upper, about_lower = _half_turn(joint.translation), _half_turn(ends[0].translation)
        bind, end_bind = np.asarray(joint.rotation_xyzw, float), np.asarray(ends[0].rotation_xyzw, float)
        back = np.array([-1.0, -1.0, -1.0, 1.0])
        end = quat_multiply(quat_multiply(quat_multiply(end_bind * back, about_lower * back), end_bind), rotations[:, c])
        if wrong.mean() <= WRONG_SHARE or right.mean() > WRONG_SHARE:
            if _from_rest(rotations[:, c]) > 120.0 and _from_rest(end) < 60.0:       # a sound leg with its foot the wrong way round
                rotations[:, c], turned = end, turned + 1
            continue
        turned += 1
        lower = quat_multiply(quat_multiply(quat_multiply(bind * back, about_upper * back), bind), rotations[:, b])
        # The dance source has no ankles: its feet go with the shin, so they pointed backwards, and stayed there half a turn from rest until
        # planting ran into the ankle's limit (24 December). Such an end goes round with the shin.
        end = min(end, rotations[:, c], key=_from_rest)
        rotations[:, a], rotations[:, b], rotations[:, c] = quat_multiply(rotations[:, a], about_upper), quat_multiply(lower, about_lower), end
    if not turned:
        return clip, 0
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=clip.root_translation,
                      translations=clip.translations, name=clip.name, source=clip.source, licence=clip.licence), turned


WRONG_DEG, WRONG_SHARE = 15.0, 0.03        # a bend this far past the hinge's limit, in more than this part of the clip


def _from_rest(turns: np.ndarray) -> float:
    """How far a joint is from its rest over a clip, in degrees."""
    return float(np.degrees(2.0 * np.arccos(np.abs(turns[:, 3]).clip(0.0, 1.0))).mean())


def _half_turn(about) -> np.ndarray:
    axis = np.asarray(about, float)
    return np.concatenate([axis / max(float(np.linalg.norm(axis)), 1e-12), [0.0]])          # 180 degrees, as x, y, z, w
