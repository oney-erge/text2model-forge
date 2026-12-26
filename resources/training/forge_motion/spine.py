"""Bones of the back that are turned over against each other.

A bone can turn about its own length without moving anything that sits further along it. A recording system may therefore write one bone of
the back turned by 180 degrees and the next one turned back: every joint is where it was, and no measure of places sees it. In 4% of the
RoboMoCap lessons (26 December; 10% for one performer) the third bone was written so, and the people's model learned it. Moved onto a
character whose skin hangs on that bone, the chest was wrung like a wet cloth.

``untwisted`` takes the turn out of the first bone and out of the second, which leaves every joint in its place. ``twists`` measures it, for
the checker.

The hips have an error of the same kind. The CMU lessons were moved onto the model's body with the pelvis tipped by 65 degrees and every
other bone right (``retarget._hips_stand``), the converted ACCAD files themselves hold a pelvis about 100 degrees off the back, and the
people's model learned its runs and its sword swings from the two. ``hips_level`` tips it back."""
from __future__ import annotations

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, joint_positions, quat_multiply, rest_world

CORE = ("spine", "chest", "neck", "head")
WRUNG_DEG = 75.0             # a clip in which no bone of the back turns further than this about its own length is left as it is
TIPPED_DEG = 35.0            # in 997 of 1,000 RoboMoCap recordings the first bone of the back stays within 25 degrees of the pelvis
TWISTED_DEG = 90.0           # no back or neck turns so far in one joint: in 99 of 100 recordings the neck stays under 62 degrees, the back under 17


def _core(name: str | None) -> bool:
    return (name or "").startswith(CORE)


def _angle_about(axis: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """How far each turn (T, 4) goes about ``axis``, in radians from -pi to pi: the twist of its swing and twist."""
    angle = 2 * np.arctan2(turns[:, :3] @ axis, turns[:, 3])
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _along(spec: ArticulationSpec) -> dict[int, tuple[int, np.ndarray, int]]:
    """Each bone of the back: the next bone, the direction to it, and how many bones it carries."""
    index, out = {joint.joint_id: n for n, joint in enumerate(spec.joints)}, {}
    carried: dict[int, list[int]] = {}
    for n, joint in enumerate(spec.joints):
        if joint.parent_id is not None:
            carried.setdefault(index[joint.parent_id], []).append(n)
    for n, joint in enumerate(spec.joints):
        below = carried.get(n, [])
        following = [k for k in below if _core(spec.joints[k].semantic)] or (below if len(below) == 1 else [])
        if not _core(joint.semantic) or not following:
            continue
        way = np.asarray(spec.joints[following[0]].translation, dtype=float)
        if np.linalg.norm(way) > 1e-6:
            out[n] = (following[0], way / np.linalg.norm(way), len(below))
    return out


def twists(spec: ArticulationSpec, clip: MotionClip) -> dict[str, np.ndarray]:
    """How far each bone of the back is turned about its own length (T,), in degrees."""
    column = {name: n for n, name in enumerate(clip.joint_ids)}
    return {spec.joints[n].joint_id: np.degrees(np.abs(_angle_about(way, clip.rotations[:, column[spec.joints[n].joint_id]])))
            for n, (_, way, _) in _along(spec).items() if spec.joints[n].joint_id in column}


def untwisted(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """The same motion, without two bones of the back that turn over against each other. Only a bone that carries nothing but the next
    one can be turned without moving anything, and only a turn that the next one undoes is an error of writing: a head that a recording
    shows from behind is wrong in itself, and stays for the checker to name."""
    column, rotations = {name: n for n, name in enumerate(clip.joint_ids)}, None
    for n, (after, way, carries) in _along(spec).items():
        first, second = spec.joints[n].joint_id, spec.joints[after].joint_id
        if carries != 1 or first not in column or second not in column:
            continue
        turns = (clip.rotations if rotations is None else rotations)
        own = _angle_about(way, turns[:, column[first]])
        if np.degrees(np.abs(own).max(initial=0.0)) <= WRUNG_DEG:
            continue
        rest = np.tile(np.asarray(spec.joints[after].rotation_xyzw, dtype=float), (clip.frames, 1))
        back = rest * np.array([-1.0, -1.0, -1.0, 1.0])
        ways = np.tile(way, (clip.frames, 1))
        given = quat_multiply(axis_angle_to_quat(ways, own), quat_multiply(rest, turns[:, column[second]]))         # what the second then holds
        total = _angle_about(way, given)                                                                           # what is left of the two
        if np.degrees(np.median(np.abs(total[np.degrees(np.abs(own)) > WRUNG_DEG]))) > WRUNG_DEG:
            continue
        rotations = np.array(turns, copy=True)
        half = axis_angle_to_quat(ways, total / 2)
        rotations[:, column[first]] = quat_multiply(quat_multiply(rotations[:, column[first]], axis_angle_to_quat(ways, -own)), half)
        rotations[:, column[second]] = quat_multiply(back, quat_multiply(half * np.array([-1.0, -1.0, -1.0, 1.0]), given))
    if rotations is None:
        return clip
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=clip.root_translation,
                      name=clip.name, source=clip.source, licence=clip.licence)


def tipped(spec: ArticulationSpec, clip: MotionClip) -> tuple[int, int, np.ndarray, np.ndarray] | None:
    """The pelvis, the first bone of the back, the axis from hip to hip and how far the back leans from the pelvis about it (T,), in radians.
    None for a body that is no standing person."""
    part = {joint.semantic: n for n, joint in reversed(list(enumerate(spec.joints)))}
    if spec.family != "humanoid" or not {"pelvis", "thigh_l", "thigh_r"} <= set(part):
        return None
    pelvis, rest = part["pelvis"], joint_positions(rest_world(spec))
    back = [n for n, joint in enumerate(spec.joints) if joint.parent_id == spec.joints[pelvis].joint_id and _core(joint.semantic)]
    across = rest[part["thigh_l"]] - rest[part["thigh_r"]]
    if not back or spec.joints[back[0]].joint_id not in clip.joint_ids or np.linalg.norm(across) < 1e-6:
        return None
    across = across / np.linalg.norm(across)
    return pelvis, back[0], across, _angle_about(across, clip.rotations[:, clip.joint_ids.index(spec.joints[back[0]].joint_id)])


def hips_level(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """The same motion with the pelvis under the back, where it is tipped away from it through the whole clip. The back, the legs and all
    that they carry keep their turns in the world. Needs a skeleton whose bones rest without a turn, as the model's own body is."""
    found = tipped(spec, clip)
    if found is None:
        return clip
    pelvis, _, across, angle = found
    lean = float(np.median(angle))
    if np.degrees(abs(lean)) <= TIPPED_DEG:
        return clip
    rotations = np.array(clip.rotations, copy=True)
    turn = axis_angle_to_quat(np.tile(across, (clip.frames, 1)), np.full(clip.frames, lean))
    back = turn * np.array([-1.0, -1.0, -1.0, 1.0])
    at = clip.joint_ids.index(spec.joints[pelvis].joint_id)
    rotations[:, at] = quat_multiply(rotations[:, at], turn)
    for joint in spec.joints:
        if joint.parent_id == spec.joints[pelvis].joint_id and joint.joint_id in clip.joint_ids:
            n = clip.joint_ids.index(joint.joint_id)
            rotations[:, n] = quat_multiply(back, rotations[:, n])
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=clip.root_translation,
                      name=clip.name, source=clip.source, licence=clip.licence)
