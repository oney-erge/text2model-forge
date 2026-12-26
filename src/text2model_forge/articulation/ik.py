"""Inverse kinematics on motion clips: foot planting, two-bone reach and finger curls.

These are the bounded edits the director applies (plan §4 K: ``set_contact``, finger commands).
They change joint rotations in the clip; they never move the rest mesh or relax limits.
"""
from __future__ import annotations

import numpy as np

from .contracts import ArticulationSpec
from .motion import MotionClip, axis_angle_to_quat, bind_matrices, clip_world, matrix_to_quat, quat_multiply


STRAIGHT = 0.05                         # the sine of a bend that no longer tells which way a joint bends (3 degrees)
WRONG_SIDE = np.radians(5.0)            # a joint posed this far outside its limits is meant to be there


def _local_delta(spec: ArticulationSpec, world_frame: np.ndarray, joint_index: int, rotation_world: np.ndarray,
                 index: dict[str, int], bind: np.ndarray) -> np.ndarray:
    """Delta rotation (quaternion) that gives ``joint_index`` the requested world rotation."""
    joint = spec.joints[joint_index]
    parent_rotation = world_frame[index[joint.parent_id], :3, :3] if joint.parent_id else np.eye(3)
    local = parent_rotation.T @ rotation_world
    return matrix_to_quat(bind[joint_index, :3, :3].T @ local)


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    c = float(np.clip(np.dot(a, b), -1, 1))
    if s < 1e-9:
        return np.eye(3)
    axis /= s
    angle = np.arctan2(s, c)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _hinge_angle(q: np.ndarray, axis: np.ndarray) -> float:
    """The signed angle of a local rotation (quaternion, xyzw) about a hinge axis."""
    q = np.asarray(q, dtype=np.float64)
    q = q * (1.0 if q[3] >= 0 else -1.0)
    axis = np.asarray(axis, dtype=np.float64) / max(float(np.linalg.norm(axis)), 1e-12)
    return float(2 * np.arctan2(float(q[:3] @ axis), q[3]))


def _hinge_for_reach(frame: np.ndarray, axis: np.ndarray, lower_vector: np.ndarray, offset: np.ndarray,
                     distance: float, lower: float, upper: float, current: float, reach) -> float:
    """The hinge angle in [lower, upper] whose reach is ``distance``, nearest ``current``.

    ``frame`` turns the middle joint's local axes into world axes at angle 0; ``offset`` runs from the upper joint to
    the middle one. With v the effector offset and u = frame^T offset, reach^2 = c0 + A cos(angle) + B sin(angle)."""
    k = np.asarray(axis, dtype=np.float64) / max(float(np.linalg.norm(axis)), 1e-12)
    v = np.asarray(lower_vector, dtype=np.float64)
    u = frame.T @ np.asarray(offset, dtype=np.float64)
    along = float(u @ k) * float(k @ v)
    a = 2.0 * (float(u @ v) - along)
    b = 2.0 * float(u @ np.cross(k, v))
    c0 = float(u @ u) + float(v @ v) + 2.0 * along
    size = float(np.hypot(a, b))
    if size < 1e-12:
        return float(np.clip(current, lower, upper))
    phase = float(np.arctan2(b, a))
    spread = float(np.arccos(np.clip((distance * distance - c0) / size, -1.0, 1.0)))
    solutions = [(phase + sign * spread + np.pi) % (2 * np.pi) - np.pi for sign in (1.0, -1.0)]
    inside = [s for s in solutions if lower - 1e-9 <= s <= upper + 1e-9]
    if inside:
        # A joint (nearly) straight at rest has a solution on each side. Stay on the side the joint is bent to; near
        # straight, take its natural side (where most of its range is), so a deepening bend never runs into the
        # short side's limit and flips.
        side = np.sign(current) if abs(current) > np.radians(2.0) else np.sign(lower + upper)
        pool = [s for s in inside if np.sign(s) == side] or inside
        return float(min(pool, key=lambda s: abs(s - current)))
    return float(min((lower, upper), key=lambda s: abs(reach(s) - distance)))


def _fold_axes(world: np.ndarray, a: int, b: int, c: int, toes: list[int]) -> np.ndarray:
    """(T, 3) unit world axes about which a middle joint without a hinge is bent, for a chain at joints a, b, c of (T, J, 4, 4) frames.

    A person's own skeleton does not say how its knee bends. Bent about a fixed axis, to the side that came first, a sitting person's
    thighs were turned from level to straight down in every frame a foot was planted (26 December). The posed leg says it: the axis is
    square to its two bones. A leg that is almost straight in a frame takes the axis of its bent frames, carried by the upper bone; one
    that is straight throughout bends its knee to where the toes point."""
    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    place, turn = world[..., :3, 3], world[:, a, :3, :3]
    upper = unit(place[:, b] - place[:, a])
    bent = np.cross(upper, unit(place[:, c] - place[:, b]))                    # as long as the sine of the bend
    usual = np.einsum("tji,tj->i", turn, bent * np.linalg.norm(bent, axis=1, keepdims=True))
    if np.linalg.norm(bent, axis=1).max(initial=0.0) > STRAIGHT:
        carried = np.einsum("tij,j->ti", turn, unit(usual))
    elif toes:
        carried = np.cross(place[:, c] - place[:, toes].mean(axis=1), upper) * -1.0
    else:
        carried = turn[:, :, 0]
    carried = unit(carried - (carried * upper).sum(axis=1, keepdims=True) * upper)
    return unit(bent + STRAIGHT * carried)


def two_bone_ik(clip: MotionClip, spec: ArticulationSpec, effector_id: str, targets: np.ndarray,
                weights: np.ndarray, *, keep_effector_orientation: bool = True) -> MotionClip:
    """Move a three-joint chain (upper, middle, effector) so the effector reaches targets.

    The middle joint bends only about its own hinge axis and within its limits, and one without a hinge in the plane
    it is posed in (``_fold_axes``); the upper joint then aims the chain. ``weights`` (T,) blends the original pose (0) with the solved one (1).
    An out-of-range target is reached as far as the limits allow, never by breaking them.
    """
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    effector = spec.joint(effector_id)
    middle = spec.joint(effector.parent_id) if effector.parent_id else None
    upper = spec.joint(middle.parent_id) if middle and middle.parent_id else None
    if middle is None or upper is None:
        raise ValueError(f"{effector_id} needs two ancestors for two-bone IK")
    a, b, c = index[upper.joint_id], index[middle.joint_id], index[effector.joint_id]
    position = {j: k for k, j in enumerate(clip.joint_ids)}
    for joint_id in (upper.joint_id, middle.joint_id, effector.joint_id):
        if joint_id not in position:
            raise ValueError(f"clip does not animate {joint_id}")
    rotations = clip.rotations.copy()
    bind = bind_matrices(spec)
    world = clip_world(spec, clip)
    hinge = middle.kind == "revolute" and middle.axis is not None
    axis_local = np.asarray(middle.axis if middle.axis is not None else (1.0, 0.0, 0.0))
    lower = middle.lower if hinge else 0.0
    upper_limit = middle.upper if hinge else np.pi * 0.95
    toes = [index[child] for child in spec.children()[effector_id]] if (effector.semantic or "").startswith("foot") else []
    folds = None if hinge else _fold_axes(world, a, b, c, toes)
    previous: float | None = None
    for t in range(clip.frames):
        w = float(weights[t])
        if w <= 0:
            previous = None                     # the next plant starts from the posed leg, not from the last plant's
            continue
        frame = world[t]
        pa, pb, pc = frame[a, :3, 3], frame[b, :3, 3], frame[c, :3, 3]
        target = pc + w * (np.asarray(targets[t]) - pc)
        l1, l2 = np.linalg.norm(pb - pa), np.linalg.norm(pc - pb)
        # Interior angle needed at the middle joint, then the bend that produces it.
        distance = float(np.clip(np.linalg.norm(target - pa), abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6))
        cos_interior = (l1 * l1 + l2 * l2 - distance * distance) / (2 * l1 * l2)
        needed_bend = np.pi - np.arccos(np.clip(cos_interior, -1, 1))
        lower_vector = np.linalg.inv(frame[b])[:3, :3] @ (pc - pb)            # effector offset in middle's frame
        posed = rotations[t, position[middle.joint_id]]
        posed_bend = _hinge_angle(posed, axis_local) if hinge else 0.0
        # The middle joint's frame at bend 0. A posed knee may be turned off its hinge as well (a sampled motion, a carried
        # capture, a frame in which a turn is eased): that part stays as posed and only the bend is solved. Written as a
        # pure hinge, such a knee was thrown round in the frame a plant took hold (23 December).
        hinge_frame = frame[b, :3, :3] @ _rotation_matrix(axis_local, -posed_bend) if hinge else None

        def reach(angle: float) -> float:
            rot = hinge_frame @ _rotation_matrix(axis_local, angle)
            return float(np.linalg.norm(pb + rot @ lower_vector - pa))

        if hinge:
            # The hinge angle is measured from the bind pose, which may already be bent (a quadruped's stifle rests
            # at about 40 degrees). Solve reach(angle) = distance exactly: reach^2 = c0 + A cos + B sin. Of the
            # solutions inside the limits, keep the one nearest the posed angle; with none inside, the nearer limit.
            # The previous frame's solution is the reference once there is one (continuity), else the posed angle.
            # A sampled motion can bend the knee to the far side of its limits (-36 degrees where 0 to 150 are allowed). The limits
            # threw it over to the other side in the frame a plant took hold, 60 to 165 degrees at once (24 December): moving a
            # foot by a hand's width is no reason to turn a leg over, so such a frame may be solved on the side it is posed on.
            low, high = lower, upper_limit
            if not lower - WRONG_SIDE <= posed_bend <= upper_limit + WRONG_SIDE:
                low, high = -max(abs(lower), abs(upper_limit)), max(abs(lower), abs(upper_limit))
            reference = previous if previous is not None else posed_bend
            angle = _hinge_for_reach(hinge_frame, axis_local, lower_vector, pb - pa, distance,
                                     low, high, reference, reach)
            previous = angle
            if w < 1.0:
                # While a plant eases in or out, the bend goes over to the animation's with the weight. The solver follows
                # its own last answer, which after a long plant can be the other way to fold the leg; at the end of the
                # ease the knee then jumped back to the animation in one frame (strafe and dance clips of T2,
                # 23 December). Where both are the same answer nothing changes.
                home = _hinge_for_reach(hinge_frame, axis_local, lower_vector, pb - pa, distance,
                                        low, high, posed_bend, reach)
                angle = home + w * (angle - home)
            new_middle_world = hinge_frame @ _rotation_matrix(axis_local, angle)
        else:
            first, second = pb - pa, pc - pb
            bend = float(np.arctan2(np.cross(first, second) @ folds[t], first @ second))
            new_middle_world = _rotation_matrix(folds[t], min(needed_bend, upper_limit) - bend) @ frame[b, :3, :3]
        new_c = pb + new_middle_world @ lower_vector
        # Aim the upper joint so the effector lands as close to the target as the bend allows.
        aim = _rotation_between(new_c - pa, target - pa)
        rot_a = aim @ frame[a, :3, :3]
        rot_b = aim @ new_middle_world
        updated = frame.copy()
        updated[a, :3, :3] = rot_a
        updated[b, :3, :3] = rot_b
        rotations[t, position[upper.joint_id]] = _local_delta(spec, updated, a, rot_a, index, bind)
        if hinge:
            turn = axis_angle_to_quat(axis_local / max(float(np.linalg.norm(axis_local)), 1e-12), np.asarray(angle - posed_bend))
            rotations[t, position[middle.joint_id]] = quat_multiply(posed, turn)
        else:
            rotations[t, position[middle.joint_id]] = _local_delta(spec, updated, b, rot_b, index, bind)
        if keep_effector_orientation and effector.kind == "revolute" and effector.axis is not None:
            # A hinged effector (a hock) can hold its world angle only about its hinge, blended by the weight, so a
            # fading plant (a body rolling onto its side) never twists it off its axis.
            held = _hinge_angle(_local_delta(spec, updated, c, frame[c, :3, :3], index, bind), effector.axis)
            posed = _hinge_angle(rotations[t, position[effector.joint_id]], effector.axis)
            rotations[t, position[effector.joint_id]] = matrix_to_quat(
                _rotation_matrix(np.asarray(effector.axis), posed + w * (held - posed)))
        elif keep_effector_orientation:
            delta = _local_delta(spec, updated, c, frame[c, :3, :3], index, bind)
            limit = effector.swing_limit if effector.kind == "ball" and effector.swing_limit else np.pi
            angle = float(2 * np.arccos(min(abs(delta[3]), 1.0)))
            if angle > limit:
                axis = delta[:3] * np.sign(delta[3] + 1e-12)
                axis = axis / max(np.linalg.norm(axis), 1e-12)
                delta = np.concatenate([axis * np.sin(limit / 2), [np.cos(limit / 2)]])
            rotations[t, position[effector.joint_id]] = delta
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                      root_translation=clip.root_translation.copy(),
                      translations=None if clip.translations is None else clip.translations.copy(),
                      contacts=clip.contacts, contact_ids=list(clip.contact_ids), name=clip.name,
                      source=f"{clip.source}+ik", licence=clip.licence)


def detect_contacts(spec: ArticulationSpec, clip: MotionClip, effector_ids: list[str], *, height_fraction: float = 0.03,
                    speed_heights: float = 1.2) -> np.ndarray:
    """(T, E) contact guesses from effector height and speed."""
    world = clip_world(spec, clip)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    positions = world[:, [index[e] for e in effector_ids]][..., :3, 3]
    body = float(np.ptp(world[0, :, :3, 3], axis=0).max()) or 1.0
    height = positions[..., 2]
    speed = np.zeros_like(height)
    speed[1:] = np.linalg.norm(np.diff(positions, axis=0), axis=2) * clip.fps
    speed[0] = speed[1] if len(speed) > 1 else 0
    return (height - height.min(axis=0, keepdims=True) < height_fraction * body * 3) & (speed < speed_heights * body)


def _intervals(flags: np.ndarray, circular: bool, positions: np.ndarray | None = None, far: float = np.inf) -> list[np.ndarray]:
    """The runs of contact. A loop's last and first run are one stand, but only where the foot is at the same place in both: a walk that
    travels ends its cycle a stride further on, and the one lock point stretched both legs of the first and last steps out to it
    (seen in pictures of walks and of our own training rows, 24 December)."""
    frames = np.flatnonzero(flags)
    if not len(frames):
        return []
    pieces = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
    if circular and len(pieces) > 1 and flags[0] and flags[-1] and (
            positions is None or np.linalg.norm(positions[-1, :2] - positions[0, :2]) <= far):
        pieces = [np.concatenate([pieces[-1], pieces[0]])] + pieces[1:-1]
    return pieces


STAY, SLIDE = 0.15, 1.0                      # in leg lengths: how far a standing foot may be from its place, and its speed over a whole stand


def _stands(interval: np.ndarray, positions: np.ndarray, far: float, fastest: float) -> list[np.ndarray]:
    """The parts of one guessed contact in which the foot stays within ``far`` of a place, the longest found first.

    Slow steps are low and slow all through, so several of them read as one contact, and the foot was held in one place while the
    body walked on: in 591 of 2,640 of T2's tries of people a foot was pulled more than 0.2 body heights away, and people ended
    standing with both legs aslant (24 December). A part the foot crosses faster than ``fastest`` a frame is a step, not a stand."""
    kept, todo = [], [np.asarray(interval)]
    while todo:
        part = todo.pop()
        if len(part) < 2:
            continue
        at, best, start = positions[part, :2], (0, 0), 0
        for end in range(len(part)):
            while np.linalg.norm(at[start:end + 1] - (at[start:end + 1].min(axis=0) + at[start:end + 1].max(axis=0)) / 2, axis=1).max() > far:
                start += 1
            if end + 1 - start > best[1] - best[0]:
                best = (start, end + 1)
        a, b = best
        if np.ptp(at[a:b], axis=0).max() <= fastest * (b - a):
            kept.append(part[a:b])
        if (a, b) != (0, len(part)):
            todo += [part[:a], part[b:]]
    return sorted(kept, key=lambda part: int(part[0]))


def _standing(intervals: list[np.ndarray], positions: np.ndarray, fastest: float, max_blend_frames: int) -> list[np.ndarray]:
    """One foot's contact intervals, each shortened until its entry and its release fit into the swing beside it.

    Contacts are guessed from height and speed, and a low, slow swing reads as contact. T2's walks came out as two plants
    a frame apart with a whole stride between their lock points; the foot was held through its swing and crossed the
    stride in that one frame (302 of 1,320 clips, 23 December). An ease has half of the free frames to the foot's
    neighbouring plant. Where the foot would have to move more than ``fastest`` a frame in them, the plant gives up its
    outermost frame: the foot is not standing there, and the lock point moves towards where it does stand."""
    intervals = [np.asarray(interval) for interval in intervals]
    trimmed = True
    while trimmed:
        trimmed = False
        intervals = [interval for interval in intervals if len(interval)]
        starts = sorted(int(interval[0]) for interval in intervals)
        ends = sorted(int(interval[-1]) for interval in intervals)
        for n, interval in enumerate(intervals):
            for edge in (0, -1):
                if not len(interval):
                    break
                if edge == 0:
                    gap = min((int(interval[0]) - end for end in ends if end < interval[0]), default=None)
                else:
                    gap = min((start - int(interval[-1]) for start in starts if start > interval[-1]), default=None)
                if gap is None:                               # the clip's own first or last plant on that side
                    continue
                lock = positions[interval[len(interval) // 2]].copy()
                lock[2] = positions[interval, 2].min()
                needed = int(np.ceil(1.5 * np.linalg.norm(lock - positions[interval[edge]]) / fastest - 1e-9))
                if needed > min(max_blend_frames, (gap - 1) // 2):
                    interval = interval[1:] if edge == 0 else interval[:-1]
                    intervals[n] = interval
                    trimmed = True
    return [interval for interval in intervals if len(interval)]


SOFT_FROM, SOFT_TO = 0.96, 0.99              # of the leg's length: where a plant's pull on the leg begins to give, and what it never passes


def _within_reach(targets: np.ndarray, animated: np.ndarray, hip: np.ndarray, leg: float) -> np.ndarray:
    """A plant's targets, drawn towards the hip where they would stretch the leg further than the animation does.

    A lock point is as low as the foot ever is in its interval, and the body moves on above it: in 175 of T2's 1,320
    delivered exam clips a knee the model had bent 10 to 40 degrees was pulled to its limit, dead straight, and held
    there for half a second to two (23 December). A plant may use the extension the animated leg itself has; beyond
    that it gives softly and never reaches the last hundredth of the leg."""
    reach = targets - hip
    asked = np.linalg.norm(reach, axis=1)
    start, end = SOFT_FROM * leg, SOFT_TO * leg
    soft = np.where(asked > start, end - (end - start) * np.exp(-(asked - start) / (end - start)), asked)
    most = np.maximum(np.linalg.norm(animated - hip, axis=1), soft)
    over = asked > most
    out = targets.copy()
    out[over] = hip[over] + reach[over] * (most[over] / asked[over])[:, None]
    return out


def plant_feet(clip: MotionClip, spec: ArticulationSpec) -> MotionClip:
    """``plant_contacts`` on every foot and paw the rig has (generated motion slides its feet; M4 results, 10 December).

    Contacts are found from the clip itself, so a clip in the air (flying, swimming) has none and comes back unchanged;
    a rig without feet or paws comes back unchanged too."""
    from .skeletons import effectors

    feet = [e for e in effectors(spec, "foot") + effectors(spec, "paw") if e in clip.joint_ids]
    return plant_contacts(clip, spec, feet) if feet else clip


def plant_contacts(clip: MotionClip, spec: ArticulationSpec, effector_ids: list[str], contacts: np.ndarray | None = None,
                   *, blend_frames: int = 3, loop: bool | None = None, max_correction_speed: float = 2.0,
                   max_blend_frames: int = 12) -> MotionClip:
    """Lock each effector's horizontal position during its contact intervals (removes foot skate).

    The lock point is the effector's position in the middle of the interval, which halves the
    largest correction. Looping clips join the last and first intervals. Entry and exit ease over
    ``blend_frames`` with a smoothstep, so planting does not create pops; a larger correction eases over more frames,
    so the foot moves back to its animated place at no more than ``max_correction_speed`` leg lengths a second (at most
    ``max_blend_frames``, and at most half the swing to the foot's next or previous contact). A slow walk with a long
    stance ended its plant with the foot 0.2 body heights behind its animated place and snapped it back in 3 frames
    (board review, 9 December: walk_cautious). A plant whose entry or release does not fit into the swing beside it
    is shortened first (``_standing``), a guessed contact is held only where the foot stays (``_stands``), and the clip's ``contacts`` are the frames each foot is held in. A plant does
    not stretch the leg further than the animation does (``_within_reach``).
    """
    guessed = contacts is None
    if guessed:
        contacts = detect_contacts(spec, clip, effector_ids)
    contacts = np.asarray(contacts, dtype=bool)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    if loop is None:
        start, end = clip.rotations[0], clip.rotations[-1]
        loop = bool(np.max(2 * np.arccos(np.abs(np.sum(start * end, axis=1)).clip(0, 1))) < 0.35)
    result = clip
    held = contacts.copy()                                # the frames each foot is really held in
    rest = clip_world(spec, MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[:1],
                                       root_translation=clip.root_translation[:1]))[0, :, :3, 3]
    for e, effector_id in enumerate(effector_ids):
        world = clip_world(spec, result)
        positions = world[:, index[effector_id], :3, 3]
        chain = [effector_id]
        while len(chain) < 3 and spec.joint(chain[-1]).parent_id:
            chain.append(spec.joint(chain[-1]).parent_id)
        leg = sum(float(np.linalg.norm(rest[index[a]] - rest[index[b]])) for a, b in zip(chain, chain[1:])) or 1.0
        per_frame = max_correction_speed * leg / clip.fps
        targets = positions.copy()
        weights = np.zeros(result.frames)
        # A release may run at twice the eased speed when the swing is short, never faster: see _standing.
        intervals = _intervals(contacts[:, e], loop, positions, STAY * leg)
        if guessed:                                       # told contacts are held as they are told
            intervals = [part for interval in intervals for part in _stands(interval, positions, STAY * leg, SLIDE * leg / clip.fps)]
        intervals = _standing(intervals, positions, 2.0 * per_frame, max_blend_frames)
        held[:, e] = False
        for interval in intervals:
            held[interval, e] = True
        starts = sorted(int(i[0]) for i in intervals)
        ends = sorted(int(i[-1]) for i in intervals)
        for interval in intervals:
            # A blend never takes more than half the swing to this foot's next or previous contact (a trot's swing is
            # short; a 12-frame release let the foot drift along the floor).
            after = min((s0 - int(interval[-1]) for s0 in starts if s0 > interval[-1]), default=result.frames)
            before = min((int(interval[0]) - e0 for e0 in ends if e0 < interval[0]), default=result.frames)
            room = {0: max(blend_frames, before // 2), -1: max(blend_frames, after // 2)}
            middle = interval[len(interval) // 2]
            lock = positions[middle].copy()
            lock_track = np.tile(lock, (len(interval), 1))
            lock_track[:, 2] = positions[interval, 2].min()
            targets[interval] = lock_track
            weights[interval] = 1.0
            for edge, step in ((0, -1), (-1, 1)):
                offset = lock_track[edge] - positions[interval[edge]]
                frames = int(np.clip(np.ceil(1.5 * np.linalg.norm(offset) / per_frame), blend_frames,
                                     min(max_blend_frames, room[edge])))
                for k in range(1, frames + 1):
                    fade = 1 - k / (frames + 1)
                    fade = fade * fade * (3 - 2 * fade)
                    frame = interval[edge] + step * k
                    if 0 <= frame < result.frames and weights[frame] < fade:
                        weights[frame] = fade
                        targets[frame] = positions[frame] + offset
        if len(chain) == 3:
            targets = _within_reach(targets, positions, world[:, index[chain[2]], :3, 3], leg)
        result = two_bone_ik(result, spec, effector_id, targets, weights)
    return MotionClip(fps=result.fps, joint_ids=list(result.joint_ids), rotations=result.rotations,
                      root_translation=result.root_translation, translations=result.translations,
                      contacts=held, contact_ids=list(effector_ids), name=result.name, source=result.source,
                      licence=result.licence)


def curl_fingers(clip: MotionClip, spec: ArticulationSpec, joint_ids: list[str], angle: float, *,
                 start_fraction: float = 0.0, end_fraction: float = 1.0) -> MotionClip:
    """Ramp revolute finger joints by ``angle`` radians about their hinge axes (negative opens).

    The ramp eases in from ``start_fraction`` to ``end_fraction`` of the clip and holds; limits are
    clamped to each joint's range.
    """
    rotations = clip.rotations.copy()
    position = {j: k for k, j in enumerate(clip.joint_ids)}
    t = np.linspace(0, 1, clip.frames)
    ramp = np.clip((t - start_fraction) / max(end_fraction - start_fraction, 1e-6), 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    for joint_id in joint_ids:
        joint = spec.joint(joint_id)
        if joint_id not in position or joint.axis is None:
            continue
        values = angle * ramp
        if joint.kind == "revolute":
            values = np.clip(values, joint.lower, joint.upper)
        delta = axis_angle_to_quat(np.tile(np.asarray(joint.axis), (clip.frames, 1)), values)
        rotations[:, position[joint_id]] = quat_multiply(rotations[:, position[joint_id]], delta)
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                      root_translation=clip.root_translation.copy(), translations=clip.translations,
                      contacts=clip.contacts, contact_ids=list(clip.contact_ids), name=clip.name,
                      source=f"{clip.source}+fingers", licence=clip.licence)
