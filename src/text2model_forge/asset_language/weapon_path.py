"""Fit a scored grip and blade to one articulated arm and its measured aperture."""

from dataclasses import replace

import numpy as np

from ..articulation.dof import project_rotation, rotation_error
from ..articulation.motion import (
    axis_angle_to_quat, clip_world, quat_multiply, quat_slerp, quat_to_matrix, swing_twist,
)
from .joint_trajectory import rotation_steps, trajectory_step
from .jump_pose import smooth_rotations
from .motion_score import AIM_SCALE_DEG, GRIP_SCALE_ARM, PERFORMANCE, resolve_beats, sample_program
from .strike import _unit, windows


def _apply(r, v):
    return np.einsum("nij,nj->ni", r, v)


def _increment(q, v):
    return quat_multiply(axis_angle_to_quat(v, np.linalg.norm(v, axis=1)), q)


def _cone(q, hand_axis, arm):
    # Project the measured hand ray into the anatomical cone, accounting for
    # palms whose centre line is slightly oblique to the forearm even at rest.
    ray = quat_to_matrix(q) @ hand_axis
    excess = np.maximum(0, np.arccos((ray @ arm).clip(-1, 1)) - np.radians(41))
    return quat_multiply(axis_angle_to_quat(np.cross(ray, arm), excess), q)


def _constrain(lhs, rhs, upper, flex, wrist, chain, hand_axis, forearm):
    # At a joint stop, re-solve along the tangent of the limit. Simply
    # clipping the unconstrained step loses the blade when the elbow extends.
    mat = np.zeros((len(lhs), 6, 7))
    for i, (q, joint, start) in enumerate(((upper, chain[0], 0), (wrist, chain[2], 4))):
        if joint.axis is None:
            continue
        axis = np.asarray(joint.axis)
        swing, twist = swing_twist(q, axis)
        ray = quat_to_matrix(q) @ axis
        twist_axis = ray + axis
        if joint.twist_lower is not None:
            limit = np.where(twist < joint.twist_lower+.01, -1., (twist > joint.twist_upper-.01)*1.)
            mat[:, 2*i, start:start+3] = limit[:, None]*twist_axis
        if joint.swing_limit is not None:
            mat[:, 2*i+1, start:start+3] = np.cross(axis, ray)*(swing > joint.swing_limit-.01)[:, None]
    ray = quat_to_matrix(wrist) @ hand_axis
    mat[:, 4, 4:] = np.cross(forearm, ray)*((ray @ forearm) < np.cos(np.radians(40.5)))[:, None]
    mat[:, 5, 3] = np.where(flex < chain[1].lower+.01, -1., (flex > chain[1].upper-.01)*1.)
    for _ in range(2):
        delta = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        active = mat*(_apply(mat, delta) > 1e-6)[:, :, None]
        lhs = lhs + 30*active.transpose(0, 2, 1) @ active
    return lhs


def _ik(chain, frame, target, aim, grip_weight, width):
    """Batched damped least squares on SO(3) x hinge x SO(3), in shoulder-parent space."""
    shoulder, elbow, hand = chain
    scale = sum(np.linalg.norm(b.translation) for b in (elbow, hand))
    shaft, hand_axis = (_unit(np.asarray(frame[k])) for k in ("shaft", "hand_axis"))
    offset = np.asarray(frame["offset_m"])/scale
    forearm = _unit(np.asarray(hand.translation))
    n = len(aim)
    upper = np.tile([0., 0., 0., 1.], (n, 1))
    wrist = upper.copy()
    flex = np.full(n, .87)
    axes = np.broadcast_to(np.eye(3), (n, 3, 3))
    target = target/scale
    for iteration in range(24):
        u = quat_to_matrix(upper)
        lower = axis_angle_to_quat(elbow.axis, flex)
        f = u @ quat_to_matrix(lower)
        w = f @ quat_to_matrix(wrist)
        e = u @ (np.asarray(elbow.translation)/scale)
        h = e + f @ (np.asarray(hand.translation)/scale)
        g, d = h + w @ offset, w @ shaft
        # For a positive increment about axis a at p, dg=a x (g-p), dd=a x d.
        a = np.concatenate((axes, (u @ elbow.axis)[:, None], f.transpose(0, 2, 1)), axis=1)
        p = np.concatenate((np.zeros_like(axes), e[:, None], np.repeat(h[:, None], 3, axis=1)), axis=1)
        jt = np.concatenate((grip_weight * np.cross(a, g[:, None]-p), np.cross(a, d[:, None])), axis=2)
        error = np.column_stack((grip_weight * (target-g), aim-d))
        damping = np.array([.019]*3 + [.016] + [.027]*3)
        # Gentle neutral-pose regularization resolves the redundant roll DOF.
        bias = np.column_stack((.003*upper[:, :3], .001*(flex-.87), .009*wrist[:, :3]))
        rhs = _apply(jt, error) - bias
        lhs = _constrain(jt @ jt.transpose(0, 2, 1) + np.diag(damping), rhs,
                         upper, flex, wrist, chain, hand_axis, forearm)
        # Establish the reach first, then resolve redundant shoulder and
        # wrist roll across the whole performance, including phase joins.
        if iteration < 8:
            delta = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        else:
            steps = np.column_stack((rotation_steps(upper), np.diff(flex), rotation_steps(wrist)))
            delta = trajectory_step(lhs, rhs, steps, width)
        delta *= np.minimum(.85, .37/np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8))
        upper = project_rotation(shoulder, _increment(upper, delta[:, :3]))
        flex = (flex + delta[:, 3]).clip(elbow.lower, elbow.upper)
        wrist = _cone(project_rotation(hand, _increment(wrist, delta[:, 4:])), hand_axis, forearm)
    return np.stack((upper, axis_angle_to_quat(elbow.axis, flex), wrist), axis=1)


def _ease(t, start, stop):
    """Match source velocity and acceleration at both ends of a guard blend."""
    u = np.clip((t-start)/(stop-start), 0., 1.)
    return u**3 * (10. - 15.*u + 6.*u**2)


def _bridge(q, start, end):
    """Match both external velocities on the unit quaternion sphere."""
    if end-start < 2:
        return
    a, b = q[start], q[end]
    if a @ b < 0:
        b = -b
    # Use tangent vectors from outside the transition. The original
    # motion inside can be a different donor, including a clipped hinge.
    def tangent(base, other):
        if base @ other < 0:
            other = -other
        return other - (other @ base)*base

    incoming = -tangent(a, q[max(0, start-1)])
    outgoing = tangent(b, q[min(len(q)-1, end+1)])
    t = np.arange(1, end-start)[:, None] / (end-start)
    pose = a + (b-a)*t*t*(3-2*t) + (end-start)*t*(1-t)*((1-t)*incoming-t*outgoing)
    q[start+1:end] = pose / np.maximum(np.linalg.norm(pose, axis=1, keepdims=True), 1.e-12)


def _body(rig, clip, score, strikes, sign):
    q = clip.rotations.copy()
    envelope = np.zeros(clip.frames)
    enter, leave = PERFORMANCE["guard"]["blend"]
    for _, section in strikes:
        t = np.linspace(0, 1, len(q[section]))
        envelope[section] = _ease(t, 0, enter)*(1-_ease(t, leave, 1))
    for name, weight in PERFORMANCE["spine"].items():
        if name not in clip.joint_ids:
            continue
        i = clip.joint_ids.index(name)
        joint = rig.joint(name)
        base = quat_slerp(project_rotation(joint, q[:, i]), [0., 0., 0., 1.], envelope)
        yaw = axis_angle_to_quat([0, 0, 1], -sign*np.radians(score["turn"])*weight)
        lean = axis_angle_to_quat([1, 0, 0], np.radians(score["lean"])*weight)
        q[:, i] = quat_multiply(quat_multiply(yaw, lean), base)
        # The arm solver must see the reachable torso, including motion
        # inherited from other phases such as a jump or a recovery.
        q[:, i] = project_rotation(joint, q[:, i])
    # Pull the free hand back as the weapon shoulder drives forward.
    free = "l" if sign < 0 else "r"
    arm, fore, palm = "upper_arm_" + free, "lower_arm_" + free, "hand_" + free
    if arm in clip.joint_ids and fore in clip.joint_ids:
        for name, axis, degrees in (
            (arm, [1, 0, 0], score["guard.retract"]),
            (fore, rig.joint(fore).axis, score["guard.flex"]),
        ):
            joint = rig.joint(name)
            i = clip.joint_ids.index(name)
            target = project_rotation(joint, axis_angle_to_quat(axis, np.radians(degrees)))
            source = project_rotation(joint, q[:, i]).copy()
            for _, section in strikes:
                start, end = section.start, section.stop-1
                first = start + round(enter*(end-start))
                last = start + round(leave*(end-start))
                source[first:last+1] = target[first:last+1]
                _bridge(source, start, first)
                _bridge(source, last, end)
            q[:, i] = project_rotation(joint, source)
        if palm in clip.joint_ids:
            i = clip.joint_ids.index(palm)
            joint = rig.joint(palm)
            # The score controls the guarding elbow, not the free wrist.
            # Carry its own motion across the replaced donor frames.
            source = project_rotation(joint, q[:, i]).copy()
            for _, section in strikes:
                _bridge(source, section.start, section.stop-1)
            q[:, i] = project_rotation(joint, source)
    return replace(clip, rotations=q)


def _balance_elbow(rig, clip, chain, frame, width):
    """Relax both ball joints while holding the complete hand transform fixed.

    A swivel about the shoulder-to-wrist line moves the elbow on a circle.
    Right-multiply the shoulder by that turn in its local frame, and the
    wrist by the inverse in its own frame. This also works for nonidentity
    bind rotations. The hinge, grip and every descendant remain unchanged.
    """
    if clip.frames < 3:
        return
    ids = [joint.joint_id for joint in rig.joints]
    shoulder, forearm, hand = [ids.index(joint.joint_id) for joint in chain]
    slots = [clip.joint_ids.index(joint.joint_id) for joint in chain[::2]]
    world = clip_world(rig, clip)
    axis = world[:, hand, :3, 3] - world[:, shoulder, :3, 3]
    length = np.linalg.norm(axis, axis=1)
    axis /= np.maximum(length[:, None], 1.e-10)
    local = np.einsum("ntji,nj->nti", world[:, [shoulder, hand], :3, :3], axis)
    local[:, 1] *= -1
    q = clip.rotations[:, slots]
    # For q=(v,w), the new scalar part is w cos(t/2) - (v.axis) sin(t/2).
    # Maximize its square for both joints, with one identity prior per link
    # to keep the authored posture when the solution is underdetermined.
    w = q[:, :, 3]
    v = (q[:, :, :3] * local).sum(axis=2)
    angle = np.arctan2(-2*(w*v).sum(axis=1), len(chain)+(w*w-v*v).sum(axis=1))
    # Bias relief toward loaded shoulders. A neutral carry needs little roll.
    angle *= np.clip(2*(1-w[:, 0]**2), 0., 1.)
    n = clip.frames
    angle = trajectory_step(np.ones((n, 1, 1)), angle[:, None], np.zeros((n-1, 1)), width)[:, 0]
    edge = np.arange(n)
    extent = max(1., 3*width)
    angle *= _ease(np.minimum(edge, edge[::-1]), 0., extent)
    palm = world[:, hand, :3, :3] @ _unit(np.asarray(frame["hand_axis"]))
    bone = world[:, hand, :3, 3] - world[:, forearm, :3, 3]
    if np.min(np.linalg.norm(bone, axis=1)) < 1.e-8:
        return
    bone = _unit(bone)

    def turn(amount):
        return quat_multiply(q, axis_angle_to_quat(local, np.repeat(amount[:, None], 2, axis=1)))

    def legal(amount):
        test = turn(amount)
        moved = _apply(quat_to_matrix(axis_angle_to_quat(axis, amount)), bone)
        # Leave a quarter degree below the grip audit for resampling.
        valid = (moved*palm).sum(axis=1) >= np.cos(np.radians(45. - .25))
        for i, joint in enumerate(chain[::2]):
            valid &= rotation_error(joint, test[:, i]) <= 1.e-9
        return valid & (length > 1.e-10)

    # Bound the scalar, never clip joints independently (that loses the
    # blade). Spread active bounds out in time to avoid isolated stop pops.
    valid = legal(angle)
    if not valid.all():
        lo, hi = valid.astype(float), np.ones(n)
        for _ in range(12):
            mid = (lo + hi) / 2
            valid = legal(mid*angle)
            lo, hi = np.where(valid, mid, lo), np.where(valid, hi, mid)
        limit = lo.copy()
        for k in range(1, min(n, int(np.ceil(extent)))):
            blend = _ease(k, 0., extent)
            limit[k:] = np.minimum(limit[k:], lo[:-k]*(1-blend) + blend)
            limit[:-k] = np.minimum(limit[:-k], lo[k:]*(1-blend) + blend)
        angle *= limit
        # A nonconvex feasible interval can cross a swing/twist branch cut.
        if not legal(angle)[angle != 0.].all():
            return
    result = turn(angle)
    adjacent = np.sum(result[1:]*result[:-1], axis=-1)
    result[1:] *= np.cumprod(np.where(adjacent < 0, -1., 1.), axis=0)[..., None]
    clip.rotations[:, slots] = result


def solve_path(rig, clip, program, part, frame, *, whole_body=False):
    ids = [j.joint_id for j in rig.joints]
    side = part.socket[-1]
    sign = 1 if side == "l" else -1
    names = ["upper_arm_" + side, "lower_arm_" + side, part.socket]
    chain = [rig.joints[ids.index(name)] for name in names]
    if (any(b.parent_id != a.joint_id for a, b in zip(chain, chain[1:]))
            or [j.kind for j in chain] != ["ball", "revolute", "ball"]
            or chain[1].axis is None or chain[1].lower is None or chain[1].upper is None):
        raise ValueError("weapon path needs a connected shoulder, elbow and wrist")
    times = np.arange(clip.frames)/clip.fps
    score = sample_program(program, times)
    strikes = list(windows(program, part, times))
    if any(t.channel.startswith("guard.") for t in program.tracks):
        free = "l" if side == "r" else "r"
        if any(name + free not in clip.joint_ids for name in ("upper_arm_", "lower_arm_")):
            raise ValueError("guard tracks require an articulated free arm")
    posed = _body(rig, clip, score, strikes, sign)
    world = clip_world(rig, posed)
    parent = world[:, ids.index(chain[0].parent_id), :3, :3].transpose(0, 2, 1)
    from .body_frame import BodyFrame

    from .motion_score import path_loss

    body = BodyFrame.measure(rig, world, part.socket)
    grip, aim = body.project(score["grip"], score["aim"])
    reach = grip - world[:, ids.index(names[0]), :3, 3]
    indices = [clip.joint_ids.index(s) for s in names]
    # Compare isotropic and tolerance-scaled least squares after smoothing.
    # Choose once per clip. A low mean can hide a sharp miss during a cut,
    # and splicing per-frame winners can introduce jumps in elbow rotation.
    chord = 2 * np.sin(np.radians(AIM_SCALE_DEG) / 2)
    # The fastest authored beat interval sets the upper motion bandwidth.
    # Keep the previous smoothing window as a ceiling for long holds.
    beats = resolve_beats(program)
    shortest = min((b.t-a.t)*phase.seconds/phase.rate for phase in program.phases
                   for a, b in zip(beats[phase.id], beats[phase.id][1:]))
    horizon = min(.032, shortest/(2*np.pi))

    def solve(weight):
        q = _ik(chain, frame, _apply(parent, reach), _apply(parent, aim), weight, clip.fps*horizon)
        q = smooth_rotations(q, clip.fps, sigma=horizon)
        for i in (0, 2):
            q[:, i] = project_rotation(chain[i], q[:, i])
        posed.rotations[:, indices] = q
        wrist = clip_world(rig, posed)[:, ids.index(part.socket)]
        rotation = wrist[:, :3, :3]
        actual = wrist[:, :3, 3] + rotation @ np.asarray(frame["offset_m"])
        direction = rotation @ _unit(np.asarray(frame["shaft"]))
        distance = np.linalg.norm(actual - grip, axis=1) / body.arm
        angle = np.degrees(np.arccos(np.sum(direction * aim, axis=1).clip(-1., 1.)))
        loss = path_loss(distance, angle)
        rms = np.sqrt(np.mean(np.square([distance/GRIP_SCALE_ARM, angle/AIM_SCALE_DEG]), axis=1))
        return float(loss.mean() + loss.max()), q, rms, weight

    best = min((solve(1.), solve(chord / GRIP_SCALE_ARM)), key=lambda c: c[0])
    # A joint limit can saturate just one component even after normalization.
    # Balance the residuals by a damped step in log weight space, keeping
    # the whole motion and refusing trades that increase the mean error.
    _, q, rms, weight = best
    if max(rms) > 1. and min(rms) < 1.:
        ratio = np.clip(rms[0] / max(rms[1], 1.e-9), 1./16, 16.)
        trial = solve(weight * ratio**.25)
        if max(trial[2]) < max(rms) and trial[2] @ trial[2] < rms @ rms:
            q = trial[1]
    posed.rotations[:, indices] = q
    from .locomotion import coordinated

    if whole_body or coordinated(program):
        _balance_elbow(rig, posed, chain, frame, clip.fps*horizon)
    report = [{"phase": name, "target": part.id, "socket": part.socket, "source": "weapon score"}
              for name, _ in strikes]
    return posed, report
