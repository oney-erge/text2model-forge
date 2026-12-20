"""Fit a scored grip and blade to one articulated arm and its measured aperture."""

from dataclasses import replace

import numpy as np

from ..articulation.motion import (
    axis_angle_to_quat, clip_world, quat_multiply, quat_slerp, quat_to_matrix, swing_twist,
)
from .jump_pose import smooth_rotations
from .motion_score import PERFORMANCE, sample_program
from .strike import _ease, _unit, windows


def _apply(r, v):
    return np.einsum("nij,nj->ni", r, v)


def _increment(q, v):
    return quat_multiply(axis_angle_to_quat(v, np.linalg.norm(v, axis=1)), q)


def _ball(q, joint):
    axis = joint.axis
    if axis is None:
        return q
    swing, twist = swing_twist(q, axis)
    pure = quat_multiply(q, axis_angle_to_quat(axis, -twist))
    limit = joint.swing_limit if joint.swing_limit is not None else np.pi
    limited = quat_slerp(pure, [0., 0., 0., 1.], 1-np.minimum(1, limit/np.maximum(swing, 1e-9)))
    if joint.twist_lower is not None:
        twist = twist.clip(joint.twist_lower, joint.twist_upper)
    return quat_multiply(limited, axis_angle_to_quat(axis, twist))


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
    return np.linalg.solve(lhs, rhs[..., None])[..., 0]


def _ik(chain, frame, target, aim):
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
    for _ in range(24):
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
        jt = np.concatenate((np.cross(a, g[:, None]-p), np.cross(a, d[:, None])), axis=2)
        error = np.column_stack((target-g, aim-d))
        damping = np.array([.019]*3 + [.016] + [.027]*3)
        # Gentle neutral-pose regularization resolves the redundant roll DOF.
        bias = np.column_stack((.003*upper[:, :3], .001*(flex-.87), .009*wrist[:, :3]))
        rhs = _apply(jt, error) - bias
        delta = _constrain(jt @ jt.transpose(0, 2, 1) + np.diag(damping), rhs, upper, flex, wrist, chain, hand_axis, forearm)
        delta *= np.minimum(.85, .37/np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8))
        upper = _ball(_increment(upper, delta[:, :3]), shoulder)
        flex = (flex + delta[:, 3]).clip(elbow.lower, elbow.upper)
        wrist = _cone(_ball(_increment(wrist, delta[:, 4:]), hand), hand_axis, forearm)
    return np.stack((upper, axis_angle_to_quat(elbow.axis, flex), wrist), axis=1)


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
        base = quat_slerp(q[:, i], [0., 0., 0., 1.], envelope)
        yaw = axis_angle_to_quat([0, 0, 1], -sign*np.radians(score["turn"])*weight)
        lean = axis_angle_to_quat([1, 0, 0], np.radians(score["lean"])*weight)
        q[:, i] = quat_multiply(quat_multiply(yaw, lean), base)
        if name.startswith("clavicle") or name == "pelvis":
            q[:, i] = _ball(q[:, i], rig.joint(name))
    # Pull the free hand back as the weapon shoulder drives forward.
    free = "l" if sign < 0 else "r"
    arm, fore = "upper_arm_" + free, "lower_arm_" + free
    if arm in clip.joint_ids and fore in clip.joint_ids:
        for name, axis, degrees in (
            (arm, [1, 0, 0], score["guard.retract"]),
            (fore, rig.joint(fore).axis, score["guard.flex"]),
        ):
            i = clip.joint_ids.index(name)
            target = axis_angle_to_quat(axis, np.radians(degrees))
            q[:, i] = quat_slerp(q[:, i], target, envelope)
        hinge = rig.joint(fore)
        if hinge.kind == "revolute":
            i = clip.joint_ids.index(fore)
            _, angle = swing_twist(q[:, i], hinge.axis)
            q[:, i] = axis_angle_to_quat(hinge.axis, np.clip(angle, hinge.lower, hinge.upper))
    return replace(clip, rotations=q)


def solve_path(rig, clip, program, part, frame):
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
    arm = sum(np.linalg.norm(b.translation) for b in chain[1:])
    # Forge canonical heading is -Y. The same score mirrors for a left hand.
    basis = np.array([sign, -1., 1.])
    grip = world[:, ids.index("chest"), :3, 3] + score["grip"]*basis*arm
    reach = grip - world[:, ids.index(names[0]), :3, 3]
    q = _ik(chain, frame, _apply(parent, reach), _apply(parent, score["aim"]*basis))
    q = smooth_rotations(q, clip.fps, sigma=.032)
    for i in (0, 2):
        q[:, i] = _ball(q[:, i], chain[i])
    posed.rotations[:, [clip.joint_ids.index(s) for s in names]] = q
    report = [{"phase": name, "target": part.id, "socket": part.socket, "source": "weapon score"}
              for name, _ in strikes]
    return posed, report
