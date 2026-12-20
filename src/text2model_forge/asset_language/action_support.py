"""Plan sole contacts and free-flight arcs for a grounded humanoid sequence."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..articulation.motion import clip_world, matrix_to_quat, rest_world


def _smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def _jump(times, heights, roots, height):
    """Use the source's strongest two-foot lift for timing, then solve a ballistic arc."""
    if len(times) < 5 or height <= 0:
        raise ValueError("jump needs a measured body and at least five sampled poses")
    baseline = np.percentile(heights.min(axis=1), 20)
    raised = heights.min(axis=1) - baseline
    if raised.max() < 0.04 * height:
        raise ValueError("jump has no measured two-foot lift")
    peak = int(raised.argmax())
    mask = raised > 0.04 * height
    start = np.flatnonzero(~mask[:peak])
    end = np.flatnonzero(~mask[peak:])
    if not len(start) or not len(end):
        raise ValueError("jump needs both a takeoff and a landing")
    middle = (times[start[-1]] + times[peak + end[0]]) / 2
    gravity = 9.81
    rise = np.percentile(roots, 95) - np.percentile(roots, 20)
    half = np.sqrt(2 * np.clip(rise, 0.06 * height, 0.23 * height) / gravity)
    half = min(half, (times[-1] - times[0]) * 0.28)
    if half < 0.13:
        raise ValueError("jump phase too short for a supported takeoff and landing")
    middle = np.clip(middle, times[0] + 1.6 * half, times[-1] - 1.6 * half)
    takeoff, landing = [
        times[np.argmin(abs(times - t))] for t in (middle - half, middle + half)
    ]
    duration = landing - takeoff
    if not times[0] < takeoff < landing < times[-1]:
        raise ValueError(
            "jump needs distinct sampled load, takeoff, landing and recovery poses"
        )
    t = np.clip(times - takeoff, 0, duration)
    arc = 0.5 * gravity * t * (duration - t)
    # Accelerate out of a crouch and absorb the same vertical velocity at
    # touchdown. A smooth recovery returns to the standing height.
    outside = np.maximum(takeoff - times, times - landing)
    margin = min(takeoff - times[0], times[-1] - landing)
    load = min(0.08, 0.38 * margin)
    depth = 0.25 * gravity * duration * load
    compression = np.where(
        outside <= load,
        depth * (1 - (1 - np.clip(outside / load, 0, 1)) ** 2),
        depth * _smooth((margin - outside) / (margin - load)),
    )
    # Knees tuck a little beyond the pelvis arc. Use zero relative speed
    # at takeoff and landing so the ankle does not snap on either boundary.
    feet = arc + 0.035 * height * np.sin(np.pi * t / duration) ** 2
    # Retain some knee flexion when force peaks. Preserve the whole airborne
    # parabola by applying the same offset from lift-off through touchdown.
    reserve = min(0.018 * height, 0.2 * float(arc.max()))
    ramp = min(margin - load, 0.3)
    ready = _smooth(np.minimum(times - times[0], times[-1] - times) / ramp)
    return (
        arc - compression - reserve * ready,
        feet,
        {
            "takeoff_s": float(takeoff),
            "landing_s": float(landing),
            "root_rise_m": float(arc.max()),
            "compression_m": float(depth),
            "knee_flexion_reserve_m": float(reserve),
        },
    )


def _neutral_legs(rig, clip, feet):
    """Keep the torso performance, solve legs without inheriting donor knee twists."""
    world = clip_world(rig, clip)
    bind = rest_world(rig)
    lookup = {joint.joint_id: i for i, joint in enumerate(rig.joints)}
    rotations = clip.rotations.copy()
    for foot in feet:
        ankle = rig.joint(foot.name)
        knee = rig.joint(ankle.parent_id)
        hip = rig.joint(knee.parent_id)
        if (
            hip.parent_id is None
            or knee.kind != "revolute"
            or not all(
                np.allclose(j.rotation_xyzw, (0, 0, 0, 1)) for j in (hip, knee, ankle)
            )
        ):
            raise ValueError(
                "sequenced support needs aligned hip, knee hinge and ankle"
            )
        parent = lookup[hip.parent_id]
        rotations[:, clip.joint_ids.index(hip.joint_id)] = matrix_to_quat(
            world[:, parent, :3, :3].transpose(0, 2, 1) @ bind[parent, :3, :3]
        )
        for joint in (knee, ankle):
            rotations[:, clip.joint_ids.index(joint.joint_id)] = [0, 0, 0, 1]
    return replace(clip, rotations=rotations)


def plan(
    rig,
    clip,
    feet,
    height,
    times,
    phases,
    duration,
    walking,
    observed,
    heights,
    clearance,
):
    """Set one contact schedule for the whole performance, including phase boundaries."""
    from .walk_contact import _intervals

    stance = np.zeros(clip.frames, bool)
    jump_lift = np.zeros(clip.frames)
    body = np.zeros(clip.frames)
    jumps = []
    for phase in phases:
        active = (times >= phase.start_fraction * duration - 1e-6) & (
            times <= phase.end_fraction * duration + 1e-6
        )
        if phase.intent.action == "jump":
            root, lift, record = _jump(
                times[active], heights[active], clip.root_translation[active, 2], height
            )
            jumps.append({"phase": phase.name, **record})
            jump_lift[active] = lift
            body[active] = root
            stance[active] = lift <= 1e-9
        elif phase.intent.action != "walk":
            stance |= active

    near = heights - heights.min(axis=1, keepdims=True) <= 0.015 * height / 1.8
    contacts = (near & walking[:, None]) | stance[:, None]
    if not np.all(contacts.any(axis=1) | (jump_lift > 1e-9)):
        raise ValueError("missing ground support outside the jump")
    desired = observed.copy()
    desired[:, :, 2] = clearance + jump_lift[:, None]
    bind = rest_world(rig)
    lookup = {joint.joint_id: i for i, joint in enumerate(rig.joints)}
    for side, foot in enumerate(feet):
        rest = foot.points[foot.sole, :2].mean(axis=0)
        knee = rig.joint(foot.name).parent_id
        hip = rig.joint(knee).parent_id
        offset = bind[lookup[hip], :2, 3] - bind[lookup[foot.name], :2, 3]
        neutral = clip.root_translation[:, :2] + rest + [0, offset[1]]
        for interval in _intervals(contacts[:, side]):
            # When a walk ends on a loaded boot its plant survives the
            # transition. Center the anchor between both reach extremes.
            path = neutral[interval]
            anchor = (path.min(axis=0) + path.max(axis=0)) * 0.5
            desired[interval, side, :2] = anchor
        for interval in _intervals(~contacts[:, side]):
            start = max(int(interval[0]) - 1, 0)
            end = min(int(interval[-1]) + 1, clip.frames - 1)
            u = (interval - start) / max(1, end - start)
            a, b = desired[[start, end], side, :2]
            desired[interval, side, :2] = a + _smooth(u)[:, None] * (b - a)
            if not jump_lift[interval].any():
                # A boot travels only while unloaded, with zero velocity at
                # each plant. Partial swings can start or end the recording.
                if interval[0] == 0:
                    u = (1 + u) / 2
                if interval[-1] == clip.frames - 1:
                    u = u / 2
                desired[interval, side, 2] += 0.045 * height * np.sin(np.pi * u) ** 2

    roots = clip.root_translation.copy()
    roots[:, 2] = clearance - 0.015 * height + body
    candidate = _neutral_legs(rig, replace(clip, root_translation=roots), feet)
    return candidate, desired, contacts, jumps
