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


def _smooth_approach(xy, times, phases, duration):
    """Decelerate through a walk stop and remove high-frequency donor lurches."""
    if len(times) < 3:
        return
    radius = 0.15
    weight = np.zeros(len(times))
    for i, phase in enumerate(phases):
        if phase.intent.action != "swing":
            continue
        start = phase.start_fraction * duration
        if i and phases[i - 1].intent.action == "walk":
            start -= radius
        end = phase.end_fraction * duration
        weight = np.maximum(weight, _smooth(np.minimum(times - start, end - times) / radius))
    if not weight.any():
        return
    half = max(1, round(radius / (times[1] - times[0])))
    kernel = np.hanning(2 * half + 1)
    padded = np.pad(xy, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=0)
    xy += weight[:, None] * (windows @ (kernel / kernel.sum()) - xy)


def _brace(program, times, phases, duration, leg, contacts, roots):
    """Place one staggered stance per contact and transfer weight with the cut."""
    from .motion_score import sample_program

    score = sample_program(program, times)
    part = next(p for p in program.parts if p.id == program.motion.part)
    lead = 1 if part.socket == "hand_r" else 0
    # World axes are left, back, up. The score is weapon-relative for both hands.
    drive = np.array([(1 - 2 * lead) * 0.105, -0.15]) * leg
    _smooth_approach(roots[:, :2], times, phases, duration)
    roots[:, 2] -= leg * score["sink"]
    stagger = np.zeros(contacts.shape)
    for i, phase in enumerate(phases):
        if phase.intent.action != "swing":
            continue
        start = phase.start_fraction * duration
        end = phase.end_fraction * duration
        active = (times >= start - 1e-6) & (times <= end + 1e-6)
        # Continue the final unloaded step into guard. If the other foot
        # finished the walk, let it take the load before advancing the lead.
        first = np.searchsorted(times, start - 1e-6)
        if (
            i
            and phases[i - 1].intent.action == "walk"
            and first
            and contacts[first - 1, lead]
        ):
            plant = start + min(0.26, 0.25 * (end - start))
            step = (times > start + 1e-6) & (times < plant - 1e-6)
            contacts[step, lead] = False
            active &= times >= plant - 1e-6
        stagger[active, lead] = -0.215 * leg
        stagger[active, 1 - lead] = 0.215 * leg
        # Ease the transfer to zero at phase boundaries so authored travel
        # and the jump's takeoff and landing coordinates remain unchanged.
        fade = min(0.16, 0.25 * (end - start))
        weight = _smooth(np.minimum(times - start, end - times) / fade)
        roots[:, :2] += (weight * np.sin(np.deg2rad(score["turn"])))[:, None] * drive
    return stagger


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
    program,
    leg,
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
    roots = clip.root_translation.copy()
    roots[:, 2] = clearance - 0.015 * height + body
    stagger = None
    if program.motion is not None:
        stagger = _brace(program, times, phases, duration, leg, contacts, roots)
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
            if stagger is not None:
                brace = interval[stagger[interval, side] != 0]
                if len(brace):
                    anchor = np.median(neutral[brace], axis=0)
                    anchor[1] += stagger[brace[0], side]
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

    candidate = _neutral_legs(rig, replace(clip, root_translation=roots), feet)
    return candidate, desired, contacts, jumps
