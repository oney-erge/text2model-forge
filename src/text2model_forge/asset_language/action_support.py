"""Plan sole contacts and free-flight arcs for a grounded humanoid sequence."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..articulation.motion import clip_world, matrix_to_quat, rest_world
from .controls import CHANNELS, PERFORMANCE, control

STANCE = PERFORMANCE["stance"]
JUMP = PERFORMANCE["jump"]


def _smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def _jump(times, heights, roots, height, *, requested_height=None, tuck=None):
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
    return ballistic(times, middle, height, requested_height=requested_height, tuck=tuck, roots=roots)


def ballistic(times, middle, height, *, requested_height, tuck=None, roots=None, continuous_soles=False):
    """One gravity law for measured takeoff timing and a scored apex."""
    if len(times) < 5 or height <= 0 or (requested_height is None and roots is None):
        raise ValueError("jump needs measured height, rise and enough samples for a full arc")
    gravity = 9.81
    half_fraction = JUMP["max_air_fraction"] / 2
    budget = (times[-1] - times[0]) * half_fraction
    if requested_height is None:
        rise = np.percentile(roots, 95) - np.percentile(roots, 20)
        half = min(np.sqrt(2 * np.clip(rise, *(bound * height for bound in CHANNELS["jump.height"]["range"])) / gravity), budget)
    else:
        half = np.sqrt(2 * requested_height * height / gravity)
        if half > budget:
            raise ValueError(
                f"jump.height {requested_height:g} needs at least {half / half_fraction:.3f}s "
                "including load and recovery, phase too short"
            )
    if half < 0.13:
        raise ValueError("jump phase too short for a supported takeoff and landing")
    middle = np.clip(middle, times[0] + 1.6 * half, times[-1] - 1.6 * half)
    if requested_height is None:
        takeoff, landing = [
            times[np.argmin(abs(times - t))] for t in (middle - half, middle + half)
        ]
    else:
        # Put the apex on a sample. Rounding both flight boundaries instead
        # would change the requested rise or the gravitational acceleration.
        apex = times[np.argmin(abs(times - middle))]
        takeoff, landing = apex - half, apex + half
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
    load = min(JUMP["max_load_s"], 0.38 * margin)
    depth = 0.25 * gravity * duration * load
    compression = np.where(
        outside <= load,
        depth * (1 - (1 - np.clip(outside / load, 0, 1)) ** 2),
        depth * _smooth((margin - outside) / (margin - load)),
    )
    # Knees tuck a little beyond the pelvis arc. Use zero relative speed
    # at takeoff and landing so the ankle does not snap on either boundary.
    tuck_height = JUMP["tuck_height"] if tuck is None else tuck
    feet = arc + tuck_height * height * np.sin(np.pi * t / duration) ** 2
    # Retain some knee flexion when force peaks. Preserve the whole airborne
    # parabola by applying the same offset from lift-off through touchdown.
    reserve = min(JUMP["flexion_reserve_height"] * height, 0.2 * float(arc.max()))
    if continuous_soles:
        # Gravity governs the pelvis in flight. The shoe leaves a stationary
        # contact and must not inherit the pelvis velocity instantaneously.
        # Minimum integrated squared acceleration between stationary
        # contact and stationary peak tuck gives B s²(3-2s) on each half.
        # Extra reach A s(2-s) - B s²(3-2s) peaks at s=A/(3B). Allocate
        # that much knee travel before takeoff and keep it through landing.
        rise = gravity * duration**2 / 8
        peak = rise + tuck_height * height
        s = np.minimum(t, duration - t) * 2 / duration
        feet = peak * s**2 * (3 - 2 * s)
        extreme = rise / (3 * peak)
        reserve += rise * extreme * (1 - extreme / 3)
    ramp = min(margin - load, 0.3)
    ready = _smooth(np.minimum(times - times[0], times[-1] - times) / ramp)
    record = {
        "takeoff_s": float(takeoff),
        "landing_s": float(landing),
        "root_rise_m": float(arc.max()),
        "compression_m": float(depth),
        "knee_flexion_reserve_m": float(reserve),
    }
    if requested_height is not None:
        record.update(requested_height=float(requested_height), actor_height_m=height)
    if tuck is not None:
        record.update(tuck_m=float(tuck * height))
    return arc - compression - reserve * ready, feet, record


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
    radius = STANCE["smoothing_s"]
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


def _stance(program, phase):
    weapon = next(p for p in program.parts if p.id == program.motion.part)
    weapon_side = 1 if weapon.socket == "hand_r" else 0
    body = next(p.id for p in program.parts if p.parent is None)
    gap = control(program, phase.name, body, "stance.stagger", 0.0)
    lead = 1 - weapon_side if gap is not None and gap < 0 else weapon_side
    return body, weapon_side, lead, gap


def _brace(program, times, phases, duration, leg, contacts, roots, boot_centres):
    """Place one staggered stance per contact and transfer weight with the cut."""
    from .motion_score import sample_program

    score = sample_program(program, times)
    _smooth_approach(roots[:, :2], times, phases, duration)
    roots[:, 2] -= leg * score["sink"]
    # Zero is a valid parallel stance. NaN marks frames outside a brace.
    stagger = np.full(contacts.shape, np.nan)
    for i, phase in enumerate(phases):
        if phase.intent.action != "swing":
            continue
        start = phase.start_fraction * duration
        end = phase.end_fraction * duration
        active = (times >= start - 1e-6) & (times <= end + 1e-6)
        body, weapon_side, lead, gap = _stance(program, phase)
        # Continue the final unloaded step into guard. If the other foot
        # finished the walk, let it take the load before advancing the lead.
        first = np.searchsorted(times, start - 1e-6)
        if (
            i
            and phases[i - 1].intent.action == "walk"
            and not program.phases[i-1].gait
            and first
            and contacts[first - 1, lead]
        ):
            plant = start + min(STANCE["plant_s"], 0.25 * (end - start))
            step = (times > start + 1e-6) & (times < plant - 1e-6)
            contacts[step, lead] = False
            active &= times >= plant - 1e-6
        half = 0.5 * STANCE["gap_leg"] * leg if gap is None else 0.5 * abs(gap) * leg
        stagger[active, lead] = -half
        stagger[active, 1 - lead] = half
        if gap is not None:
            # Remove bind-pose asymmetry so the measured sole separation
            # matches the requested signed gap even with unequal boot shapes.
            stagger[active] += boot_centres.mean() - boot_centres
        # Ease the transfer to zero at phase boundaries so authored travel
        # and the jump's takeoff and landing coordinates remain unchanged.
        fade = min(STANCE["transfer_s"], 0.25 * (end - start))
        weight = _smooth(np.minimum(times - start, end - times) / fade)
        drive = np.array([(1 - 2 * lead) * STANCE["lateral_leg"], -STANCE["advance_leg"]]) * leg
        shift = (weight * np.sin(np.deg2rad(score["turn"])))[:, None] * drive
        # A track replaces just one axis of the automatic transfer. +X in
        # world space is left, so weapon-side drive mirrors with the socket.
        t = (times - start) / (end - start)
        for axis, channel, sign in (
            (0, "drive.side", 1 - 2 * weapon_side),
            (1, "drive.forward", -1),
        ):
            values = control(program, phase.name, body, channel, t)
            if values is not None:
                shift[:, axis] = np.where((t > 0) & (t < 1), sign * leg * values, 0)
        roots[:, :2] += shift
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
            actor = next(p.id for p in program.parts if p.parent is None)
            requested = control(program, phase.name, actor, "jump.height", 0.0)
            root, lift, record = _jump(
                times[active], heights[active], clip.root_translation[active, 2], height,
                requested_height=requested,
                tuck=control(program, phase.name, phase.intent.target, "jump.tuck", 0.),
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
    bind = rest_world(rig)
    lookup = {joint.joint_id: i for i, joint in enumerate(rig.joints)}
    from .locomotion import coordinated, schedule, swing_fraction, transfer

    coupled = coordinated(program)
    foot_lift = np.zeros_like(heights)
    progress = np.zeros_like(heights)
    toe = np.zeros_like(heights)
    if coupled:
        # Keep centreline, weight shift and boot anchors separate. A planted
        # sole does not slide sideways with the pelvis.
        roots[:, :2] = 0.
        shift = np.zeros(clip.frames)
        for phase, mask, first, (k, distance, signal, weight, envelope) in schedule(program, times):
            g = phase.gait
            advance = leg*g.stride*distance
            roots[mask, 1] -= advance
            roots[np.flatnonzero(mask)[-1]+1:, 1] -= leg*g.stride*(g.steps-1)
            shift[mask] = .052*leg*weight
            # Rise at passing, sink at double support.
            roots[mask, 2] -= leg*envelope*(.019+.024*np.cos(2*np.pi*k))
            for side, foot in enumerate(feet):
                parity = 0 if (foot.name == "foot_l") == (first > 0) else 1
                u = swing_fraction((k-parity) % 2)
                active = (u>0) & (u<1)
                contacts[mask,side] = ~active
                progress[mask,side], window = transfer(u)
                foot_lift[mask,side] = leg*g.lift*window
                toe[mask,side] = .55*window*(1.-2.*u)
    paths = []
    for foot in feet:
        rest = foot.points[foot.sole, :2].mean(axis=0)
        knee = rig.joint(foot.name).parent_id
        hip = rig.joint(knee).parent_id
        offset = bind[lookup[hip], :2, 3] - bind[lookup[foot.name], :2, 3]
        if coupled:
            hip_point = bind[lookup[hip], :2, 3]
            # Preserve the measured ankle-to-sole offset. Placing the toe box
            # directly below the hip pushes the ankle back and forces a squat.
            ankle = bind[lookup[foot.name], :2, 3]
            centre = hip_point + (rest-ankle)
            centre[0] += .27*(ankle[0]-hip_point[0])
            paths.append(roots[:, :2] + centre)
        else:
            paths.append(clip.root_translation[:, :2] + rest + [0, offset[1]])
    if coupled:
        roots[:, 0] += shift
    stagger = None
    if program.motion is not None:
        stagger = _brace(
            program, times, phases, duration, leg, contacts, roots,
            np.array([path[0, 1] for path in paths]),
        )
    if not np.all(contacts.any(axis=1) | (jump_lift > 1e-9)):
        raise ValueError("missing ground support outside the jump")
    desired = observed.copy()
    desired[:, :, 2] = clearance + jump_lift[:, None]
    for side, neutral in enumerate(paths):
        for interval in _intervals(contacts[:, side]):
            # When a walk ends on a loaded boot its plant survives the
            # transition. Center the anchor between both reach extremes.
            path = neutral[interval]
            anchor = (path.min(axis=0) + path.max(axis=0)) * 0.5
            if coupled and interval[0] == 0:
                anchor = path[0].copy()
            if coupled and interval[-1] == clip.frames-1:
                anchor = path[-1].copy()
            if stagger is not None:
                brace = interval[np.isfinite(stagger[interval, side])]
                if len(brace):
                    if np.ptp(stagger[brace, side]) > 1e-8:
                        raise ValueError(
                            "cannot change stance.stagger on a planted boot, "
                            "add a step or jump between strikes"
                        )
                    anchor = np.median(neutral[brace], axis=0)
                    anchor[1] += stagger[brace[0], side]
            desired[interval, side, :2] = anchor
        for interval in _intervals(~contacts[:, side]):
            start = max(int(interval[0]) - 1, 0)
            end = min(int(interval[-1]) + 1, clip.frames - 1)
            u = (interval - start) / max(1, end - start)
            a, b = desired[[start, end], side, :2]
            travel = progress[interval, side] if coupled and walking[interval].all() else _smooth(u)
            desired[interval, side, :2] = a + travel[:, None] * (b - a)
            if not jump_lift[interval].any():
                # A boot travels only while unloaded, with zero velocity at
                # each plant. Partial swings can start or end the recording.
                if interval[0] == 0:
                    u = (1 + u) / 2
                if interval[-1] == clip.frames - 1:
                    u = u / 2
                if coupled and walking[interval].all():
                    desired[interval, side, 2] += foot_lift[interval, side]
                else:
                    desired[interval, side, 2] += STANCE["step_height"] * height * np.sin(np.pi * u) ** 2

    candidate = _neutral_legs(rig, replace(clip, root_translation=roots), feet)
    if coupled:
        from ..articulation.motion import axis_angle_to_quat
        for side, foot in enumerate(feet):
            candidate.rotations[:, clip.joint_ids.index(foot.name)] = axis_angle_to_quat([1,0,0],toe[:,side])
    return candidate, desired, contacts, jumps
