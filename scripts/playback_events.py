"""Choose diagnostic views from measured GLB motion in Blender's world axes."""

import numpy as np


def playback_events(times, schedule, floor, roots, stretch, tips, arms, socket):
    frames, readings, blockers = [], [], []
    times, floor, roots, stretch = map(np.asarray, (times, floor, roots, stretch))
    tip = np.asarray(tips) - roots if tips else None
    grip_time = None

    def show(view, index, event, phase=""):
        frames.append({"file": f"{len(frames):02}-{view}.png", "seconds": float(times[index]),
                       "view": view, "event": event, "phase": phase})

    def nearest(seconds):
        return int(np.argmin(np.abs(times - seconds)))

    if not schedule:
        show("front", 0, "Start")
        show("side", nearest(times[-1] * .31), "Profile")
        show("back", nearest(times[-1] * .63), "Back")
    for phase in schedule:
        start, end = phase["start"], phase["end"]
        idx = np.flatnonzero((times >= start - 1e-6) & (times <= end + 1e-6))
        if len(idx) < 2:
            raise ValueError("insufficient playback samples in " + phase["id"])
        name, action = phase["id"], phase["action"]
        peak = idx[stretch[idx].argmax()]
        row = dict(phase=name, action=action, samples=len(idx), peak_strain_s=float(times[peak]),
                   worst_body_edge_stretch_p99=float(stretch[peak]))
        readings.append(row)
        if action == "swing":
            if tip is None or not arms:
                raise ValueError("missing equipped arm during swing")
            # A rigid weapon can move rapidly even with the elbow and shoulder
            # frozen. Require motion of the weapon arm relative to its parents.
            core = idx[(times[idx] >= start + .24 * (end - start)) & (times[idx] <= start + .84 * (end - start))]
            if len(core) < 2:
                raise ValueError("insufficient interior strike samples")
            local = np.asarray(arms)[core]
            angle = 2 * np.degrees(np.arccos(np.clip(abs((local * local[0]).sum(axis=-1)), 0, 1)))
            travel = np.linalg.norm(np.diff(tip[idx], axis=0), axis=1)
            speed = travel / np.diff(times[idx])
            hit = idx[speed.argmax() + 1]
            row.update(peak_tip_speed_m_s=float(speed.max()), peak_tip_speed_s=float(times[hit]),
                       arm_excursion_deg=float(angle.max()), tip_path_m=float(travel.sum()))
            if angle.max() < 5 or travel.sum() < .15:
                blockers.append(f"{name} has no independent arm strike")
            gap = min(.22, .22 * (end - start))
            show("front", nearest(max(start, times[hit] - gap)), "Windup", name)
            show("side", hit, "Peak blade speed", name)
            if "reach" in phase:
                show("side", nearest(phase["reach"]), "Full reach", name)
            show("front", nearest(min(end, times[hit] + gap)), "Follow-through", name)
            grip_time = hit
        elif action == "jump":
            apex = idx[floor[idx].argmax()]
            grounded = idx[floor[idx] <= .011]
            before, after = grounded[grounded < apex], grounded[grounded > apex]
            landed = bool(len(before) and len(after) and floor[idx[-1]] <= .006)
            row.update(apex_s=float(times[apex]), clearance_m=float(floor[apex]), landed=landed)
            if not landed or floor[apex] < .03:
                blockers.append(f"{name} missing a supported jump and landing")
            show("front", before[-1] if len(before) else idx[0], "Takeoff", name)
            show("side", apex, "Apex", name)
            show("front", after[0] if len(after) else idx[-1], "Landing", name)
        elif action in ("walk", "run"):
            for view, at in zip(("front", "side", "back"), (.1, .46, .78)):
                show(view, nearest(start + at * (end - start)), action.title(), name)
        else:
            show("front", idx[-1] if action in ("stop", "wait") else peak, action.title(), name)
    for view in ("front", "side", "back"):
        if not any(f["view"] == view for f in frames):
            show(view, 0, "Start")
    show("front", stretch.argmax(), "Peak strain")
    if socket:
        show("grip", grip_time if grip_time is not None else stretch.argmax(), "Grip")
    return frames, readings, blockers
