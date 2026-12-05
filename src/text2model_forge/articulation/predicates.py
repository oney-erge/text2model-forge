"""Action predicates: does the clip actually perform the requested action? (plan §4 F3)

The motion compiler (9B) writes predicates from the request; this module computes them from the
evaluated motion. Each result is satisfied, unsatisfied, or unknown (with the reason), and
carries the measurements a reviewer needs.
"""
from __future__ import annotations

import numpy as np

from .metrics import AnimatedAsset, contact_states, motion_amount
from .motion import swing_twist


def _index(asset: AnimatedAsset) -> dict[str, int]:
    return {j.joint_id: i for i, j in enumerate(asset.spec.joints)}


def _result(predicate, satisfied: bool | None, reason: str, **measurements) -> dict:
    return {"kind": predicate.kind, "satisfied": satisfied, "reason": reason,
            "measurements": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in measurements.items()},
            "predicate": predicate.model_dump(mode="json")}


def _missing(predicate, asset: AnimatedAsset, ids: list[str]) -> dict | None:
    known = _index(asset)
    absent = [j for j in ids if j not in known]
    if absent:
        return _result(predicate, None, f"rig has no joints {absent[:4]}")
    return None


def _hinge_angle(asset: AnimatedAsset, rotations: np.ndarray, joint_id: str) -> np.ndarray:
    joint = asset.spec.joint(joint_id)
    i = _index(asset)[joint_id]
    axis = np.asarray(joint.axis if joint.axis is not None else (1.0, 0.0, 0.0))
    _, twist = swing_twist(rotations[:, i], axis)
    return twist


def gait(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, p.effector_ids)) is not None:
        return missing
    contact, positions = contact_states(asset, p.effector_ids)
    fraction = contact.mean(axis=0)
    if not np.all((fraction > 0.15) & (fraction < 0.92)):
        return _result(p, False, "an effector never lifts or never lands", contact_fraction=fraction.round(3).tolist())
    differing = float(np.mean(contact[:, 0] != contact[:, 1])) if contact.shape[1] >= 2 else 0.0
    if differing < 0.15:
        return _result(p, False, "effectors step in unison rather than alternating", differing_share=differing,
                       contact_fraction=fraction.round(3).tolist())
    index = _index(asset)
    root = next(i for i, j in enumerate(asset.spec.joints) if j.parent_id is None)
    leg = [float(np.linalg.norm(asset.rest_world[index[e], :3, 3] - asset.rest_world[root, :3, 3])) for e in p.effector_ids]
    root_xy = asset.world[:, root, :3, 3][:, None, :2]
    track = positions[..., :2] - (root_xy if p.in_place else 0.0)
    strides = []
    for e in range(len(p.effector_ids)):
        swing = ~contact[:, e]
        if swing.any():
            frames = np.flatnonzero(swing)
            breaks = np.flatnonzero(np.diff(frames) > 1)
            for segment in np.split(frames, breaks + 1):
                if len(segment) >= 2:
                    strides.append(float(np.linalg.norm(track[segment[-1], e] - track[segment[0], e])) / max(leg[e], 1e-6))
    if not strides:
        return _result(p, None, "no complete swing phase in the clip")
    stride = float(np.median(strides))
    ok = p.stride_min_leg <= stride <= p.stride_max_leg
    return _result(p, ok, "alternating steps with plausible stride" if ok else "stride outside the expected range",
                   stride_over_leg=stride, differing_share=differing, contact_fraction=fraction.round(3).tolist())


def _wing_signal(asset: AnimatedAsset, joint_ids: list[str], root: int) -> np.ndarray:
    """Wing stroke angle over time, independent of the creature's rest orientation.

    The base-to-tip direction is expressed in the root's own frame (so banking and turning do not
    count), and the stroke is its projection on the main axis of variation (radians, approx.).
    """
    index = _index(asset)
    base = asset.world[:, index[joint_ids[0]], :3, 3]
    tip = asset.world[:, index[joint_ids[-1]], :3, 3]
    if joint_ids[0] == joint_ids[-1]:
        children = asset.spec.children()[joint_ids[0]]
        tip = asset.world[:, index[children[0]], :3, 3] if children else tip
    direction = tip - base
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    local = np.einsum("tji,tj->ti", asset.world[:, root, :3, :3], direction)
    centred = local - local.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    return centred @ axis


def flight(asset: AnimatedAsset, p, rotations) -> dict:
    ids = [*p.left_joint_ids, *p.right_joint_ids]
    if (missing := _missing(p, asset, ids)) is not None:
        return missing
    root = next(i for i, j in enumerate(asset.spec.joints) if j.parent_id is None)
    if asset.world.shape[0] < 8:
        return _result(p, None, "clip too short to measure a wing stroke")
    left = _wing_signal(asset, p.left_joint_ids, root)
    right = _wing_signal(asset, p.right_joint_ids, root)
    correlation = float(np.corrcoef(left, right)[0, 1]) if np.std(left) > 1e-6 and np.std(right) > 1e-6 else 0.0
    signal = left + np.sign(correlation or 1.0) * right
    signal = signal - signal.mean()
    spectrum = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / asset.fps)
    peak = int(np.argmax(spectrum[1:]) + 1) if len(spectrum) > 1 else 0
    frequency = float(freqs[peak]) if peak else 0.0
    amplitude = float(min(np.percentile(left, 95) - np.percentile(left, 5), np.percentile(right, 95) - np.percentile(right, 5)) / 2)
    height = asset.world[:, root, 2, 3]
    rise = float((height[-1] - height[0]) / asset.height)
    checks = {
        "frequency": p.min_frequency_hz <= frequency <= p.max_frequency_hz,
        "amplitude": amplitude >= p.min_amplitude_rad,
        "both_wings": abs(correlation) > 0.6,
        "lift": p.lift == "any" or (p.lift == "rise" and rise > 0.1) or (p.lift == "hold" and abs(rise) < 0.25),
    }
    failed = [k for k, v in checks.items() if not v]
    return _result(p, not failed, "wing stroke present" if not failed else f"failed: {failed}", frequency_hz=frequency,
                   amplitude_rad=amplitude, wing_correlation=correlation, root_rise_heights=rise)


def _strike_point(asset: AnimatedAsset, effector_id: str) -> np.ndarray:
    """Trajectory of a held prop's far tip when the effector holds one, else of the effector joint."""
    for part in asset.spec.parts:
        b = part.behaviour
        if b is not None and b.behaviour == "rigid_held" and b.socket_joint_id == effector_id and part.part_id in asset.part_masks:
            mask = np.asarray(asset.part_masks[part.part_id], bool)
            rest = asset.rest_vertices[mask]
            tip = int(np.argmax(np.linalg.norm(rest - np.asarray(b.grip_point), axis=1)))
            return asset.frames[:, np.flatnonzero(mask)[tip]]
    return asset.world[:, _index(asset)[effector_id], :3, 3]


def strike(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, [p.effector_id])) is not None:
        return missing
    point = _strike_point(asset, p.effector_id)
    if len(point) < 5:
        return _result(p, None, "clip too short to measure a strike")
    velocity = np.gradient(point, axis=0) * asset.fps
    speed = np.linalg.norm(velocity, axis=1) / asset.height
    peak = int(np.argmax(speed))
    peak_speed = float(speed[peak])
    position = peak / max(len(speed) - 1, 1)
    direction = velocity[peak] / max(np.linalg.norm(velocity[peak]), 1e-9)
    before = velocity[: max(peak - 1, 0)] @ direction
    anticipation = bool(len(before) and (before < -0.1 * peak_speed * asset.height).any())
    recovery = bool(speed[-max(2, len(speed) // 8):].mean() < 0.35 * peak_speed)
    checks = {
        "peak_speed": peak_speed >= p.min_peak_speed_heights_per_s,
        "peak_timing": 0.12 <= position <= 0.92,
        "anticipation": anticipation or not p.require_anticipation,
        "recovery": recovery or not p.require_recovery,
    }
    failed = [k for k, v in checks.items() if not v]
    return _result(p, not failed, "wind-up, strike and recovery present" if not failed else f"failed: {failed}",
                   peak_speed_heights_per_s=peak_speed, peak_frame=peak, peak_position=position,
                   anticipation=anticipation, recovery=recovery)


def reach(asset: AnimatedAsset, p, rotations) -> dict:
    ids = [p.effector_id] + ([p.above_joint_id] if p.above_joint_id else [])
    if (missing := _missing(p, asset, ids)) is not None:
        return missing
    index = _index(asset)
    effector = asset.world[:, index[p.effector_id], :3, 3]
    checks = {}
    measured = {}
    if p.above_joint_id:
        lift = (effector[:, 2] - asset.world[:, index[p.above_joint_id], 2, 3]) / asset.height
        measured["max_height_above"] = float(lift.max())
        checks["above"] = lift.max() > 0
    if p.forward_heights is not None:
        forward = float((-(effector[:, 1] - effector[0, 1])).max() / asset.height)
        measured["forward_heights"] = forward
        checks["forward"] = forward >= p.forward_heights
    failed = [k for k, v in checks.items() if not v]
    return _result(p, not failed if checks else None, "reached" if not failed else f"failed: {failed}", **measured)


def fingers(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, [*p.moving_joint_ids, *p.still_joint_ids])) is not None:
        return missing
    changes = {}
    for joint_id in p.moving_joint_ids:
        angle = _hinge_angle(asset, rotations, joint_id)
        changes[joint_id] = float(angle[-1] - angle[0]) if asset.spec.joint(joint_id).kind == "revolute" else \
            float(motion_amount(rotations, [_index(asset)[joint_id]]) * 2)
    still = {j: motion_amount(rotations, [_index(asset)[j]]) for j in p.still_joint_ids}
    sign = -1.0 if p.action == "open" else 1.0
    moved = [j for j, c in changes.items() if sign * c >= p.min_change_rad or (asset.spec.joint(j).kind != "revolute" and abs(c) >= p.min_change_rad)]
    held = [j for j, a in still.items() if a <= 0.1]
    ok = len(moved) == len(changes) and len(held) == len(still)
    return _result(p, ok, "named fingers moved and the others held" if ok else "some named fingers did not move or others moved",
                   moved=moved, not_moved=[j for j in changes if j not in moved],
                   still_moved=[j for j in still if j not in held])


def jaw(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, [p.joint_id])) is not None:
        return missing
    angle = _hinge_angle(asset, rotations, p.joint_id)
    opening = float(angle.max() - angle[0])
    closes = bool(angle[-1] < angle.max() - 0.5 * p.min_open_rad)
    ok = opening >= p.min_open_rad and closes
    return _result(p, ok, "jaw opens and closes" if ok else "jaw does not open and close enough",
                   opening_rad=opening, closes=closes)


def fall(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, [p.root_id])) is not None:
        return missing
    height = asset.world[:, _index(asset)[p.root_id], 2, 3] - asset.ground
    start = float(height[0])
    end = float(np.mean(height[-max(2, len(height) // 5):]))
    drop = (start - end) / max(start, 1e-6)
    ok = drop >= p.min_drop_fraction
    return _result(p, ok, "falls and stays down" if ok else "does not drop enough", drop_fraction=float(drop))


def moves(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, p.joint_ids)) is not None:
        return missing
    amount = motion_amount(rotations, [_index(asset)[j] for j in p.joint_ids])
    ok = p.min_rms_rad <= amount <= p.max_rms_rad
    return _result(p, ok, "moves within range" if ok else ("barely moves" if amount < p.min_rms_rad else "moves too much"),
                   rms_rad=amount)


def still(asset: AnimatedAsset, p, rotations) -> dict:
    if (missing := _missing(p, asset, p.joint_ids)) is not None:
        return missing
    amount = motion_amount(rotations, [_index(asset)[j] for j in p.joint_ids])
    ok = amount <= p.max_rms_rad
    return _result(p, ok, "holds still" if ok else "moves when it should hold", rms_rad=amount)


def loop(asset: AnimatedAsset, p, rotations) -> dict:
    first, last = rotations[0], rotations[-1]
    dot = np.abs(np.sum(first * last, axis=1)).clip(0, 1)
    gap = float((2 * np.arccos(dot)).max())
    ok = gap <= p.tolerance_rad
    return _result(p, ok, "ends where it starts" if ok else "end pose differs from the start", max_gap_rad=gap)


_EVALUATORS = {"gait": gait, "flight": flight, "strike": strike, "reach": reach, "fingers": fingers, "jaw": jaw,
               "fall": fall, "moves": moves, "still": still, "loop": loop}


def evaluate(asset: AnimatedAsset, predicate, rotations: np.ndarray) -> dict:
    return _EVALUATORS[predicate.kind](asset, predicate, rotations)
