"""Route fitted surface motion to independent digital rays and their bones."""
from __future__ import annotations

import numpy as np

from .finger_chain import DIGITS
from .handling_score import aperture, finger_weights, ramp


def digit_curves(sampled, instructions, events, ticks):
    """Invert each surface's arc length, skipping coupled response plateaus.

    The common aperture already reserves part of the motion for opposition.
    Simply changing the clock for a thumb would leave it frozen for half
    its requested interval. Parameterize by RMS travel of every vertex of
    that finger. The same scalar drives both skin residuals and joint SLERP.
    """
    levels, meta = sampled["levels"], sampled["meta"]
    base = aperture(ticks, events)
    curves = {}
    for d in instructions:
        event, = (e for e in events if e["phase"] == d.phase)
        start, end = d.interval(events)
        if np.count_nonzero((ticks > start) & (ticks < end)) < 3:
            raise ValueError(f"{d.name}: lengthen the {d.phase} interval for the animation sample rate")
        active = meta[:, 0] == DIGITS.index(d.name)+1
        steps = np.diff(sampled["deltas"][:, active].astype(float), axis=0)
        lengths = np.sqrt(np.mean(np.sum(steps*steps, axis=2), axis=1))
        if not np.isfinite(lengths).all() or lengths.sum() < 1.e-8:
            raise ValueError(f"{d.name}: no fitted surface travel")
        moving = np.flatnonzero(lengths > 1.e-7*lengths.sum())
        lo, hi = moving[0], moving[-1]+1
        arc = np.r_[0., lengths[lo:hi].cumsum()]
        if np.any(np.diff(arc) <= 0):
            raise ValueError(f"{d.name}: interrupted fitted surface travel")
        mask = (ticks >= event["start"]) & (ticks <= event["end"])
        u = ramp(ticks[mask], start, end)
        if d.phase == "grip":
            u = 1.-u
        values = np.interp(u, arc/arc[-1], levels[lo:hi+1])
        # Exact closed and open samples retain the source normals at rest.
        values[u <= 0.] = levels[0]
        values[u >= 1.] = levels[-1]
        curves.setdefault(d.name, base.copy())[mask] = values
    return curves


def channels(sampled, common, curves):
    """Partition the morph data once, sharing a channel among unedited rays."""
    meta = sampled["meta"][:, 0]
    levels = sampled["levels"]
    labels, controls, masks = [], [], []
    groups = {name: meta == DIGITS.index(name)+1 for name in DIGITS if name in curves}
    if len(groups) != len(curves):
        raise ValueError("unknown digit channel")
    if len(groups) != len(DIGITS):
        shared = ~np.isin(meta, [DIGITS.index(name)+1 for name in curves])
        groups = {"open": shared, **groups}
    for name, vertices in groups.items():
        masks.append(vertices)
        labels.extend(f"{name}_{k:02}" for k in range(1, len(levels)))
        controls.append(finger_weights(levels, curves.get(name, common)))
    return labels, np.column_stack(controls), masks


def corrections(sampled, masks):
    """Morphs are in inverse skin space. Call after binding the digit chains."""
    for mask in masks:
        for dp, dn in zip(sampled["deltas"][1:], sampled["normals"][1:]):
            yield dp*mask[:, None], dn*mask[:, None]


def inspect(clip, events, instructions):
    """Measure independent travel on the decoded GLB while the wrist is at rest."""
    from .finger_pose import _layout
    from .hand_contact import _inspect
    from .handling_audit import _matrices, _skin

    hand, = [i for i, n in enumerate(clip.doc["nodes"]) if n.get("name") == "articulated_hand"]
    times = clip.times[clip.tracks[hand, "weights"][0]]
    rows, contact = [], {}
    for phase in ("grip", "release"):
        event, = (e for e in events if e["phase"] == phase)
        edits = [d for d in instructions if d.phase == phase]
        if not edits:
            continue
        t = times[(times >= event["start"]-1.e-6) & (times <= event["end"]+1.e-6)]
        bounds = np.array([d.interval(events) for d in edits]).ravel()
        t = np.unique(np.r_[t, event["start"], event["end"], bounds])
        t = np.sort(np.r_[t, .5*(t[:-1]+t[1:])])
        # Sample in small blocks to bound the temporary skin matrices.
        data = []
        for block in np.array_split(t, (len(t)+63)//64):
            (xyz, tri), = _skin(clip, hand, block, _matrices(clip, hand, block))
            data.append(xyz)
        surface = np.concatenate(data)
        layout, _ = _layout(surface.shape[1], tri)
        # A short authored gesture can fit between regular contact samples.
        # Audit every actual key and midpoint on the combined weighted skin.
        contact[phase] = dict(samples=len(t), **_inspect(surface, tri, t))
        for d in edits:
            a, b = d.interval(events)
            ids = np.flatnonzero(layout[:, 0] == DIGITS.index(d.name)+1)
            xyz = surface[:, ids]
            early = np.linalg.norm(xyz[t <= a]-xyz[0], axis=-1).max()
            late = np.linalg.norm(xyz[t >= b]-xyz[-1], axis=-1).max()
            hold = float(max(early, late))
            distance = float(np.linalg.norm(xyz[-1, -1]-xyz[0, -1]))
            rows.append(dict(name=d.name, phase=phase, interval_s=[a, b], vertices=len(ids), samples=len(t),
                             hold_drift_m=hold, tip_travel_m=distance, passed=hold <= 1.e-6 and distance > 1.e-6))
    passed = bool(rows) and all(row["passed"] for row in rows)
    passed &= all(not evidence["max_overlapping_pairs"] for evidence in contact.values())
    return dict(passed=passed, instructions=rows, contact=contact)


def verify_import(clip, report, info):
    """Compare Unity's imported tracks to the GLB at every reported timestamp.

    Import can reorder nodes or morph columns. Match each by name. Compare
    angular excursions from rest since Unity also changes coordinate axes.
    """
    hand = report["hand_rig"]
    independent = {r["name"] for r in hand["independent"]["instructions"]}
    bones = [f"finger_{digit}_{i}" for digit in DIGITS for i in range(1, 4)]
    if (sorted(info.get("fingerBones", [])) != sorted(bones)
            or sorted(info.get("digitNames", [])) != sorted(DIGITS)):
        raise ValueError("Unity did not import every digit and finger joint")
    counts = dict(zip(bones, hand["positive_weights"], strict=True))
    if [counts[b] for b in info["fingerBones"]] != info.get("weightedVertices"):
        raise ValueError("Unity finger skin weight counts changed")

    times = np.asarray(info["timeline"], dtype=float)
    if (times.shape != (info["samples"],) or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0. or abs(times[-1]-clip.grid[-1]) > 1.e-5
            or np.any(np.diff(times) < 0.) or np.max(np.diff(times)) > 1/60.+1.e-5):
        raise ValueError("Unity samples must cover the clip at 60 Hz or faster")
    values = np.asarray(info["digitOpening"], dtype=float).reshape(len(times), len(DIGITS))
    angles = np.asarray(info["flexion"], dtype=float).reshape(len(times), len(bones))
    if not np.isfinite(values).all() or not np.isfinite(angles).all():
        raise ValueError("nonfinite Unity digit samples")

    nodes = clip.doc["nodes"]
    actor, = [i for i, n in enumerate(nodes) if n.get("name") == "articulated_hand"]
    mesh = clip.doc["meshes"][nodes[actor]["mesh"]]
    controls = clip.sample(actor, "weights", times, tuple(mesh["weights"]))
    labels = mesh["extras"]["targetNames"]
    levels = report["hand"]["levels"][1:]
    control_error, angle_error = {}, {}
    for i, digit in enumerate(info["digitNames"]):
        prefix = digit if digit in independent else "open"
        ids = [labels.index(f"{prefix}_{k:02}") for k in range(1, len(levels)+1)]
        control_error[digit] = float(np.max(np.abs(values[:, i] - controls[:, ids] @ levels)))
    for i, name in enumerate(info["fingerBones"]):
        node, = [k for k, n in enumerate(nodes) if n.get("name") == name]
        q = clip.sample(node, "rotation", times, (0., 0., 0., 1.))
        q = q/np.linalg.norm(q, axis=1, keepdims=True)
        excursion = np.degrees(2.*np.arccos(np.clip(np.abs(q @ q[0]), 0., 1.)))
        angle_error[name] = float(np.max(np.abs(angles[:, i]-excursion)))
    if not max(control_error.values()) <= 1.e-4 or not max(angle_error.values()) <= .02:
        raise ValueError("Unity finger controls or joint motion differ from the compiled GLB")
    return dict(passed=True, samples=len(times), drive_error=control_error, rotation_error_deg=angle_error)
