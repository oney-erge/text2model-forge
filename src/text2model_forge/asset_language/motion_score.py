"""Compile phase-relative weapon beats into a continuous, actor-relative score."""

from __future__ import annotations

import numpy as np

from .program import Beat, Program

# name, phase fraction, grip in arm lengths, aim, turn degrees, sink in legs, lean degrees.
_READY = {
    "sword": ((.72, .12, -.90), (.32, .90, -.32)),
    "mace": ((.64, .14, -.91), (.40, .90, -.15)),
    "staff": ((.64, .35, -.79), (.16, .25, .95)),
}
_SWING = {
    "sword": [
        ("draw", .14, (.87, .21, -.58), (.45, .76, .45), -10, .025, 3),
        ("load", .29, (.93, .37, .18), (.30, -.36, .91), -22, .05, 4),
        ("drive", .41, (.79, .84, .21), (.41, .07, .91), -6, .075, 8),
        ("cut", .51, (.29, 1.17, -.15), (.12, .86, .49), 18, .10, 13),
        ("follow", .65, (-.14, .87, -.66), (-.90, .41, -.04), 29, .105, 14),
        ("release", .79, (.28, .73, -.78), (-.10, .93, -.34), 16, .065, 8),
        ("clear", .89, (.68, .49, -.77), (.25, .91, -.31), 6, .028, 4),
    ],
    "mace": [
        ("load", .36, (.94, .26, .23), (.32, -.24, .91), -21, .055, 3),
        ("drive", .49, (.79, .74, .36), (.38, .22, .90), -4, .069, 7),
        ("cut", .60, (.39, 1.03, -.07), (.06, .96, .23), 19, .11, 14),
        ("follow", .72, (.06, .86, -.59), (-.39, .76, -.48), 25, .12, 16),
    ],
    "staff": [
        ("load", .28, (.95, .21, -.16), (.56, -.20, .79), -19, .05, 3),
        ("cut", .54, (.50, .97, -.05), (.34, .80, .48), 16, .09, 10),
        ("follow", .70, (.21, .87, -.31), (-.46, .82, .31), 24, .10, 12),
    ],
}


def profile(program: Program) -> str:
    motion = program.motion
    if motion is None:
        raise ValueError("declare motion PART auto before sampling a weapon path")
    return motion.resolve_profile(next(p.shape for p in program.parts if p.id == motion.part))


def _values(b):
    aim = np.asarray(b.aim)
    length = np.linalg.norm(aim)
    if length < 1e-8:
        raise ValueError("undefined beat aim")
    return np.r_[b.grip, aim / length, b.turn, b.sink, b.lean]


def resolve_beats(program: Program) -> dict[str, list[Beat]]:
    """Fill sparse edits by name. Adjacent phases share their boundary poses."""
    kind = profile(program)
    grip, aim = _READY[kind]
    result = {}
    previous = None
    for phase in program.phases:
        rows = [("start", 0, grip, aim, 0, 0, 0), ("end", 1, grip, aim, 0, 0, 0)]
        if phase.action == "swing":
            rows.extend(_SWING[kind])
        if phase.action == "walk" and kind != "staff":
            for i, sign in enumerate((1, -1, 1, -1)):
                rows.append((f"stride{i+1}", .125 + .25*i,
                             (grip[0], round(grip[1]+.11*sign, 6), round(grip[2]+.025*sign, 6)),
                             (aim[0], aim[1], round(aim[2]+.085*sign, 6)), 0, 0, 0))
        by_name = {n: Beat(phase=phase.id, name=n, t=t, grip=g, aim=d, turn=y, sink=s, lean=l)
                   for n, t, g, d, y, s, l in rows}
        by_name.update({b.name: b for b in program.motion.beats if b.phase == phase.id})
        beats = sorted(by_name.values(), key=lambda b: b.t)
        if by_name["start"].t != 0 or by_name["end"].t != 1:
            raise ValueError("start and end beats must stay at 0 and 1")
        if previous is not None and not np.allclose(_values(previous), _values(beats[0])):
            raise ValueError(f"discontinuous weapon path at {phase.id} start")
        for left, right in zip(beats, beats[1:]):
            if (right.t - left.t) * phase.seconds / phase.rate < 1 / 60 - 1e-8:
                raise ValueError(f"beats too close for 60 Hz in {phase.id}")
            if _values(left)[3:6] @ _values(right)[3:6] < -.96:
                raise ValueError("ambiguous opposite aims, insert an intermediate beat")
        result[phase.id] = beats
        previous = beats[-1]
    return result


def _curve(beats, t):
    """Shape-preserving cubic Hermite, zero velocity at phase joins."""
    x = np.array([b.t for b in beats])
    y = np.stack([_values(b) for b in beats])
    h = np.diff(x)[:, None]
    v = np.diff(y, axis=0) / h
    slope = np.zeros_like(y)
    a, b = v[:-1], v[1:]
    w1, w2 = 2*h[1:]+h[:-1], h[1:]+2*h[:-1]
    np.divide((w1+w2)*a*b, w1*b+w2*a, out=slope[1:-1], where=a*b > 0)
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(h)-1)
    u = ((t-x[i])[:, None] / h[i]).clip(0, 1)
    return (y[i] + u*u*(3-2*u)*(y[i+1]-y[i])
            + u*(1-u)*h[i]*((1-u)*slope[i] - u*slope[i+1]))


def sample_program(program: Program, times):
    times = np.asarray(times, float)
    phases, duration = program.motion_phases()
    beats = resolve_beats(program)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("expected finite playback times")
    data = np.empty((len(times), 9))
    times = times.clip(0, duration)
    for phase in phases:
        lo, hi = phase.start_fraction*duration, phase.end_fraction*duration
        mask = (times >= lo) & (times <= hi)
        data[mask] = _curve(beats[phase.name], (times[mask]-lo)/(hi-lo))
    norms = np.linalg.norm(data[:, 3:6], axis=1, keepdims=True)
    if np.any(norms < .05):
        raise ValueError("aim curve passes through zero")
    return dict(grip=data[:, :3], aim=data[:, 3:6]/norms, turn=data[:, 6],
                sink=data[:, 7], lean=data[:, 8])
