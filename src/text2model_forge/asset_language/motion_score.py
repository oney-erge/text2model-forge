"""Compile phase-relative weapon beats into a continuous, actor-relative score."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .controls import PERFORMANCE, combined_range, evaluate, tangents

from .program import Beat, Program

# The arm solver and the delivered-path evaluator share the same units of loss.
GRIP_SCALE_ARM = .05
AIM_SCALE_DEG = 5.


def path_loss(distance_arms, degrees):
    """Dimensionless position and direction errors at each sample."""
    return (distance_arms / GRIP_SCALE_ARM)**2 + (degrees / AIM_SCALE_DEG)**2


COLUMNS = {"grip.out": 0, "grip.forward": 1, "grip.up": 2,
           "body.turn": 6, "body.drop": 7, "body.lean": 8}


@lru_cache
def _library(kind, shape):
    from .syntax import _beat, _rows
    from .weapon_mechanics import REFERENCE, carry_gain

    source = Path(__file__).with_name(f"{kind}.forge").read_text(encoding="utf-8")
    poses = {}
    gain = carry_gain(shape)
    for _, op, args in _rows(source):
        if op == "inherit" and args == [REFERENCE] and kind != REFERENCE and not poses:
            # Transfer the complete arc, correcting for the handle's angle
            # across the palm. Keep user-authored role overrides absolute.
            closure = PERFORMANCE["closure_deg"]
            rise = np.tan(np.radians(closure[kind]-closure[REFERENCE]))
            for beat in _library(REFERENCE, REFERENCE):
                aim = np.asarray(beat.aim) + [0., 0., rise]
                poses[beat.phase, beat.name] = beat.model_copy(update={
                    "aim": tuple(aim/np.linalg.norm(aim)),
                })
            continue
        if op != "beat":
            raise ValueError("expected a beat or an initial reference arc")
        b = _beat(args)
        poses[b.phase, b.name] = b
    if gain == 1.:
        return tuple(poses.values())
    # Share forward drive between trunk and arm. Normalize contributions
    # (1, gain) to the reference pair (1, 1). Keep the strike heading.
    trunk = 2./(1.+gain)
    ready = np.array(poses["ready", "start"].grip)
    for key, b in poses.items():
        grip = ready + gain*(b.grip-ready) if b.phase == "walk" else b.grip
        poses[key] = Beat.model_validate(dict(b.model_dump(), grip=tuple(grip), lean=trunk*b.lean))
    return tuple(poses.values())


def defaults(kind, shape=None):
    return [PERFORMANCE, [b.model_dump(mode="json") for b in _library(kind, shape or kind)]]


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
    part = next(p for p in program.parts if p.id == program.motion.part)
    poses = _library(kind, part.shape)
    ready, = (b for b in poses if b.phase == "ready")
    result = {}
    previous = None
    for phase in program.phases:
        by_name = {n: ready.model_copy(update={"phase": phase.id, "name": n, "t": t})
                   for n, t in (("start", 0.), ("end", 1.))}
        if phase.gait:
            from .locomotion import walking_beats

            from .weapon_mechanics import carry_gain

            gain = carry_gain(part.shape)
            for b in walking_beats(phase, part, ready):
                if gain != 1.:
                    origin = np.asarray(ready.grip)
                    b = b.model_copy(update={"grip": tuple(origin+gain*(b.grip-origin))})
                by_name[b.name] = b
        else:
            for pose in poses:
                if pose.phase == phase.action:
                    by_name[pose.name] = pose.model_copy(update={"phase": phase.id})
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
    slope = tangents(x, y)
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
    overrides = {k: np.full(len(times), np.nan) for k in ("guard.flex", "guard.retract")}
    times = times.clip(0, duration)
    for phase in phases:
        lo, hi = phase.start_fraction*duration, phase.end_fraction*duration
        mask = (times >= lo) & (times <= hi)
        t = (times[mask]-lo)/(hi-lo)
        pose = _curve(beats[phase.name], t)
        for track in program.tracks:
            if track.phase != phase.name:
                continue
            name = track.channel
            if name in COLUMNS:
                pose[:, COLUMNS[name]] += evaluate(track, t)
            elif name in overrides:
                overrides[name][mask] = evaluate(track, t)
        # Rotate about fixed actor axes, first out (pitch), then up (yaw).
        # This stays well-defined even if the blade passes through vertical.
        for name, i, j in (("aim.pitch", 4, 5), ("aim.yaw", 4, 3)):
            track = next((a for a in program.tracks if a.phase == phase.name and a.channel == name), None)
            if track is not None:
                theta = np.radians(evaluate(track, t))
                c, s = np.cos(theta), np.sin(theta)
                x, y = pose[:, i].copy(), pose[:, j].copy()
                pose[:, i], pose[:, j] = c*x-s*y, s*x+c*y
        data[mask] = pose
    for name, values in overrides.items():
        offset, scale = PERFORMANCE["guard"][name.split(".")[1]]
        overrides[name] = np.where(np.isnan(values), offset+scale*data[:, 6], values)
    norms = np.linalg.norm(data[:, 3:6], axis=1, keepdims=True)
    if np.any(norms < .05):
        raise ValueError("aim curve passes through zero")
    return dict(grip=data[:, :3], aim=data[:, 3:6]/norms, turn=data[:, 6],
                sink=data[:, 7], lean=data[:, 8], **overrides)


def validate_composition(program):
    """Check additive channels between keys before a model proposal can reach a build."""
    beats = resolve_beats(program)
    fields = Beat.model_json_schema()["properties"]
    for track in program.tracks:
        if track.channel not in COLUMNS:
            continue
        column = COLUMNS[track.channel]
        field = (fields["grip"]["prefixItems"][column] if column < 3
                 else fields[{6: "turn", 7: "sink", 8: "lean"}[column]])
        keys = tuple((b.t, float(_values(b)[column])) for b in beats[track.phase])
        lo, hi = combined_range(keys, track)
        if lo < field["minimum"]-1e-9 or hi > field["maximum"]+1e-9:
            raise ValueError(f"combined {track.channel} exceeds absolute beat limits in {track.phase}")
