"""Unit-checked physical tracks on one phase clock, with analytic rates and integrals."""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import Field, StrictFloat, model_validator

from ..schemas import StrictModel
from ..settings import bundled_profiles_dir

PERFORMANCE = tomllib.loads((bundled_profiles_dir() / "base.toml").read_text(encoding="utf-8"))["performance"]
CHANNELS = tomllib.loads(Path(__file__).with_name("channels.toml").read_text(encoding="utf-8"))
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,47}$")]
Number = Annotated[StrictFloat, Field(allow_inf_nan=False)]


class Track(StrictModel):
    phase: Name
    part: Name
    channel: Name
    unit: str = Field(min_length=1, max_length=16)
    keys: tuple[tuple[Number, Number], ...] = Field(min_length=2, max_length=64)

    @property
    def address(self):
        return self.phase, self.part, self.channel

    @model_validator(mode="after")
    def valid_track(self) -> Self:
        spec = CHANNELS.get(self.channel)
        if not spec or self.unit != spec["unit"]:
            raise ValueError(f"unknown channel or incorrect units for {self.channel}")
        lo, hi = spec["range"]
        if self.keys[0][0] != 0 or self.keys[-1][0] != 1:
            raise ValueError("a track must cover phase fractions 0 to 1")
        if any(b[0] - a[0] < 1e-6 for a, b in zip(self.keys, self.keys[1:])):
            raise ValueError("track times must increase")
        if any(not lo <= y <= hi for _, y in self.keys):
            raise ValueError(f"{self.channel} must be in [{lo}, {hi}] {self.unit}")
        if spec["rule"] == "constant" and len({y for _, y in self.keys}) != 1:
            raise ValueError(f"{self.channel} is constant across the phase")
        if spec["rule"] == "zero" and (self.keys[0][1] or self.keys[-1][1]):
            raise ValueError(f"{self.channel} must return to zero at both boundaries")
        return self

    def line(self):
        values = " ".join(f"{t} {v}" for t, v in self.keys)
        return f"track {self.phase} {self.part} {self.channel} {self.unit} {values}"


def backend(channel):
    kind = CHANNELS[channel]["solver"]
    return {"flight": "flight", "hinge": "blockout"}.get(kind, "reference")


def check_backend(program, name):
    if any(p.gait for p in program.phases):
        if name not in {"reference", "flight"}:
            raise ValueError("ground gait needs build-reference, preview --body or preview --flight")
        if name=="reference" and any(p.gait and (p.gait.turn or not p.gait.stride) for p in program.phases):
            raise ValueError("use preview --body on a neutral skin for a ground turn")
        if name=="reference" and any(p.action not in {"walk","swing","jump","stop","wait"} for p in program.phases):
            raise ValueError("unsupported action in a coordinated ground performance")
    if getattr(program, "anatomy", None) and name != "anatomy":
        raise ValueError("this score requires the joint solver, use program anatomy or program preview")
    if name == "reference" and any(CHANNELS[t.channel]["solver"] == "ballistic" for t in program.tracks):
        if any(p.action not in {"walk", "swing", "jump", "wait", "stop", "raise"} for p in program.phases):
            raise ValueError("jump support requires a humanoid sequence of walk, swing, jump, wait, stop or raise")
    bodies = {p.id for p in program.parts if p.kind == "skin"}
    if name == "reference" and any(p.action == "swing" and p.target in bodies for p in program.phases):
        raise ValueError("a blow without a weapon needs the armour kit")
    for track in program.tracks:
        if backend(track.channel) != name:
            target = backend(track.channel)
            command = {"reference": "build-reference", "flight": "preview --flight", "blockout": "preview"}[target]
            raise ValueError(f"{track.channel} needs the {target} backend, received {name}. Use program {command}")


def addresses(program):
    """Yield legal control locations for this rig and phase list, before checking values."""
    required = {backend(t.channel) for t in program.tracks}
    if program.motion:
        required.add("reference")
    if any(p.action in {"fly", "land", "takeoff"} for p in program.phases):
        required.add("flight")
    if len(required) > 1:
        raise ValueError("mixed physical tracks need incompatible backends")
    for phase in program.phases:
        for channel, spec in CHANNELS.items():
            if phase.action not in spec["actions"] or required and backend(channel) not in required:
                continue
            kind = spec["target"]
            if spec["solver"] in {"pose", "support"} and not program.motion:
                continue
            for part in program.parts:
                if spec["solver"] == "ballistic" and phase.target != part.id:
                    continue
                if (kind == "body" and not part.parent and part.kind == "skin"
                        or kind == "hinge" and part.kind == "rigid_jointed" and phase.target == part.id
                        or kind == "cloth" and part.kind == "cloth"
                        or kind == "wing" and part.kind == "skin" and part.socket == "shoulders"
                        or kind == "weapon" and program.motion and program.motion.part == part.id):
                    yield phase.id, part.id, channel


def validate_tracks(program):
    phases = {p.id: p for p in program.phases}
    legal = set(addresses(program))
    for track in program.tracks:
        if track.address not in legal:
            kind = CHANNELS[track.channel]["target"]
            raise ValueError(f"wrong target or incompatible action for {track.address}, expected {kind}")
    validate_clock(phases, program.tracks)
    if program.motion:
        from .motion_score import validate_composition
        validate_composition(program)
    if any(backend(t.channel) == "blockout" for t in program.tracks):
        from .blockout import validate_hinges
        validate_hinges(program)


def validate_clock(phases, tracks):
    """Reject timing and continuity defects before a role is bound to a rig."""
    by_key = {}
    for track in tracks:
        phase = phases[track.phase]
        if track.address in by_key:
            raise ValueError(f"duplicate track {track.address}")
        if any((b[0]-a[0])*phase.seconds/phase.rate < 1/60-1e-8
               for a, b in zip(track.keys, track.keys[1:])):
            raise ValueError(f"{track.channel} keys closer than a 60 Hz frame")
        by_key[track.address] = track
    for track in tracks:
        if CHANNELS[track.channel]["rule"] != "match":
            continue
        order = list(phases)
        i = order.index(track.phase)
        for k, j in ((0, i-1), (-1, i+1)):
            if 0 <= j < len(order):
                adjacent = by_key.get((order[j], track.part, track.channel))
                value = adjacent.keys[-1-k][1] if adjacent else 0.
                if abs(track.keys[k][1]-value) > 1e-8:
                    raise ValueError(f"discontinuous {track.channel} at {track.phase}")


def tangents(x, y):
    """Monotonic cubic Hermite slopes with zero velocity at ends and reversals."""
    h = np.diff(x)[:, None]
    v = np.diff(y, axis=0)/h
    slope = np.zeros_like(y, dtype=float)
    a, b = v[:-1], v[1:]
    w1, w2 = 2*h[1:]+h[:-1], h[1:]+2*h[:-1]
    np.divide((w1+w2)*a*b, w1*b+w2*a, out=slope[1:-1], where=a*b > 0)
    return slope


@lru_cache(maxsize=512)
def _polynomial(keys):
    x, y = np.asarray(keys, dtype=float).T
    h = np.diff(x)
    m = tangents(x, y[:, None])[:, 0]
    dy = np.diff(y)
    a = y[:-1]
    b = h*m[:-1]
    c = 3*dy - 2*b - h*m[1:]
    d = -2*dy + b + h*m[1:]
    integral = np.r_[0., np.cumsum(h*(a+b/2+c/3+d/4))]
    return x, h, a, b, c, d, integral


def evaluate(track: Track, t, mode="value"):
    """Coordinates and derivatives use normalized phase time. Integrals begin at zero."""
    return _sample(track.keys, t, mode)


def _sample(keys, t, mode):
    x, h, a, b, c, d, area = _polynomial(keys)
    t = np.asarray(t, float)
    if not np.isfinite(t).all():
        raise ValueError("nonfinite track time")
    i = np.clip(np.searchsorted(x, t, side="right")-1, 0, len(h)-1)
    u = ((t-x[i])/h[i]).clip(0., 1.)
    if mode == "value":
        result = a[i]+u*(b[i]+u*(c[i]+u*d[i]))
    elif mode == "rate":
        result = (b[i]+u*(2*c[i]+u*3*d[i]))/h[i]
    elif mode == "area":
        result = area[i]+h[i]*u*(a[i]+u*(b[i]/2+u*(c[i]/3+u*d[i]/4)))
    else:
        raise ValueError("unknown curve operation")
    return float(result) if t.ndim == 0 else result


def control(program, phase_id, part_id, channel, t, *, default=None):
    for track in program.tracks:
        if track.address == (phase_id, part_id, channel):
            return evaluate(track, t)
    return default


def control_area(program, phase_id, part_id, channel, t, *, default=None):
    for track in program.tracks:
        if track.address == (phase_id, part_id, channel):
            return evaluate(track, t, "area")
    return None if default is None else np.clip(t, 0, 1)*default

def combined_range(keys, track):
    """Extrema of a sum of two cubics over their merged knot partition."""
    x = np.union1d([t for t, _ in keys], [t for t, _ in track.keys])
    y = _sample(keys, x, "value") + evaluate(track, x)
    m = _sample(keys, x, "rate") + evaluate(track, x, "rate")
    lo, hi = y.min(), y.max()
    for a, step, delta, left, right in zip(y, np.diff(x), np.diff(y), m, m[1:]):
        b = step * left
        c = 3 * delta - 2 * b - step * right
        d = -2 * delta + b + step * right
        for u in np.roots([3 * d, 2 * c, b]):
            if np.isreal(u) and 0 < u.real < 1:
                u = u.real
                v = a + u * (b + u * (c + u * d))
                lo, hi = min(lo, v), max(hi, v)
    return lo, hi


def orient_joints(program, rig, clip):
    """Layer declared local axes in registry order after the base animation and before contacts."""
    from dataclasses import replace
    from ..articulation.motion import axis_angle_to_quat, quat_multiply, swing_twist

    axes = {name: spec for name, spec in CHANNELS.items()
            if "joint" in spec and any(t.channel == name for t in program.tracks)}
    if not axes:
        return clip
    q = clip.rotations.copy()
    phases, duration = program.motion_phases()
    root = next(p.id for p in program.parts if not p.parent)
    for name, spec in axes.items():
        joint = rig.joint(spec["joint"])
        if joint.kind != "ball":
            raise ValueError(f"{name} needs a freely rotating {joint.joint_id}")
        i = clip.joint_ids.index(joint.joint_id)
        angle = np.zeros(clip.frames)
        for phase in phases:
            start = round(phase.start_fraction * duration * clip.fps)
            end = round(phase.end_fraction * duration * clip.fps)
            if end <= start:
                raise ValueError("phase too short for joint rotation")
            angle[start:end+1] = control(program, phase.name, root, name, np.linspace(0, 1, end-start+1), default=0.)
        delta = axis_angle_to_quat(np.array(spec["axis"], float), np.radians(angle))
        q[:, i] = quat_multiply(q[:, i], delta)
    for joint_id in {spec["joint"] for spec in axes.values()}:
        j = rig.joint(joint_id)
        if j.axis is not None:
            swing, twist = swing_twist(q[:, clip.joint_ids.index(joint_id)], j.axis)
            if (j.swing_limit is not None and np.any(swing > j.swing_limit + 1e-6)
                    or j.twist_lower is not None and np.any(twist < j.twist_lower - 1e-6)
                    or j.twist_upper is not None and np.any(twist > j.twist_upper + 1e-6)):
                raise ValueError(f"rotation exceeds {joint_id} limits")
    return replace(clip, rotations=q)
