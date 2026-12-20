"""Bake a winged quadruped's performance in world metres, Y up and Z forward."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, isfinite, sin, tau

import numpy as np

from .flight_rig import parents, rest

Phase = tuple[str, float, float]
_LIMITS = {"walk": (0.8, 12), "takeoff": (1.1, 3), "fly": (1, 20), "land": (1.1, 3)}
_REST = {key: np.array(value) for key, value in rest().items()}
_PARENT = parents()
_STRIDE = 1.26
_SPEED = 5.8
_HEIGHT = 3.5


def validate(phases: list[Phase]) -> None:
    """Allow a grounded walk or one complete flight."""
    for name, seconds, rate in phases:
        if name not in _LIMITS:
            raise ValueError(f"unknown flight action {name}")
        lo, hi = _LIMITS[name]
        if not lo <= seconds <= hi or isinstance(seconds, bool):
            raise ValueError(f"{name} duration must be {lo} to {hi} seconds")
        if not 0.5 <= rate <= 1.5 or isinstance(rate, bool):
            raise ValueError("flight rate must be 0.5 to 1.5")
    actions = [p[0] for p in phases]
    if actions == ["walk"]:
        return
    if actions[:1] == ["walk"]:
        actions.pop(0)
    if actions[-1:] == ["walk"]:
        actions.pop()
    if actions != ["takeoff", "fly", "land"]:
        raise ValueError("expected a walk or takeoff, fly and land in order, optionally walking before and after")


def _ease(x: float) -> float:
    x = max(0.0, min(x, 1.0))
    return x**3 * (10 + x * (6 * x - 15))


def _bell(x: float) -> float:
    return (4 * x * (1 - x)) ** 3 if 0 < x < 1 else 0.0


def _rx(a):
    c, s = cos(a), sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = cos(a), sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = cos(a), sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _walk_z(step: float, cycles: int) -> float:
    # Integrate a smooth velocity ramp at each end of the walk.
    span, ramp = cycles + 0.20, 0.55
    edge = min(step, span - step)
    x = edge / ramp
    distance = ramp * x**3 * (1 - x / 2) if x < 1 else edge - ramp / 2
    return _STRIDE * (distance if step <= span / 2 else span - ramp - distance)


def _launch_z(u: float) -> float:
    # Integral of smoothstep. Remain planted through the push, then reach cruising speed.
    x = min(1.0, max(0.0, (u - 0.32) / 0.44))
    return _SPEED * (0.44 * x**3 * (1 - x / 2) + max(0.0, u - 0.76))


@dataclass
class _State:
    z: float
    height: float = 0
    pitch: float = 0
    sway: float = 0
    cycles: int = 0
    step: float = 0
    walk: float = 0
    lift: float = 0
    spread: float = 0
    beat: float = 0


def _sample(t: float, phases: list[Phase], *, walk_cycles: int | None = None) -> _State:
    z = elapsed = 0.0
    launch_seconds = next((seconds for action, seconds, _ in phases if action == "takeoff"), 0.0)
    for i, (action, seconds, rate) in enumerate(phases):
        duration = seconds / rate
        cycles = walk_cycles if walk_cycles is not None else max(1, round(seconds * 1.05))
        if action == "walk":
            travel = _walk_z(cycles + 0.20, cycles)
        else:
            travel = seconds * (_SPEED if action == "fly" else _launch_z(1))
        if t > duration and i + 1 < len(phases):
            t -= duration
            z += travel
            if action != "walk":
                elapsed += seconds
            continue

        # Match the clock's slope on either side of a rate edit (harmonic mean).
        u = max(0.0, min(t / duration, 1.0))
        prev = phases[i - 1][2] if action in ("fly", "land") else rate
        nxt = phases[i + 1][2] if action in ("fly", "takeoff") else rate
        u += u * (1 - u) * ((1 - u) * (prev - rate) / (prev + rate) - u * (nxt - rate) / (nxt + rate))
        if action == "walk":
            step = u * (cycles + 0.20)
            walk = _ease(min(step, cycles + 0.20 - step) / 0.36)
            # A shorter step needs less body rotation. The transfer scales
            # translation separately to retain the requested travel.
            lean = walk
            if walk_cycles is not None:
                base = max(1, round(seconds * 1.05))
                lean *= min(1., _walk_z(base + 0.20, base) / travel)
            return _State(
                z + _walk_z(step, cycles),
                height=0.032 * walk * sin(2 * tau * step),
                pitch=0.028 * lean * cos(2 * tau * step),
                sway=lean * sin(tau * step),
                cycles=cycles, step=step, walk=walk,
            )

        # The landing reverses the launch envelope but the wing clock always advances.
        q = 1 - u if action == "land" else u if action == "takeoff" else 1.0
        if action == "fly":
            z += u * travel
        else:
            offset = seconds * _launch_z(q)
            z += travel - offset if action == "land" else offset
        beat = tau * 1.12 * (elapsed + u * seconds - 0.31 * launch_seconds)
        sky = _ease((q - 0.25) / 0.66)
        return _State(
            z,
            height=_HEIGHT * sky - 0.26 * _bell(q / 0.32) - 0.12 * sky * sin(beat - 0.4),
            pitch=-0.185 * _bell(q) - 0.034 * sky * sin(beat),
            lift=q, spread=_ease(q / 0.39), beat=beat,
        )
    raise ValueError("empty performance")


def _foot(state: _State, front: bool, left: bool):
    """Return world sole height, forward displacement and toe pitch."""
    if state.cycles:
        # Four beats, one per limb. Each stance target stays fixed in world space.
        center = 0.225 + 0.25 * front + 0.50 * left
        stride = min(state.cycles - 1, max(0, int(state.step - center + 0.5)))
        center += stride
        swing = (state.step - center + 0.21) / 0.42
        a = _walk_z(center - 0.5, state.cycles) if stride else 0.0
        end = center + 0.5 if stride < state.cycles - 1 else state.cycles + 0.20
        b = _walk_z(end, state.cycles)
        start = state.z - _walk_z(state.step, state.cycles)
        return 0.20 * _bell(swing), start + a + (b - a) * _ease(swing), 0.24 * _bell(swing) * (1 - 2 * swing)

    # Forefeet leave first and reach down last. Keep the rear legs driving through launch.
    q = state.lift
    tuck = _ease((q - (0.24 if front else 0.32)) / 0.27)
    sky = _ease((q - 0.32) / 0.59)
    y = _HEIGHT * sky - 0.12 * sky * sin(state.beat - 0.4)
    return y + (0.67 if front else 0.56) * tuck, state.z - (0.36 if front else 0.72) * tuck, 0.92 * tuck


def _leg(upper, lower, target, bend):
    """Roll the leg plane toward its planted foot and solve the two-link triangle."""
    dx, dy, dz = target
    lateral = upper[0] + lower[0]
    # In the rotated plane each bone keeps its rest X offset, including the splayed knee.
    vertical = (dx**2 + dy**2 - lateral**2) ** 0.5
    plane = _rz(atan2(dx, -dy) - atan2(lateral, vertical))
    a, b = hypot(*upper[1:]), hypot(*lower[1:])
    d = hypot(vertical, dz)
    if not abs(a - b) < d < a + b:
        raise ValueError("unreachable flight foot target")
    heading = atan2(-dz, vertical)
    first = heading + bend * acos((a * a + d * d - b * b) / (2 * a * d))
    second = heading - bend * acos((b * b + d * d - a * a) / (2 * b * d))
    return (plane @ _rx(first - atan2(-upper[2], -upper[1])),
            plane @ _rx(second - atan2(-lower[2], -lower[1])))


def pose(t: float, phases: list[Phase], *, walk_cycles: int | None = None) -> dict[str, np.ndarray]:
    """Absolute joint frames at playback time t, holding the endpoints outside the clip."""
    validate(phases)
    if not isfinite(t):
        raise ValueError("nonfinite playback time")
    if walk_cycles is not None and (
        type(walk_cycles) is not int or walk_cycles < 1 or len(phases) != 1 or phases[0][0] != "walk"
    ):
        raise ValueError("cycle override requires one walk and a positive cycle count")
    p = _sample(t, phases, walk_cycles=walk_cycles)
    body = np.eye(4)
    body[:3, :3] = _rz(-0.031 * p.sway) @ _rx(p.pitch)
    body[:3, 3] = _REST["body"] + (0.041 * p.sway, p.height, p.z)
    frames = {"body": body}

    def pivot(name):
        parent = _PARENT[name]
        base = frames[parent]
        return base[:3, 3] + base[:3, :3] @ (_REST[name] - _REST[parent])

    def joint(name, rotation):
        mat = np.eye(4)
        mat[:3, :3] = rotation
        mat[:3, 3] = pivot(name)
        frames[name] = mat

    for suffix, side in (("_l", 1), ("_r", -1)):
        for front, chain in ((True, ("front", "elbow", "wrist")), (False, ("rear", "knee", "ankle"))):
            hip, knee, foot = (name + suffix for name in chain)
            y, z, toe = _foot(p, front, side == 1)
            delta = _REST[foot] + (0, y, z) - pivot(hip)
            first, second = _leg(_REST[knee] - _REST[hip], _REST[foot] - _REST[knee],
                                 delta, 1 if front else -1)
            joint(hip, first)
            joint(knee, second)
            joint(foot, _rx(toe))

        # Fold the elbow back and the carpus forward. The distal wing trails the shoulder.
        sky = _ease((p.lift - 0.32) / 0.59)
        stroke = p.beat + 0.16 * (1 - cos(p.beat))  # shorter power stroke, slower return
        for j, name in enumerate(("wing", "wing_arm", "wing_hand", "wing_tip")):
            phase = stroke - (0, 0.27, 0.53, 0.78)[j]
            recovery = max(0.0, -sin(phase)) ** 2
            folded = (0.20, 0.23, -0.60, -0.68)[j] + 0.025 * p.walk * sin(2 * tau * p.step - j * 0.22)
            power = (0.64, 0.78, 0.97, 1.06)[j] * cos(phase) * (0.46 + 0.54 * sky)
            roll = (1 - p.spread) * folded + p.spread * (power + 0.12 * (1 - sky))
            sweep = (1 - p.spread) * (0.35, -0.15, 0.47, 0.79)[j]
            sweep += p.spread * (0.11, -0.15, 0.08, 0.18)[j] * recovery
            joint(name + suffix, _rx(p.pitch * 0.65) @ _rz(side * roll - 0.024 * p.sway) @ _ry(side * sweep))

    for j, name in enumerate(("neck0", "neck1", "neck2", "head")):
        nod = p.walk * sin(2 * tau * p.step - 0.26 * j)
        pitch = (0.24, 0.42, 0.34, 0.04)[j] * _ease(p.lift) + 0.025 * nod + 0.45 * p.pitch
        yaw = 0.045 * p.walk * sin(tau * p.step - j * 0.12) + 0.038 * p.spread * sin(p.beat / 3)
        joint(name, _ry(yaw) @ _rx(pitch))
    for j in range(9):
        yaw = 0.21 * p.walk * sin(tau * p.step - j * 0.38)
        yaw += 0.14 * p.spread * sin(p.beat / 2 - j * 0.32)
        pitch = 0.065 * p.walk * sin(2 * tau * p.step - j * 0.33)
        pitch += p.spread * (0.07 + 0.085 * sin(p.beat - j * 0.37))
        joint(f"tail{j}", _ry(yaw) @ _rx(pitch))
    return frames
