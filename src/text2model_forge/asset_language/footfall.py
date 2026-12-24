"""One rule for walking on any number of legs.

Every limb that carries a body does the same thing, each at its own moment of the cycle: it stands on the ground while
the body passes over it, then it lifts and reaches forward. The two limbs of a pair are half a cycle apart. Every pair
steps a fixed share of a cycle after the pair behind it. A body on two legs is the case with one pair. On four legs a
lag of a quarter gives a walk, where each foot lands on its own and a hind foot is followed by the fore foot of its
side, and a lag of a half gives a trot, where the legs that lie across from each other move together. Lengths are in the units of the caller, times in cycles.
"""

from __future__ import annotations

from math import pi, sin


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def lags(pairs: int, lag: float = 0.0) -> list[tuple[float, float]]:
    """How far into its own cycle the right and the left limb of every pair is when the cycle begins. Pairs count from the
    back, and each one is `lag` behind the pair behind it, so a foot lands that long after the foot behind it on its side."""
    return [((-i * lag) % 1.0, (0.5 - i * lag) % 1.0) for i in range(pairs)]


def step(p: float, duty: float, stride: float, lift: float) -> tuple[float, float, float | None]:
    """Where a foot is at share `p` of its own cycle: ahead of its place under the body, above the ground, and how far
    through its swing it is. It stands for the share `duty` and moves back at the speed of the body, so it holds still
    on the ground. A standing foot has no swing."""
    if p < duty:
        return stride * (0.5 - p / duty), 0.0, None
    t = (p - duty) / (1 - duty)
    return stride * (-0.5 + smooth(t)), lift * sin(pi * t) ** 1.4, t


def travel(full: float, u: float, cycles: float) -> float:
    """How far the body has come at share `u` of a move of `cycles` cycles. `full` is the ground one cycle covers at full
    speed. The first and the last half cycle start from standing and stop there."""

    def ramped(x):  # Integral of the smoothstep over the first half cycle.
        t = min(1.0, x / 0.5)
        return 0.5 * (t**3 - t**4 / 2) + max(0.0, x - 0.5)

    phase = u * cycles
    if phase <= cycles / 2:
        return full * ramped(phase)
    return full * (2 * ramped(cycles / 2) - ramped(cycles - phase))
