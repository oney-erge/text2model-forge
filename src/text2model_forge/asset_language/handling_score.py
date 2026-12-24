"""Time a grasp over a compiled performance, in seconds."""
from dataclasses import dataclass
import math

import numpy as np

from .finger_chain import DIGITS
from .syntax import _rows


@dataclass(frozen=True)
class Grasp:
    """Finger geometry and synergy in the measured shaft frame."""
    links: tuple[float, ...]
    curl: tuple[float, ...]
    fan: tuple[float, ...]
    oppose: tuple[float, ...]
    couple: tuple[float, ...]
    exit: tuple[float, ...]

    @classmethod
    def read(cls, rows):
        def vector(verb, units, length, lo, hi):
            n, op, args = next(rows, (0, "", []))
            if units and args[:1] == [units]:
                args = args[1:]
            elif units:
                raise ValueError(f"line {n}: expected {verb} {units}")
            if op != verb or len(args) != length:
                raise ValueError(f"line {n}: expected {verb} with {length} values")
            values = tuple(map(float, args))
            if not all(lo <= x <= hi for x in values):
                raise ValueError(f"line {n}: {verb} outside [{lo}, {hi}]")
            return values

        g = cls(vector("links", "", 3, .1, .7), vector("curl", "deg", 4, 0., 90.),
                vector("fan", "deg", 4, -30., 30.), vector("oppose", "deg", 3, -180., 180.),
                vector("couple", "", 2, 0., 1.), vector("exit", "grip", 3, -100., 100.))
        if not math.isclose(sum(g.links), 1., abs_tol=1.e-6):
            raise ValueError("link lengths must sum to one")
        if not 0 <= g.couple[0] < g.couple[1] <= 1:
            raise ValueError("expect finger onset before thumb completion")
        if g.exit[2] <= 0:
            raise ValueError("exit needs positive outward motion")
        return g


@dataclass(frozen=True)
class Digit:
    """Travel between the two fitted endpoints within one phase."""
    name: str
    phase: str
    start: float
    end: float

    def interval(self, events):
        event, = (e for e in events if e["phase"] == self.phase)
        return tuple(event["start"] + t*(event["end"]-event["start"]) for t in (self.start, self.end))


@dataclass(frozen=True)
class Handling:
    part: str
    opening: float
    closing: float
    retract: float
    rate: float
    releasing: float
    falling: float
    grasp: Grasp | None = None
    digits: tuple[Digit, ...] = ()

    def intervals(self, duration):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid motion duration")
        t = 0.
        events = []
        for phase, seconds in zip(("open", "grip", "retract", "perform", "release", "drop"),
                                  (self.opening, self.closing, self.retract, duration / self.rate,
                                   self.releasing, self.falling)):
            events.append(dict(phase=phase, start=t, end=t+seconds))
            t += seconds
        return events


def parse_handling(text):
    """Only a closed grip can carry the prop. A dropped prop cannot be gripped again in air."""
    rows = iter(_rows(text))
    _, header, version = next(rows, (0, "", []))
    if header != "handling" or version not in (["1"], ["2"], ["3"]):
        raise ValueError("start with handling 1, handling 2 or handling 3")
    grasp = Grasp.read(rows) if version != ["1"] else None
    digits = {}
    if version == ["3"]:
        from itertools import chain

        for n, verb, args in rows:
            if verb != "digit":
                rows = chain([(n, verb, args)], rows)
                break
            if len(args) != 4 or args[0] not in DIGITS or args[1] not in ("grip", "release"):
                raise ValueError(f"line {n}: expected digit NAME grip|release START END")
            name, phase = args[:2]
            a, b = map(float, args[2:])
            if not 0 <= a < b <= 1 or (name, phase) in digits:
                raise ValueError(f"line {n}: use one increasing [0,1] interval per digit and phase")
            digits[name, phase] = Digit(name, phase, a, b)
        if not digits:
            raise ValueError("handling 3 needs at least one digit instruction")
    part, values = None, []
    for op in ("open", "grip", "retract", "perform", "release", "drop"):
        n, verb, args = next(rows, (0, "", []))
        rate = op == "perform"
        if verb != op or len(args) != (1 if rate else 2):
            raise ValueError(f"line {n}: expected {op} " + ("RATE" if rate else "PART SECONDS"))
        if op == "retract":
            if args[0] != "rack":
                raise ValueError(f"line {n}: expected a presentation rack")
        elif not rate:
            part = part or args[0]
            if not part or part != args[0]:
                raise ValueError(f"line {n}: name the same prop throughout")
        value = float(args[-1])
        lo, hi = (.25, 2.) if rate else ((1., 5.) if op == "drop" else (.1, 5.))
        if not lo <= value <= hi:
            raise ValueError(f"line {n}: expected {op} in [{lo}, {hi}]")
        values.append(value)
    if next(rows, None) is not None:
        raise ValueError("drop is terminal until the next pickup")
    return Handling(part, *values, grasp=grasp, digits=tuple(digits.values()))


def ramp(t, start, end):
    u = np.clip((t-start)/(end-start), 0., 1.)
    return u**3*(10 + u*(6*u - 15))


def aperture(t, intervals):
    """Minimum-jerk opening, with zero end velocity and acceleration."""
    grip, release = intervals[1], intervals[-2]
    return 1. - ramp(t, grip["start"], grip["end"]) + ramp(t, release["start"], release["end"])


def finger_weights(levels, opening):
    """Blend adjacent samples of the articulated curve. The bind shape is closed."""
    if (levels[0] != 0 or levels[-1] != 1 or not np.all(np.diff(levels) > 0)
            or not np.isfinite(opening).all()):
        raise ValueError("invalid finger response")
    t = np.interp(opening, levels, np.arange(len(levels)))
    return np.maximum(0., 1.-abs(t[:, None]-np.arange(1, len(levels))))
