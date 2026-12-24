"""Typed geometry, joint coordinates and coupled commands in a Forge program."""

from __future__ import annotations

from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, StrictFloat, model_validator

from ..schemas import StrictModel

Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,47}$")]
Scalar = Annotated[StrictFloat, Field(ge=-100000., le=100000., allow_inf_nan=False)]
Command = Annotated[StrictFloat, Field(ge=-1., le=1., allow_inf_nan=False)]
Vector = tuple[Scalar, Scalar, Scalar]
Marker = Annotated[str, Field(pattern=r"^@[a-z][a-z0-9_.-]{0,47}$")]
AxisRule = Annotated[str, Field(max_length=160, pattern=r"^(along|normal)\([a-z0-9_.-]+(,[a-z0-9_.-]+){1,2}\)$")]


class Point(StrictModel):
    id: Name
    parent: Name | None
    rest: Vector | Marker


class Coordinate(StrictModel):
    point: Name
    kind: Literal["hinge", "slide"]
    driver: Name
    axis: Vector | AxisRule
    low: Scalar
    high: Scalar
    gain: Scalar

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if not self.low <= 0 <= self.high or self.low == self.high:
            raise ValueError("each limit interval must include the neutral pose and allow motion")
        if not self.gain or not self.low <= self.gain <= self.high:
            raise ValueError(f"{self.point} gain must be nonzero and inside its limits")
        if self.kind == "hinge" and max(abs(self.low), abs(self.high)) >= 180:
            raise ValueError("hinge excursion must stay inside (-180, 180) degrees")
        if isinstance(self.axis, str):
            if len(self.references()) != (2 if self.axis.startswith("along(") else 3):
                raise ValueError("expected along(A,B) or normal(A,B,C)")
        elif np.linalg.norm(self.axis) < 1.e-8:
            raise ValueError("a joint needs a nonzero axis")
        return self

    @property
    def unit(self):
        return "deg" if self.kind == "hinge" else "mm"

    def references(self):
        return self.axis[:-1].split("(")[1].split(",") if isinstance(self.axis, str) else []

    def direction(self, positions=None):
        if not isinstance(self.axis, str):
            return np.array(self.axis) / np.linalg.norm(self.axis)
        a, b, *others = [positions[name] for name in self.references()]
        v = b-a
        if others:
            other = others[0]-a
            v = np.cross(v, other)/max(1.e-18, np.linalg.norm(v)*np.linalg.norm(other))
        if np.linalg.norm(v) < 1.e-6:
            raise ValueError(f"{self.point}: degenerate axis {self.axis}")
        return v/np.linalg.norm(v)


class Calibration(StrictModel):
    point: Name
    tip: Name
    anchors: list[Name] = Field(min_length=3, max_length=16)


class Reach(StrictModel):
    phase: Name
    tip: Name
    position: Vector
    radius_mm: Annotated[StrictFloat, Field(gt=0, le=100000, allow_inf_nan=False)] | None = None
    tolerance_mm: Annotated[StrictFloat, Field(gt=0, le=1000, allow_inf_nan=False)]


class Follow(StrictModel):
    phase: Name
    driver: Name
    direction: Literal["forward", "reverse"]


class Clearance(StrictModel):
    first: Name
    second: Name
    minimum_mm: Annotated[StrictFloat, Field(gt=0, le=1000, allow_inf_nan=False)]


class Anatomy(StrictModel):
    """Neutral coordinates are absolute mm. Local axes are applied in written order."""
    part: Name
    points: list[Point] = Field(min_length=2, max_length=160)
    coordinates: list[Coordinate] = Field(min_length=1, max_length=192)
    fits: list[Calibration] = Field(default_factory=list, max_length=64)
    targets: list[Reach] = Field(default_factory=list, max_length=32)
    follow: list[Follow] = Field(default_factory=list, max_length=64)
    clearances: list[Clearance] = Field(default_factory=list, max_length=64)
    neutral_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None

    def links(self, name):
        """All spans from a point to its descendants, excluding the span to its parent."""
        seen = {name}
        for p in self.points:
            if p.parent in seen:
                seen.add(p.id)
                yield p.parent, p.id

    def grouped(self):
        result = {p.id: [] for p in self.points}
        for c in self.coordinates:
            result[c.point].append(c)
        return result

    def intervals(self):
        limits = {}
        for c in self.coordinates:
            low, high = sorted([c.low/c.gain, c.high/c.gain])
            a, b = limits.get(c.driver, (-1., 1.))
            limits[c.driver] = (max(a, low), min(b, high))
        return limits

    @model_validator(mode="after")
    def consistent(self) -> Self:
        points = {}
        for p in self.points:
            if p.id in points or "__" in p.id:
                raise ValueError(f"duplicate or reserved pivot {p.id}")
            if (not points and p.parent is not None) or (points and p.parent not in points):
                raise ValueError(f"{p.id} needs one root and parent before child")
            points[p.id] = p
        if any(c.point not in points for c in self.coordinates):
            raise ValueError("axis refers to an unknown pivot")
        if any(ref not in points for c in self.coordinates for ref in c.references()):
            raise ValueError("axis rule refers to an unknown point")
        if self.neutral_sha256 and not any(isinstance(p.rest, str) for p in self.points):
            raise ValueError("a pinned neutral pose needs observed markers")
        count = 0
        for check in self.clearances:
            left, right = list(self.links(check.first)), list(self.links(check.second))
            if not left or not right or set(left) & set(right):
                raise ValueError("clearance needs two distinct branches with moving links")
            count += len(left)*len(right)
        if count > 512:
            raise ValueError("narrow the clearance checks to smaller branches")
        grouped = self.grouped()
        for point, axes in grouped.items():
            for kind in ("hinge", "slide"):
                directions = [c.direction() for c in axes if c.kind == kind and not c.references()]
                if directions and np.linalg.matrix_rank(directions, tol=1.e-5) < len(directions):
                    raise ValueError(f"dependent {kind} axes at {point}")
        if len({m.point for m in self.fits}) != len(self.fits):
            raise ValueError("duplicate axis calibration")
        for m in self.fits:
            axes = grouped.get(m.point, [])
            if len(axes) != 1 or axes[0].kind != "hinge":
                raise ValueError("fit needs exactly one hinge at a known pivot")
            if not isinstance(points[m.point].rest, str):
                raise ValueError("fit requires an observed pivot")
            if m.tip not in points or points[m.tip].parent != m.point or not isinstance(points[m.tip].rest, str):
                raise ValueError("fit needs an observed child marker as its tip")
            if len(set(m.anchors)) != len(m.anchors):
                raise ValueError("fit anchors must be distinct")
        if len({(t.phase, t.tip) for t in self.targets}) != len(self.targets):
            raise ValueError("duplicate target for a phase and effector")
        if any(t.tip not in points for t in self.targets):
            raise ValueError("reach target needs an existing effector")
        return self

    def validate_phases(self, phases):
        if not phases or not any(p.commands for p in phases) and not self.targets:
            raise ValueError("anatomy needs motion controls or reach targets")
        if any(t.phase not in {p.id for p in phases} for t in self.targets):
            raise ValueError("reach refers to an unknown pose")
        limits = self.intervals()
        if len({(m.phase, m.driver) for m in self.follow}) != len(self.follow):
            raise ValueError("duplicate timing measurement")
        for m in self.follow:
            if not any(m.phase == p.id and m.driver in p.commands for p in phases):
                raise ValueError("follow requires an explicit endpoint for the named control")
            if not any(c.driver == m.driver and c.point in {f.point for f in self.fits}
                       for c in self.coordinates):
                raise ValueError("follow can only replay a measured driver")
        for phase in phases:
            if phase.action != "pose" or phase.target != self.part:
                raise ValueError("anatomy expects pose actions on the declared part")
            for name, value in phase.commands.items():
                if name not in limits:
                    raise ValueError(f"unknown control {name}")
                lo, hi = limits[name]
                if not lo-1.e-10 <= value <= hi+1.e-10:
                    raise ValueError(f"{phase.id}: {name} exceeds shared interval [{lo:g}, {hi:g}]")

    def lines(self):
        yield f"skeleton {self.part} mm" + (f" neutral {self.neutral_sha256}" if self.neutral_sha256 else "")
        for p in self.points:
            value = p.rest if isinstance(p.rest, str) else vector_text(p.rest)
            yield f"point {p.id} {p.parent or '-'} {value}"
        for c in self.coordinates:
            direction = c.axis if isinstance(c.axis, str) else vector_text(c.axis)
            yield f"{c.kind} {c.point} {c.driver} {direction} {c.low} {c.high} {c.gain}"
        for check in self.clearances:
            yield f"clearance {check.minimum_mm} {check.first} {check.second}"
        for m in self.fits:
            yield f"fit {m.point} {m.tip} " + " ".join(m.anchors)
        for m in self.follow:
            yield f"follow {m.phase} {m.driver} {m.direction}"
        for t in self.targets:
            if t.radius_mm is None:
                yield f"reach {t.phase} {t.tip} {vector_text(t.position)} {t.tolerance_mm}"
            else:
                yield f"touch {t.phase} {vector_text(t.position)} {t.radius_mm} {t.tolerance_mm} {t.tip}"


def vector_text(v):
    return ",".join(map(str, v))


def vector(text, *, axes=False):
    if axes and text in ("x", "y", "z", "-x", "-y", "-z"):
        return tuple(float(i == text[-1])*(-1 if text.startswith("-") else 1) for i in "xyz")
    x, y, z = text.split(",")
    return float(x), float(y), float(z)


def commands(pairs):
    if len(pairs) % 2 or len(set(pairs[::2]))*2 != len(pairs):
        raise ValueError("expected unique control/value pairs")
    return {k: float(v) for k, v in zip(pairs[::2], pairs[1::2])}


class AnatomySource:
    """Lower chains and grouped hinges to the same typed, addressable pivots."""

    def __init__(self, args):
        self.part, units, *reference = args
        if units != "mm" or reference and (len(reference) != 2 or reference[0] != "neutral"):
            raise ValueError("expected skeleton PART mm [neutral HASH]")
        self.neutral_sha256 = reference[1] if reference else None
        self.clearances = []
        self.points, self.coordinates, self.fits, self.targets = [], [], [], []
        self.chains, self.follow = {}, []

    def row(self, op, args):
        if op == "point":
            name, parent, position = args
            self.points.append(Point(id=name, parent=None if parent == "-" else parent,
                                     rest=position if position.startswith("@") else vector(position)))
        elif op == "chain":
            parent, name, *points = args
            if name in self.chains or not 2 <= len(points) <= 32:
                raise ValueError("expected unique chain with 2 to 32 positions")
            pivots = [f"{name}.{i+1}" for i in range(len(points)-1)]
            self.chains[name+".*"] = pivots
            for p, pos in zip([*pivots, name+".tip"], points):
                self.row("point", [p, parent, pos])
                parent = p
        elif op in ("hinge", "slide"):
            who, driver, direction, low, high, *gains = args
            pivots = self.chains.get(who, [who])
            if len(gains) == 1:
                gains *= len(pivots)
            if len(gains) != len(pivots):
                raise ValueError("supply one gain or one value per moving pivot")
            axis = direction if "(" in direction else vector(direction, axes=True)
            for p, gain in zip(pivots, gains):
                self.coordinates.append(Coordinate(point=p, kind=op, driver=driver, axis=axis,
                                                   low=float(low), high=float(high), gain=float(gain)))
        elif op == "clearance":
            minimum, first, second, *others = args
            for branch in [second, *others]:
                self.clearances.append(Clearance(first=first, second=branch, minimum_mm=float(minimum)))
        elif op == "fit":
            point, tip, *anchors = args
            self.fits.append(Calibration(point=point, tip=tip, anchors=anchors))
        elif op == "follow":
            phase, driver, direction = args
            self.follow.append(Follow(phase=phase, driver=driver, direction=direction))
        elif op == "reach":
            phase, tip, position, tolerance = args
            self.targets.append(Reach(phase=phase, tip=tip, position=vector(position), tolerance_mm=float(tolerance)))
        elif op == "touch":
            phase, position, radius, tolerance, tip, *others = args
            for effector in [tip, *others]:
                self.targets.append(Reach(phase=phase, tip=effector, position=vector(position),
                                          radius_mm=float(radius), tolerance_mm=float(tolerance)))
        else:
            raise ValueError(f"unexpected anatomy directive {op}")

    def build(self):
        return Anatomy(part=self.part, points=self.points, coordinates=self.coordinates,
                       fits=self.fits, targets=self.targets, follow=self.follow,
                       clearances=self.clearances, neutral_sha256=self.neutral_sha256)
