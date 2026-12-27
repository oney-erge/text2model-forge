"""A sculpted body, described by what carries it.

A trunk has a main axis. Limbs stand under it and carry it. One end holds the head and the other may hold a tail. An
upright fighter is the case with two such limbs and a trunk that stands on end: `embody` measures that one and `combat`
moves it, and what they give is fixed. This module measures the bodies whose trunk is level, which a program asks for
with `stands on four legs`. It finds every part by its place in the shape, so it knows no wolf from a boar.

Lengths are in metres. +Y is up, +Z is where the head is and +X is the body's left.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import atan2, cos, pi, sin
from pathlib import Path

import numpy as np

from ..articulation.volume_weights import geodesic_field, voxelize
from .biped import COMBAT, SLOTS, record
from .blows import FEET, _place, rhythm
from .combat import _curve, _r, body_frame, quaternion, slerp
from .embody import _between, _made, _painted, bound, skinned
from .folk import PLATE
from .footfall import lags, smooth, step, travel
from .kit_mesh import Scene
from .program import Blow, Piece, Program

SIDES = (("right", -1), ("left", 1))
PAIRS = ("hind", "fore")  # from the back to the front
BEND = {"hind": -1.0, "fore": 1.0}  # the middle joint of a hind leg folds backwards as a hock does, that of a fore leg forwards as a knee does
JOINTS = {"hind": "hip", "fore": "shoulder"}  # the name of the joint in the trunk that each pair of legs turns on
COUNTED = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


@dataclass(frozen=True)
class Limb:
    """One limb that carries the body: the joint it turns on inside the trunk, its middle joint and its ankle."""

    pair: str
    side: str
    root: tuple[float, float, float]
    knee: tuple[float, float, float]
    ankle: tuple[float, float, float]

    @property
    def name(self) -> str:
        return f"{self.pair}_{self.side}"


@dataclass(frozen=True)
class Body:
    """What was measured, made the same on both sides. A point is out, up, forward. `landmark` lines correct the named ones."""

    height: float
    limbs: tuple[Limb, ...]
    hip: tuple[float, float, float]  # the joint of a hind leg, on the left
    shoulder: tuple[float, float, float]  # the joint of a fore leg, on the left
    neck: tuple[float, float, float]
    head: tuple[float, float, float]
    nose: tuple[float, float, float]
    made: tuple[tuple[float, float, float], ...]  # the neck, the head and the nose where the model has them, before it looks ahead
    tail: tuple[tuple[float, float, float], ...]  # its joints from the root to the tip; none without a tail
    wide: float  # half the width of the trunk

    def limb(self, pair: str, side: str) -> Limb:
        return next(limb for limb in self.limbs if (limb.pair, limb.side) == (pair, side))


NAMED = ("hip", "shoulder", "neck", "head", "tail")  # what a landmark line can correct


def _standing(solid, count: int, ground: int, flare: int):
    """The limbs that stand on the ground: for each one its level cross-sections from the floor up, as (level, cells).

    A plane rises from the floor. What lies under it falls into pieces, and those that reach the floor are the limbs. There
    must be `count` of them from the start: pieces only ever join as the plane rises, so a tail on the ground cannot pass for
    a leg once two legs have met. A limb ends where its piece joins another limb's. A tail that hangs down or a lowered head
    is a piece too, but it does not reach the floor. Above the floor a limb's cross-section widens by no more than `flare` cells
    from one level to the next, so a tail that touches it stays out."""
    from scipy.ndimage import binary_dilation, label

    lowest = int(np.argmax(solid.any(axis=(0, 2))))
    floor = lowest + ground
    last = None
    for level in range(floor, solid.shape[1]):
        marks, _ = label(solid[:, : level + 1, :])
        standing = np.unique(marks[:, lowest : floor + 1, :])
        standing = standing[standing > 0]
        if len(standing) < count and last is None:
            raise ValueError(f"only {COUNTED.get(len(standing), len(standing))} of its legs stand apart on the ground and it needs {COUNTED.get(count, count)}; draw the legs apart")
        if len(standing) > count:
            raise ValueError(f"more than {COUNTED.get(count, count)} things stand on the ground; draw the tail and the head off the ground")
        if len(standing) < count:
            break
        last = level, marks, standing
    split, marks, standing = last
    probes = [tuple(np.argwhere(marks == piece)[0]) for piece in standing]
    tops = [None] * count
    for level in range(split + 1, solid.shape[1]):
        joined, _ = label(solid[:, : level + 1, :])
        names = [joined[probe] for probe in probes]
        for k, name in enumerate(names):
            if tops[k] is None and names.count(name) > 1:
                tops[k] = level - 1
        if None not in tops:
            break
    columns = []
    for piece, top in zip(standing, tops):
        cells = marks[:, floor, :] == piece
        column = [(level, marks[:, level, :] == piece) for level in range(lowest, floor)] + [(floor, cells)]
        for level in range(floor + 1, (top if top is not None else split) + 1):
            near, _ = label(solid[:, level, :] & binary_dilation(cells, iterations=flare))
            if not near.any():
                break
            cells = near == np.bincount(near[near > 0]).argmax()
            column.append((level, cells))
        columns.append([(level, cells) for level, cells in column if cells.any()])
    return columns


def _chain(solid, seeds, region):
    """How far every cell of `region` is from `seeds`, going through the body: the way along a neck or a tail, however it bends."""
    field = geodesic_field(solid & (region | seeds), seeds)
    field[~region] = np.inf
    return field


def _along(field, cells, share, width=1.5):
    """The middle of the body at one share of the way along a chain."""
    far = field[np.isfinite(field)].max()
    band = np.abs(field - share * far) <= width
    if not band.any():
        band = np.isfinite(field)
    return cells[band].mean(axis=0)


def _framed(solid, columns, place, forward):
    """Every cell as out, up and forward for a body that faces `forward` over the ground, with its legs in pairs from the
    back, the right one first. Out is from the plane between the left and the right legs, up is from the floor and forward
    is from the middle between the pairs. Also where that middle is over the ground and how far each pair stands from it."""
    flat = place[..., [0, 2]]
    middle = flat[solid].mean(axis=0)
    out = np.array([forward[1], -forward[0]])
    across, along = (flat - middle) @ out, (flat - middle) @ forward
    stood = np.array([np.mean([[across[:, level, :][found].mean(), along[:, level, :][found].mean()] for level, found in column], axis=0) for column in columns])
    pairs = dict(zip(PAIRS, np.split(np.argsort(stood[:, 1]), len(PAIRS))))
    plane, (behind, ahead) = stood[:, 0].mean(), (stood[members, 1].mean() for members in pairs.values())
    if any((stood[a, 0] - plane) * (stood[b, 0] - plane) >= 0 for a, b in pairs.values()):
        raise ValueError("its legs do not stand in pairs, one on each side; draw the body from its side, standing square on all four legs")
    cells = np.stack([across - plane, place[..., 1], along - (behind + ahead) / 2], axis=-1)
    sided = {pair: sorted(members, key=lambda k: stood[k, 0]) for pair, members in pairs.items()}
    return cells, sided, middle + forward * (behind + ahead) / 2 + out * plane, (ahead - behind) / 2


def _leg(solid, cells, column, s, get, size):
    """The joint in the trunk and the ankle of one leg, as if it were a left one."""
    line = np.array([cells[:, level, :][found].mean(axis=0) for level, found in column]) * (s, 1, 1)
    top = np.median(line[-3:], axis=0)
    # The leg turns inside the trunk, above where it leaves it: part of the way up to the back over it.
    level, found = column[-1]
    over = (solid[:, level:, :] & found[:, None, :]).any(axis=(0, 2))
    back = top[1] + (int(np.argmin(over)) if not over.all() else len(over)) * size
    root = np.array([top[0], top[1] + get("bodies.root") * (back - top[1]), top[2]])
    up = line[0, 1] + get("bodies.ankle") * (top[1] - line[0, 1])
    return root, np.array([np.interp(up, line[:, 1], line[:, 0]), up, np.interp(up, line[:, 1], line[:, 2])])


def _beyond(trunk, cells, hip, shoulder, get, size):
    """The neck, the head, the nose and the joints of the tail. The head end and the tail end begin where the body passes
    the joints of its legs. Each is followed through the body, so a neck may rise or reach down and a tail may hang."""
    far = cells[..., 2]
    ahead = _chain(trunk, trunk & (np.abs(far - shoulder[2]) <= size), trunk & (far > shoulder[2] + size))
    if not np.isfinite(ahead).any():
        raise ValueError("no neck and head beyond the fore legs; draw the head forward of the body")
    neck, head = (_along(ahead, cells, get(f"bodies.{name}_at")) for name in ("neck", "head"))
    # The nose is what reaches out furthest from the head, of all that lies beyond it, whichever way it was drawn to look.
    there = cells[np.isfinite(ahead) & (ahead >= get("bodies.head_at") * ahead[np.isfinite(ahead)].max())]
    out = np.hypot(there[:, 0] - head[0], there[:, 2] - head[2])
    nose = there[out >= out.max() - 2 * size].mean(axis=0)
    rear = _chain(trunk, trunk & (np.abs(far - hip[2]) <= size), trunk & (far < hip[2] - size))
    tail = []
    if np.isfinite(rear).any():
        end = rear[np.isfinite(rear)].max()
        steps = np.arange(0.0, end, 2.0)
        thick = np.array([(np.abs(rear - d) <= 1.0).sum() for d in steps])
        thin = thick < get("bodies.tail_thin") * thick.max()
        # A tail begins where the body has thinned for good, and it is longer than it is thick there. The round end of a
        # rump thins as well, but over less than its own width.
        first = 0 if thin.all() else len(thin) - int(np.argmin(thin[::-1]))
        if thin[-1] and end - steps[first] > (2 * thick[first] / pi) ** 0.5:
            tail = [_along(rear, cells, (steps[first] + share * (end - steps[first])) / end) * (0, 1, 1) for share in (0.0, 0.5, 1.0)]
    return neck, head, nose, tail


def measure(vertices, faces, height: float, legs: int, hints: dict[str, tuple] | None = None, settings=None):
    """Stand the body on the floor at the given height, find what carries it and turn its head to the front.

    Returns the vertices in the body's own frame, what was measured, and the turn about the upright axis that leads there
    from the model as it was made."""
    from ..settings import resolve_settings

    get, hints = (settings or resolve_settings()).get, hints or {}
    if unknown := set(hints) - set(NAMED):
        raise ValueError(f"unknown landmarks: {', '.join(sorted(unknown))}; a body on {COUNTED[legs]} legs has {', '.join(NAMED)}")
    v = vertices - vertices.min(axis=0)
    v = v * (height / v[:, 1].max())
    grid = voxelize(v, faces, 128, close=1)
    solid, origin, size = grid["solid"], grid["origin"], grid["size"]
    place = np.stack(np.meshgrid(*[origin[k] + (np.arange(n) + 0.5) * size for k, n in enumerate(solid.shape)], indexing="ij"), axis=-1)
    columns = _standing(solid, legs, max(1, round(get("bodies.ground") * height / size)), get("bodies.flare"))
    if min(map(len, columns)) < get("bodies.shortest_leg") * max(map(len, columns)):
        raise ValueError("one of its legs is far shorter than the others; draw every leg apart and down to the ground")
    owned = np.zeros(solid.shape, bool)
    for column in columns:
        for level, found in column:
            owned[:, level, :] |= found
    trunk = solid & ~owned

    def facing(way):
        """Everything that is measured, for a body whose head is this way."""
        cells, sided, centre, _ = _framed(solid, columns, place, way)
        # The two legs of a pair are made the same: a body is the same on both sides, and its model only nearly.
        ends = {pair: [np.mean(both, axis=0) for both in zip(_leg(solid, cells, columns[left], 1, get, size), _leg(solid, cells, columns[right], -1, get, size))]
                for pair, (right, left) in sided.items()}
        found = {JOINTS[pair]: root for pair, (root, _) in ends.items()}
        found["neck"], found["head"], nose, tail = _beyond(trunk, cells, found["hip"], found["shoulder"], get, size)
        return cells, centre, ends, found, nose, tail

    # The trunk lies along the longest spread of the body over the ground. Two things say which end is the head. The head
    # end carries more: more of the trunk lies beyond the fore legs than beyond the hind legs. And the geometry model stands
    # what it makes to face its own front. A model that lies across has no front of its own, so the shape alone decides.
    over = place[..., [0, 2]][solid]
    spread = np.linalg.eigh(np.cov((over - over.mean(axis=0)).T))[1][:, -1]
    forward = spread if (spread[1], spread[0]) > (-spread[1], -spread[0]) else -spread
    cells, _, _, half = _framed(solid, columns, place, forward)
    heavy = 1 if (trunk & (cells[..., 2] > half)).sum() >= (trunk & (cells[..., 2] < -half)).sum() else -1
    own = abs(forward[1]) > abs(forward[0])
    front = 1 if own else heavy
    if "head" in hints:
        front *= 1 if hints["head"][2] >= 0 else -1
    elif own and heavy < 0:
        lines = []
        for sign, where in ((1, "where the model faces"), (-1, "at the other end")):
            try:
                at = facing(sign * forward)[3]["head"] / height
            except ValueError:
                continue
            lines.append(f"landmark body head 0 {at[1]:.2f} {sign * at[2]:.2f} if it is {where}")
        raise ValueError("cannot tell its head from its tail: the model faces one way, and more of the body lies beyond the legs at the other end. "
                         f"Say where the head is: {', '.join(lines)}")
    forward = front * forward
    cells, centre, ends, found, nose, tail = facing(forward)
    for name, (off, up, forth) in hints.items():
        at = height * np.array([off, up, abs(forth) if name == "head" else forth])
        if name == "tail":
            tail = [joint + at - tail[0] for joint in tail] if tail else [at, at - (0, 0, 0.1 * height), at - (0, 0, 0.2 * height)]
        else:
            found[name] = at
    made = np.array([found["neck"], found["head"], nose])
    found["neck"], found["head"], nose = _straight(made)
    limbs = []
    for pair, (_, ankle) in ends.items():
        root = found[JOINTS[pair]]
        # A leg stands a little bent, the way it will fold, so that it can give under the body.
        knee = ankle + get("bodies.knee") * (root - ankle) + (0, 0, BEND[pair] * get("bodies.flex") * np.linalg.norm(root - ankle))
        for side, s in SIDES:
            limbs.append(Limb(pair, side, *(tuple(float(x) for x in point * (s, 1, 1)) for point in (root, knee, ankle))))
    inner = trunk & (np.abs(cells[..., 2]) < half / 2)
    as_tuple = lambda point: tuple(float(x) for x in point)  # noqa: E731
    out = np.array([forward[1], -forward[0]])
    moved = (v - (centre[0], 0, centre[1])) @ np.array([[out[0], 0, out[1]], [0, 1, 0], [forward[0], 0, forward[1]]]).T
    return moved, Body(
        height=height, limbs=tuple(limbs), hip=as_tuple(found["hip"]), shoulder=as_tuple(found["shoulder"]), neck=as_tuple(found["neck"]), head=as_tuple(found["head"]),
        nose=as_tuple(nose), made=tuple(as_tuple(point) for point in made), tail=tuple(as_tuple(point) for point in tail),
        wide=float(np.quantile(np.abs(cells[..., 0][inner]), 0.98))), float(np.degrees(np.arctan2(forward[0], forward[1])))


def _aside(made) -> list[float]:
    """How far the neck and the head of the model are turned to the body's left, in radians, from the neck, the head and the nose."""
    return [atan2(b[0] - a[0], b[2] - a[2]) for a, b in zip(made, made[1:])]


def _straight(made) -> list[np.ndarray]:
    """The same three points when the body looks where it goes: as long and as high, in its middle."""
    points = [np.array(made[0]) * (0, 1, 1)]
    for a, b in zip(made, made[1:]):
        points.append(points[-1] + (0, b[1] - a[1], np.hypot(b[0] - a[0], b[2] - a[2])))
    return points


# Joints and skin

GIRDLES = {"hind": "hips", "fore": "chest"}  # the joint of the trunk that each pair of legs hangs from


def skeleton(body: Body) -> dict[str, tuple[str | None, np.ndarray]]:
    """Every joint with its parent and its place in the pose the body was sculpted in. The first one is the root.

    The root is called `body` and lies over the middle between the pairs of legs, so the body turns and is placed there."""
    hips, chest = np.array([0.0, body.hip[1], body.hip[2]]), np.array([0.0, body.shoulder[1], body.shoulder[2]])
    joints = {"body": (None, np.array([0.0, (hips[1] + chest[1]) / 2, 0.0])), "hips": ("body", hips), "chest": ("body", chest),
              "neck": ("chest", np.array(body.neck)), "head": ("neck", np.array(body.head))}
    before = "hips"
    for n, at in enumerate(body.tail[:-1]):
        name = f"tail_{n}" if n else "tail"
        joints[name] = (before, np.array(at))
        before = name
    for limb in body.limbs:
        names = [f"{limb.pair}_{part}_{limb.side}" for part in ("thigh", "shin", "foot")]
        for name, parent, at in zip(names, (GIRDLES[limb.pair], *names), (limb.root, limb.knee, limb.ankle)):
            joints[name] = (parent, np.array(at))
    return joints


def _bones(body: Body, joints) -> np.ndarray:
    """The line inside the model that each joint moves, in the order of the joints. The neck and the head are where they were made."""
    at = {name: place for name, (_, place) in joints.items()}
    third, thirds = at["hips"] + (at["chest"] - at["hips"]) / 3, at["hips"] + 2 * (at["chest"] - at["hips"]) / 3
    ends = {"body": (third, thirds), "hips": (at["hips"], third), "chest": (thirds, at["chest"]), "neck": tuple(np.array(body.made[:2])), "head": tuple(np.array(body.made[1:]))}
    chain = [name for name in joints if name.startswith("tail")]
    for name, end in zip(chain, body.tail[1:]):
        ends[name] = (at[name], np.array(end))
    for limb in body.limbs:
        thigh, shin, foot = (f"{limb.pair}_{part}_{limb.side}" for part in ("thigh", "shin", "foot"))
        ends.update({thigh: (at[thigh], at[shin]), shin: (at[shin], at[foot]), foot: (at[foot], at[foot] * (1, 0, 1))})
    return np.array([ends[name] for name in joints])


def _weights(vertices, faces, body: Body, joints, resolution=128):
    """Bind with the forge's volume solver, which takes any bones: every point of the skin follows the bones that are
    nearest to it through the body."""
    from ..articulation.motion import dense_to_sparse
    from ..articulation.volume_weights import segment_weights
    from .skin_import import smooth_weights, taper_weights

    dense, report = segment_weights(vertices, faces, _bones(body, joints), resolution=resolution)
    dense = taper_weights(smooth_weights(vertices, faces, dense, iterations=32))
    order, values = dense_to_sparse(dense, 4)
    return order, values, {"method": "volume-smooth", **report}


def _looking_ahead(vertices, order, weights, body: Body, joints) -> np.ndarray:
    """The skin with its neck and its head turned to where the body goes. An animal is often drawn looking at whoever sees
    it, and would run and bite with its face to one side."""
    names, points = list(joints), np.array(body.made)
    straight = np.array(_straight(points))
    moved = np.array(vertices, float)
    for n, (name, angle) in enumerate(zip(("neck", "head"), _aside(points))):
        share = np.where(order == names.index(name), weights, 0.0).sum(axis=1)[:, None]
        moved += share * ((vertices - points[n]) @ _r(-angle, 1).T + straight[n] - vertices)
    return moved


# Motion

# The actions of a body on four legs, the part each one names, and its shortest and longest phase in seconds.
ACTIONS = {"idle": "body", "walk": "body", "run": "body", "swing": "head", "hit": "body", "stagger": "body", "fall": "body"}
# What it does when a `swing` names no attack of its own: the head goes up and back, then the jaws go forward on a lunge.
BITE = Blow(start="high", end="middle", lead="point", feet="lunge", weight=0.45)
# Being struck and reeling, as poses like those of `combat`: lengths in legs, angles in radians. Everything starts and ends at rest.
SCORES = {
    "hit": [
        (0.16, dict(ahead=-0.34, sink=0.22, lean=-0.10, turn=0.10, roll=0.05, neck=-0.30, nod=0.32, look=0.40, tail=-0.35)),
        (0.42, dict(ahead=-0.22, sink=0.14, lean=0.04, turn=0.04, neck=-0.10, nod=0.16, look=0.18, tail=-0.20)),
        (0.72, dict(ahead=-0.06, sink=0.04, neck=0.04, nod=0.02)),
    ],
    "stagger": [
        (0.12, dict(ahead=-0.40, sink=0.26, lean=-0.14, turn=0.16, roll=0.08, side=0.10, neck=-0.36, nod=0.36, look=0.46, tail=-0.40)),
        (0.30, dict(ahead=-0.62, sink=0.44, lean=0.10, turn=-0.08, roll=-0.10, side=-0.16, neck=0.34, nod=0.30, look=-0.30, tail=-0.30)),
        (0.50, dict(ahead=-0.52, sink=0.50, lean=0.16, turn=0.10, roll=0.07, side=0.12, neck=0.46, nod=0.22, look=0.24, tail=-0.24)),
        (0.68, dict(ahead=-0.36, sink=0.34, lean=0.10, turn=-0.06, roll=-0.04, side=-0.06, neck=0.30, nod=0.16, look=-0.14, tail=-0.16)),
        (0.86, dict(ahead=-0.12, sink=0.12, lean=0.03, turn=0.02, neck=0.08, nod=0.04, look=0.0)),
    ],
}
# Dying: struck, the legs give way, it goes over on its side and lies there. `down` is the way from standing to lying and
# `limp` is how far the legs have stopped reaching for the ground.
FALL = [
    (0.12, dict(down=0.04, ahead=-0.30, lean=-0.16, turn=0.10, roll=0.06, neck=-0.40, nod=0.34, look=0.36, tail=-0.4)),
    (0.30, dict(down=0.30, ahead=-0.40, lean=0.12, turn=0.04, roll=0.30, neck=0.20, nod=0.24, look=-0.10, limp=0.15, tail=-0.2)),
    (0.52, dict(down=0.88, ahead=-0.44, lean=0.05, turn=0.0, roll=1.28, neck=0.50, nod=0.12, look=0.0, limp=0.9, tail=0.1)),
    (0.64, dict(down=1.0, ahead=-0.46, lean=0.0, roll=1.54, neck=0.66, nod=0.10, limp=1.0, tail=0.3)),
    (0.76, dict(down=0.95, roll=1.46, neck=0.56, limp=1.0)),
    (0.90, dict(down=1.0, roll=1.52, neck=0.66, limp=1.0)),
    (1.0, dict(down=1.0, ahead=-0.46, lean=0.0, turn=0.0, roll=1.52, neck=0.66, nod=0.10, look=0.0, limp=1.0, tail=0.3)),
]


@dataclass(frozen=True)
class Gait:
    """How a body on four legs covers ground. Lengths are in legs, as for the strides of the kit: a leg is half the way from
    the joint in the trunk to the ankle. Times are in cycles and angles in radians. The numbers are named settings."""

    duty: float  # share of a cycle each foot is down
    stride: float
    lag: float  # of a cycle; how long after the hind legs the fore legs step
    lift: float
    bounce: float  # how far each end of the trunk falls onto its standing leg and rises between two steps
    sway: float
    turn: float
    roll: float
    nod: float
    cycles: float  # per second for legs as long as the plate body's


def struck(blow: Blow) -> tuple[float, list[tuple[float, dict]]]:
    """When a described attack lands and the poses around it, for a body that strikes with its head.

    The words mean what they mean for a weapon. `from` is where the head gathers and `to` is where the jaws go. The feet
    stay, step, lunge or leap, and the weight gives the same rhythm that a blade of that weight has."""
    (a, high), (b, low) = _place(blow.start), _place(blow.end)
    force = 0.75 + 0.6 * blow.weight
    far, _, reach = FEET[blow.feet]
    gathered, hung, contact, through, stay = rhythm(blow)
    # It sits back on its hind legs with the head drawn to where the blow starts.
    gather = dict(ahead=-0.55 * force, sink=0.40 * force, lean=-0.10 * force - 0.05 * high, turn=0.14 * a, neck=-0.14 - 0.22 * high, nod=0.30, look=0.45 * a, tail=0.25)
    # The head goes first. The neck stretches to where the blow ends and the body comes after it.
    stretch = 0.46 - 0.40 * max(low, -1.3)
    strike = dict(ahead=1.7 * reach * force, sink=0.06 + 0.22 * max(-low, 0), lean=0.10 * force + 0.10 * max(-low, 0), turn=0.14 * b, neck=stretch, nod=-0.30 - 0.10 * max(low, 0),
                  look=0.45 * b, tail=-0.25)
    follow = {**strike, "ahead": strike["ahead"] + 0.08, "neck": 0.9 * stretch, "nod": 0.22, "look": 0.2 * b}
    settle = dict(ahead=0.5 * strike["ahead"], sink=0.5 * strike["sink"], lean=0.4 * strike["lean"], turn=0.3 * strike["turn"], neck=0.3 * stretch, nod=0.06, look=0.0, tail=0.0)
    keys = [(gathered, gather)]
    if hung:
        keys.append((gathered + hung, {**gather, "ahead": gather["ahead"] * 1.06, "sink": gather["sink"] * 1.08}))
    keys += [(contact, strike), (through, follow), (stay, follow), ((1 + stay) / 2, settle)]
    if far > FEET["planted"][0]:
        # The fore feet reach forward for the ground under the blow and come back when it is over. In a leap the hind feet follow.
        home = stay + 0.75 * (1 - stay)
        pace = 1.5 * far
        steps = [("fore_left", gathered, contact - 0.03, pace), ("fore_right", gathered + 0.03, contact, 0.8 * pace)]
        if blow.feet == "leap":
            steps += [("hind_right", gathered + 0.05, contact + 0.02, 0.7 * pace), ("hind_left", gathered + 0.07, contact + 0.04, 0.6 * pace)]
            keys.append(((gathered + contact) / 2, dict(sink=-0.55)))
        for name, lifts, lands, length in steps:
            keys += [(lifts, {name: (0, 0, 0)}), ((lifts + lands) / 2, {name: (0, 0.55 * length, 0.34)}), (lands, {name: (0, length, 0)}),
                     (stay, {name: (0, length, 0)}), ((stay + home) / 2, {name: (0, 0.5 * length, 0.26)}), (home, {name: (0, 0, 0)})]
    return contact, sorted(keys, key=lambda key: key[0])


def _swept(keys, u, back=True):
    """Every channel of a list of poses at one moment. A channel starts at rest. It returns there unless the poses are where the action ends."""
    names = dict.fromkeys(name for _, key in keys for name in key)
    now = {}
    for name in names:
        rows = [(t, key[name]) for t, key in keys if name in key]
        zero = np.zeros_like(np.asarray(rows[0][1], float))
        times, values = [0.0, *(t for t, _ in rows)], [zero, *(np.asarray(v, float) for _, v in rows)]
        if back:
            times, values = [*times, 1.0], [*values, zero]
        now[name] = _curve(times, values, u)
    return now


class Carried:
    """A measured body that moves: where its joints rest, and the length its motion is written in."""

    def __init__(self, body: Body, joints, gaits: dict[str, Gait], attacks=()):
        self.body, self.gaits = body, gaits
        self.at = {name: place for name, (_, place) in joints.items()}
        self.tail = [name for name in joints if name.startswith("tail")]
        self.long = {limb.name: np.linalg.norm(np.subtract(limb.root, limb.knee)) + np.linalg.norm(np.subtract(limb.knee, limb.ankle)) for limb in body.limbs}
        self.leg = float(np.mean(list(self.long.values()))) / 2
        self.span = body.shoulder[2] - body.hip[2]
        described = {attack.id: struck(attack.blow) for attack in attacks}
        self.contact = {"bite": struck(BITE)[0], **{name: contact for name, (contact, _) in described.items()}}
        self.scores = {**SCORES, "bite": struck(BITE)[1], **{name: keys for name, (_, keys) in described.items()}}

    def cycles(self, name: str, seconds: float) -> int:
        """Whole cycles of a gait in this time. Shorter legs turn over faster."""
        return max(2, round(seconds * self.gaits[name].cycles * (PLATE.leg / self.leg) ** 0.5))

    def covered(self, name: str, u: float, cycles: float) -> float:
        g = self.gaits[name]
        return travel(g.stride * self.leg / g.duty, u, cycles)

    def _leg(self, out, limb: Limb, axes, root, target, limp=0.0):
        """Two bones from the joint in the trunk to the ankle. The middle joint folds the way this pair of legs folds, and the foot stays level."""
        thigh, shin, foot = (f"{limb.pair}_{part}_{limb.side}" for part in ("thigh", "shin", "foot"))
        upper, lower = np.subtract(limb.knee, limb.root), np.subtract(limb.ankle, limb.knee)
        a, b = np.linalg.norm(upper), np.linalg.norm(lower)
        reach = axes.T @ (np.asarray(target, float) - root)
        d = float(np.clip(np.linalg.norm(reach), abs(a - b) + 1e-4, 0.9999 * (a + b)))
        way = reach / np.linalg.norm(reach)
        along = (a * a - b * b + d * d) / (2 * d)
        pole = np.array([0.0, 0.0, BEND[limb.pair]])
        pole = pole - way * (pole @ way)
        knee = way * along + pole / max(np.linalg.norm(pole), 1e-9) * max(a * a - along * along, 0.0) ** 0.5
        first = _between(upper, knee)
        second = _between(first @ lower, way * d - knee) @ first
        out[thigh, "rotation"] = quaternion(first)
        out[shin, "rotation"] = quaternion(first.T @ second)
        # A foot on the ground keeps its sole level. A limp one hangs from its leg.
        out[foot, "rotation"] = slerp(quaternion((axes @ second).T), np.array([0.0, 0.0, 0.0, 1.0]), limp)

    def _hung(self, place, frame, turns):
        """Every leg with the frame it hangs in and the place of its joint, for a trunk that stands like this."""
        for pair, girdle in GIRDLES.items():
            axes = frame @ turns.get(girdle, np.eye(3))
            base = place + frame @ (self.at[girdle] - self.at["body"])
            for side, _ in SIDES:
                limb = self.body.limb(pair, side)
                yield limb, axes, base + axes @ (np.asarray(limb.root) - self.at[girdle])

    def _short(self, place, frame, turns, feet) -> dict[str, float]:
        """How far each end of the trunk stands above where its legs can still reach their feet. A leg is only so long, so
        the body comes down this far: onto a foot that lands far ahead, and before one that leaves the ground far behind."""
        short = dict.fromkeys(GIRDLES.values(), 0.0)
        for limb, _, root in self._hung(place, frame, turns):
            flat = np.linalg.norm((feet[limb.name] - root)[[0, 2]])
            reach = max((0.999 * self.long[limb.name]) ** 2 - flat * flat, 0.0) ** 0.5
            short[GIRDLES[limb.pair]] = max(short[GIRDLES[limb.pair]], root[1] - feet[limb.name][1] - reach)
        return short

    def _carry(self, out, place, frame, turns, feet, limp=0.0):
        """Write the trunk and solve every leg from where its joint is now to where its foot is."""
        out["body", "translation"] = place
        out["body", "rotation"] = quaternion(frame)
        for girdle in GIRDLES.values():
            out[girdle, "rotation"] = quaternion(turns.get(girdle, np.eye(3)))
        for limb, axes, root in self._hung(place, frame, turns):
            self._leg(out, limb, axes, root, feet[limb.name], limp)
        return out

    def _head(self, out, neck, nod, look, tail=0.0, wag=0.0):
        out["neck", "rotation"] = quaternion(_r(look, 1) @ _r(neck, 0))
        out["head", "rotation"] = quaternion(_r(nod, 0))
        for n, name in enumerate(self.tail):
            out[name, "rotation"] = quaternion(_r(wag * (1 + 0.5 * n), 1) @ _r(-tail, 0))

    def _idle(self, u, seconds, start):
        beat = 2 * pi * u * (1 if seconds < 3 else round(seconds / 2))
        breath = sin(beat)
        place = self.at["body"] + (0, -0.03 * self.leg * (1 - cos(beat)), start)
        feet = {limb.name: np.add(limb.ankle, (0, 0, start)) for limb in self.body.limbs}
        out = self._carry({}, place, body_frame(0.0, 0.012 * (1 - cos(beat)), 0.0), {}, feet)
        self._head(out, 0.05 * breath, -0.04 * breath, 0.05 * sin(2 * pi * u), 0.04 * breath, 0.16 * sin(2 * pi * u))
        return out

    def _stride(self, name, u, start, cycles):
        """Walk by the rule in `footfall`. Each end of the trunk rides its own pair of legs, as the hips of a body on two
        legs do: it leans over the standing leg, swings with the leg that reaches forward, and comes down as far as its
        legs need to reach their feet. The trunk lies between its two ends, so it pitches in a walk and stays level in a
        trot."""
        g, leg = self.gaits[name], self.leg
        phase = u * cycles
        ramp = smooth(min(phase, cycles - phase) / 0.5)
        stride = g.stride * leg
        z = start + self.covered(name, u, cycles)
        when = lags(len(PAIRS), g.lag)
        ends, feet = {}, {}
        for pair, both in zip(PAIRS, when):
            p = phase + both[0]
            ends[GIRDLES[pair]] = [-ramp * g.sway * leg * cos(2 * pi * (p - g.duty / 2)), ramp * g.bounce * leg * cos(4 * pi * (p - g.duty / 2 - 0.25)),
                                   -ramp * g.turn * sin(2 * pi * (p - g.duty / 2) + pi / 2), ramp * g.roll * sin(2 * pi * p)]
            for (side, _), lag in zip(SIDES, both):
                limb = self.body.limb(pair, side)
                ahead, up, _ = step((phase + lag) % 1.0, g.duty, stride, g.lift * leg)
                feet[limb.name] = np.add(limb.ankle, (0, ramp * up, z + ramp * ahead))

        def trunk():
            (hx, hy, hturn, hroll), (cx, cy, cturn, croll) = ends["hips"], ends["chest"]
            pitch, yaw, roll = -atan2(cy - hy, self.span), atan2(cx - hx, self.span), (hroll + croll) / 2
            turns = {"hips": _r(hturn, 1) @ _r(hroll - roll, 2), "chest": _r(cturn, 1) @ _r(croll - roll, 2)}
            return (self.at["body"] + ((hx + cx) / 2, (hy + cy) / 2, z), body_frame(yaw, pitch, roll), turns), pitch, yaw + cturn

        for girdle, short in self._short(*trunk()[0], feet).items():
            ends[girdle][1] -= short
        stands, pitch, heading = trunk()
        out = self._carry({}, *stands, feet)
        # The head stays level and looks where the body goes, and nods with the fore legs.
        self._head(out, -0.7 * pitch + ramp * g.nod * cos(4 * pi * (phase + when[-1][0] - g.duty / 2)), -0.3 * pitch, -0.7 * heading,
                   0.10 * ramp, ramp * 2.2 * g.turn * sin(2 * pi * (phase - 0.15)))
        return out

    def _moved(self, now, start):
        """The body in one pose of an action that stays where it is."""
        leg = self.leg
        get = lambda name: float(now[name][0]) if name in now else 0.0  # noqa: E731
        down, limp = get("down"), get("limp")
        frame = body_frame(get("turn"), get("lean"), get("roll"))
        height = self.at["body"][1] - leg * get("sink")
        place = np.array([leg * get("side"), height + down * (1.15 * self.body.wide - height), start + leg * get("ahead")])
        feet = {}
        for limb in self.body.limbs:
            out_, ahead, up = now.get(limb.name, (0.0, 0.0, 0.0))
            planted = np.add(limb.ankle, (leg * out_ * (1 if limb.side == "left" else -1), leg * up, start + leg * ahead))
            # A limp leg goes where the body takes it and sinks to the ground.
            hangs = place + frame @ (np.asarray(limb.root) + 0.92 * np.subtract(limb.ankle, limb.root) - self.at["body"])
            hangs[1] = max(0.5 * limb.ankle[1], hangs[1] - 0.8 * limp * (hangs[1] - limb.ankle[1]))
            feet[limb.name] = planted + limp * (hangs - planted)
        # Each end of the trunk comes down as far as its legs need to reach their feet, for as long as they carry it.
        short = self._short(place, frame, {}, feet)
        place[1] -= (1 - limp) * (short["hips"] + short["chest"]) / 2
        frame = body_frame(get("turn"), get("lean") + (1 - limp) * atan2(short["chest"] - short["hips"], self.span), get("roll"))
        out = self._carry({}, place, frame, {}, feet, limp)
        self._head(out, get("neck"), get("nod"), get("look"), get("tail"))
        return out

    def pose(self, action, u, seconds, start, cycles=0, strike=None):
        """Joint rotations for one instant of an action."""
        if action in self.gaits:
            return self._stride(action, u, start, cycles)
        if action == "idle" or action == "wait":
            return self._idle(u, seconds, start)
        if action == "fall":
            return self._moved(_swept(FALL, u, back=False), start)
        return self._moved(_swept(self.scores[strike or "bite" if action == "swing" else action], u), start)


def checked(program: Program) -> dict[str, Piece]:
    """What a body on four legs can be asked to do, with the reason when it cannot."""
    program.require_unscored("armour")
    if program.reference_sha256:
        raise ValueError("this kit cannot reproduce a reference image")
    parts = {p.id: p for p in program.parts}
    if not {"head", "body"} <= parts.keys():
        raise ValueError("requires body and head")
    if extra := sorted(set(parts) - {"head", "body"}):
        raise ValueError(f"a body on four legs has no hands or shoulders for the kit's equipment; leave out {', '.join(extra)}")
    for name in ("body", "head"):
        kind, parent, socket, _ = SLOTS[name]
        if (kind, parent, socket) != (parts[name].kind, parts[name].parent, parts[name].socket) or parts[name].box:
            raise ValueError(f"unsupported attachment for {name}; write: part {name} {kind} {parent or '-'} {socket or '-'}")
    if not parts["body"].sculpt:
        raise ValueError("sculpt the body: a body on four legs is measured on its model")
    if parts["body"].drape:
        raise ValueError("a drape hangs from a waist; leave out the drape line for a body on four legs")
    for unused, reason in (("stance", "a stance is how a weapon is carried"), ("temper", "temper changes the moves of a body on two legs"),
                           ("hands", "paws and hoofs hold nothing"), ("trail", "a trail is the streak a blade leaves")):
        if getattr(program, unused):
            raise ValueError(f"{reason}; leave out the {unused} line for a body on four legs")
    for attack in program.attacks:
        if not attack.blow:
            raise ValueError(f"the keys of {attack.id} place hands; describe an attack of a body on four legs with from and to")
        if attack.id in SCORES or attack.id == "bite":
            raise ValueError(f"{attack.id} is built in; give the attack another name")
    named = {"bite", *(a.id for a in program.attacks)}
    for i, p in enumerate(program.phases):
        duration = p.seconds / p.rate
        if p.action not in ACTIONS:
            raise ValueError(f"a body on four legs can {', '.join(ACTIONS)}, not {p.action}")
        _, low, high = COMBAT.get(p.action, (None, 0.4, 12))
        if p.target != ACTIONS[p.action] or not low <= duration <= high:
            raise ValueError(f"{p.action} needs {ACTIONS[p.action]} and {low} to {high} s")
        if p.strike and p.strike not in named:
            raise ValueError(f"unknown strike {p.strike}; use {', '.join(sorted(named))}")
        if p.action == "fall" and i + 1 < len(program.phases):
            raise ValueError("fall must be the last phase")
    return parts


def preview(program: Program, art: Path):
    """Compile a program whose body stands on four legs and was sculpted into `art`. Returns GLB bytes and a report."""
    from ..settings import resolve_settings

    parts = checked(program)
    settings = resolve_settings()
    raw, faces, own = _made(art / "body" / "mesh.glb")
    vertices, body, turn = measure(raw, faces, parts["body"].sculpt.size, program.stands, parts["body"].landmarks, settings)
    # The drawings were made of the model as it stood, so the paint goes on before the body is turned to face the front.
    coat = _painted(art / "body", raw, faces, program.tone, own=own)
    joints = skeleton(body)
    scene = Scene(program, {})
    for name, (parent, at) in joints.items():
        scene.node(name, "head" if name == "head" else "body", parent, tuple(float(x) for x in (at - joints[parent][1] if parent else at)))
    order, weights, binding = bound(lambda points, triangles: _weights(points, triangles, body, joints), vertices, faces, own)
    vertices = _looking_ahead(vertices, order, weights, body, joints)
    skinned(scene, list(joints), {name: (at, np.eye(3)) for name, (_, at) in joints.items()}, vertices, coat, order, weights, program.glow)
    mover = Carried(body, joints, {name: Gait(**values) for name, values in settings.get("bodies.gait").items()}, program.attacks)

    def paced(p, start, duration):
        if p.action in mover.gaits:
            cycles = mover.cycles(p.action, p.seconds)
            return cycles, mover.covered(p.action, 1.0, cycles), {"cycles": cycles}
        if p.action == "swing":
            return 0, 0.0, {"contact_s": start + duration * mover.contact[p.strike or "bite"], "strike": p.strike or "bite"}
        return 0, 0.0, {}

    intervals = record(scene, program, mover.pose, paced)
    data = scene.pack()
    return data, {
        "revision": program.revision, "source_sha256": hashlib.sha256(data).hexdigest(), "status": "unreviewed preview",
        "kit": "embody-v1", "parts": dict(scene.bindings), "intervals": intervals, "clip": program.asset if intervals else None,
        "triangles": len(faces), "stands": program.stands, "turned": round(turn, 2), "looked_aside": [round(float(np.degrees(angle)), 1) for angle in _aside(body.made)],
        "joints": {"height": body.height, "chest": body.shoulder[1], "shoulder": list(body.shoulder), "hip": list(body.hip), "neck": [body.neck[1], body.neck[2]],
                   "head": [body.head[1], body.head[2]], "nose": [body.nose[1], body.nose[2]], "tail": [list(joint) for joint in body.tail], "wide": body.wide,
                   "limbs": {limb.name: {"root": list(limb.root), "knee": list(limb.knee), "ankle": list(limb.ankle)} for limb in body.limbs}},
        "paint": coat.report, "binding": binding, "equipment": [],
    }
