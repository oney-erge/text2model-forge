"""Hands with fingers for a generated body, closed around what they hold.

A generated body comes with fists that are one lump each. A weapon can only be set into such a lump, and nothing says which way
round it lies there. The line `hands with fingers` takes the lumps off at the wrist and puts hands in their place that are built
here: a palm, four fingers and a thumb, as wide as the drawn fist, with the paint that was drawn on it, and in plates where it was
drawn in steel. The fingers go around a shaft as thick as the one of this weapon. The weapon tells where its shaft is, how thick it is there and to which side it strikes, and lies in the
fist by these three. The arms are then solved again for the whole clip, so that a wrist bends as far as a wrist does. What an
attack asks for beyond that the weapon gives. It turns about its shaft while a blow is wound up, so that its edge lies in the plane
of the swing, and never while it swings. Lengths in metres, +Y up, +Z front.

A hand has axes of its own, for the right one: +Y along the shaft towards the thumb, +Z away from the wrist, +X out of the palm.
The left one is its mirror image. Its measure is a finger's breadth, `pitch`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from ..articulation.volume_weights import _sample_surface
from . import combat, drape
from .projected_paint import _sample, added, normals

SIDES = (("right", -1), ("left", 1))
LEAN = np.radians(15)  # a shaft lies across the palm with its upper end that far away from the wrist
WRIST = np.array([0.0, -0.9, 0.0])  # below the middle of the shaft, so the forearm points at it
PALM = 0.52  # half as thick as a palm
BREADTH = 4.7  # of a fist, across its fingers and the thumb beside them
MAX_GRIP_RADIUS = 1.7  # in finger breadths
CELL = 0.13  # of the grid a hand is built on
# Knuckles, the lengths of the three bones of a finger and its half thickness, from the index finger to the little one.
KNUCKLE = np.array([(0.02, 1.48, 3.85), (-0.12, 0.5, 4.08), (-0.08, -0.5, 3.9), (0.08, -1.43, 3.5)])
BONES = np.array([(2.05, 1.3, 1.05), (2.25, 1.45, 1.1), (2.1, 1.35, 1.1), (1.7, 1.05, 0.98)])
THICK = np.array([0.52, 0.535, 0.52, 0.47])
TAPER = np.array([1.0, 0.97, 0.9, 0.8])  # at the knuckle, the two joints and the tip
FLEX = np.radians([95, 112, 80])  # how far each joint bends
THUMB = np.array([0.7, 0.63, 0.58, 0.5])
SPOT, AROUND = 0.1, 140  # the paint of a hand laid flat: a finger's breadth has ten rows, and once around the arm are so many columns
TINT, SHINE = 0.03, 3.2  # steel shines white and far brighter than its middle tone, see `_steel`
DIM = 0.55  # of the light on a fist: what is darker was drawn in the shade and says nothing about its colour
ABOVE, BELOW = 1.0, 9.0  # finger's breadths of it above the wrist and beyond
# Joint turns of the fingers in hands that are not closed around a shaft, from the index finger to the little one.
BENT = {
    "hook": np.radians([(12, 92, 48), (12, 92, 48), (14, 92, 48), (60, 95, 50)]),
    "rest": np.radians([(26, 34, 20), (32, 40, 22), (38, 46, 24), (44, 50, 26)]),
    "open": np.radians([(2, 10, 6), (5, 12, 8), (9, 14, 9), (14, 18, 10)]),
}
EMPTY = ("rest", "open")


def _bent(start, lengths, turns):
    """The joints of a finger that bends from pointing away from the wrist into the palm."""
    angle = np.cumsum(turns)
    steps = lengths[:, None] * np.column_stack([np.sin(angle), np.zeros(3), np.cos(angle)])
    return np.vstack([start, start + np.cumsum(steps, axis=0)])


def _off(point, a, b):
    """Distance of a point from the segment between a and b."""
    d = b - a
    return float(np.linalg.norm(point - a - np.clip((point - a) @ d / max(d @ d, 1e-12), 0, 1) * d))


def _around(start, lengths, thick, centre, radius):
    """The turns of a finger that lies on a shaft with every one of its bones."""
    turns, angle, at = [], 0.0, start[[0, 2]]
    for bone, (length, most) in enumerate(zip(lengths, FLEX)):
        room = radius + 0.94 * thick * TAPER[bone]
        best = 0.0
        for turn in np.arange(0, most, np.radians(1.5)):
            end = at + length * np.array([np.sin(angle + turn), np.cos(angle + turn)])
            # A finger that has gone all the way round a thin shaft ends at the palm.
            if _off(centre, at, end) < room or (end[1] < start[2] and end[0] < PALM + 0.9 * thick * TAPER[bone + 1]):
                if turn > 0:
                    break
                continue
            best = turn
        turns.append(best)
        angle += best
        at = at + length * np.array([np.sin(angle), np.cos(angle)])
    return np.array(turns)


@dataclass(frozen=True)
class Shape:
    """One posture of a right hand, in finger's breadths: its bones as capsules, and the middle of what it holds."""

    fingers: list  # five chains of joints; the last one is the thumb
    middle: np.ndarray
    radius: float
    plated: bool = False  # a gauntlet: plates over its back, its fingers and its wrist


def shape(kind: str, radius: float = 0.0, plated: bool = False) -> Shape:
    """A hand closed around a shaft (`grip`), with a bowstring in its bent fingers (`hook`), hanging empty (`rest`), or
    stretched out behind what it has just let go (`open`)."""
    knuckles = KNUCKLE.copy()
    middle = np.array([PALM + radius, 0.0, 3.0 + 0.12 * min(radius, 1.5)])
    if kind == "grip":
        chains = [_bent(at, length, _around(at, length, thick, middle[[0, 2]], radius)) for at, length, thick in zip(knuckles, BONES, THICK)]
    else:
        chains = [_bent(at, length, turns) for at, length, turns in zip(knuckles, BONES, BENT[kind])]
    if kind == "hook":
        # The string lies in the bend of the middle finger.
        middle = np.array([chains[1][1][0] + 0.75, 0.0, chains[1][1][2] - THICK[1] - 0.1])
    return Shape([*chains, _thumb(kind, chains, middle, radius)], middle, radius, plated)


def _thumb(kind, chains, middle, radius):
    base = np.array([0.42, 0.55, 1.05])
    if kind == "open":
        return np.array([base, (0.95, 2.05, 2.3), (1.2, 2.95, 3.4), (1.25, 3.45, 4.35)])
    if kind == "rest":
        return np.array([base, (0.95, 1.75, 2.55), (1.25, 2.0, 3.95), (1.3, 1.85, 5.0)])
    if kind == "hook":
        return np.array([base, (1.0, 1.55, 2.35), (1.35, 0.95, 3.35), (1.3, 0.35, 4.05)])
    # It goes round the other way and lies on the fingers, or on the shaft where they do not reach.
    ends = [(a, b, r) for chain, thick in zip(chains[:3], THICK) for a, b, r in zip(chain, chain[1:], thick * TAPER)]

    def place(turn, up, thick):
        way = np.array([np.sin(turn), 0.0, -np.cos(turn)])
        for out in np.arange(radius + 0.92 * thick, radius + 4, 0.04):
            point = middle + out * way + (0, up, 0)
            if min(_off(point, a, b) - r for a, b, r in ends) > 0.8 * thick:
                break
        return point

    first = place(np.radians(12), 1.72, THUMB[1])
    chain = [base, first]
    turn = np.radians(12)
    for length, up, thick in ((1.65, 1.2, THUMB[2]), (1.3, 0.62, THUMB[3])):
        while turn < np.radians(230):
            turn += np.radians(3)
            point = place(turn, up, thick)
            if np.linalg.norm(point - chain[-1]) >= length:
                break
        chain.append(point)
    return np.array(chain)


def _cone(points, a, b, r, e):
    """Distance from a bone that is `r` thick at `a` and `e` at `b`."""
    d = b - a
    t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(points - a - t[:, None] * d, axis=1) - (r + t * (e - r))


def _joined(a, b, soft):
    """Two bodies that run into each other. The larger `soft`, the wider the fillet between them."""
    h = np.clip(0.5 + 0.5 * (b - a) / soft, 0, 1)
    return b + h * (a - b) - soft * h * (1 - h)


def _within(*bodies):
    """What lies in all of these bodies, with an edge as round as the grid can hold."""
    out = bodies[0]
    for body in bodies[1:]:
        out = -_joined(-out, -body, 0.16)
    return out


def _distance(points, hand: Shape, sleeve):
    """How far points are from the surface of a hand, and which finger is nearest (-1 for the palm)."""
    # The bones of the palm run from the wrist to the knuckles, thicker at the ball of the little finger.
    palm = None
    for k, (x, y, z) in enumerate(KNUCKLE):
        heel = WRIST + (0.0, 0.62 * (1.5 - k) / 1.5, 0.75)
        bone = _cone(points, heel, np.array([x, y, z - 0.1]), 0.62, 0.56)
        palm = bone if palm is None else _joined(palm, bone, 0.55)
    palm = _joined(palm, _cone(points, WRIST + (0.28, -0.35, 0.9), np.array([0.3, -1.35, 2.5]), 0.6, 0.5), 0.5)
    # The skin between the thumb and the index finger.
    thumb = hand.fingers[4]
    palm = _joined(palm, _cone(points, 0.45 * thumb[0] + 0.55 * thumb[1], KNUCKLE[0] - (0.0, 0.1, 0.9), 0.5, 0.42), 0.5)
    # The wrist fills the end of the sleeve or runs on into a bare arm.
    a, b = sleeve
    along = points - WRIST
    lean = np.array([0.0, np.sin(LEAN), np.cos(LEAN)])
    t = along @ lean
    flat = along - t[:, None] * lean
    fade = np.clip((t + 0.2) / 2.0, 0, 1)
    # Inside the sleeve it is a little thinner, so that it does not come through.
    wide = np.column_stack([a + fade * (min(a, 0.62) - a), b + fade * (min(b, 1.05) - b)]) * (1 - 0.3 * np.clip(-t, 0, 0.9))[:, None]
    across = np.column_stack([flat[:, 0], flat @ np.array([0.0, np.cos(LEAN), -np.sin(LEAN)])])
    ring = np.maximum(np.linalg.norm(across / wide, axis=1), 1e-6)
    stub = np.maximum(np.linalg.norm(across, axis=1) * (1 - 1 / ring), np.abs(t - 0.35) - 1.25)
    palm = _joined(palm, stub, 0.7)
    if hand.plated:
        # Three plates over the back, each under the one before it, and a cuff that stands out over the wrist.
        bare, cut = palm, points[:, 2] + 0.1 * points[:, 1] ** 2
        for start, stop, out in ((2.45, 3.75, 0.13), (1.4, 2.65, 0.24), (0.3, 1.6, 0.35)):
            palm = np.minimum(palm, _within(bare - out, start - cut, cut - stop, points[:, 0] + 0.05))
        flare = np.array([0.62, 1.05]) + 0.4 + 0.3 * np.clip(0.75 - t, 0, 2)[:, None]
        ring = np.maximum(np.linalg.norm(across / flare, axis=1), 1e-6)
        palm = np.minimum(palm, _within(np.linalg.norm(across, axis=1) * (1 - 1 / ring), np.abs(t - 0.02) - 0.73))
    near, part = palm.copy(), np.full(len(points), -1)
    for k, chain in enumerate(hand.fingers):
        thick = THUMB if k == 4 else THICK[k] * TAPER
        finger = None
        for i in range(3):
            bone = _cone(points, chain[i], chain[i + 1], thick[i], thick[i + 1])
            finger = bone if finger is None else _joined(finger, bone, 0.12)
        for i in (1, 2):
            # The joints stand out a little.
            finger = _joined(finger, np.linalg.norm(points - chain[i], axis=1) - 1.03 * thick[i], 0.1)
        if hand.plated:
            finger = np.minimum(finger, _scales(points, chain, thick, hand.middle))
        # Each finger grows out of the palm and lies beside the next one with a crease between them.
        root = _joined(palm, finger, 0.75 if k == 4 else 0.4)
        blend = np.clip(1 - np.linalg.norm(points - chain[0], axis=1) / (3.2 if k == 4 else 1.35), 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        own = np.minimum(palm, finger) * (1 - blend) + root * blend
        part = np.where((own < near - 1e-9) & (finger < palm), k, part)
        near = _joined(near, own, 0.07)
    return near, part


def _scales(points, chain, thick, middle):
    """The plates of one finger: one on the outside of every bone, and a cap on every joint between them."""
    near = np.full(len(points), np.inf)
    for i in range(3):
        a, b = chain[i], chain[i + 1]
        way = (b - a) / np.linalg.norm(b - a)
        out = 0.5 * (a + b) - middle * (1, 0, 1) - (0, 0.5 * (a + b)[1], 0)
        out = _unit(out - (out @ way) * way)
        along, up = (points - a) @ way, (points - a) @ out
        plate = _within(_cone(points, a, b, thick[i] + 0.13, thick[i + 1] + 0.13), 0.12 * thick[i] - up, 0.24 - along, along - np.linalg.norm(b - a) + 0.12)
        cap = _within(np.linalg.norm(points - a, axis=1) - thick[i] - 0.2, 0.25 * thick[i] - up, np.abs(along) - 0.42)
        near = np.minimum(near, np.minimum(plate, cap))
    return near


def _field(low, count, hand, sleeve, step=4):
    """Distances on a grid. Far from the surface only every fourth place is worked out, for all of those around it."""
    points = lambda n: np.stack(np.meshgrid(*n, indexing="ij"), axis=-1)  # noqa: E731
    rough = points([np.arange((n - 1) // step + 2) * step for n in count])
    far = _distance(low + CELL * rough.reshape(-1, 3), hand, sleeve)[0].reshape(rough.shape[:3])
    index = points([np.arange(n) for n in count])
    value = far[tuple(np.moveaxis((index + step // 2) // step, -1, 0))]
    near = np.abs(value) < 1.7 * CELL * step
    value[near] = _distance(low + CELL * index[near], hand, sleeve)[0]
    return value


def _mesh(hand: Shape, sleeve):
    """The surface of a hand: one point for every cell it runs through, drawn onto it."""
    joints, (a, b) = np.concatenate(hand.fingers), np.array(sleeve) + (0.6 if hand.plated else 0)
    low = np.minimum(joints.min(axis=0) - 1, (-a - 0.3, WRIST[1] - b - 0.6, -1.6))
    high = np.maximum(joints.max(axis=0) + 1, (a + 0.3, WRIST[1] + b + 0.6, 2.0))
    count = np.ceil((high - low) / CELL).astype(int) + 1
    value = _field(low, count, hand, sleeve)
    inside = value < 0
    corner = np.stack(np.meshgrid((0, 1), (0, 1), (0, 1), indexing="ij"), axis=-1).reshape(-1, 3)
    cells = tuple(count - 1)
    filled = sum(inside[c[0]:c[0] + cells[0], c[1]:c[1] + cells[1], c[2]:c[2] + cells[2]].astype(int) for c in corner)
    index = np.full(cells, -1)
    mixed = (filled > 0) & (filled < 8)
    index[mixed] = np.arange(mixed.sum())
    points = low + CELL * (np.argwhere(mixed) + 0.5)
    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        ahead = np.take(inside, np.arange(1, count[axis]), axis) != np.take(inside, np.arange(count[axis] - 1), axis)
        edge = np.argwhere(ahead)
        edge = edge[(edge[:, u] > 0) & (edge[:, v] > 0) & (edge[:, u] < cells[u]) & (edge[:, v] < cells[v])]
        out = inside[tuple(edge.T)]
        quad = np.repeat(edge[:, None], 4, axis=1)
        quad[:, [1, 2], u] -= 1
        quad[:, [2, 3], v] -= 1
        ids = index[tuple(np.moveaxis(quad, -1, 0))]
        ids = np.where(out[:, None], ids, ids[:, ::-1])
        faces += [ids[:, [0, 2, 1]], ids[:, [0, 3, 2]]]
    faces = np.concatenate(faces)[:, ::-1]
    for _ in range(4):
        slope = _slope(points, hand, sleeve)
        points = points - np.clip(_distance(points, hand, sleeve)[0], -CELL, CELL)[:, None] * slope
    return points, faces


def _slope(points, hand, sleeve, step=0.02):
    out = np.column_stack([
        _distance(points + step * axis, hand, sleeve)[0] - _distance(points - step * axis, hand, sleeve)[0] for axis in np.eye(3)])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


# What is held


@dataclass(frozen=True)
class Grip:
    """Where a hand closes on a thing, in the thing's own axes."""

    at: np.ndarray  # the middle of the shaft inside the fist
    along: np.ndarray  # the shaft, towards the end that strikes
    ahead: np.ndarray  # the side that strikes: the edge of an axe, or of a blade that is alike on both sides one of them
    single: bool  # it strikes to that side only
    radius: float
    ends: tuple[float, float]  # how far the shaft goes on from there, down and up, before it ends or gets too thick for a hand


def sections(vertices, faces, cell):
    """The thing cut into level slices, filled: which cells are inside, by height, x and z, and the lowest cell of each."""
    from scipy.ndimage import binary_fill_holes

    at = np.floor(_sample_surface(vertices, faces, cell / 2) / cell).astype(int)
    low = at.min(axis=0) - 1
    slices = np.zeros((at.max(axis=0) - low + 2)[[1, 0, 2]], bool)
    slices[tuple((at - low)[:, [1, 0, 2]].T)] = True
    return np.stack([binary_fill_holes(one) for one in slices]), low


def _shaft(vertices, faces, cell, start):
    """What runs through the hand, slice by slice: its height, its middle in x and z and how thick it is."""
    from scipy.ndimage import label

    slices, low = sections(vertices, faces, cell)
    first = int(np.clip(round(start / cell) - low[1], 0, len(slices) - 1))
    if not slices[first].any():
        first = int(min(np.flatnonzero(slices.any(axis=(1, 2))), key=lambda j: abs(j - first)))
    rows, seed = {}, np.zeros(2)
    for way in (1, -1):
        near = seed if way == 1 else rows[first][:2]
        for j in range(first, len(slices) if way == 1 else -1, way):
            marks, count = label(slices[j], np.ones((3, 3)))
            best = None
            for k in range(1, count + 1):
                spots = (np.argwhere(marks == k) + (low[0], low[2]) + 0.5) * cell
                off = np.linalg.norm(spots - near, axis=1).min()
                if best is None or off < best[0]:
                    best = off, spots
            if best is None or (j != first and best[0] > 4 * cell):
                break
            spots = best[1]
            middle = spots.mean(axis=0)
            # A flat thing is as thick for a hand as a round one with the same section.
            rows[j] = np.array([*middle, np.sqrt(len(spots) / np.pi) * cell])
            near = middle
    heights = np.array(sorted(rows))
    found = np.array([rows[j] for j in heights])
    return (heights + low[1] + 0.5) * cell, found[:, :2], found[:, 2]


def _ahead(vertices, faces, at, along, pitch):
    """The side of a thing that strikes. What sticks out to one side of the shaft leads: the head of an axe, a hook, a lamp.
    Without such a thing it is the way in which the thing is widest, and a blade is widest from edge to edge."""
    corner = vertices[faces]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
    middle = corner.mean(axis=1) - at
    height = middle @ along
    middle = middle - height[:, None] * along
    far = np.abs(height) > 2.5 * pitch
    if area[far].sum() < 1e-9:
        return np.array([1.0, 0.0, 0.0]), False
    flat, area = middle[far][:, [0, 2]], area[far]
    mean = (flat * area[:, None]).sum(axis=0) / area.sum()
    spread = np.einsum("ni,nj,n->ij", flat, flat, area) / area.sum()
    size, axes = np.linalg.eigh(spread)
    way = axes[:, 1] if size[1] > 1.2 * size[0] else np.array([1.0, 0.0])
    side = way @ mean
    single = abs(side) > 0.12 * np.sqrt(size[1])
    if not single:
        side = way[0] if abs(way[0]) > 0.3 else way[1]
    way = way * (1 if side >= 0 else -1)
    return np.array([way[0], 0.0, way[1]]), bool(single)


def grasp(vertices, faces, pitch: float, at: float = 0.0, slide: float = 1.6) -> Grip:
    """Find the place for a fist near the height `at`: where the shaft is even over the breadth of a hand, between the pommel and
    the guard of a sword."""
    heights, middle, radius = _shaft(vertices, faces, pitch / 6, at)
    here = np.abs(heights - at) < 3 * pitch
    usual = float(np.quantile(radius[here], 0.35)) if here.any() else float(np.median(radius))

    def fits(place):
        spots = place + pitch * np.linspace(-2.0, 2.0, 25)
        thick = np.interp(spots, heights, radius)
        gone = (spots < heights[0]) | (spots > heights[-1])
        return float(np.mean(np.where(gone, 1.0, np.clip(thick / usual - 1.2, 0, 2)))) + 0.05 * abs(place - at) / pitch

    place = min(at + pitch * np.linspace(-slide, slide, 33), key=fits)
    place = float(np.clip(place, heights[0], heights[-1]))
    within = (np.abs(heights - place) < 2 * pitch) & (radius < 1.35 * usual)
    if within.sum() < 4:
        within = np.abs(heights - place) < 2 * pitch
    (ax, bx), (az, bz) = (np.polyfit(heights[within], middle[within, k], 1) if within.sum() > 3 else (0.0, middle[within, k].mean()) for k in (0, 1))
    along = np.array([ax, 1.0, az])
    if np.hypot(ax, az) > np.tan(np.radians(12)):
        # What bends that much inside a fist has no direction there.
        along, bx, bz = np.array([0.0, 1.0, 0.0]), middle[within, 0].mean(), middle[within, 1].mean()
        ax = az = 0.0
    point = np.array([bx + ax * place, place, bz + az * place])
    along = along / np.linalg.norm(along)
    ahead, single = _ahead(vertices, faces, point, along, pitch)
    ahead = ahead - (ahead @ along) * along
    held = radius < max(1.7 * usual, 1.2 * pitch)
    up, down = heights[(heights > place) & ~held], heights[(heights < place) & ~held]
    ends = (float(place - (down.max() if len(down) else heights[0])), float((up.min() if len(up) else heights[-1]) - place))
    return Grip(point, along, ahead / np.linalg.norm(ahead), single, float(np.clip(np.median(radius[within]), 0.28 * pitch, MAX_GRIP_RADIUS * pitch)), ends)


# The hands on the body


GRIP = np.array([[1, 0, 0], [0, np.cos(np.pi / 2 + LEAN), -np.sin(np.pi / 2 + LEAN)], [0, np.sin(np.pi / 2 + LEAN), np.cos(np.pi / 2 + LEAN)]])


@dataclass(frozen=True)
class Wrists:
    """What was measured where the drawn fists begin."""

    pitch: float
    sleeve: tuple[float, float]  # half as wide and half as deep as the end of a forearm, in finger's breadths
    narrow: float  # how much narrower than drawn the forearm gets towards that end


def wrists(vertices, joints, wide=None):
    """Where the forearms are thinnest, above the drawn fists: the joints with the wrists moved there, and the size of the hands. `wide` is
    the width of a fist as a fraction of the height, in place of the measured one."""
    height, moved, breadth, ends = joints.height, [], [], []
    for _, s in SIDES:
        top, end = (np.array(p) * (s, 1, 1) for p in (joints.shoulder, joints.wrist))
        down = (end - top) / np.linalg.norm(end - top)
        front = np.array([0, 0, 1.0]) - down * down[2]
        front /= np.linalg.norm(front)
        out = np.cross(down, front) * s * np.sign(np.cross(down, front)[0])
        off = vertices - end
        along, x, z = off @ down, off @ out, off @ front
        # The side away from the body, where no skirt comes near.
        mine = (np.hypot(x, z) < 0.075 * height) & (x > -0.01 * height)

        def across(t):
            here = mine & (np.abs(along - t * height) < 0.005 * height)
            return np.quantile(z[here], [0.02, 0.98]) if here.sum() > 8 else np.array([np.nan, np.nan])

        steps = np.arange(-0.025, 0.0151, 0.0025)
        girth = np.array([np.ptp(across(t)) for t in steps])
        usable = np.isfinite(girth)
        thin = float(steps[usable][np.argmin(girth[usable])]) if usable.any() else 0.0
        moved.append(thin)
        fist = [np.ptp(across(thin + t)) for t in np.arange(0.02, 0.0651, 0.005)]
        breadth.append(np.nanquantile(fist, 0.75) if np.isfinite(fist).any() else 0.07 * height)
        here = mine & (np.abs(along - thin * height) < 0.006 * height)
        ends.append((np.quantile(x[here], 0.97), np.ptp(np.quantile(z[here], [0.02, 0.98])) / 2) if here.sum() > 8 else (0.025 * height, 0.03 * height))
    pitch = wide * height / BREADTH if wide else float(np.clip(np.mean(breadth) / BREADTH, 0.0125 * height, 0.027 * height))
    top, end = np.array(joints.shoulder), np.array(joints.wrist)
    end = end + np.mean(moved) * height * (end - top) / np.linalg.norm(end - top)
    # A wrist is much narrower than a fist. Drawn ones often are not, and the arm would end in a funnel around the hand.
    ends = np.mean(ends, axis=0) / pitch
    narrow = float(np.clip(1.4 / ends.mean(), 0.7, 1))
    sleeve = np.clip(0.98 * narrow * ends, (0.6, 0.8), (1.7, 1.9))
    return replace(joints, wrist=tuple(float(v) for v in end)), Wrists(pitch, tuple(float(v) for v in sleeve), narrow)


def _mirror(points, side):
    return points * ((1, 1, 1) if side == "right" else (-1, 1, 1))


def _straight(points, hand, part):
    """Where the points of a closed hand lie when it is open, so that paint runs from its back along the fingers."""
    flat = points.copy()
    for k, chain in enumerate(hand.fingers):
        mine = np.flatnonzero(part == k)
        bones = np.diff(chain, axis=0)
        lengths = np.linalg.norm(bones, axis=1)
        ways = bones / lengths[:, None]
        offs, shares = [], []
        for a, d, length in zip(chain, ways, lengths):
            shares.append(np.clip((points[mine] - a) @ d, 0, length))
            offs.append(points[mine] - a - shares[-1][:, None] * d)
        best = np.argmin([np.linalg.norm(off, axis=1) for off in offs], axis=0)
        # A finger points away from the wrist when it is open, and a thumb where its first bone does.
        first = ways[0] if k == 4 else np.array([0.0, 0.0, 1.0])
        back, start, last = np.eye(3), chain[0], first
        for i, way in enumerate(ways):
            # Undo the bend of this joint.
            axis = np.cross(way, last)
            size = np.linalg.norm(axis)
            if size > 1e-6:
                back = back @ _about(axis / size, np.arctan2(size, way @ last), np.eye(3)).T
            here, last = best == i, way
            flat[mine[here]] = start + shares[i][here, None] * first + offs[i][here] @ back.T
            start = start + lengths[i] * first
    return flat


def _unrolled(points, wrist, down, turn, pitch):
    """Rows along an arm and columns around it, for paint as if the skin were cut open and laid flat."""
    off = points - wrist
    side = _unit(turn[:, 0] - (turn[:, 0] @ down) * down)
    around = np.arctan2(off @ np.cross(down, side), off @ side) / (2 * np.pi) + 0.5
    return np.column_stack([(off @ down / pitch + ABOVE) / SPOT, around * AROUND])


def _surface(corners, faces, spacing):
    """Rows of values spread over triangles, whose first three are a place in space."""
    a, b, c = (corners[faces[:, i]] for i in range(3))
    steps = np.clip(np.ceil(np.max([np.linalg.norm((p - q)[:, :3], axis=1) for p, q in ((a, b), (b, c), (c, a))], axis=0) / spacing).astype(int), 1, 64)
    rows = []
    for n in np.unique(steps):
        mine = steps == n
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        i, j = i[i + j < n], j[i + j < n]
        u, v = ((i + 1 / 3) / n)[None, :, None], ((j + 1 / 3) / n)[None, :, None]
        rows.append((a[mine][:, None] * (1 - u - v) + b[mine][:, None] * u + c[mine][:, None] * v).reshape(-1, corners.shape[1]))
    return np.concatenate(rows)


def _skin(points, colour, drawn, place):
    """The paint of a drawn fist laid flat, from the wrist on. Only what a drawing shows in the light counts, and only what has the colour
    that most of the fist has, so that neither a sleeve over the wrist nor clothes beside it get onto the hand. The rest is filled with
    the paint beside it, as in a mirror. Nothing is averaged: the hand keeps the spots, the contrast and the shine it was drawn with.

    Also returns every colour that was drawn on the fist, without what a sleeve or a bracer leaves of its rim there."""
    from scipy.ndimage import distance_transform_edt, label, uniform_filter

    rows = int(round((ABOVE + BELOW) / SPOT))
    at = _unrolled(points, *place)
    end = np.quantile(at[:, 0], 0.98)
    at = np.floor(at).astype(int)
    there = (at[:, 0] >= 0) & (at[:, 0] < rows)
    there &= drawn if (there & drawn).any() else True
    fist = colour[there & (at[:, 0] > ABOVE / SPOT + 0.2 * (end - ABOVE / SPOT))]
    total, count = np.zeros((rows, AROUND, 3)), np.zeros((rows, AROUND))
    spot = at[there, 0], at[there, 1] % AROUND
    np.add.at(total, spot, colour[there])
    np.add.at(count, spot, 1)
    known = count > 0
    picture = total / np.maximum(count, 1)[..., None]
    light = picture.mean(axis=2)
    hue = picture / np.maximum(picture.sum(axis=2, keepdims=True), 1)
    row = np.arange(rows)[:, None]
    # Half way to the knuckles it is a hand for certain. Its very end is seen by no drawing but edge-on.
    known &= row < end - 0.3 / SPOT
    sure = known & (row > 0.5 * (end + ABOVE / SPOT))
    if sure.any():
        lit = np.quantile(light[sure], 0.8)
        sure &= light > DIM * lit
        most = np.median(hue[sure], axis=0)
        # Steel over a green hand is grey, and grey is nearer to a dull colour than to a strong one.
        strong = np.linalg.norm(most - 1 / 3)
        fits = known & (light > DIM * lit) & (np.linalg.norm(hue - most, axis=2) < (min(0.13, 0.65 * strong) if strong > 0.06 else 0.13))
        near = distance_transform_edt(~np.tile(fits, 3), return_distances=False, return_indices=True)[:, :, AROUND:2 * AROUND]
        whole = uniform_filter(fits.astype(float), 7, mode=("nearest", "wrap")) > 0.5
        # A few odd spots in the middle of it take the colour next to them.
        picture = np.where((whole & ~fits)[..., None], picture[near[0], near[1] % AROUND], picture)
        # A small island would be mirrored over everything around it.
        piece, _ = label(whole)
        size = np.bincount(piece.ravel())
        size[0] = 0
        whole &= size[piece] > 0.12 * size.sum()
        known = whole if whole.any() else fits if fits.any() else known
    wide = np.tile(known, 3)
    near = distance_transform_edt(~wide, return_distances=False, return_indices=True)
    here = np.stack(np.meshgrid(np.arange(rows), np.arange(AROUND) + AROUND, indexing="ij"))
    for _ in range(5):
        over = 2 * near[:, here[0], here[1]] - here
        over = np.stack([np.clip(over[0], 0, rows - 1), over[1] % AROUND + AROUND])
        here = np.where(wide[here[0], here[1]], here, over)
    here = near[:, here[0], here[1]]
    return picture[here[0], here[1] % AROUND], fist


def _steel(fist):
    """The two marks of steel in the colours of a drawn fist: how much colour its highlights have, and how much brighter they are than its
    middle tone. Skin and leather shine in a colour of their own, steel in that of the light, and hard."""
    if not len(fist):
        return 1.0, 1.0
    light = fist.mean(axis=1)
    high = fist[light >= np.quantile(light, 0.95)]
    tint = np.linalg.norm(high / np.maximum(high.sum(axis=1, keepdims=True), 1) - 1 / 3, axis=1)
    return float(np.median(tint)), float(np.quantile(light, 0.97) / max(np.median(light), 1.0))


def _painted(points, skin, place):
    """The colours that points have on skin laid flat."""
    at = _unrolled(points, *place)
    ring = np.concatenate([skin[:, -1:], skin, skin[:, :1]], axis=1)
    return _sample(ring, at[:, 1] + 0.5, at[:, 0] - 0.5)


def _polished(colour, facing, drawn):
    """Steel in the colours of a drawn fist. What is polished mirrors by the way it faces: the drawing's tones, from its darkest to its
    highlights, are laid over the plates in that order, and `colour`, the paint of the place, breaks them up as dirt and scratches do."""
    drawn = drawn[np.argsort(drawn.mean(axis=1))]
    tones = np.stack([part.mean(axis=0) for part in np.array_split(drawn, 48)])
    rank = lambda v: np.argsort(np.argsort(v)) / max(len(v) - 1, 1)  # noqa: E731
    # A fist that holds something is raised: light falls on the side of the thumb, the knuckles and the back of it.
    lit = _unit(facing) @ (-0.35, 0.55, 0.5)
    at = rank(0.8 * rank(lit) + 0.2 * rank(colour.mean(axis=1))) * (len(tones) - 1)
    return np.stack([np.interp(at, np.arange(len(tones)), tones[:, k]) for k in range(3)], axis=1)


def _shade(points, facing, hand, sleeve):
    """Light and shade as a painter puts them on a hand: dark between the fingers, light on the knuckles."""
    open_ = np.clip(_distance(points + 0.42 * facing, hand, sleeve)[0] / 0.42, 0, 1)
    wide = np.clip(_distance(points + 1.1 * facing, hand, sleeve)[0] / 1.1, 0, 1)
    thin = 1 - np.clip(-_distance(points - 0.35 * facing, hand, sleeve)[0] / 0.35, 0, 1)
    return (0.2 + 0.55 * open_ ** 1.5 + 0.35 * wide) * (1 + 0.45 * thin)


def _limb(vertices, faces, near, along, off, turn):
    """Which points of the surface `near` a wrist belong to the arm and its fist, and not to a wide sleeve that hangs around them.

    A cut through the wrist shows the arm as the ring that goes all the way round, and a sleeve as an arc further out. Further down the
    two may have grown together, so a point belongs to the one of them that it is nearer to along the surface."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    def edges(triangles, value):
        ends = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        _, first = np.unique(ends.min(axis=1) * len(near) + ends.max(axis=1), return_index=True)
        size = np.linalg.norm(value[ends[first, 0]] - value[ends[first, 1]], axis=1) + 1e-9
        return coo_matrix((size, ends[first].T), shape=(len(near), len(near))).tocsr()

    def round_(ring):
        angle = np.sort(turn[ring])
        return 2 * np.pi - np.diff(np.append(angle, angle[0] + 2 * np.pi)).max()

    mine = faces[near[faces].all(axis=1)]
    cut = mine[(along[mine] <= 0).any(axis=1) & (along[mine] > 0).any(axis=1)]
    spots = np.unique(cut)
    ring = connected_components(edges(cut, vertices), directed=False)[1][spots]
    rings = [r for r in (spots[ring == k] for k in np.unique(ring)) if len(r) > 12]
    if len(rings) < 2:
        return near
    first = max(rings, key=round_)
    sleeves = [r for r in rings if np.quantile(off[r], 0.3) > 1.5 * np.median(off[first])]
    if not sleeves:
        return near
    paths = edges(mine, vertices)
    arm, rest = (dijkstra(paths, directed=False, indices=start, min_only=True) for start in (first, np.concatenate(sleeves)))
    return near & (arm <= rest)


def _adrift(faces, gone, beyond):
    """What has nothing left to hang on once `gone` is taken away: pieces that touched it and lie wholly `beyond` the wrists. The end of a
    long fist lies further down than a fist is looked for, and it stayed in the air under the new hand."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rest = faces[~gone]
    ends = np.concatenate([rest[:, :2], rest[:, 1:]])
    count, piece = connected_components(coo_matrix((np.ones(len(ends)), ends.T), shape=(len(beyond), len(beyond))), directed=False)
    adrift = np.zeros(count, bool)
    adrift[piece[faces[gone]]] = True
    adrift[piece[~beyond]] = False
    return ~gone & adrift[piece[faces[:, 0]]]


def fitted(scene, size: Wrists, bind, body, kinds):
    """Take the drawn fists off a bound body and put the hands of `kinds` there: {side: {shape: radius of what it holds}}.

    `body` holds bones, vertices, coat, order and weights. A hand that changes its shape during a clip has a joint for each one."""
    bones, vertices, coat, order, weights = body
    bones, pitch = list(bones), size.pitch
    vertices, weights, order = vertices.copy(), weights.astype(float).copy(), order.astype(np.int64)
    gone, beyond, fists = np.zeros(len(coat.faces), bool), np.zeros(len(vertices), bool), {}
    texture = np.asarray(coat.image.convert("RGB"), float)
    pixels = coat.uv * (texture.shape[1], texture.shape[0]) - 0.5
    seen, places, drawn, shines = _sample(texture, *pixels.T), {}, {}, {}
    of = coat.source[coat.faces]
    for side, _ in SIDES:
        wrist, turn = bind["hand_" + side]
        down = -bind["forearm_" + side][1][:, 1]
        along = (vertices - wrist) @ down
        beside = vertices - wrist - along[:, None] * down
        off = np.linalg.norm(beside, axis=1)
        limb = [bones.index(name + side) for name in ("forearm_", "hand_")]
        share = (weights * np.isin(order, limb)).sum(axis=1)
        arm = _limb(vertices, of, (along > -3 * pitch) & (along < 9 * pitch) & (off < 6 * pitch) & (share > 0.4), along, off,
                    np.arctan2(beside @ np.cross(down, turn[:, 0]), beside @ turn[:, 0]))
        fist = arm & (along > 0)
        beyond |= (share > 0.4) & (along > 0)
        mine = fist[of]
        gone |= mine.all(axis=1)
        near = (arm & (along > -ABOVE * pitch))[of].all(axis=1)
        shown = coat.faces[near]
        spots = _surface(np.concatenate([vertices[coat.source], pixels], axis=1), shown, 0.5 * SPOT * pitch)
        places[side] = wrist, down, turn, pitch
        fists[side], drawn[side] = _skin(spots[:, :3], _sample(texture, *spots[:, 3:].T), spots[:, 3] < (coat.drawn or np.inf) - 1, places[side])
        if coat.gloss:
            gloss = np.asarray(coat.gloss.convert("RGB").resize(coat.image.size), float)
            shines[side] = np.median(_sample(gloss, *spots[:, 3:].T), axis=0)
        # The forearm ends in a straight cut as wide as the arm is above it, and up to there nothing follows the hand.
        rim = np.zeros(len(vertices), bool)
        # Where the fist touched a sleeve or a skirt further down, the edge stays with the cloth.
        rim[of[mine.any(axis=1) & (along[of] <= 0).any(axis=1)]] = True
        rim &= fist
        above = np.flatnonzero(arm & (along <= 0) & (along > -1.5 * pitch))
        if len(above) > 8:
            alike = _unit(beside[rim]) @ _unit(beside[above]).T
            wide = np.median(off[above][np.argpartition(-alike, 8, axis=1)[:, :8]], axis=1)
            beside[rim] *= np.minimum(1, wide / np.maximum(off[rim], 1e-9))[:, None]
        vertices[rim] = wrist + beside[rim]
        end = rim | (arm & (along <= 0) & (along > -2.5 * pitch))
        slim = (1 - size.narrow) * _smooth(1 + np.minimum(along[end], 0) / (2.5 * pitch))
        # The ball of a drawn thumb may begin above the cut. It must not stand out over the hand that comes there.
        most = 0.95 * pitch * max(size.sleeve) + 1.2 * np.maximum(-along[end], 0)
        keep = np.minimum(1 - slim, most / np.maximum(np.linalg.norm(beside[end], axis=1), 1e-9))
        vertices[end] -= (1 - keep)[:, None] * beside[end]
        order[order == limb[1]] = limb[0]
    # A drawn gauntlet is grey and has the hard lights of a mirror. A surface that came with its gloss says itself what is metal.
    metal = np.concatenate(list(drawn.values()))
    tint, shine = _steel(metal)
    plated = bool(np.mean([gloss[2] for gloss in shines.values()]) > 127) if shines else bool(tint < TINT and shine > SHINE)
    # Cloth that touched the arm at the cut was pulled along with it. What became much longer by that is no cloth any more.
    longest = lambda points: np.linalg.norm(points[of] - points[of[:, [1, 2, 0]]], axis=2).max(axis=1)  # noqa: E731
    pulled = longest(vertices)
    gone |= (pulled > 1.2 * pitch) & (pulled > 2 * longest(body[1]))
    gone |= _adrift(of, gone, beyond)
    old, painted = len(vertices), len(coat.source)
    coat, vertices, source = drape.closed(coat, vertices, gone)
    # One looks into a sleeve there, so it is dark.
    lid = (coat.faces >= painted).any(axis=1)
    wide = np.linalg.norm(vertices[coat.source[coat.faces]] - vertices[coat.source[coat.faces[:, [2]]]], axis=2).max(axis=1) > 2.5 * pitch
    coat, lid = replace(coat, faces=coat.faces[~(lid & wide)]), lid[~(lid & wide)]
    rim, light = coat.source[coat.faces[lid]], np.zeros((len(vertices), 3))
    near = np.zeros(old, int)
    near[coat.source[:painted]] = np.arange(painted)
    light[:old] = 0.3 * seen[near]
    light[old:] = 0.1 * seen[near[source[old:]]]
    coat = added(replace(coat, faces=coat.faces[~lid]), 0, rim, light)
    # A joint may stand twice in a row now. The export wants every joint once.
    full = np.zeros((len(vertices), len(bones)))
    np.add.at(full, (np.arange(len(vertices))[:, None], order[source]), weights[source])
    for side, _ in SIDES:
        wrist, turn = bind["hand_" + side]
        for kind, radius in kinds[side].items():
            hand = shape(kind, radius / pitch, plated)
            points, faces = _mesh(hand, size.sleeve)
            facing = normals(points, faces)
            shade = _shade(points, facing, hand, size.sleeve)
            local = _mirror(pitch * (points - WRIST), side)
            if side == "left":
                faces = faces[:, ::-1]
            place = wrist + local @ turn.T
            open_ = _mirror(pitch * (_straight(points, hand, _distance(points, hand, size.sleeve)[1]) - WRIST), side)
            colour = _painted(wrist + open_ @ turn.T, fists[side], places[side])
            if plated:
                colour = _polished(colour, facing, metal)
            name = "hand_" + side
            if len(kinds[side]) > 1:
                name = f"{kind}_{side}"
                scene.node(name, "body", "hand_" + side)
                bones.append(name)
                bind[name] = bind["hand_" + side]
                full = np.pad(full, ((0, 0), (0, 1)))
            # The skin over the wrist goes along with both.
            t = np.clip((local @ GRIP.T @ (0, -1.0, 0) / pitch + 0.35) / 1.5, 0, 1)
            t = t * t * (3 - 2 * t)
            row = np.zeros((len(points), len(bones)))
            row[:, bones.index("forearm_" + side)] = 1 - t
            row[:, bones.index(name)] += t
            coat = added(coat, len(vertices), faces, np.clip(colour * shade[:, None], 0, 255), shines.get(side))
            vertices, full = np.concatenate([vertices, place]), np.concatenate([full, row])
    from ..articulation.motion import dense_to_sparse

    order, weights = dense_to_sparse(full, 4)
    report = {"finger_m": round(pitch, 4), "plated": plated, "tint_and_shine": [round(tint, 3), round(shine, 2)], "shapes": {side: {kind: round(radius, 4) for kind, radius in kinds[side].items()} for side in kinds}}
    return tuple(bones), vertices, coat, order.astype(np.uint16), weights, report


# The arms


@dataclass(frozen=True)
class Limits:
    """How far a wrist goes, in degrees: bent to the little finger, to the back of the hand, and turned about the forearm. During a
    clip each of them is a row with one value for every moment."""

    aside: tuple[float, float]
    bend: tuple[float, float]
    turn: float


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _about(axis, angle, v):
    """`v` turned about a unit axis."""
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return c * v + s * np.cross(axis, v) + (1 - c) * _dot(axis, v)[..., None] * axis


class _Arm:
    """One arm of the kit, from the shoulder to a wrist, in the frame of the chest."""

    def __init__(self, scene, side, s, offset):
        place = lambda name: np.array(scene.doc["nodes"][scene.ids[name]]["translation"], float)  # noqa: E731
        self.side, self.s, self.offset = side, s, np.asarray(offset, float)
        self.shoulder, self.upper, self.fore = place("arm_" + side), -place("forearm_" + side)[1], -place("hand_" + side)[1]
        self.palm = 1.0 if side == "right" else -1.0

    def bent(self, wrist, pole, swivel):
        """The elbow for a wrist, on the side of the shoulder's line on which `pole` lies, turned outwards by `swivel`."""
        way = wrist - self.shoulder
        far = np.linalg.norm(way, axis=-1)
        reach = np.clip(far, abs(self.upper - self.fore) + 0.02, 0.9985 * (self.upper + self.fore))
        way = _unit(way)
        x = (self.upper**2 - self.fore**2 + reach**2) / (2 * reach)
        across = pole - self.shoulder
        across = _unit(across - _dot(across, way)[..., None] * way)
        across = np.cos(swivel)[..., None] * across + self.s * np.sin(swivel)[..., None] * np.cross(way, across)
        elbow = self.shoulder + x[..., None] * way + np.sqrt(np.maximum(self.upper**2 - x**2, 0))[..., None] * across
        return elbow, self.shoulder + reach[..., None] * way, far - reach

    def angles(self, hand, elbow, wrist):
        """How the wrist is bent, in radians, and the frame of the forearm."""
        f, a = _unit(wrist - elbow), _unit(elbow - self.shoulder)
        hinge = _unit(np.cross(f, a))
        inside = lambda v: np.stack([_dot(v, hand[..., k]) for k in range(3)], axis=-1)  # noqa: E731
        way, bar = inside(f), inside(hinge)
        rest = np.array([0.0, np.sin(LEAN), np.cos(LEAN)])
        axis = np.cross(np.broadcast_to(rest, way.shape), way)
        size = np.linalg.norm(axis, axis=-1)
        swing = axis * (np.arctan2(size, way @ rest) / np.maximum(size, 1e-9))[..., None]
        aside, bend = -swing[..., 0], self.palm * _dot(swing, np.cross(rest, (1.0, 0, 0)))
        straight = _about(_unit(axis), np.arctan2(size, way @ rest), np.broadcast_to(np.array([1.0, 0, 0]), way.shape))
        turn = np.arctan2(_dot(np.cross(straight, bar), way), _dot(straight, bar))
        return aside, bend, turn, np.stack([hinge, -f, np.cross(hinge, -f)], axis=-1)

    def hand_for(self, frame, aside, bend, turn):
        """The hand on a forearm that has this frame, with its wrist bent like that."""
        rest = np.array([0.0, np.sin(LEAN), np.cos(LEAN)])
        swing = -aside[..., None] * np.array([1.0, 0, 0]) + self.palm * bend[..., None] * np.cross(rest, (1.0, 0, 0))
        size = np.linalg.norm(swing, axis=-1)
        axis = _unit(swing)
        way = _about(axis, size, np.broadcast_to(rest, swing.shape))
        bar = _about(way, turn, _about(axis, size, np.broadcast_to(np.array([1.0, 0, 0]), swing.shape)))
        inner = np.stack([bar, -way, np.cross(bar, -way)], axis=-1)
        return frame @ np.swapaxes(inner, -1, -2)


def _hands(along, ahead):
    """Axes of a hand on a shaft, from the shaft and the way its knuckles point."""
    return np.stack([np.cross(along, ahead), along, ahead], axis=-1)


def _carried(along):
    """For every moment a direction across the shaft that never turns about it from one moment to the next."""
    out = np.zeros_like(along)
    start = np.array([0, 0, 1.0]) if abs(along[0, 2]) < 0.9 else np.array([0, 1.0, 0])
    out[0] = _unit(start - (start @ along[0]) * along[0])
    for i in range(1, len(along)):
        a, b = along[i - 1], along[i]
        axis, c = np.cross(a, b), max(-0.9999, float(a @ b))
        turned = c * out[i - 1] + np.cross(axis, out[i - 1]) + axis * (axis @ out[i - 1]) / (1 + c)
        out[i] = _unit(turned - (turned @ b) * b)
    return out


def _path(cost, turns, swivels, pace):
    """The cheapest way through a table of moments x turns x swivels, in which neither jumps. The turns close into a ring."""
    apart = turns[:, None] - turns[None]
    apart = (apart + np.pi) % (2 * np.pi) - np.pi
    a, b = (apart / pace) ** 2, ((swivels[:, None] - swivels[None]) / pace) ** 2
    best, back = cost[0], []
    for row in cost[1:]:
        one = best[None] + a[:, :, None]
        i = one.argmin(axis=1)
        half = np.take_along_axis(one, i[:, None], axis=1)[:, 0]
        two = half[:, None] + b[None]
        j = two.argmin(axis=2)
        best = np.take_along_axis(two, j[:, :, None], axis=2)[:, :, 0] + row
        back.append((np.take_along_axis(i, j, axis=1), j))
    at = [np.unravel_index(best.argmin(), best.shape)]
    for i, j in reversed(back):
        at.append((i[at[-1]], j[at[-1]]))
    return np.array(at[::-1])


def _even(values, sigma=1.6):
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(values, sigma, axis=0, mode="nearest") if len(values) > 3 else values


def _early(values):
    """A distance to keep, over a clip. It is there before it is needed and does not jump."""
    from scipy.ndimage import maximum_filter1d

    return _even(maximum_filter1d(values, 9), 3.0)[:, None]


def _beyond(x, low, high):
    return np.maximum(x - high, 0) + np.maximum(low - x, 0)


def _strain(aside, bend, limits):
    """How much a wrist is bent, where 1 is as far as it goes. It cannot be bent all the way to one side and all the way back at once."""
    (a0, a1), (b0, b1) = limits
    return np.hypot(aside / np.maximum(np.where(aside > 0, a1, -a0), 1e-6), bend / np.maximum(np.where(bend > 0, b1, -b0), 1e-6))


def _asks(aside, bend, about):
    """How much a hold asks of a wrist that is bent and turned by so many degrees. A hand lies a little to its back by itself."""
    return (aside / 25) ** 2 + ((bend - 8) / 32) ** 2 + (about / 55) ** 2


def _bound(strain):
    """What is left of an angle that asks so much of a joint. Small ones stay, and large ones come close to the most."""
    return 1 / (1 + strain ** 6) ** (1 / 6)


def _held(arm: _Arm, spot, along, pole, limits, wish=None, sure=None):
    """Solve an arm for a whole clip, so that its hand closes around the shaft that goes through `spot` in the direction `along`.

    What stays free is chosen: how the hand turns about the shaft, and where the elbow goes. `wish` is the way the knuckles should
    point, and `sure` how much that counts. Returns the hand, the elbow, the wrist and the frame of the forearm for every moment."""
    turns, swivels = np.radians(np.arange(0, 360, 6)), np.radians(np.arange(-45, 76, 15))
    basis = _carried(along)
    beside = np.cross(along, basis)
    count = len(spot)

    def tried(turn, swivel, y, u, v, p, e):
        ahead = np.cos(turn)[..., None] * u + np.sin(turn)[..., None] * v
        hand = _hands(np.broadcast_to(y, ahead.shape), ahead)
        elbow, wrist, over = arm.bent(p - hand @ arm.offset, e, swivel)
        return hand, elbow, wrist, over

    wide = lambda v: v[:, None, None]  # noqa: E731
    turn, swivel = np.broadcast_to(turns[None, :, None], (count, len(turns), len(swivels))), np.broadcast_to(swivels[None, None], (count, len(turns), len(swivels)))
    hand, elbow, wrist, over = tried(turn, swivel, *(wide(v) for v in (along, basis, beside, spot, pole)))
    aside, bend, about, _ = (np.degrees(v) if v.ndim == 3 else v for v in arm.angles(hand, elbow, wrist))
    (a0, a1), (b0, b1), most = limits.aside, limits.bend, limits.turn
    bends = (wide(a0), wide(a1)), (wide(b0), wide(b1))
    cost = _asks(aside, bend, about) + (np.degrees(swivel) / np.where(swivel < 0, 25, 40)) ** 2
    cost = cost + (50 * np.maximum(_strain(aside, bend, bends) - 1, 0) / 6) ** 2 + (_beyond(about, -wide(most), wide(most)) / 6) ** 2 + (np.maximum(over, 0) / 0.01) ** 2
    if wish is not None:
        off = np.degrees(np.arccos(np.clip(_dot(hand[..., 2], wide(_unit(wish - _dot(wish, along)[:, None] * along))), -1, 1)))
        cost = cost + wide(sure) * (off / 10) ** 2
    at = _path(cost, turns, swivels, np.radians(7))
    # Between two steps of the table the lowest place of the curve through three of them.
    rows = np.arange(count)

    def finer(k, size, ring):
        near = [np.array(at) for _ in range(3)]
        for shift in (-1, 0, 1):
            near[shift + 1][:, k] = (at[:, k] + shift) % size if ring else np.clip(at[:, k] + shift, 0, size - 1)
        low, mid, high = (cost[rows, n[:, 0], n[:, 1]] for n in near)
        return np.clip(0.5 * (low - high) / np.maximum(low - 2 * mid + high, 1e-6), -0.5, 0.5)

    turn = np.unwrap(turns[at[:, 0]]) + finer(0, len(turns), True) * (turns[1] - turns[0])
    swivel = swivels[at[:, 1]] + finer(1, len(swivels), False) * (swivels[1] - swivels[0])
    turn, swivel = _even(turn, 2.5), _even(swivel, 2.5)
    asked, elbow, wrist, _ = tried(turn, swivel, along, basis, beside, spot, pole)
    near = np.radians
    for _ in range(5):
        # What is asked of the wrist beyond its reach, the thing in the hand gives.
        aside, bend, about, frame = arm.angles(asked, elbow, wrist)
        less = _bound(_strain(aside, bend, ((near(a0), near(a1)), (near(b0), near(b1)))))
        hand = arm.hand_for(frame, less * aside, less * bend, about * _bound(np.abs(about) / near(most)))
        elbow, wrist, _ = arm.bent(spot - hand @ arm.offset, pole, swivel)
    hand = _calm(hand, along)
    elbow, wrist, _ = arm.bent(spot - hand @ arm.offset, pole, swivel)
    *_, frame = arm.angles(hand, elbow, wrist)
    return hand, elbow, wrist, frame


def _calm(hand, along, most=np.radians(15)):
    """A hand that changes over from one way to hold a thing to the other takes a few moments for it, not one. A quick blow is as
    quick as the shaft that it moves."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from scipy.spatial.transform import Rotation

    if len(hand) < 4:
        return hand
    turn = Rotation.from_matrix(hand)
    quick = np.concatenate([[0.0], (turn[1:] * turn[:-1].inv()).magnitude()])
    swept = np.concatenate([[0.0], np.arccos(np.clip(_dot(along[1:], along[:-1]), -1, 1))])
    quats = turn.as_quat()
    quats *= np.cumprod(np.concatenate([[1.0], np.where(_dot(quats[1:], quats[:-1]) < 0, -1.0, 1.0)]))[:, None]
    soft = gaussian_filter1d(quats, 2.5, axis=0, mode="nearest")
    much = gaussian_filter1d(maximum_filter1d(np.clip((quick - 1.5 * swept) / most - 1, 0, 1), 9), 2.0, mode="nearest")[:, None]
    return Rotation.from_quat(quats + much * (soft - quats)).as_matrix()


@dataclass(frozen=True)
class Task:
    """What the hands of one figure do."""

    hands: dict  # side: what it holds ("weapon", "offhand", "bow", "shield") or None
    offsets: dict  # side: from the wrist to the node of what it holds, in the axes of the hand
    palm: float  # from a wrist to the middle of the kit's fist
    pitch: float
    single: dict  # side: the weapon in it strikes to one side only
    ends: tuple[float, float]  # how far the shaft of the weapon goes on below and above the right hand
    shelf: float  # how far beside the middle of the bow the arrow lies
    gear: float  # size of the bow against the kit's own
    trunk: dict  # the skin of the hips, the chest and the head, in the axes of these joints
    firm: dict | None = None  # side: the axes of the shaft and the edge of what it holds, as the thing was drawn; it does not turn in the fist
    guard: np.ndarray | None = None  # points on a shield that hangs on the left forearm, in its own axes
    easy: tuple[float, float] | None = None  # degrees a wrist bends to the thumb and to the little finger while it is at ease, for a figure that asks for it


def taken(program, props, pitch):
    """What the hands of a figure close around. `props` holds the points and triangles of what it carries, by slot. Returns the grips
    by slot, and for every side its shapes, each with the radius of what is in it."""
    grips = {slot: grasp(*prop, pitch) for slot, prop in props.items() if slot in ("weapon", "offhand")}
    if "bow" in props:
        # The arrow lies over the fist and not in it, and the kit knows which way a bow looks.
        grips["bow"] = replace(grasp(*props["bow"], pitch, OVER * pitch, 0.0), along=np.array([0, 1.0, 0]), ahead=np.array([0, 0, 1.0]))
    thin = 0.3 * pitch  # a strap, or nothing in a fist
    strikes = [combat.score(SimpleNamespace(shapes={p.id: p.shape for p in program.parts}, strikes={**combat.STRIKES, **{a.id: ("swing", None) for a in program.attacks}}), "swing", p.strike)
               for p in program.phases if p.action == "swing"]
    empty = {"grip": thin} if not grips and set(strikes) - combat.ONE_HANDED else {"rest": 0.0}
    right = {**({"open": 0.0} if combat.THROWN & set(strikes) else {}), "grip": grips["weapon"].radius} if "weapon" in grips else {"rest": 0.0, "hook": 0.0} if "bow" in grips else empty
    if other := next((grips[slot] for slot in ("bow", "offhand") if slot in grips), None):
        left = {"grip": other.radius}
    elif "shield" in props:
        left = {"grip": thin}
    else:
        left = {**empty, "grip": grips["weapon"].radius} if combat.joins(program) else empty
    return grips, {"right": right, "left": left}


def inside(vertices, faces, pitch):
    """The inner side of a shield, as points of its face, without what is narrower than a hand. An arm goes under a strap, and a loose
    end of one does not keep it away from the shield."""
    from scipy.ndimage import maximum_filter, minimum_filter

    cell = pitch / 2
    points = _sample_surface(vertices, faces, cell / 2)
    at = np.floor(points[:, :2] / cell).astype(int)
    low = at.min(axis=0)
    depth = np.full(at.max(axis=0) - low + 1, np.inf)
    np.minimum.at(depth, tuple((at - low).T), points[:, 2])
    there = np.isfinite(depth)
    # Beside the shield there is nothing that could be narrower.
    deep = minimum_filter(maximum_filter(np.where(there, depth, -np.inf), 7), 7)
    seen = there & np.isfinite(deep)
    return np.column_stack([(np.argwhere(seen) + low + 0.5) * cell, np.maximum(depth, deep)[seen]])


def spread(vertices, faces, spacing):
    """Points all over a thing, about `spacing` apart: one for every cell of that width in which its surface lies. A shape of many
    small triangles gives a point for each of them otherwise, and a shield had forty thousand."""
    points = _sample_surface(vertices, faces, spacing)
    _, first = np.unique(np.floor(points / spacing).astype(int), axis=0, return_index=True)
    return points[np.sort(first)]


def drawn(grip: Grip):
    """The axes of a thing in a fist, as the thing was drawn: across, along its shaft and where its edge looks."""
    return _hands(grip.along, grip.ahead)


def laid(vertices, grip: Grip):
    """A thing with its shaft in the middle of the fist, along +Y, and its edge ahead, along +Z."""
    return (vertices - grip.at) @ drawn(grip)


def within(kind, radius, pitch, side):
    """The middle of what a hand holds, from the wrist, in the axes of the hand."""
    return _mirror(pitch * (shape(kind, radius / pitch).middle - WRIST), side)


LOOSE = Limits((-10, 16), (-12, 22), 55)  # an empty hand
LIFT = 5  # finger's breadths, at most, by which a fist goes to a better place on the way of its shaft
EASE = 10  # the same for a fist that looks for a place where its wrist is at ease
STILL = 30  # moments a figure is taken to stand still before and after each of its movements
CLEAR = 0.5  # finger's breadths between a shield and the body it is carried in front of
FAR = 10  # finger's breadths, at most, by which an arm carries a shield further out than the kit does
LONG = 8  # palms of the kit from the fist to the place on a weapon whose way counts
OVER = -2.35  # finger's breadths from the arrow of a bow to the middle of the fist below it


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _slid(spot, along, shoulder, reach, at, low, high):
    """How far along a shaft a second hand lies: near `at`, where its arm reaches and where there is a shaft."""
    away = spot - shoulder
    half = _dot(away, along)
    room = half**2 - _dot(away, away) + reach**2
    root = np.sqrt(np.maximum(room, 0))
    return np.clip(np.clip(at, np.minimum(-half - root, high), np.maximum(-half + root, low)), low, high)


def _fading(values, much, keep=0.86):
    """`values` where they count, by `much`. Afterwards they fade away and do not stop at once."""
    out, last = np.zeros_like(values), np.zeros_like(values[0])
    for i, share in enumerate(much):
        last = out[i] = share * values[i] + (1 - share) * keep * last
    return out


def _edge(scene, poses, place, hand, single, size, clock, blows):
    """How far a weapon is turned about its shaft in the fist, for every pose. A round shaft can be held any way round.

    Each of the `blows` (start, landing and end in seconds) lands with the edge ahead: the blade lies in the plane in which its head
    swings, so from beside the swing one sees it broad. Two blows of a clip may swing in two planes. The fist shifts on the shaft
    while it winds up, never while it swings, and back after the blow. A thrust has no side. In between, the broad side is turned to
    who stands in front. `size` is the length of a palm."""
    turn, origin = drape._worlds(scene, poses, ("chest",))["chest"]
    axes = turn @ hand
    tip = origin + np.einsum("nij,nj->ni", turn, place) + LONG * size * axes[..., 1]
    way = np.gradient(tip, axis=0) / size if len(tip) > 1 else tip * 0
    seen = lambda v: (_dot(v, axes[..., 0]), _dot(v, axes[..., 2]))  # noqa: E731
    x, z = seen(way)
    speed, same = np.hypot(x, z), 1 if single else 2  # a blade that is alike on both sides looks as before after half a turn
    apart = lambda one, two: np.angle(np.exp(1j * same * (one - two))) / same  # noqa: E731
    found = []
    for start, lands, stop in blows:
        near = np.exp(-(((clock - lands) / 0.05) ** 2)) * speed
        if near @ speed > 0.5 * near.sum():
            found.append((start, lands, stop, np.angle(near @ np.exp(1j * same * np.arctan2(x, z))) / same))
    angle = np.radians(np.arange(0, 360, 3))
    calm = 1 - _smooth((speed - 0.5) / 1.0)
    out = np.stack([np.sin(angle), np.cos(angle)])
    front = calm @ (np.stack(seen(np.array([0, 0, 1.0])), axis=-1) @ out) ** 2 / max(calm.sum(), 1.0)
    much = np.max([np.abs(apart(at, angle)) for *_, at in found], axis=0) if found else angle * 0
    rest = angle[np.argmin(front - 0.02 * np.cos(angle) + 0.1 * much + (much > np.radians(100)))]
    held = np.full(len(poses), rest)
    for start, lands, stop, at in found:
        there, back = _smooth((clock - start) / (0.7 * (lands - start) + 1e-9)), _smooth((stop - clock) / (0.7 * (stop - lands) + 1e-9))
        held += apart(at, rest) * np.minimum(there, back)
    return held, [round(float(np.degrees(apart(at, rest)))) for *_, at in found]


def _as_moved(axes, wanted):
    """How far a thing is turned about its shaft in a fist with the axes `axes`, so that it lies as near as it can to `wanted`: the
    axes it has where the motion holds it, for every pose. Nothing is decided here, so a blade shows the side the motion shows."""
    x, z = axes[..., 0], axes[..., 2]
    return np.unwrap(np.arctan2(_dot(x, wanted[..., 2]) - _dot(z, wanted[..., 0]), _dot(x, wanted[..., 0]) + _dot(z, wanted[..., 2])))


def _girth(points, pitch, sectors=24):
    """How far the skin of a trunk is from its middle, by height and direction, with the breadth of a fist to every side. What stands
    out behind a gap that a hand fits into, such as a wing, does not count. Returns the table, the height of its first row and the middle."""
    from scipy.ndimage import maximum_filter

    middle = np.median(points[:, [0, 2]], axis=0)
    flat = points[:, [0, 2]] - middle
    far, low = np.hypot(*flat.T), int(np.floor(points[:, 1].min() / pitch)) - 3
    row = np.floor(points[:, 1] / pitch).astype(int) - low
    column = np.floor((np.arctan2(*flat.T) / (2 * np.pi) + 0.5) * sectors).astype(int) % sectors
    table = np.zeros((row.max() + 4, sectors))
    first = np.full(table.shape, np.nan)
    order = np.lexsort([far, column, row])
    cell = (row * sectors + column)[order]
    for radii in np.split(far[order], np.flatnonzero(np.diff(cell)) + 1) if len(cell) else ():
        gap = np.flatnonzero(np.diff(radii) > 4 * pitch)
        table.flat[cell[0]], first.flat[cell[0]] = radii[gap[0] if len(gap) else -1], radii[0]
        cell = cell[len(radii):]
    table[first > np.nanmedian(first) + 4 * pitch] = 0
    return maximum_filter(table, (5, 3), mode=("constant", "wrap")), low, middle


def _outside(scene, task: Task, poses, spot):
    """Where a fist has to be instead of `spot` so that it is not inside the body. The kit's own body is slim."""
    from scipy.ndimage import map_coordinates

    worlds, push = drape._worlds(scene, poses, ("chest", "body")), np.zeros_like(spot)
    chest, origin = worlds["chest"]
    place = origin + np.einsum("nij,nj->ni", chest, spot)
    for name in worlds:
        if len(task.trunk[name]) < 100:
            continue
        table, low, middle = _girth(task.trunk[name], task.pitch)
        turn, origin = worlds[name]
        inside = np.einsum("nji,nj->ni", turn, place - origin)
        flat = inside[:, [0, 2]] - middle
        far = np.hypot(*flat.T)
        table = np.column_stack([table[:, -1], table, table[:, 0]])  # a ring
        at = inside[:, 1] / task.pitch - low - 0.5, (np.arctan2(*flat.T) / (2 * np.pi) + 0.5) * (table.shape[1] - 2) + 0.5
        skin = map_coordinates(table, at, order=1, mode="nearest")
        need = np.where(skin > 0, np.clip(skin + 1.9 * task.pitch - far, 0, 6 * task.pitch), 0)
        way = np.zeros_like(spot)
        way[:, [0, 2]] = flat / np.maximum(far, 1e-6)[:, None]
        way = np.einsum("nji,nj->ni", chest, np.einsum("nij,nj->ni", turn, way))
        out = _early(need) * _unit(_even(way, 3.0))
        push = np.where(np.linalg.norm(out, axis=1, keepdims=True) > np.linalg.norm(push, axis=1, keepdims=True), out, push)
    return spot + _even(push, 1.5)


def _clear(scene, task: Task, poses, arm: _Arm, upper, fore):
    """How the upper arm that carries a shield has to lie so that the shield is not in the body. Returns it with how far the shield
    moves for it at most.

    The kit's own body is slim, and a stout one would stand in its own shield. The forearm keeps its slope, so the shield looks
    where it looked. It goes straight away from the middle of the chest, where it was carried before, only further out."""
    from scipy.ndimage import map_coordinates
    from scipy.spatial.transform import Rotation

    node = scene.doc["nodes"][scene.ids["shield"]]
    mount = Rotation.from_quat(node.get("rotation", (0, 0, 0, 1))).as_matrix()
    points = np.array(node["translation"], float) + (np.array(node.get("scale", (1, 1, 1)), float) * task.guard) @ mount.T
    worlds = drape._worlds(scene, poses, tuple(task.trunk))
    chest, origin = worlds["chest"]
    tables = {name: _girth(skin, task.pitch) for name, skin in task.trunk.items() if len(skin) >= 100}
    hangs, carried = -arm.upper * upper[..., 1], np.einsum("nij,kj->nki", fore, points)

    def lies(shift):
        return arm.upper * _unit(hangs + shift)

    def deep(shift):
        """How deep the deepest point of the shield is under the skin, at every moment."""
        place = origin[:, None] + np.einsum("nij,nkj->nki", chest, (arm.shoulder + lies(shift))[:, None] + carried)
        worst = np.zeros(len(poses))
        for name, (table, low, middle) in tables.items():
            turn, at = worlds[name]
            inside = np.einsum("nji,nkj->nki", turn, place - at[:, None])
            flat = inside[..., [0, 2]] - middle
            far = np.hypot(flat[..., 0], flat[..., 1])
            ring = np.column_stack([table[:, -1], table, table[:, 0]])
            where = inside[..., 1] / task.pitch - low - 0.5, (np.arctan2(flat[..., 0], flat[..., 1]) / (2 * np.pi) + 0.5) * (ring.shape[1] - 2) + 0.5
            skin = map_coordinates(ring, where, order=1, mode="nearest")
            worst = np.maximum(worst, np.where(skin > 0, np.maximum(skin + CLEAR * task.pitch - far, 0), 0).max(axis=1))
        return worst

    way = arm.shoulder + hangs + carried.mean(axis=1)
    if "chest" in tables:
        way[:, [0, 2]] -= tables["chest"][2]
    way[:, 1] = 0
    way = _unit(_even(_unit(way), 3.0))
    low, high = np.zeros(len(poses)), np.full(len(poses), FAR * task.pitch)
    for _ in range(8):
        half = (low + high) / 2
        still = deep(half[:, None] * way) > 0
        low, high = np.where(still, half, low), np.where(still, high, half)
    shift = _early(np.where(deep(0 * way) > 0, high, 0)) * way
    axis = np.cross(_unit(hangs), _unit(lies(shift)))
    angle = np.arctan2(np.linalg.norm(axis, axis=1), _dot(_unit(hangs), _unit(lies(shift))))
    return Rotation.from_rotvec(_unit(axis) * angle[:, None]).as_matrix() @ upper, float(np.linalg.norm(lies(shift) - hangs, axis=1).max())


def _drawn(scene, task: Task, poses, spot, way, nock, start):
    """How far a bow can be drawn: until the hand on its string meets the body. `way` is where the arrow goes."""
    from scipy.ndimage import minimum_filter1d
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    neck = np.array(scene.doc["nodes"][scene.ids["head"]]["translation"], float)
    looks = Rotation.from_quat(np.array([pose["head", "rotation"] for pose in poses], float)).as_matrix()
    steps = np.arange(0, 1.0001, 0.02)
    at = spot[:, None] + (start + steps[None, :, None] * (nock - start)[:, None, None]) * way[:, None]
    near = np.minimum(cKDTree(task.trunk["chest"]).query(at)[0], cKDTree(task.trunk["head"]).query(np.einsum("nji,nsj->nsi", looks, at - neck))[0])
    met = near < 1.9 * task.pitch
    share = np.where(met.any(axis=1), steps[met.argmax(axis=1)], 1.0)
    return start + _even(minimum_filter1d(share, 5), 2.0) * (nock - start)


def _raised(arm: _Arm, task: Task, limits, spot, along, pole):
    """Where a fist has to be so that its wrist can point a shaft in the direction `along`, while nothing moves fast.

    A hand far below its elbow cannot hold a sword upright. The blade would lean to whoever stands in front, who then sees little of
    it. Someone who stands or walks lifts the fist instead, along the shaft, so that the shaft stays on its line. For a figure whose
    wrists are to be at ease the fist goes as far as a resting wrist asks."""
    tip = spot + LONG * task.palm * along
    pace = np.linalg.norm(np.gradient(tip, axis=0), axis=1) / task.palm if len(tip) > 1 else np.zeros(len(tip))
    calm = _even(1 - _smooth((pace - 0.15) / 0.35), 6.0)
    # The angles between forearm and shaft that a wrist reaches, with a little to spare.
    (thumb, little), far = (task.easy, EASE) if task.easy else ((limits.aside[0] + 5, limits.aside[1] - 5), LIFT)
    least, most = (np.radians(90 - at) - LEAN for at in (little, thumb))
    moved, way = np.zeros(len(spot)), spot - pole
    for _ in range(5):
        fist = spot + moved[:, None] * along
        elbow = arm.bent(fist - np.linalg.norm(arm.offset) * _unit(way), pole, np.zeros(len(spot)))[0]
        way = fist - elbow
        up = _dot(way, along)
        off = np.linalg.norm(way - up[:, None] * along, axis=1)
        moved = np.clip(moved + np.clip(up, off / np.tan(most), off / np.tan(least)) - up, -far * task.pitch, far * task.pitch)
    return spot + (calm * _even(moved, 4.0))[:, None] * along


def _in_a_blow(clock, blows, ease=0.25):
    """How much each moment belongs to a blow: all of it from early in the wind-up until late on the way back."""
    much = np.zeros(len(clock))
    for start, lands, stop in blows:
        much = np.maximum(much, np.minimum(_smooth((clock - start) / (ease * (lands - start) + 1e-9)), _smooth((stop - clock) / (ease * (stop - lands) + 1e-9))))
    return much


def _leaning(hand, along, much):
    """The turn in the axes of a hand that lays its shaft on the line `along` by the shortest way, as far as `much` says."""
    from scipy.spatial.transform import Rotation

    line = _unit(np.einsum("nji,nj->ni", hand, along))
    axis = np.column_stack([line[:, 2], 0 * line[:, 0], -line[:, 0]])
    angle = np.arctan2(np.linalg.norm(axis, axis=1), line[:, 1])
    return Rotation.from_rotvec(_unit(axis) * (much * angle)[:, None]).as_matrix()


def _times(a, b):
    """The turn `b` and then `a`, as quaternions x, y, z, w."""
    (x1, y1, z1, w1), (x2, y2, z2, w2) = a.T, b.T
    return np.column_stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def solve(scene, task: Task, limits: Limits, poses, clock, blows, report, begins=()):
    """Close the hands on what they hold in every pose of a clip. `clock` tells when each of them is, `blows` when a strike starts,
    meets its target and ends, and `begins` when each movement of the clip begins.

    The kit says where a thing is and where it points. It holds it with a rigid fist straight in front of the forearm. Here the
    wrist, the elbow and the other hand are found that hold it there. A wrist goes only so far. Between two blows the thing gives
    way and lies in the fist. In a blow it keeps the line of its stroke, which is what is seen of a blow from afar, and its shaft
    leans in the fist by what the wrist could not do, as a hand lets a sword go forward in a cut.

    A game plays each movement by itself, after any other one. A hold that is found over the whole clip depends on what comes
    before and after a movement, and jumps where the game cuts. For a figure whose wrists are to be at ease each movement is
    solved as it is played: the figure stands still for a while where it begins and where the clip ends."""
    from scipy.spatial.transform import Rotation

    if task.easy and len(begins):
        still = np.unique(np.minimum(np.append(np.searchsorted(clock, np.asarray(begins, float) - 1e-9), len(clock) - 1), len(clock) - 1))
        times = np.ones(len(clock), int)
        times[still] += STILL
        order = np.repeat(np.arange(len(clock)), times)
        solved = solve(scene, task, limits, [dict(poses[i]) for i in order], clock[order], blows, report)
        return [solved[k] for k in np.cumsum(times) - 1 - np.where(times > 1, STILL // 2, 0)]
    turns = lambda name: Rotation.from_quat(np.array([pose[name, "rotation"] for pose in poses], float)).as_matrix()  # noqa: E731
    count, nothing = len(poses), np.zeros(len(poses))
    meant, asked, arms, hands, things, lines, leans = {}, {}, {}, {}, {}, {}, {}
    struck = _in_a_blow(clock, blows)
    for side, s in SIDES:
        arm = arms[side] = _Arm(scene, side, s, task.offsets[side])
        upper = turns("arm_" + side)
        fore = upper @ turns("forearm_" + side)
        elbow = arm.shoulder - arm.upper * upper[..., 1]
        # The kit's fist lies straight on from the forearm, and what it holds has the axes of the hand.
        meant[side] = elbow - (arm.fore + task.palm) * fore[..., 1]
        axes, spot = fore @ turns("hand_" + side), meant[side]
        if side in task.single:
            spot = _raised(arm, task, limits, spot, axes[..., 1], elbow)
        asked[side] = elbow, _outside(scene, task, poses, spot), axes

    def close(side, spot, along, hold, wish=None, sure=None):
        """`hold` tells for every moment how much this hand holds something. An empty one hangs as it likes. Returns how much
        the hold asks of the wrist over the clip."""
        mix = lambda one, two: tuple(b + (a - b) * hold for a, b in zip(one, two))  # noqa: E731
        now = Limits(mix(limits.aside, LOOSE.aside), mix(limits.bend, LOOSE.bend), LOOSE.turn + (limits.turn - LOOSE.turn) * hold)
        hand, elbow, wrist, frame = _held(arms[side], spot, _unit(along), asked[side][0], now, wish, sure)
        lines[side] = _unit(along)
        leans[side] = _leaning(hand, lines[side], struck) if task.hands[side] in ("weapon", "offhand") else np.broadcast_to(np.eye(3), hand.shape)
        hands[side], things[side] = (hand, frame, elbow), (wrist + hand @ arms[side].offset, hand @ leans[side])
        return float((hold * _asks(*np.degrees(arms[side].angles(hand, elbow, wrist)[:3]))).sum())

    def to(side, spot, along, much):
        """What the kit asks of a hand, led over to another place where it helps to hold something."""
        _, place, axes = asked[side]
        return place + _fading(spot - place, much), axes[..., 1] + _fading(along - axes[..., 1], much)

    helps, gap, turned_in, shifts, carried = nothing, nothing[:0], {}, {}, {}
    thrown = np.array([pose.get(("weapon", "scale"), (1.0,))[0] < 0.5 for pose in poses], float)
    if task.hands["left"] == "bow":
        start = task.gear * combat.BOW_TIP[1]
        nock = task.gear * np.array([pose["arrow", "translation"][2] for pose in poses], float)
        loaded = np.array([pose["arrow", "scale"][0] for pose in poses], float) > 0.5
        _, spot, axes = asked["left"]
        off = np.linalg.norm(meant["right"] - meant["left"] - nock[:, None] * axes[..., 2], axis=1)
        helps = _smooth(1 - (off - 0.02) / 0.09) * loaded
        # Who draws a bow stretches the arm that holds it, and it has to look where the arrow goes.
        way, arm = axes[..., 2], arms["left"]
        reach = arm.upper + arm.fore + 0.9 * task.palm
        half = _dot(spot - arm.shoulder, way)
        room = np.sqrt(np.maximum(half**2 - ((spot - arm.shoulder) ** 2).sum(axis=1) + (0.98 * reach) ** 2, 0)) - half
        pulled = _smooth((start - nock) / (0.2 * task.gear))
        spot = spot + _fading(np.maximum(room, 0)[:, None] * way, _even(pulled, 2.0))
        close("left", spot, axes[..., 1], nothing + 1, way, 0.7 + 30 * _even(helps, 4))
        spot, axes = things["left"]
        nock = np.where(loaded, _drawn(scene, task, poses, spot, axes[..., 2], np.minimum(nock, start), start), nock)
        string = spot + nock[:, None] * axes[..., 2]
        close("right", *to("right", string, axes[..., 1], helps), helps)
        gap = np.linalg.norm(things["right"][0] - string, axis=1)[helps > 0.99]
    else:
        _, spot, axes = asked["right"]
        # A hand that has thrown its weapon stretches out, until it holds the next one.
        close("right", spot, axes[..., 1], (nothing + (task.hands["right"] is not None)) * (1 - _even(thrown, 1.5)))
        if task.hands["left"] is None and task.hands["right"]:
            shaft, apart = axes[..., 1], meant["left"] - meant["right"]
            at = _dot(apart, shaft)
            off = np.linalg.norm(apart - at[:, None] * shaft, axis=1)
            helps = _smooth(1 - (off - 0.02) / 0.06) * (np.abs(at) > 2 * task.pitch)
            (below, above), apart = task.ends, BREADTH * task.pitch
            low, high = (apart, max(apart, above - 2 * task.pitch))
            if (helps > 0.5).any() and np.median(at[helps > 0.5]) < 0:
                low, high = min(-apart, 1.2 * task.pitch - below), -apart
            arm = arms["left"]
            reach = 0.98 * (arm.upper + arm.fore + 0.8 * np.linalg.norm(arm.offset))
            for last in (False, True):
                held, shaft = things["right"][0], things["right"][1][..., 1]
                on = held + _even(_slid(held, shaft, arm.shoulder, reach, np.clip(at, low, high), low, high), 2.5)[:, None] * shaft
                short = np.maximum(np.linalg.norm(on - arm.shoulder, axis=1) - reach, 0) * helps
                if last or short.max() < 0.005:
                    break
                # Both arms have to reach it, also where a stout body keeps the first hand away.
                close("right", spot - _early(short) * _unit(on - arm.shoulder), axes[..., 1], nothing + 1)
            # A hand that only helps can take a shaft either way round. One whose wrist is to be at ease takes the way that
            # asks less of it, and keeps it for the whole clip.
            ways = [to("left", on, way, helps) for way in ((shaft, -shaft) if task.easy else (shaft,))]
            asks = [close("left", *way, helps) for way in ways]
            if len(asks) > 1:
                report["second_hand_turned_round"] = asks[1] < asks[0]
                if asks[0] <= asks[1]:
                    close("left", *ways[0], helps)
            away = things["left"][0] - held
            gap = np.linalg.norm(away - _dot(away, shaft)[:, None] * shaft, axis=1)[helps > 0.99]
        # A shield hangs on the forearm, which keeps its slope. The arm carries it where the body leaves room.
        elif task.hands["left"] != "shield":
            close("left", asked["left"][1], asked["left"][2][..., 1], nothing + (task.hands["left"] is not None))
        elif task.guard is not None and len(task.guard):
            upper = turns("arm_left")
            fore = upper @ turns("forearm_left")
            carried["arm_left"], moved = _clear(scene, task, poses, arms["left"], upper, fore)
            report["shield_carried_out_m"] = round(moved, 3)
            carried["forearm_left"] = np.swapaxes(carried["arm_left"], 1, 2) @ fore
    for side, single in task.single.items():
        if task.firm:
            # The kit holds a thing as it was drawn, in the axes of its hand.
            angle, shifts[side] = _as_moved(things[side][1], asked[side][2] @ task.firm[side]), []
        else:
            angle, shifts[side] = _edge(scene, poses, things[side][0], things[side][1], single, task.palm, clock, blows)
        turned_in[side], slot = angle[0], task.hands[side]
        lean = Rotation.from_matrix(leans[side]).as_quat()
        lean *= np.where(lean[:, 3:] < 0, -1.0, 1.0)
        about = _times(lean, np.column_stack([angle * 0, np.sin(angle / 2), angle * 0, np.cos(angle / 2)]))
        scene.doc["nodes"][scene.ids[slot]]["rotation"] = about[0].tolist()
        if np.ptp(about, axis=0).max() > 1e-6:
            for pose, value in zip(poses, about):
                pose[slot, "rotation"] = value
    turned = {**carried, **{"hand_" + side: np.broadcast_to(GRIP, (count, 3, 3)) for side, _ in SIDES if side not in hands}}
    for side, (hand, frame, elbow) in hands.items():
        way = _unit(arms[side].shoulder - elbow)
        upper = np.stack([frame[..., 0], way, np.cross(frame[..., 0], way)], axis=-1)
        turned |= {"arm_" + side: upper, "forearm_" + side: np.swapaxes(upper, 1, 2) @ frame, "hand_" + side: np.swapaxes(frame, 1, 2) @ hand}
    turned = {name: Rotation.from_matrix(value).as_quat() for name, value in turned.items()}
    changing = [(kind, side) for kind in ("grip", "hook", *EMPTY) for side, _ in SIDES if f"{kind}_{side}" in scene.ids]
    for i, pose in enumerate(poses):
        pose.update({(name, "rotation"): values[i] for name, values in turned.items()})
        closed = helps[i] > 0.5
        full = {"left": closed, "right": thrown[i] < 0.5 if "open_right" in scene.ids else closed}
        pose.update({(f"{kind}_{side}", "scale"): np.full(3, 1.0 if full[side] == (kind not in EMPTY) else 0.001) for kind, side in changing})
        if task.hands["left"] == "bow":
            combat._string(pose, None, nock[i] / task.gear, loaded[i])
            # The arrow lies beside the bow with its end on the string. Without a hand on it, it would hang in the air.
            turn = np.arctan2(task.shelf, -nock[i])
            pose["arrow", "rotation"] = np.array([0, np.sin(turn / 2), 0, np.cos(turn / 2)])
            if not closed:
                pose["arrow", "scale"] = np.full(3, 0.001)
    most = lambda values: round(float(np.max(values)), 3)  # noqa: E731
    holding = [side for side in things if task.hands[side]]
    report["turned_from_the_motion_deg"] = {side: most(np.degrees(np.arccos(np.clip(_dot(things[side][1][..., 1], asked[side][2][..., 1]), -1, 1)))) for side in holding}
    blow = struck > 0.99
    off = lambda one, two: np.degrees(np.arccos(np.clip(_dot(one, two), -1, 1)))  # noqa: E731
    report["off_the_stroke_deg"] = {side: most(off(things[side][1][..., 1], lines[side])[blow]) for side in task.single if blow.any()}
    report["shaft_in_the_fist_deg"] = {side: most(off(things[side][1][..., 1], hands[side][0][..., 1])) for side in task.single}
    report["edge_from_the_knuckles_deg"] = {side: round(float(np.degrees(angle))) for side, angle in turned_in.items()}
    report["edge_shifts_for_a_blow_deg"] = shifts
    report["moved_from_the_motion_m"] = {side: most(np.linalg.norm(things[side][0] - meant[side], axis=1)) for side in holding}
    if len(gap):
        report["second_hand"] = {**({"draw_m": most(start - nock[loaded])} if task.hands["left"] == "bow" else {}), "moments": round(float((helps > 0.5).mean()), 3), "off_m": most(gap)}
    return poses
