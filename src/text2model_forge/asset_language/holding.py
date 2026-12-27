"""Hands with fingers for a generated body, closed around what they hold.

A generated body comes with fists that are one lump each. A weapon can only be set into such a lump, and nothing says which way
round it lies there. The line `hands with fingers` takes the lumps off at the wrist and puts hands in their place that are built
here: a palm, four fingers and a thumb, as wide as the drawn fist and in its colours. The fingers go around a shaft as thick as
the one of this weapon. The weapon tells where its shaft is, how thick it is there and to which side it strikes, and lies in the
fist by these three. The arms are then solved again for the whole clip, so that a wrist bends as far as a wrist does. What an
attack asks for beyond that the weapon gives, and it never turns inside the fist. Lengths in metres, +Y up, +Z front.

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
CELL = 0.13  # of the grid a hand is built on
# Knuckles, the lengths of the three bones of a finger and its half thickness, from the index finger to the little one.
KNUCKLE = np.array([(0.02, 1.48, 3.85), (-0.12, 0.5, 4.08), (-0.08, -0.5, 3.9), (0.08, -1.43, 3.5)])
BONES = np.array([(2.05, 1.3, 1.05), (2.25, 1.45, 1.1), (2.1, 1.35, 1.1), (1.7, 1.05, 0.98)])
THICK = np.array([0.52, 0.535, 0.52, 0.47])
TAPER = np.array([1.0, 0.97, 0.9, 0.8])  # at the knuckle, the two joints and the tip
FLEX = np.radians([95, 112, 80])  # how far each joint bends
THUMB = np.array([0.7, 0.63, 0.58, 0.5])
# Joint turns of the fingers in hands that are not closed around a shaft, from the index finger to the little one.
BENT = {
    "hook": np.radians([(12, 92, 48), (12, 92, 48), (14, 92, 48), (60, 95, 50)]),
    "rest": np.radians([(26, 34, 20), (32, 40, 22), (38, 46, 24), (44, 50, 26)]),
}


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


def shape(kind: str, radius: float = 0.0) -> Shape:
    """A hand closed around a shaft (`grip`), with a bowstring in its bent fingers (`hook`), or empty (`rest`)."""
    knuckles = KNUCKLE.copy()
    middle = np.array([PALM + radius, 0.0, 3.0 + 0.12 * min(radius, 1.5)])
    if kind == "grip":
        chains = [_bent(at, length, _around(at, length, thick, middle[[0, 2]], radius)) for at, length, thick in zip(knuckles, BONES, THICK)]
    else:
        chains = [_bent(at, length, turns) for at, length, turns in zip(knuckles, BONES, BENT[kind])]
    if kind == "hook":
        # The string lies in the bend of the middle finger.
        middle = np.array([chains[1][1][0] + 0.75, 0.0, chains[1][1][2] - THICK[1] - 0.1])
    return Shape([*chains, _thumb(kind, chains, middle, radius)], middle, radius)


def _thumb(kind, chains, middle, radius):
    base = np.array([0.42, 0.55, 1.05])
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
        # Each finger grows out of the palm and lies beside the next one with a crease between them.
        root = _joined(palm, finger, 0.75 if k == 4 else 0.4)
        blend = np.clip(1 - np.linalg.norm(points - chain[0], axis=1) / (3.2 if k == 4 else 1.35), 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        own = np.minimum(palm, finger) * (1 - blend) + root * blend
        part = np.where((own < near - 1e-9) & (finger < palm), k, part)
        near = _joined(near, own, 0.07)
    return near, part


def _mesh(hand: Shape, sleeve):
    """The surface of a hand: one point for every cell it runs through, drawn onto it."""
    joints, (a, b) = np.concatenate(hand.fingers), sleeve
    low = np.minimum(joints.min(axis=0) - 1, (-a - 0.3, WRIST[1] - b - 0.6, -1.6))
    high = np.maximum(joints.max(axis=0) + 1, (a + 0.3, WRIST[1] + b + 0.6, 2.0))
    count = np.ceil((high - low) / CELL).astype(int) + 1
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in count], indexing="ij"), axis=-1)
    value = _distance(low + CELL * grid.reshape(-1, 3), hand, sleeve)[0].reshape(count)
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
    return Grip(point, along, ahead / np.linalg.norm(ahead), single, float(np.clip(np.median(radius[within]), 0.28 * pitch, 1.7 * pitch)), ends)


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


def _tinted(points, spots, colour, pitch):
    """The colours of the drawn fist on another shape: what lies near, without the lines drawn there, which were other fingers."""
    from scipy.spatial import cKDTree

    tree = cKDTree(spots)
    far, near = tree.query(points, k=min(160, len(spots)))
    weight = np.exp(-((far - far[:, :1]) / (0.55 * pitch)) ** 2)
    # The middle of the light tones: a line between two drawn fingers is dark and no colour of the glove.
    light = colour.mean(axis=1)
    keep = weight * (0.35 + light[near] / max(light.mean(), 1.0))
    base = np.einsum("ij,ijk->ik", keep / keep.sum(axis=1, keepdims=True), colour[near])
    grain = light[near[:, 0]] / np.maximum(base.mean(axis=1), 1.0)
    return base * (1 + 0.5 * (np.clip(grain, 0.7, 1.4) - 1))[:, None]


def _shade(points, facing, hand, sleeve):
    """Light and shade as a painter puts them on a hand: dark between the fingers, light on the knuckles."""
    open_ = np.clip(_distance(points + 0.42 * facing, hand, sleeve)[0] / 0.42, 0, 1)
    wide = np.clip(_distance(points + 1.1 * facing, hand, sleeve)[0] / 1.1, 0, 1)
    thin = 1 - np.clip(-_distance(points - 0.35 * facing, hand, sleeve)[0] / 0.35, 0, 1)
    return (0.2 + 0.55 * open_ ** 1.5 + 0.35 * wide) * (1 + 0.45 * thin)


def fitted(scene, size: Wrists, bind, body, kinds):
    """Take the drawn fists off a bound body and put the hands of `kinds` there: {side: {shape: radius of what it holds}}.

    `body` holds bones, vertices, coat, order and weights. A hand that changes its shape during a clip has a joint for each one."""
    bones, vertices, coat, order, weights = body
    bones, pitch = list(bones), size.pitch
    vertices, weights, order = vertices.copy(), weights.astype(float).copy(), order.astype(np.int64)
    gone, fists = np.zeros(len(coat.faces), bool), {}
    texture = np.asarray(coat.image.convert("RGB"), float)
    seen = _sample(texture, *(coat.uv * (texture.shape[1], texture.shape[0]) - 0.5).T)
    of = coat.source[coat.faces]
    for side, _ in SIDES:
        wrist, turn = bind["hand_" + side]
        down = -bind["forearm_" + side][1][:, 1]
        along = (vertices - wrist) @ down
        beside = vertices - wrist - along[:, None] * down
        off = np.linalg.norm(beside, axis=1)
        limb = [bones.index(name + side) for name in ("forearm_", "hand_")]
        share = (weights * np.isin(order, limb)).sum(axis=1)
        fist = (along > 0) & (along < 9 * pitch) & (off < 6 * pitch) & (share > 0.4)
        mine = fist[of]
        gone |= mine.all(axis=1)
        # What is painted near the wrist is the end of a sleeve as often as a hand.
        shown = of[mine.all(axis=1)], coat.faces[mine.all(axis=1)]
        past = along[shown[0]].min(axis=1) > 0.4 * along[fist].max()
        fists[side] = vertices[shown[0][past]].mean(axis=1), seen[shown[1][past]].mean(axis=1)
        # The forearm ends in a straight cut as wide as the arm is above it, and up to there nothing follows the hand.
        rim = np.zeros(len(vertices), bool)
        rim[of[mine.any(axis=1) & ~mine.all(axis=1)]] = True
        rim &= fist
        above = np.flatnonzero((along <= 0) & (along > -1.5 * pitch) & (off < 6 * pitch) & (share > 0.4))
        if len(above) > 8:
            alike = _unit(beside[rim]) @ _unit(beside[above]).T
            wide = np.median(off[above][np.argpartition(-alike, 8, axis=1)[:, :8]], axis=1)
            beside[rim] *= np.minimum(1, wide / np.maximum(off[rim], 1e-9))[:, None]
        vertices[rim] = wrist + beside[rim]
        end = rim | ((along <= 0) & (along > -2.5 * pitch) & (off < 6 * pitch) & (share > 0.4))
        vertices[end] -= ((1 - size.narrow) * _smooth(1 + np.minimum(along[end], 0) / (2.5 * pitch)))[:, None] * beside[end]
        order[order == limb[1]] = limb[0]
    old, painted = len(vertices), len(coat.source)
    coat, vertices, source = drape.closed(coat, vertices, gone)
    # One looks into a sleeve there, so it is dark.
    lid = (coat.faces >= painted).any(axis=1)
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
            hand = shape(kind, radius / pitch)
            points, faces = _mesh(hand, size.sleeve)
            facing = normals(points, faces)
            shade = _shade(points, facing, hand, size.sleeve)
            local = _mirror(pitch * (points - WRIST), side)
            if side == "left":
                faces = faces[:, ::-1]
            place = wrist + local @ turn.T
            colour = _tinted(place, *fists[side], pitch)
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
            coat = added(coat, len(vertices), faces, np.clip(colour * shade[:, None], 0, 255))
            vertices, full = np.concatenate([vertices, place]), np.concatenate([full, row])
    from ..articulation.motion import dense_to_sparse

    order, weights = dense_to_sparse(full, 4)
    report = {"finger_m": round(pitch, 4), "shapes": {side: {kind: round(radius, 4) for kind, radius in kinds[side].items()} for side in kinds}}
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


def _bound(x, low, high):
    """An angle a joint can do. Small ones stay, and large ones come close to the most."""
    most = np.where(x > 0, high, -low)
    return x / (1 + (np.abs(x) / np.maximum(most, 1e-6)) ** 6) ** (1 / 6)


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
    cost = (aside / 25) ** 2 + ((bend - 8) / 32) ** 2 + (about / 55) ** 2 + (np.degrees(swivel) / np.where(swivel < 0, 25, 40)) ** 2
    cost = cost + (_beyond(aside, wide(a0), wide(a1)) / 6) ** 2 + (_beyond(bend, wide(b0), wide(b1)) / 6) ** 2 + (_beyond(about, -wide(most), wide(most)) / 6) ** 2 + (np.maximum(over, 0) / 0.01) ** 2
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
        hand = arm.hand_for(frame, _bound(aside, near(a0), near(a1)), _bound(bend, near(b0), near(b1)), _bound(about, near(-most), near(most)))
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
    right = {"grip": grips["weapon"].radius} if "weapon" in grips else {"rest": 0.0, "hook": 0.0} if "bow" in grips else empty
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


def laid(vertices, grip: Grip, roll=0.0):
    """A thing with its shaft in the middle of the fist, along +Y, and its edge ahead, along +Z. `roll` turns it further, in degrees."""
    return (vertices - grip.at) @ _hands(grip.along, grip.ahead) @ combat._r(np.radians(roll), 1).T


def within(kind, radius, pitch, side):
    """The middle of what a hand holds, from the wrist, in the axes of the hand."""
    return _mirror(pitch * (shape(kind, radius / pitch).middle - WRIST), side)


LOOSE = Limits((-10, 16), (-12, 22), 55)  # an empty hand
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


def _edge(scene, poses, place, hand, single, size, lands):
    """How far a weapon is turned in the fist, once for a whole clip. A round shaft can be held any way round, and it is held so that
    the edge goes ahead where a blow lands. As far as that is hardly worse for it, the broad side is turned to who stands in front.
    `size` is the length of a palm, and `lands` tells how near every pose is to the moment in which a strike meets its target."""
    turn, origin = drape._worlds(scene, poses, ("chest",))["chest"]
    axes = turn @ hand
    tip = origin + np.einsum("nij,nj->ni", turn, place) + LONG * size * axes[..., 1]
    way = np.gradient(tip, axis=0) / size if len(tip) > 1 else tip * 0
    seen = lambda v: (_dot(v, axes[..., 0]), _dot(v, axes[..., 2]))  # noqa: E731
    angle = np.radians(np.arange(0, 360, 3))
    out = np.stack([np.sin(angle), np.cos(angle)])
    x, z = seen(way)
    speed = np.hypot(x, z)
    quick = _smooth((speed - 0.5) / 1.0)
    ahead = (np.stack([x, z], axis=-1) / np.maximum(speed, 1e-9)[:, None]) @ out
    much = quick * speed * lands
    leads = much @ (ahead if single else ahead**2) / max(much.sum(), 1.0)
    front = (1 - quick) @ (np.stack(seen(np.array([0, 0, 1.0])), axis=-1) @ out) ** 2 / max((1 - quick).sum(), 1.0)
    return float(angle[np.argmin(np.where(leads > leads.max() - 0.05, front - 0.02 * np.cos(angle), np.inf))])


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


def solve(scene, task: Task, limits: Limits, poses, lands, report):
    """Close the hands on what they hold in every pose of a clip. `lands` tells how near each of them is to the moment in which a
    strike meets its target.

    The kit says where a thing is and where it points. It holds it with a rigid fist straight in front of the forearm. Here the
    wrist, the elbow and the other hand are found that hold it there."""
    from scipy.spatial.transform import Rotation

    turns = lambda name: Rotation.from_quat(np.array([pose[name, "rotation"] for pose in poses], float)).as_matrix()  # noqa: E731
    count, nothing = len(poses), np.zeros(len(poses))
    meant, asked, arms, hands, things = {}, {}, {}, {}, {}
    for side, s in SIDES:
        arm = arms[side] = _Arm(scene, side, s, task.offsets[side])
        upper = turns("arm_" + side)
        fore = upper @ turns("forearm_" + side)
        elbow = arm.shoulder - arm.upper * upper[..., 1]
        # The kit's fist lies straight on from the forearm, and what it holds has the axes of the hand.
        meant[side] = elbow - (arm.fore + task.palm) * fore[..., 1]
        asked[side] = elbow, _outside(scene, task, poses, meant[side]), fore @ turns("hand_" + side)

    def close(side, spot, along, hold, wish=None, sure=None):
        """`hold` tells for every moment how much this hand holds something. An empty one hangs as it likes."""
        mix = lambda one, two: tuple(b + (a - b) * hold for a, b in zip(one, two))  # noqa: E731
        now = Limits(mix(limits.aside, LOOSE.aside), mix(limits.bend, LOOSE.bend), LOOSE.turn + (limits.turn - LOOSE.turn) * hold)
        hand, elbow, wrist, frame = _held(arms[side], spot, _unit(along), asked[side][0], now, wish, sure)
        hands[side], things[side] = (hand, frame, elbow), (wrist + hand @ arms[side].offset, hand)

    def to(side, spot, along, much):
        """What the kit asks of a hand, led over to another place where it helps to hold something."""
        _, place, axes = asked[side]
        return place + _fading(spot - place, much), axes[..., 1] + _fading(along - axes[..., 1], much)

    helps, gap, turned_in = nothing, nothing[:0], {}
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
        close("right", spot, axes[..., 1], nothing + (task.hands["right"] is not None))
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
            close("left", *to("left", on, shaft, helps), helps)
            away = things["left"][0] - held
            gap = np.linalg.norm(away - _dot(away, shaft)[:, None] * shaft, axis=1)[helps > 0.99]
        # A shield hangs on the forearm, and that stays as it is.
        elif task.hands["left"] != "shield":
            close("left", asked["left"][1], asked["left"][2][..., 1], nothing + (task.hands["left"] is not None))
    for side, single in task.single.items():
        angle = turned_in[side] = _edge(scene, poses, things[side][0], things[side][1], single, task.palm, lands)
        scene.doc["nodes"][scene.ids[task.hands[side]]]["rotation"] = [0.0, float(np.sin(angle / 2)), 0.0, float(np.cos(angle / 2))]
    turned = {"hand_" + side: np.broadcast_to(GRIP, (count, 3, 3)) for side, _ in SIDES if side not in hands}
    for side, (hand, frame, elbow) in hands.items():
        way = _unit(arms[side].shoulder - elbow)
        upper = np.stack([frame[..., 0], way, np.cross(frame[..., 0], way)], axis=-1)
        turned |= {"arm_" + side: upper, "forearm_" + side: np.swapaxes(upper, 1, 2) @ frame, "hand_" + side: np.swapaxes(frame, 1, 2) @ hand}
    turned = {name: Rotation.from_matrix(value).as_quat() for name, value in turned.items()}
    changing = [(f"{kind}_{side}", kind != "rest") for kind in ("grip", "hook", "rest") for side, _ in SIDES if f"{kind}_{side}" in scene.ids]
    for i, pose in enumerate(poses):
        pose.update({(name, "rotation"): values[i] for name, values in turned.items()})
        closed = helps[i] > 0.5
        pose.update({(name, "scale"): np.full(3, 1.0 if closed == holds else 0.001) for name, holds in changing})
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
    report["edge_from_the_knuckles_deg"] = {side: round(float(np.degrees(angle))) for side, angle in turned_in.items()}
    report["moved_from_the_motion_m"] = {side: most(np.linalg.norm(things[side][0] - meant[side], axis=1)) for side in holding}
    if len(gap):
        report["second_hand"] = {**({"draw_m": most(start - nock[loaded])} if task.hands["left"] == "bow" else {}), "moments": round(float((helps > 0.5).mean()), 3), "off_m": most(gap)}
    return poses
