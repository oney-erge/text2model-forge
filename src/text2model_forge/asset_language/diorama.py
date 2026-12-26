"""Compile a small stylized set: a road through a meadow, its borders, a war camp and a gatehouse.

The road runs along Z with the far end at -Z. A gatehouse stands across it and is modelled from the
defended side. Placement is random but seeded by the asset name, so a program always gives the same set.
"""

from __future__ import annotations

import hashlib
from itertools import pairwise
from math import cos, pi, sin

import numpy as np

from .armour import FRONT, GOLD, STEEL
from .folk import _path, finishes, shade
from .kit_mesh import Scene, rx, rz
from .program import Program
from .timing import _unpack_glb
from .warrior import _horn

SLOTS = {
    "ground": {"meadow"},
    "road": {"dirt"},
    "border": {"forest"},
    "camp": {"palisade"},
    "gate": {"intact", "damaged", "destroyed"},
}
HALF_WIDTH, HALF_LENGTH = 6.0, 19.0


def _ry(a):
    c, s = cos(a), sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def palette(parts):
    paint = {p.id: p.paint for p in parts.values()}
    ground, road = paint.get("ground", "#6DA544"), paint.get("road", "#C9A066")
    leaf, camp, gate = paint.get("border", "#3F8A3A"), paint.get("camp", "#A5342B"), paint.get("gate", "#9AA3B5")
    result = {
        GOLD: ("#F8B94B", 0.5, 0.36),
        STEEL: ("#A9BCCB", 0.6, 0.32),
        "grass": (ground, 0.0, 0.95),
        "grass_light": (shade(ground, 1.13), 0.0, 0.95),
        "grass_dark": (shade(ground, 0.84), 0.0, 0.95),
        "blade": (shade(ground, 1.24), 0.0, 0.9),
        "road": (road, 0.0, 0.95),
        "road_light": (shade(road, 1.1), 0.0, 0.95),
        "road_dark": (shade(road, 0.9), 0.0, 0.95),
        "road_edge": (shade(road, 0.62), 0.0, 0.95),
        "leaf": (leaf, 0.0, 0.85),
        "leaf_light": (shade(leaf, 1.18), 0.0, 0.85),
        "leaf_dark": (shade(leaf, 0.72), 0.0, 0.88),
        "bark": ("#6B4630", 0.0, 0.9),
        "rock": ("#8E97A3", 0.0, 0.85),
        "rock_light": ("#B4BCC6", 0.0, 0.8),
        "petal": ("#FFF4DC", 0.0, 0.7),
        "petal_warm": ("#FFC94F", 0.0, 0.7),
        "petal_cool": ("#8FB6FF", 0.0, 0.7),
        "ash": ("#6B5A48", 0.0, 0.95),
        "canvas": (camp, 0.0, 0.85),
        "canvas_dark": (shade(camp, 0.62), 0.0, 0.88),
        "stone": (gate, 0.0, 0.82),
        "stone_light": (shade(gate, 1.3), 0.0, 0.78),
        "stone_dark": (shade(gate, 0.68), 0.0, 0.86),
        "mortar": (shade(gate, 0.45), 0.0, 0.9),
        "roof": ("#2F62C9", 0.05, 0.5),
        "roof_dark": ("#23489A", 0.05, 0.55),
        "ink": ("#181328", 0.0, 0.7),
        "flame": ("#FFD24A", 0.0, 0.4, 1.8),
    }
    result.update(finishes("#8A5A34", "#8A5A34"))
    return result


def _patch(g, mat, x, z, size, height, rng, sides=14, rough=0.18):
    """A flat irregular blot of colour. Stacked by height, so blots never fight for the same depth."""
    a, b = size
    turn = rng.uniform(0, 2 * pi)
    radius = 1 + rough * rng.uniform(-1, 1, sides)
    points = [(x, height, z)]
    for i in range(sides):
        t = 2 * pi * i / sides
        px, pz = a * radius[i] * sin(t), b * radius[i] * cos(t)
        points.append((x + cos(turn) * px + sin(turn) * pz, height, z - sin(turn) * px + cos(turn) * pz))
    g.surface(mat, points, [(0, 1 + i, 1 + (i + 1) % sides) for i in range(sides)])


def _rock(g, x, z, r, rng, mat="rock"):
    spin = _ry(rng.uniform(0, 2 * pi))
    g.orb(mat, (x, 0.25 * r, z), (r, 0.75 * r, 0.8 * r), spin, 7, False)
    g.orb("rock_light", (x - 0.1 * r, 0.62 * r, z + 0.1 * r), (0.6 * r, 0.42 * r, 0.5 * r), spin, 6, False)


def _tuft(g, x, z, r, rng):
    for i in range(4):
        a = rng.uniform(0, 2 * pi)
        lean = 0.45 * r
        g.bar("blade" if i % 2 else "grass_light", (x + 0.12 * r * sin(a), 0, z + 0.12 * r * cos(a)),
              (x + lean * sin(a), r * rng.uniform(0.7, 1.1), z + lean * cos(a)), 0.13 * r, 0, 4)


def _flower(g, x, z, r, mat):
    g.bar("leaf", (x, 0, z), (x, 1.6 * r, z), 0.2 * r, sides=4)
    for i in range(5):
        a = 2 * pi * i / 5
        g.orb(mat, (x + 0.75 * r * sin(a), 1.7 * r, z + 0.75 * r * cos(a)), (0.55 * r, 0.25 * r, 0.55 * r), sides=6, smooth=False)
    g.orb("petal_warm" if mat != "petal_warm" else "petal", (x, 1.85 * r, z), (0.42 * r, 0.3 * r, 0.42 * r), sides=6)


def _pine(g, x, z, h, rng):
    g.bar("bark", (x, 0, z), (x, 0.3 * h, z), 0.055 * h, 0.045 * h, 7)
    twist = rng.uniform(0, 1)
    for i, (low, high, r) in enumerate(((0.16, 0.56, 0.27), (0.38, 0.76, 0.21), (0.6, 1.0, 0.145))):
        g.rings("leaf_dark" if i == 0 else "leaf" if i == 1 else "leaf_light", (x, 0, z),
                [(low * h - 0.03 * h, 0.72 * r * h, 0.72 * r * h), (low * h, r * h, r * h), (high * h, 0, 0)], 9, twist=twist + i)


def _oak(g, x, z, h, rng):
    g.bar("bark", (x, 0, z), (x + 0.04 * h, 0.5 * h, z), 0.075 * h, 0.05 * h, 7)
    for i in range(5):
        a = 2 * pi * i / 5 + rng.uniform(0, 1)
        g.orb("leaf_dark" if i % 2 else "leaf", (x + 0.2 * h * sin(a), 0.6 * h, z + 0.2 * h * cos(a)), (0.21 * h, 0.18 * h, 0.21 * h), _ry(a), 8, False)
    g.orb("leaf_light", (x, 0.79 * h, z + 0.03 * h), (0.27 * h, 0.21 * h, 0.27 * h), _ry(rng.uniform(0, 2)), 9, False)


def _bush(g, x, z, r, rng):
    for i in range(3):
        a = 2 * pi * i / 3 + rng.uniform(0, 1)
        g.orb(("leaf", "leaf_dark", "leaf_light")[i], (x + 0.45 * r * sin(a), 0.42 * r, z + 0.45 * r * cos(a)), (0.62 * r, 0.55 * r, 0.62 * r), _ry(a), 7, False)


def _fire(g, x, y, z, r):
    """Three tongues around a bright core."""
    for i in range(3):
        a = 2 * pi * i / 3 + 0.4
        cx, cz = x + 0.4 * r * sin(a), z + 0.4 * r * cos(a)
        g.rings("ember", (cx, y, cz), [(0, 0.35 * r, 0.35 * r), (0.5 * r, 0.42 * r, 0.42 * r), (1.5 * r, 0, 0, 0.18 * r * sin(3 * a), 0)], 6)
    g.rings("flame", (x, y, z), [(0, 0.3 * r, 0.3 * r), (0.6 * r, 0.42 * r, 0.42 * r), (2.0 * r, 0, 0)], 6)


def _torch(g, x, z, h):
    g.bar("timber_dark", (x, 0, z), (x, h, z), 0.05, 0.045, 7)
    g.rings("soot", (x, h, z), [(-0.06, 0.05, 0.05), (0.1, 0.11, 0.11)], 7)
    _fire(g, x, h + 0.06, z, 0.12)


def _banner(g, x, z, h, cloth, width=0.42):
    g.bar("timber_dark", (x, 0, z), (x, h, z), 0.035, sides=7)
    g.orb(GOLD, (x, h + 0.03, z), (0.055, 0.055, 0.055), sides=8, smooth=False)
    g.bar("timber_dark", (x - 0.55 * width, 0.93 * h, z), (x + 0.55 * width, 0.93 * h, z), 0.022, sides=6)
    top, low = 0.92 * h, 0.44 * h
    for s, depth in ((1, 0.03), (-1, -0.03)):
        shape = [(x - width / 2, top, z + depth), (x + width / 2, top, z + depth), (x + width / 2, low + 0.12, z + depth + 0.05), (x, low, z + depth + 0.03), (x - width / 2, low + 0.12, z + depth - 0.02)]
        faces = [(0, 4, 3), (0, 3, 2), (0, 2, 1)]
        g.surface(cloth, shape, faces if s > 0 else [f[::-1] for f in faces])
    g.rim(GOLD, (x, 0.5 * (top + low) + 0.06, z + 0.045), (0.11, 0.11), 0.02, FRONT, 4)


def _road_half(z):
    """Half width of the road. It narrows and wanders a little with distance."""
    return 2.35 + 0.18 * sin(0.45 * z) + 0.1 * sin(1.3 * z + 1)


def _ground(g, rng):
    x, z = HALF_WIDTH, HALF_LENGTH
    g.surface("grass", [(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)], [(0, 2, 1), (0, 3, 2)])
    for i in range(110):
        side = rng.choice((-1, 1))
        _patch(g, ("grass_light", "grass_dark")[i % 2], side * rng.uniform(2.2, 5.6), rng.uniform(-z, z),
               (rng.uniform(0.35, 1.1), rng.uniform(0.4, 1.3)), 0.002 + 0.0002 * i, rng)


def _road(g, rng):
    lines = np.linspace(-HALF_LENGTH, HALF_LENGTH, 90)
    for mat, grow, height in (("road_edge", 0.16, 0.03), ("road", 0.0, 0.04)):
        points, faces = [], []
        for j, z in enumerate(lines):
            jag = 0.09 * sin(5.1 * z) + 0.05 * sin(11.7 * z)
            w = _road_half(z) + grow
            points += [(-w - jag, height, z), (w + 0.09 * sin(4.3 * z + 2), height, z)]
            if j:
                k = 2 * j
                faces += [(k - 2, k, k + 1), (k - 2, k + 1, k - 1)]
        g.surface(mat, points, faces)
    for i in range(120):
        z = rng.uniform(-HALF_LENGTH, HALF_LENGTH)
        x = rng.uniform(-0.8, 0.8) * _road_half(z)
        _patch(g, ("road_light", "road_dark", "road_light")[i % 3], x, z, (rng.uniform(0.2, 0.75), rng.uniform(0.3, 1.1)), 0.043 + 0.0002 * i, rng, 18, 0.12)
    for _ in range(70):
        z = rng.uniform(-HALF_LENGTH, HALF_LENGTH)
        x = rng.choice((-1, 1)) * _road_half(z) * rng.uniform(0.55, 1.02)
        r = rng.uniform(0.035, 0.09)
        g.orb(("rock", "rock_light", "road_dark")[rng.integers(3)], (x, 0.05, z), (r, 0.6 * r, 0.9 * r), _ry(rng.uniform(0, 3)), 6, False)


def _border(g, rng):
    for side in (-1, 1):
        z = -HALF_LENGTH + 0.6
        while z < HALF_LENGTH:
            # Trees thin out towards the near end, where they would stand in front of the action.
            near = (z + HALF_LENGTH) / (2 * HALF_LENGTH)
            h = rng.uniform(1.9, 3.0) * (1 - 0.28 * near)
            x = side * rng.uniform(3.2, 4.7)
            (_pine if rng.random() < 0.62 else _oak)(g, x, z, h, rng)
            z += rng.uniform(0.75, 1.35) * (1 + 0.7 * near)
        for _ in range(16):
            _bush(g, side * rng.uniform(2.75, 4.0), rng.uniform(-HALF_LENGTH, HALF_LENGTH), rng.uniform(0.22, 0.42), rng)
        for _ in range(13):
            z = rng.uniform(-HALF_LENGTH, HALF_LENGTH)
            _rock(g, side * (_road_half(z) + rng.uniform(0.22, 0.9)), z, rng.uniform(0.12, 0.34), rng)
        for _ in range(75):
            z = rng.uniform(-HALF_LENGTH, HALF_LENGTH)
            _tuft(g, side * (_road_half(z) + rng.uniform(0.02, 2.0)), z, rng.uniform(0.13, 0.27), rng)
        for i in range(26):
            z = rng.uniform(-HALF_LENGTH, HALF_LENGTH)
            _flower(g, side * (_road_half(z) + rng.uniform(0.2, 1.6)), z, rng.uniform(0.05, 0.085), ("petal", "petal_warm", "petal_cool")[i % 3])
        # A broken fence follows the road on one stretch of each side.
        start = -5.5 if side < 0 else 0.5
        posts = [(side * (_road_half(start + 1.15 * i) + 0.42), start + 1.15 * i) for i in range(5)]
        for x, z in posts:
            g.bar("timber", (x, 0, z), (x + 0.03 * side, 0.62, z), 0.065, 0.055, 6)
        for (xa, za), (xb, zb) in pairwise(posts[:-1]):
            for y in (0.26, 0.46):
                g.bar("timber_dark", (xa, y, za), (xb, y + 0.03 * side, zb), 0.035, sides=5)
        for z in (-9.0, -1.4, 6.0):
            _torch(g, side * (_road_half(z) + 0.2), z, 1.05)


def _camp(g, rng):
    far = -HALF_LENGTH
    for i in range(26):
        _patch(g, ("ash", "road_dark")[i % 2], rng.uniform(-3.6, 3.6), rng.uniform(far, far + 6.5), (rng.uniform(0.4, 1.1), rng.uniform(0.4, 1.4)), 0.07 + 0.0003 * i, rng)
    for side in (-1, 1):
        # Sharpened logs lean over the road and leave a gap for the attackers.
        for i in range(8):
            x = side * (2.05 + 0.3 * i)
            z = far + 7.6 - 0.12 * i
            h = 1.35 + 0.16 * sin(2.3 * i)
            g.rings("timber" if i % 2 else "timber_dark", (x, 0, z), [(0, 0.145, 0.145), (h, 0.13, 0.13), (h + 0.3, 0, 0)], 7, _ry(i))
        for y in (0.45, 1.05):
            g.bar("bandage", (side * 1.95, y, far + 7.77), (side * 4.3, y + 0.04, far + 6.95), 0.05, sides=6)
        g.rings("bone", (side * 2.05, 1.78, far + 7.66), [(-0.13, 0.075, 0.07), (-0.02, 0.13, 0.13), (0.09, 0.12, 0.12), (0.16, 0, 0)], 10, None, True)
        for e in (-1, 1):
            g.orb("ink", (side * 2.05 + 0.05 * e, 1.76, far + 7.78), (0.032, 0.036, 0.02), sides=8)
            _horn(g, [(side * 2.05 + 0.1 * e, 1.84, far + 7.64), (side * 2.05 + 0.23 * e, 1.92, far + 7.64), (side * 2.05 + 0.27 * e, 2.08, far + 7.64)], [0.045, 0.035, 0.002], "bone", 8)
        _banner(g, side * 2.95, far + 8.0, 2.35, "canvas", 0.6)
        # Tents
        for x, z, r in ((side * 3.3, far + 5.0, 1.15), (side * 2.5, far + 2.6, 1.0)):
            g.rings("canvas", (x, 0, z), [(0, r, 0.9 * r), (0.55 * r, 0.62 * r, 0.56 * r), (1.45 * r, 0.05, 0.05)], 9, twist=0.35)
            g.rim("canvas_dark", (x, 0.55 * r, z), (0.65 * r, 0.59 * r), 0.07, sides=9)
            g.surface("ink", [(x - 0.26 * r, 0.0, z + 0.93 * r), (x + 0.26 * r, 0.0, z + 0.93 * r), (x, 0.72 * r, z + 0.6 * r)], [(0, 1, 2)])
            for a in (-0.35, 0.35):
                g.bar("timber_dark", (x, 1.35 * r, z), (x + a * r, 1.75 * r, z), 0.03, sides=5)
        _torch(g, side * 1.75, far + 8.4, 1.3)
    g.rim("rock", (0, 0.06, far + 4.1), (0.55, 0.55), 0.16, sides=9)
    for a in (0.3, 1.3, 2.4):
        g.bar("timber_dark", (0.5 * sin(a), 0.1, far + 4.1 + 0.5 * cos(a)), (-0.35 * sin(a), 0.32, far + 4.1 - 0.35 * cos(a)), 0.075, sides=6)
    _fire(g, 0, 0.16, far + 4.1, 0.42)


# Gatehouse. The defenders' side faces +Z, with the base of the wall on the origin.

TOWER, WALL_TOP, DOOR = 2.72, 1.15, 1.02


def _course(g, box, rng, skip=()):
    """Bonded stone blocks on the front of a wall between x0 and x1, up to a height."""
    x0, x1, height, z = box
    rows = max(2, round(height / 0.21))
    step = height / rows
    for j in range(rows):
        x = x0 - (0.17 if j % 2 else 0.0)
        while x < x1 - 0.02:
            w = 0.36 + 0.07 * sin(3.1 * j + 7.7 * x)
            a, b = max(x0, x), min(x1, x + w)
            x += w
            if b - a < 0.05 or any(cx - r < (a + b) / 2 < cx + r and abs((j + 0.5) * step - cy) < r for cx, cy, r in skip):
                continue
            mat = ("stone", "stone", "stone_light", "stone_dark")[rng.integers(4)]
            _block(g, mat, (a + 0.012, b - 0.012), (j * step + 0.012, (j + 1) * step - 0.012), (z - 0.03, z + 0.035 + 0.015 * rng.random()))


def _block(g, mat, x, y, z, bevel=0.018):
    (x0, x1), (y0, y1), (z0, z1) = x, y, z
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    hx, hy, hz = (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2
    b = min(bevel, 0.45 * hx, 0.45 * hy, 0.45 * hz)
    r2 = 2**0.5
    g.rings(mat, (cx, cy, cz), [(-hy, (hx - b) * r2, (hz - b) * r2), (-hy + b, hx * r2, hz * r2), (hy - b, hx * r2, hz * r2), (hy, (hx - b) * r2, (hz - b) * r2)], 4, twist=pi / 4)


def _merlons(g, x0, x1, z, rng, missing=()):
    count = max(1, round((x1 - x0) / 0.46))
    w = (x1 - x0) / count
    for i in range(count):
        a = x0 + i * w
        if any(abs(a + w / 2 - m) < 0.6 * w for m in missing):
            _block(g, "stone_dark", (a + 0.05, a + 0.6 * w), (WALL_TOP, WALL_TOP + 0.1), (z - 0.1, z + 0.1))
            continue
        _block(g, "stone_light" if i % 2 else "stone", (a + 0.045, a + w - 0.045), (WALL_TOP, WALL_TOP + 0.34), (z - 0.12, z + 0.12), 0.03)


def _tower(g, s, state, rng):
    x, r, h = s * TOWER, 0.74, 1.95
    g.rings("mortar", (x, 0, 0), [(0, 1.04 * r, 1.04 * r), (h, 0.93 * r, 0.93 * r)], 18)
    rows = 9
    for j in range(rows):
        radius = r * (1.06 - 0.1 * j / rows)
        for i in range(12):
            t = 2 * pi * (i + 0.5 * (j % 2)) / 12
            # Only the visible half has separate blocks.
            if cos(t) < -0.35:
                continue
            y0, y1 = h * j / rows + 0.012, h * (j + 1) / rows - 0.012
            mat = ("stone", "stone", "stone_light", "stone_dark")[rng.integers(4)]
            wide = 0.93 * pi * radius / 12
            g.rings(mat, (x + 0.955 * radius * sin(t), 0, 0.955 * radius * cos(t)),
                    [(y0, wide * 2**0.5, 0.06), (y1, wide * 2**0.5, 0.06)], 4, _ry(t), twist=pi / 4)
    g.rim("stone_light", (x, h + 0.02, 0), (1.14 * r, 1.14 * r), 0.15, sides=18)
    # A lit window with a gilt sill.
    g.rim(GOLD, (x, 1.12, 1.05 * r), (0.15, 0.21), 0.09, FRONT, 12)
    g.orb("flame" if state != "destroyed" else "ink", (x, 1.12, 1.08 * r), (0.11, 0.17, 0.045), sides=12)
    if state == "destroyed" and s > 0:
        # This roof has burnt away and left its rafters.
        for i in range(9):
            t = 2 * pi * i / 9
            _block(g, "stone", (x + 0.68 * r * sin(t) - 0.1, x + 0.68 * r * sin(t) + 0.1), (h + 0.05, h + 0.14 + 0.24 * (i % 3) / 2), (0.68 * r * cos(t) - 0.1, 0.68 * r * cos(t) + 0.1))
        for i in range(5):
            t = 2 * pi * i / 5
            g.bar("timber_dark", (x + 0.75 * r * sin(t), h + 0.05, 0.75 * r * cos(t)), (x + 0.2 * r * sin(t + 0.4), h + 0.55 + 0.12 * (i % 2), 0.2 * r * cos(t + 0.4)), 0.045, 0.02, 5)
        _fire(g, x, h + 0.08, 0.1, 0.3)
        return
    g.rings("roof_dark", (x, h, 0), [(0.05, 1.3 * r, 1.3 * r), (0.13, 1.34 * r, 1.34 * r), (0.62, 0.72 * r, 0.72 * r)], 12)
    g.rings("roof", (x, h, 0), [(0.56, 0.84 * r, 0.84 * r), (0.62, 0.86 * r, 0.86 * r), (1.38, 0.03, 0.03)], 12)
    g.rim(GOLD, (x, h + 0.11, 0), (1.365 * r, 1.365 * r), 0.05, sides=12)
    g.bar(GOLD, (x, h + 1.3, 0), (x, h + 1.72, 0), 0.028, 0.018, 6)
    g.orb(GOLD, (x, h + 1.42, 0), (0.07, 0.07, 0.07), sides=8, smooth=False)
    flag = [(x, h + 1.7, 0.02), (x, h + 1.48, 0.02), (x - s * 0.42, h + 1.56, 0.08)]
    g.surface("roof", flag, [(0, 1, 2)] if s < 0 else [(0, 2, 1)])
    g.surface("roof", [np.subtract(p, (0, 0, 0.02)) for p in flag], [(0, 2, 1)] if s < 0 else [(0, 1, 2)])
    if state != "intact" and s < 0:
        for y, a in ((h + 0.35, 0.3), (h + 0.78, -0.25)):
            _patch_up(g, x + a, y, 0.97 * r - 0.65 * (y - h) * r, 0.13)


def _patch_up(g, x, y, z, r):
    """A burnt hole in a roof."""
    g.orb("ink", (x, y, z), (r, 0.8 * r, 0.09), rx(-0.7), 7, False)
    g.orb("ember", (x, y - 0.02, z + 0.02), (0.5 * r, 0.4 * r, 0.09), rx(-0.7), 7, False)


def _crack(g, points, z, width=0.022):
    _path(g, "ink", [(x, y, z) for x, y in points], width, 5)


def _gate(g, state, rng):
    broken = state == "destroyed"
    hurt = state != "intact"
    for s in (-1, 1):
        x0, x1 = (DOOR + 0.2, TOWER - 0.5) if s > 0 else (-TOWER + 0.5, -DOOR - 0.2)
        _block(g, "mortar", (x0 - 0.02, x1 + 0.02), (0, WALL_TOP - 0.01), (-0.42, 0.3), 0.004)
        _course(g, (x0, x1, WALL_TOP - 0.05, 0.31), rng, [(s * 1.75, 0.45, 0.2)] if hurt and s > 0 else ())
        # The walk behind the battlements
        _block(g, "stone_light", (x0 - 0.04, x1 + 0.04), (WALL_TOP - 0.06, WALL_TOP + 0.02), (-0.5, 0.42), 0.02)
        _merlons(g, x0, x1, -0.4, rng, ((s * 1.5,) if hurt and s < 0 else ()) + ((s * 1.9,) if broken else ()))
        _tower(g, s, state, rng)
        # Door posts
        p = s * (DOOR + 0.1)
        tall = 1.5 if not (broken and s > 0) else 0.95
        for i in range(round(tall / 0.25)):
            wide = 0.17 if i % 2 else 0.2
            _block(g, "stone_light" if i % 2 else "stone", (p - wide, p + wide), (0.25 * i, 0.25 * i + 0.24), (-0.36, 0.4), 0.03)
        if tall > 1.2:
            _torch_arm(g, p, 1.02, 0.42)
        if hurt:
            _crack(g, [(s * 1.35, 0.95), (s * 1.42, 0.74), (s * 1.33, 0.6), (s * 1.45, 0.38), (s * 1.4, 0.2)], 0.36)
    # Lintel with the crest
    if not broken:
        _block(g, "timber_dark", (-DOOR - 0.34, DOOR + 0.34), (1.5, 1.68), (-0.3, 0.42), 0.03)
        for x in (-0.8, 0.8):
            g.rim(GOLD, (x, 1.59, 0.42), (0.05, 0.05), 0.03, FRONT, 8)
        for depth, r, mat in ((0.44, 0.27, GOLD), (0.47, 0.225, "roof"), (0.49, 0.1, GOLD)):
            g.rim(mat, (0, 1.62, depth), (r, r), 0.05, FRONT, 6 if r > 0.2 else 4)
    else:
        g.bar("timber_dark", (-DOOR - 0.3, 1.55, 0.05), (0.15, 1.12, 0.12), 0.09, 0.08, 6)
        g.bar("timber_dark", (0.55, 0.12, 0.55), (1.45, 0.3, 0.95), 0.09, 0.08, 6)
    # Two leaves of planks, seen from the side with the braces
    boards = np.linspace(-DOOR, DOOR, 11)
    for i, (a, b) in enumerate(pairwise(boards)):
        top = 1.46
        if state == "damaged" and i in (3, 6):
            top = 0.85 if i == 3 else 1.1
        if broken:
            top = (1.32, 1.05, 0.5, 0, 0, 0, 0, 0.28, 0.72, 0.4)[i]
            if not top:
                continue
        mat = "timber" if i % 2 else "timber_dark"
        if state == "damaged" and i == 7:
            _block(g, mat, (a + 0.01, b - 0.01), (0, 0.5), (-0.05, 0.05))
            _block(g, mat, (a + 0.01, b - 0.01), (0.86, top), (-0.05, 0.05))
            continue
        _block(g, mat, (a + 0.01, b - 0.01), (0, top), (-0.05, 0.05))
        if hurt and top < 1.4:
            for k in (0.3, 0.7):
                px = a + k * (b - a)
                g.bar(mat, (px, top - 0.04, 0), (px + 0.02, top + 0.14, 0), 0.045, 0, 4)
    if not broken:
        for s in (-1, 1):
            for y in (0.3, 1.14):
                _block(g, "soot", (s * 0.52 - 0.45, s * 0.52 + 0.45), (y - 0.055, y + 0.055), (0.05, 0.095))
                for x in (0.16, 0.42, 0.68, 0.9):
                    g.orb(STEEL, (s * x, y, 0.1), (0.025, 0.025, 0.018), sides=6)
            g.bar("timber", (s * 0.1, 0.36, 0.08), (s * 0.93, 1.08, 0.08), 0.05, sides=5)
        # The bar that holds the gate shut
        split = state == "damaged"
        g.bar("timber", (-0.88, 0.72, 0.15), (0.88 if not split else 0.05, 0.72 if not split else 0.66, 0.15), 0.075, sides=6)
        if split:
            g.bar("timber", (0.9, 0.74, 0.15), (0.2, 0.5, 0.24), 0.075, 0.05, 6)
        for x in (-0.62, 0.62):
            g.rim(GOLD, (x, 0.72, 0.15), (0.1, 0.1), 0.07, rz(pi / 2), 8)
    if state == "damaged":
        _fire(g, 0.42, 0.86, 0.1, 0.13)
        _fire(g, -1.62, WALL_TOP + 0.03, -0.1, 0.14)
        for _ in range(9):
            _rock(g, rng.uniform(-1.9, 1.9), rng.uniform(0.55, 1.0), rng.uniform(0.05, 0.12), rng, "stone")
    if broken:
        for x, y, z, r in ((-0.62, 0.0, 0.3, 0.28), (0.72, 0.1, 0.25, 0.32), (-1.7, WALL_TOP, -0.05, 0.22), (1.75, 0.0, 0.62, 0.22)):
            _fire(g, x, y, z, r)
        for _ in range(26):
            _rock(g, rng.uniform(-2.1, 2.1), rng.uniform(-0.2, 1.25), rng.uniform(0.07, 0.2), rng, ("stone", "stone_dark")[rng.integers(2)])
        for _ in range(9):
            x, z, a = rng.uniform(-1.1, 1.1), rng.uniform(0.1, 1.2), rng.uniform(0, pi)
            g.bar("timber" if rng.random() < 0.5 else "timber_dark", (x, 0.06, z), (x + 0.5 * cos(a), 0.1 + 0.12 * rng.random(), z + 0.5 * sin(a)), 0.055, 0.04, 4)


def _torch_arm(g, x, y, z):
    g.bar("soot", (x, y, z - 0.05), (x, y + 0.08, z + 0.13), 0.026, sides=6)
    g.rings("soot", (x, y + 0.08, z + 0.13), [(-0.05, 0.035, 0.035), (0.08, 0.085, 0.085)], 7)
    _fire(g, x, y + 0.13, z + 0.13, 0.1)


BUILDERS = {"ground": _ground, "road": _road, "border": _border, "camp": _camp}


def _laid(program) -> set[str]:
    """The surfaces that are painted into the ground of a set."""
    return {"ground", "road", *(layer.part for layer in program.layers)}


def _aside(program, piece) -> bool:
    """Whether a scan is only for the game: a sky, a land, or another surface for the ground that the game lays itself. A set has no place for them."""
    return bool(program.model and piece.scan and not piece.solid and piece.id not in _laid(program))


def checked(program):
    """The parts of a set, or the reason why this kit cannot build it."""
    program.require_unscored("diorama")
    parts = {p.id: p for p in program.parts}
    if program.phases or program.motion or program.tracks or program.anatomy:
        raise ValueError("a diorama is still and takes no phases")
    if program.reference_sha256:
        raise ValueError("this kit cannot reproduce a reference image")
    root = next(p.id for p in program.parts if p.parent is None)
    if root not in ("ground", "gate"):
        raise ValueError("a diorama starts from its ground, or from a gate on its own")
    placed = {p.part for p in [*program.places, *program.scatters]}
    drawn, laid = {p.id for p in program.parts if p.covers is not None}, _laid(program)
    for p in program.parts:
        if p.scan and not (p.solid or _aside(program, p) or p.id in laid & drawn):
            raise ValueError(f"a set has no place for the {p.scan.use} {p.id}. With a model line it leaves for the game that lays its own ground")
        # A sculpted or scanned part may be anything. The kit's own shapes are limited to its slots.
        known = p.id in SLOTS and p.shape in SLOTS[p.id] or p.id not in SLOTS and p.id in laid
        if p.kind != "static" or p.box or p.protect or not (p.solid or known or _aside(program, p)):
            raise ValueError(f"unsupported diorama part {p.id} {p.shape}")
        if p.picture and p.id not in laid & drawn:
            raise ValueError("only the ground, the road and what a lay line puts on them take a picture, as a surface")
        if p.id in placed and not p.solid:
            raise ValueError(f"{p.id} has a fixed place in the kit; only sculpted and scanned parts can be placed")
    if "road" in parts and ("road" in drawn) != ("ground" in drawn):
        raise ValueError("paint both the ground and the road, or neither")
    if (program.size or program.path or program.layers) and "ground" not in drawn:
        raise ValueError("only a drawn ground has a size, a path and patches of its own. The kit's meadow is 12 by 38 metres with a straight road")
    if program.path and "road" not in parts:
        raise ValueError("a path needs a road to paint along it")
    if program.path:
        wide, long = (program.size.width / 2, program.size.length / 2) if program.size else (HALF_WIDTH, HALF_LENGTH)
        if any(abs(spot.x) > wide or abs(spot.z) > long for spot in program.path.points):
            raise ValueError(f"the path leaves the ground, which reaches {wide:g} m to the sides and {long:g} m to the ends")
    return parts


def preview(program: Program, art=None):
    parts = checked(program)
    generated = [p.id for p in program.parts if p.made and not _aside(program, p)]
    if generated and art is None:
        raise ValueError(f"run program sculpt and pass its folder with --art for {', '.join(generated)}")
    scene = Scene(program, palette(parts))
    scene.doc["asset"]["extras"]["kit"] = "diorama-v1"
    seed = int.from_bytes(hashlib.sha256(program.asset.encode()).digest()[:4], "little")
    root = next(p for p in program.parts if p.parent is None)
    half = (program.size.width / 2, program.size.length / 2) if program.size else (HALF_WIDTH, HALF_LENGTH)

    def stream(name):
        # Each part has its own, so adding one leaves the others where they were.
        order = list(SLOTS).index(name) if name in SLOTS else int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        return np.random.default_rng([seed, order])

    if generated:
        from .scenery import Road, extents, ground_picture, painted, set_piece, textured_ground

        sizes, road = extents(program, art), Road(half, _road_half, program.path)
        coats = painted(program, art, lambda: ground_picture(art, parts, road, stream("ground"), program.layers))
    generated = []
    for p in sorted(program.parts, key=lambda p: p.parent is not None):
        if _aside(program, p):
            continue
        rng, parent = stream(p.id), None if p is root else root.id
        if p.solid:
            generated.append(set_piece(scene, program, p, parent, coats.get(p.id), road, rng, sizes, art))
            continue
        g = scene.node(p.id, p.id, parent)
        if p.covers is not None:
            # The road is painted into the ground.
            if p.id == "ground":
                textured_ground(scene, p.id, coats[p.id], half)
        elif p.id == "gate":
            _gate(g, p.shape, rng)
        else:
            BUILDERS[p.id](g, rng)
    scene.meshes()
    data = scene.pack()
    decoded, binary = _unpack_glb(data)
    if decoded != scene.doc or binary != scene.binary:
        raise ValueError("failed to recover diorama GLB")
    report = {
        "revision": program.revision,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "status": "unreviewed preview",
        "kit": "diorama-v1",
        "parts": dict(scene.bindings),
        "intervals": [],
        "clip": None,
        "triangles": sum(decoded["accessors"][p["indices"]]["count"] // 3 for m in decoded["meshes"] for p in m["primitives"]),
    }
    return data, {**report, "generated": generated} if generated else report
