"""Compile one chunky object for an icon, a pickup or a projectile.

Every shape faces +Z, is centred on the origin and is about a metre across, so a single camera frames them all.
"""

from __future__ import annotations

import hashlib
from math import cos, pi, sin

import numpy as np

from .armour import FRONT, GOLD, STEEL
from .folk import shade
from .kit_mesh import Scene, axis, rz
from .program import Piece, Program
from .timing import _unpack_glb


def palette(paint):
    return {
        GOLD: ("#F8B94B", 0.45, 0.36),
        STEEL: ("#C3D2E0", 0.45, 0.32),
        "paint": (paint, 0.0, 0.42, 0.18),
        "paint_light": (shade(paint, 1.45), 0.0, 0.36, 0.3),
        "paint_dark": (shade(paint, 0.55), 0.0, 0.5),
        "core": ("#FFF1B0", 0.0, 0.4, 0.9),
        "flame": ("#FFC233", 0.0, 0.4, 0.75),
        "ember": ("#FF7A1F", 0.0, 0.45, 0.6),
        "coal": ("#D93A1C", 0.0, 0.5, 0.35),
        "rock": ("#5A4A52", 0.0, 0.85),
        "rock_light": ("#85727A", 0.0, 0.8),
        "timber": ("#9A643A", 0.0, 0.7),
        "leather": ("#5C3522", 0.0, 0.8),
        "feather": ("#E5483A", 0.0, 0.7),
    }


def _slab(g, mat, outline, z, bevel=0.03):
    """Extrude a convex outline, listed anticlockwise from the front, with a bevelled front edge."""
    back, front = z
    p = np.array(outline, dtype=float)
    middle = p.mean(0)
    inner = middle + (p - middle) * (1 - bevel / np.linalg.norm(p - middle, axis=1).min())
    n = len(p)
    points = [(*q, back) for q in p] + [(*q, front - bevel) for q in p] + [(*q, front) for q in inner]
    faces = [(0, i + 1, i) for i in range(1, n - 1)] + [(2 * n, 2 * n + i, 2 * n + i + 1) for i in range(1, n - 1)]
    for row in (0, n):
        for i in range(n):
            a, b = row + i, row + (i + 1) % n
            faces += [(a, b, b + n), (a, b + n, a + n)]
    g.surface(mat, points, faces)


def _tongue(g, mat, base, tip, r, bend=0.0, sides=8, flat=0.8):
    """A flame that swells near its base and curls to a point."""
    base, tip = np.array(base, dtype=float), np.array(tip, dtype=float)
    h = np.linalg.norm(tip - base)
    side = [(0.0, 0.45, 0.0), (0.16, 0.92, 0.0), (0.34, 1.0, 0.05), (0.56, 0.72, 0.22), (0.78, 0.36, 0.62), (1.0, 0.0, 1.0)]
    g.rings(mat, base, [(t * h, k * r, k * r * flat, c * bend, 0) for t, k, c in side], sides, axis(tip - base), True)


def _ember(g):
    _tongue(g, "coal", (0, -0.46, 0), (0.04, 0.5, 0), 0.31, 0.1, 7, 0.7)
    _tongue(g, "ember", (0.07, -0.44, 0.08), (0.02, 0.34, 0.1), 0.24, -0.06, 7, 0.7)
    _tongue(g, "flame", (-0.01, -0.42, 0.18), (0.02, 0.12, 0.2), 0.165, 0.04, 7, 0.65)
    _tongue(g, "core", (0.01, -0.38, 0.27), (0.02, -0.06, 0.28), 0.085, 0.0, 7, 0.6)
    _tongue(g, "ember", (-0.22, -0.34, 0.0), (-0.33, 0.14, 0), 0.12, -0.05, 7)
    _tongue(g, "ember", (0.24, -0.34, 0.0), (0.36, 0.02, 0), 0.1, 0.05, 7)


def _trail(g, centre, r, tips):
    for mat, (x, y), k, lift in tips:
        _tongue(g, mat, (centre[0], centre[1], lift), (x, y, lift), k * r, 0.04, 8)


def _fireball(g):
    c = (-0.13, -0.13)
    _trail(g, c, 0.32, (("coal", (0.47, 0.47), 1.0, -0.12), ("coal", (0.18, 0.46), 0.75, -0.1), ("coal", (0.46, 0.16), 0.75, -0.1),
                        ("ember", (0.36, 0.36), 0.8, 0.0), ("ember", (0.06, 0.36), 0.5, 0.02), ("ember", (0.36, 0.05), 0.5, 0.02)))
    g.orb("ember", (*c, 0), (0.33, 0.33, 0.33), sides=18)
    g.orb("flame", (c[0] - 0.03, c[1] - 0.03, 0.12), (0.25, 0.25, 0.25), sides=18)
    g.orb("core", (c[0] - 0.06, c[1] - 0.05, 0.25), (0.14, 0.14, 0.14), sides=14)


def _meteor(g):
    c = (-0.15, -0.17)
    _trail(g, c, 0.3, (("coal", (0.48, 0.48), 1.1, -0.14), ("ember", (0.3, 0.46), 0.8, -0.08), ("ember", (0.46, 0.28), 0.8, -0.08), ("flame", (0.32, 0.32), 0.72, 0.02)))
    g.orb("rock", (*c, 0.02), (0.3, 0.28, 0.29), rz(0.4), 8, False)
    g.orb("rock_light", (c[0] - 0.07, c[1] + 0.06, 0.12), (0.19, 0.17, 0.18), rz(1.1), 7, False)
    for x, y, r in ((-0.13, -0.12, 0.05), (0.1, -0.08, 0.065), (0.04, 0.13, 0.05), (-0.02, -0.19, 0.04)):
        g.orb("flame", (c[0] + x, c[1] + y, 0.02 + (0.082 - x * x - y * y) ** 0.5), (r, 0.8 * r, 0.035), sides=8, smooth=False)


def _bolt(g):
    # Two leaning halves that overlap at the waist.
    upper = [(-0.27, -0.06), (0.06, -0.06), (0.24, 0.5), (-0.1, 0.5)]
    lower = [(-0.16, -0.5), (0.3, 0.09), (0.02, 0.09), (-0.04, 0.06)]
    for mat, grow, z in (("paint_dark", 1.0, (-0.1, 0.06)), ("paint", 0.8, (0.05, 0.11)), ("paint_light", 0.46, (0.1, 0.15))):
        for half in (upper, lower):
            p = np.array(half)
            _slab(g, mat, p.mean(0) + (p - p.mean(0)) * grow, z, 0.02)


def _shaft(g, tail, head, r=0.03):
    """A thick arrow between two points, with a steel head and red feathers."""
    tail, head = np.array(tail, dtype=float), np.array(head, dtype=float)
    along = (head - tail) / np.linalg.norm(head - tail)
    across = np.array([-along[1], along[0], 0])
    g.bar("timber", tail, head - along * 4 * r, r, sides=8)
    g.rings(STEEL, head - along * 5.2 * r, [(0, 1.0 * r, 1.0 * r), (0.6 * r, 3.0 * r, 1.4 * r), (5.2 * r, 0, 0)], 4, axis(along))
    g.rim(GOLD, head - along * 5.4 * r, (1.35 * r, 1.35 * r), 1.1 * r, axis(along), 8)
    for s in (-1, 1):
        a, b = tail + along * 0.4 * r, tail + along * 5.5 * r
        quad = [a + across * s * r, b + across * s * r, b - along * 1.2 * r + across * s * 3 * r, a - along * 1.6 * r + across * s * 3 * r]
        for flip in (1, -1):
            points = [q + np.array([0, 0, 0.012 * flip]) for q in quad]
            order = [(0, 1, 2), (0, 2, 3)]
            g.surface("feather", points, order if s * flip > 0 else [f[::-1] for f in order])


def _arrow(g):
    _shaft(g, (-0.44, 0, 0), (0.5, 0, 0), 0.035)


def _volley(g):
    for x, y, z in ((-0.3, 0.05, -0.05), (0.3, 0.02, -0.05), (0.0, -0.04, 0.08)):
        _shaft(g, (x + 0.09, y + 0.44, z), (x - 0.09, y - 0.44, z), 0.05)


def _gear(g):
    for i in range(8):
        a = 2 * pi * i / 8
        turn = np.array([[cos(a), -sin(a)], [sin(a), cos(a)]])
        tooth = np.array([(-0.115, 0.28), (0.115, 0.28), (0.08, 0.48), (-0.08, 0.48)]) @ turn.T
        _slab(g, "paint", tooth, (-0.09, 0.09))
    # A ring of slabs leaves a real hole for the axle.
    count = 24
    for i in range(count):
        a, b = 2 * pi * i / count, 2 * pi * (i + 1) / count
        ring = [(r * cos(t), r * sin(t)) for r, t in ((0.17, a), (0.36, a), (0.36, b), (0.17, b))]
        _slab(g, "paint", ring, (-0.11, 0.11), 0.004)
        rim = [(r * cos(t), r * sin(t)) for r, t in ((0.15, a), (0.21, a), (0.21, b), (0.15, b))]
        _slab(g, "paint_light", rim, (-0.12, 0.14), 0.004)


def _swords(g):
    for s in (-1, 1):
        d = np.array([sin(0.72 * s), cos(0.72), 0])
        at = np.array([0, -0.02, 0.05 * s])
        turn = axis(d)
        g.rings(STEEL, at - 0.2 * d, [(0, 0.062, 0.022), (0.55, 0.055, 0.02), (0.74, 0, 0)], 4, turn)
        g.bar(GOLD, at - 0.2 * d - 0.15 * turn[:, 0], at - 0.2 * d + 0.15 * turn[:, 0], 0.038, sides=8)
        g.bar("leather", at - 0.36 * d, at - 0.2 * d, 0.032, sides=8)
        g.orb(GOLD, at - 0.4 * d, (0.052, 0.052, 0.052), sides=8, smooth=False)


def _shield(g):
    outline = np.array([(-0.36, 0.34), (-0.34, 0.0), (-0.21, -0.27), (0, -0.46), (0.21, -0.27), (0.34, 0.0), (0.36, 0.34), (0, 0.44)])
    for mat, grow, z in ((GOLD, 1.0, (-0.08, 0.05)), ("paint_dark", 0.84, (0.0, 0.07)), ("paint", 0.76, (0.05, 0.1))):
        _slab(g, mat, outline * grow, z, 0.025)
    g.rim(GOLD, (0, 0.03, 0.12), (0.17, 0.17), 0.07, FRONT, 6)
    g.rim("paint_light", (0, 0.03, 0.15), (0.11, 0.11), 0.06, FRONT, 6)


SHAPES = {
    "ember": _ember,
    "fireball": _fireball,
    "meteor": _meteor,
    "bolt": _bolt,
    "arrow": _arrow,
    "volley": _volley,
    "gear": _gear,
    "swords": _swords,
    "shield": _shield,
}


def checked(program: Program) -> Piece:
    """The one part of an emblem, or the reason why this kit cannot build it."""
    program.require_unscored("emblem")
    if program.phases or program.motion or program.tracks or program.anatomy:
        raise ValueError("an emblem is still and takes no phases")
    if program.reference_sha256:
        raise ValueError("this kit cannot reproduce a reference image")
    part = program.parts[0]
    if len(program.parts) != 1 or part.id != "emblem" or part.kind != "static" or part.box or part.protect:
        raise ValueError("requires one static part named emblem")
    if part.shape not in SHAPES:
        raise ValueError(f"unsupported emblem {part.shape}; choose {', '.join(SHAPES)}")
    return part


def preview(program: Program):
    part = checked(program)
    scene = Scene(program, palette(part.paint))
    scene.doc["asset"]["extras"]["kit"] = "emblem-v1"
    SHAPES[part.shape](scene.node("emblem", "emblem"))
    scene.meshes()
    data = scene.pack()
    decoded, binary = _unpack_glb(data)
    if decoded != scene.doc or binary != scene.binary:
        raise ValueError("failed to recover emblem GLB")
    return data, {
        "revision": program.revision,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "status": "unreviewed preview",
        "kit": "emblem-v1",
        "parts": dict(scene.bindings),
        "intervals": [],
        "clip": None,
        "triangles": sum(decoded["accessors"][p["indices"]]["count"] // 3 for m in decoded["meshes"] for p in m["primitives"]),
    }
