"""Rigid fittings for the armour kit. Dimensions are local to the mount, in metres."""

from itertools import pairwise
from math import cos, pi, sin

import numpy as np

from .armour import DARK, FRONT, GOLD, HIDE, STEEL
from .kit_mesh import axis, rz


def _horn(g, points, radii, material, sides=12):
    """Sweep a tapered section along a bend, keeping the seam behind the horn."""
    path = np.asarray(points)
    vertices, faces = [], []
    for j, (p, radius) in enumerate(zip(path, radii, strict=True)):
        tangent = path[min(j + 1, len(path) - 1)] - path[max(j - 1, 0)]
        x, _, z = axis(tangent).T
        for i in range(sides):
            a = 2 * pi * i / sides
            vertices.append(p + radius * (sin(a) * x + cos(a) * z))
            if j:
                k = j * sides + i
                n = j * sides + (i + 1) % sides
                faces.extend(((k - sides, n - sides, k), (n - sides, n, k)))
    end = len(vertices) - sides
    for i in range(1, sides - 1):
        faces.extend(((0, i + 1, i), (end, end + i, end + i + 1)))
    g.surface(material, vertices, faces, smooth=True)


def _jewel(g, at, radius):
    x, y, z = at
    for finish, size, depth in [(GOLD, 1, 0), (DARK, 0.8, 0.25), ("ice", 0.61, 0.43)]:
        g.rim(
            finish,
            (x, y, z + depth * radius),
            (size * radius, 1.25 * size * radius),
            0.38 * radius,
            FRONT,
            4,
        )
    g.orb(
        "ice",
        (x, y, z + 0.57 * radius),
        (0.53 * radius, 0.68 * radius, 0.32 * radius),
        sides=8,
        smooth=False,
    )


def horns(g):
    for side in (-1, 1):
        points = [
            (side * x, y, z)
            for x, y, z in (
                (0.197, 0.296, 0),
                (0.284, 0.311, -0.006),
                (0.370, 0.345, -0.013),
                (0.429, 0.401, -0.022),
                (0.434, 0.473, -0.031),
                (0.407, 0.528, -0.052),
                (0.348, 0.598, -0.071),
                (0.346, 0.654, -0.094),
            )
        ]
        _horn(
            g,
            points,
            [0.077, 0.091, 0.080, 0.065, 0.048, 0.032, 0.015, 0.001],
            "ivory",
            16,
        )
        g.bar(DARK, points[0], points[1], 0.102, 0.093, 14)
        g.bar(GOLD, points[1], (side * 0.316, 0.324, -0.009), 0.098, 0.092, 14)
        g.bar(GOLD, points[2], (side * 0.384, 0.357, -0.015), 0.075, 0.071, 14)
        g.bar(GOLD, points[0], (side * 0.222, 0.3, 0), 0.108, 0.106, 14)
        for i in (-1, 1):
            g.bar(
                GOLD,
                (side * 0.22, 0.30, 0.103),
                (side * 0.276, 0.31 + i * 0.043, 0.080),
                0.009,
                0.009,
                6,
            )
        g.bar(
            GOLD,
            (side * 0.081, 0.280, 0.212),
            (side * 0.141, 0.374, 0.111),
            0.019,
            0.006,
        )
    _jewel(g, (0, 0.331, 0.247), 0.078)
    g.rings(
        GOLD,
        (0, 0, 0.068),
        [(0.332, 0.039, 0.097), (0.440, 0.025, 0.053), (0.52, 0, 0)],
        6,
    )


def mask(g):
    g.rings(
        DARK,
        (0, 0, 0),
        [
            (-0.091, 0.139, 0.138),
            (0.052, 0.224, 0.217),
            (0.216, 0.232, 0.218),
            (0.284, 0.2, 0.2),
        ],
        16,
    )
    g.rings(
        "head",
        (0, 0, 0.054),
        [
            (-0.109, 0.089, 0.11),
            (-0.043, 0.156, 0.158),
            (0.082, 0.199, 0.176),
            (0.116, 0.211, 0.173),
        ],
        12,
    )
    g.rings(
        GOLD,
        (0, 0, 0.236),
        [
            (-0.074, 0, 0),
            (0.065, 0.038, 0.025),
            (0.175, 0.019, 0.014),
            (0.236, 0.032, 0.021),
        ],
        4,
    )
    for s in (-1, 1):
        g.rings(
            "head",
            (s * 0.177, 0, 0.098),
            [
                (-0.095, 0.037, 0.058, -s * 0.039, 0),
                (0.042, 0.066, 0.091),
                (0.223, 0.057, 0.052),
            ],
            6,
        )
        g.bar(GOLD, (s * 0.015, 0.197, 0.233), (s * 0.19, 0.24, 0.156), 0.026, 0.032, 6)
        g.bar(
            GOLD, (s * 0.17, 0.106, 0.188), (s * 0.123, -0.067, 0.156), 0.019, 0.014, 6
        )
        g.bar(GOLD, (s * 0.018, 0.097, 0.23), (s * 0.17, 0.134, 0.17), 0.015, 0.009, 6)
        for j in range(3):
            x = 0.045 + 0.028 * j
            z = 0.222 - 0.011 * j
            g.bar(
                "ink",
                (s * x, 0.066 + 0.006 * j, z),
                (s * x * 0.77, -0.039 + 0.012 * j, z - 0.017),
                0.009,
                0.006,
                6,
            )


def eye(g, s):
    g.orb("ice", (s * 0.085, 0.154, 0.205), (0.055, 0.019, 0.018), rz(s * 0.31), 12)
    g.orb("ivory", (s * 0.082, 0.155, 0.22), (0.029, 0.009, 0.006), rz(s * 0.31), 10)


def braid(g):
    for s in (-1, 1):
        g.rings(
            "beard",
            (s * 0.11, 0, 0),
            [
                (-0.165, 0, 0, s * 0.03, 0.1),
                (-0.057, 0.103, 0.085),
                (0.016, 0.084, 0.089),
                (0.094, 0.052, 0.044),
            ],
            12,
            smooth=True,
        )
        g.orb(
            "beard", (s * 0.102, -0.04, 0.064), (0.129, 0.057, 0.066), rz(-s * 0.52), 12
        )
        for j in range(3):
            y = -0.093 - j * 0.056
            g.orb(
                "beard", (s * 0.139, y, 0.09), (0.039, 0.057, 0.045), rz(s * 0.18), 10
            )
        for y in (-0.100, -0.218):
            g.rim(GOLD, (s * 0.139, y, 0.093), (0.043, 0.05), 0.027, sides=10)
        g.rings(
            "beard",
            (s * 0.139, -0.222, 0.091),
            [(-0.083, 0, 0, s * 0.02, 0.021), (-0.029, 0.039, 0.04), (0, 0.027, 0.034)],
            9,
        )
    for i in range(4):
        y = -0.06 - i * 0.06
        r = 0.075 - 0.008 * i
        for s in (-1, 1):
            g.orb("beard", (s * r * 0.46, y, 0.126), (r, r * 0.71, r), rz(s * 0.61), 12)
            g.orb(
                "copper",
                (s * r * 0.57, y + r * 0.22, 0.126 + r * 0.88),
                (r * 0.72, 0.011, 0.012),
                rz(s * 0.61),
                8,
            )
    g.rim(GOLD, (0, -0.266, 0.126), (0.068, 0.065), 0.053, sides=12)
    _jewel(g, (0, -0.266, 0.19), 0.038)
    g.rings(
        "beard",
        (0, -0.282, 0.126),
        [(-0.114, 0, 0, 0, 0.018), (-0.048, 0.069, 0.049), (0, 0.044, 0.04)],
        10,
    )


def surcoat(g):
    g.rings(
        "body",
        (0, 0, 0),
        [
            (0.148, 0.258, 0.196),
            (0.338, 0.32, 0.217),
            (0.418, 0.350, 0.216),
            (0.469, 0.292, 0.16),
        ],
        14,
    )
    for s in (-1, 1):
        g.bar(GOLD, (0, 0.182, 0.205), (s * 0.275, 0.294, 0.108), 0.017, 0.025, 6)
        g.bar(GOLD, (0, 0.272, 0.226), (s * 0.307, 0.394, 0.105), 0.020, 0.027, 6)
        g.rim("body", (s * 0.244, -0.045, 0), (0.115, 0.159), 0.176, rz(0.24 * s), 8)
        g.rim(GOLD, (s * 0.261, -0.116, 0), (0.12, 0.164), 0.03, rz(0.24 * s), 8)
    g.rings(
        "brocade",
        (0, 0, 0.224),
        [
            (-0.244, 0, 0, 0, 0.13),
            (-0.166, 0.110, 0.018, 0, 0.086),
            (0.046, 0.091, 0.014),
        ],
        8,
    )
    for s in (-1, 1):
        g.bar(GOLD, (0, -0.244, 0.354), (0.098 * s, -0.159, 0.316), 0.009, 0.012, 6)
        g.bar(
            GOLD, (0.098 * s, -0.159, 0.316), (0.086 * s, 0.042, 0.225), 0.012, 0.009, 6
        )
        points = [
            (s * 0.039 * sin(i * pi / 4), 0.041 - i * 0.020, 0.246 + i * 0.0097)
            for i in range(13)
        ]
        for a, b in pairwise(points):
            g.bar(GOLD, a, b, 0.007, sides=5)
    _jewel(g, (0, 0.066, 0.249), 0.075)


def greaves(shin, foot):
    shin.rim("body", (0, 0.006, 0.106), (0.126, 0.115), 0.041, FRONT, 6)
    for s in (-1, 1):
        shin.bar(GOLD, (0, 0.101, 0.117), (s * 0.106, 0.036, 0.114), 0.020, 0.018, 6)
    _jewel(shin, (0, 0.003, 0.148), 0.049)
    foot.rim(GOLD, (0, -0.084, 0.045), (0.13, 0.193), 0.035, sides=12)
    foot.rim("body", (0, -0.043, 0.116), (0.124, 0.119), 0.071, sides=10)


def shoulder(scene, side, s):
    # A fixed abduction at the shoulder moves the hand outward while preserving the arm swing.
    socket = "shoulder_" + side
    scene.node(socket, "body", "body", (s * 0.422, 0.439, 0))
    half = s * (0.26 if side == "right" else 0.14)
    scene.doc["nodes"][scene.ids[socket]]["rotation"] = [0, 0, sin(half), cos(half)]
    return scene.node("arm_" + side, "body", socket)


def _ram(g, x):
    y, z = 0.018, 0.207
    g.rings(
        GOLD,
        (x, y, z),
        [
            (-0.098, 0.023, 0.018, 0, 0.053),
            (-0.053, 0.041, 0.043, 0, 0.053),
            (0.031, 0.080, 0.063),
            (0.078, 0.061, 0.057),
            (0.102, 0.026, 0.03),
        ],
        8,
    )
    for s in (-1, 1):
        path = [
            (x + s * u, y + v, z + w)
            for u, v, w in (
                (0.045, 0.058, 0),
                (0.090, 0.088, 0.008),
                (0.129, 0.071, 0.015),
                (0.146, 0.034, 0.027),
                (0.141, -0.009, 0.038),
                (0.115, -0.035, 0.053),
                (0.089, -0.033, 0.055),
                (0.076, -0.009, 0.064),
                (0.082, 0.009, 0.069),
            )
        ]
        _horn(
            g,
            path,
            [0.041, 0.041, 0.034, 0.029, 0.023, 0.019, 0.014, 0.009, 0.002],
            GOLD,
            10,
        )
        g.orb(
            DARK,
            (x + s * 0.041, y + 0.007, z + 0.056),
            (0.029, 0.017, 0.012),
            rz(s * 0.35),
            8,
        )
        g.orb(
            "ice",
            (x + s * 0.039, y + 0.009, z + 0.065),
            (0.016, 0.008, 0.006),
            rz(s * 0.35),
            8,
        )
        g.orb(
            DARK, (x + s * 0.012, y - 0.063, z + 0.092), (0.007, 0.007, 0.005), sides=8
        )
    _jewel(g, (x, y + 0.058, z + 0.06), 0.023)


def pauldrons(g):
    for s in (-1, 1):
        x = s * 0.462
        g.rings(
            "pauldrons",
            (x, 0, 0),
            [
                (-0.119, 0.187, 0.186),
                (-0.063, 0.247, 0.231),
                (0.048, 0.224, 0.235),
                (0.151, 0.175, 0.17),
                (0.188, 0.104, 0.104),
            ],
            12,
        )
        for y, width, depth in [
            (-0.126, 0.204, 0.197),
            (-0.065, 0.258, 0.243),
            (0.149, 0.188, 0.182),
        ]:
            g.rim(GOLD, (x, y, 0), (width, depth), 0.032, sides=12)
        g.rim(DARK, (x, -0.092, 0), (0.242, 0.228), 0.024, sides=12)
        for angle in (0, 0.74, -0.74):
            dx, dz = s * cos(angle), sin(angle)
            base = (x + dx * 0.114, 0.132, dz * 0.142)
            end = (x + dx * 0.210, 0.302 if not angle else 0.254, dz * 0.222)
            g.bar(
                GOLD,
                base,
                np.add(base, (0.022 * dx, 0.042, 0.023 * dz)),
                0.073,
                0.064,
                8,
            )
            g.bar(STEEL, base, end, 0.061, 0, 6)
        _ram(g, x)


def knotwork(g):
    # Interlocking gilt arcs on the face of the circular shield.
    for turn in range(4):
        rotation = rz(turn * pi / 2)
        for s in (-1, 1):
            points = [
                rotation @ (s * x, y, 0.087)
                for x, y in (
                    (0, 0.268),
                    (0.037, 0.224),
                    (0, 0.174),
                    (-0.075, 0.15),
                    (-0.110, 0.132),
                    (-0.136, 0.096),
                    (-0.139, 0.066),
                    (-0.118, 0.024),
                    (-0.102, 0),
                )
            ]
            for a, b in pairwise(points):
                g.bar(GOLD, a, b, 0.011, sides=6)
            for p in points[1:-1]:
                g.orb(GOLD, p, (0.011, 0.011, 0.011), sides=6)
        _jewel(g, rotation @ (0.155, 0.155, 0.086), 0.029)
    _jewel(g, (0, 0, 0.128), 0.084)


def _blade(g, side):
    """A crescent with two bevels. The central ridge and edge have different finishes."""
    # Height, root, outside cutting edge
    rows = [
        (-0.206, 0.17, 0.174),
        (-0.16, 0.147, 0.202),
        (-0.107, 0.113, 0.221),
        (-0.074, 0.033, 0.231),
        (0.0, 0.033, 0.244),
        (0.074, 0.033, 0.231),
        (0.107, 0.113, 0.221),
        (0.16, 0.147, 0.202),
        (0.206, 0.17, 0.174),
    ]
    # Fraction across the blade, front depth and finish of the strip to the next point.
    bands = [
        (0, 0, GOLD),
        (0.09, 0.037, DARK),
        (0.24, 0.043, "iron"),
        (0.61, 0.035, GOLD),
        (0.67, 0.034, "weapon"),
        (1, 0.003, "weapon"),
        (1, -0.003, "weapon"),
        (0.67, -0.034, GOLD),
        (0.61, -0.035, "iron"),
        (0.24, -0.043, DARK),
        (0.09, -0.037, GOLD),
    ]
    ring = []
    for y, start, end in rows:
        thickness = min(1, (end - start) / 0.12)
        ring.append(
            [
                (
                    side * (start + f * (end - start)) * 1.12,
                    0.657 + y * 1.12,
                    z * thickness,
                )
                for f, z, _ in bands
            ]
        )
    for j, (_, _, material) in enumerate(bands):
        k = (j + 1) % len(bands)
        for a, b in pairwise(ring):
            faces = [(0, 1, 2), (2, 1, 3)] if side > 0 else [(2, 1, 0), (3, 1, 2)]
            g.surface(material, [a[j], a[k], b[j], b[k]], faces)
    for index in (0, -1):
        face = ring[index]
        triangles = [(0, j, j + 1) for j in range(1, len(face) - 1)]
        if (index == 0) == (side > 0):
            triangles = [t[::-1] for t in triangles]
        g.surface("weapon", face, triangles)


def axe(g):
    # The handle axis crosses the hand's origin, common to all the kit's weapons.
    g.bar("boot", (0, -0.296, 0), (0, 0.751, 0), 0.029, 0.038, 12)
    for i in range(-7, 13):
        g.rim(
            "brocade" if i % 2 else HIDE,
            (0, 0.036 * i, 0),
            (0.035, 0.035),
            0.028,
            sides=10,
        )
    for y, size in [
        (-0.290, 0.053),
        (0.161, 0.049),
        (0.45, 0.052),
        (0.559, 0.069),
        (0.753, 0.069),
    ]:
        g.rim(GOLD, (0, y, 0), (size, size), 0.038, sides=10)
    g.orb("ice", (0, -0.328, 0), (0.035, 0.043, 0.035), sides=8, smooth=False)
    g.rim("iron", (0, 0.657, 0), (0.073, 0.064), 0.177, sides=8)
    for s in (-1, 1):
        _blade(g, s)
        for dy in (-0.058, 0, 0.058):
            g.rim(
                "ice", (s * 0.122, 0.657 + dy, 0.041), (0.011, 0.020), 0.008, FRONT, 4
            )
    _jewel(g, (0, 0.655, 0.066), 0.087)
    g.bar("weapon", (0, 0.76, 0), (0, 0.887, 0), 0.053, 0, 6)
