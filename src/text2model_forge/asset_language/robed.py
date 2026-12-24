"""An adult biped built from measured proportions, a CC0 head and sewn panels.

Local units are metres. Head coordinates are relative to the eye midpoint.
The staff stays upright and is lifted for each step. The cape has a joint chain.
"""

import hashlib
import io
import itertools
from collections import defaultdict
from math import acos, atan2, ceil, cos, hypot, pi, sin

import numpy as np
from PIL import Image

from .kit_mesh import Scene, rx, rz
from .material import linear_rgb

REVISION = "a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
FILES = {
    "base.obj": (
        "3dobjs/base.obj",
        "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
    ),
    "old.target": (
        "targets/macrodetails/caucasian-male-old.target",
        "b0d2b1d58cba0358af59833740e70229265f7da1c20a11240f4123b7192cfd6d",
    ),
}
SLOTS = {
    "body": ("skin", None, None, "split_robe"),
    "head": ("skin", "body", "neck", "elder"),
    "hood": ("rigid_mounted", "head", "crown", "cowl"),
    "beard": ("rigid_mounted", "head", "chin", "long"),
    "cape": ("cloth", "body", "shoulders", "mantle"),
    "staff": ("rigid_held", "body", "hand_right", "crystal"),
}
HIP, ANKLE, LEG, STEP = 0.91, 0.095, 0.433, 0.264
SHOULDER, ARM, FOREARM = 1.487, 0.313, 0.33
EYE, FACE_Z = 1.691, 0.114
GOLD, TRIM, DARK = "brass", "braid", "leather"
SIDES = [("right", -1), ("left", 1)]
FRONT = rx(pi / 2)


def check_file(name, data):
    if hashlib.sha256(data).hexdigest() != FILES[name][1]:
        raise ValueError(f"Unexpected MakeHuman source file {name}")


def _check(program):
    if program.reference_sha256:
        raise ValueError("the robed kit cannot reconstruct a reference")
    parts = {p.id: p for p in program.parts}
    if not {"body", "head", "hood"} <= parts.keys():
        raise ValueError("the robed kit requires body, head and hood")
    for p in parts.values():
        if (p.kind, p.parent, p.socket, p.shape) != SLOTS.get(p.id) or p.box:
            raise ValueError(f"unsupported robed part {p.id}")
        if set(p.protect) - ({"left_eye", "right_eye"} if p.id == "head" else set()):
            raise ValueError("unknown protected region")
        linear_rgb(p.paint)
    for p in program.phases:
        if (
            p.action not in {"walk", "wait"}
            or p.target != "body"
            or not 0.5 <= p.seconds / p.rate <= 12
        ):
            raise ValueError(
                "robed preview supports walk and wait from 0.5 to 12 seconds"
            )
    return parts


def _palette(parts):
    materials = {
        GOLD: ("#B98442", 0.72, 0.35),
        TRIM: ("#E1B770", 0.59, 0.34),
        DARK: ("#392017", 0.03, 0.62),
        "sole": ("#171219", 0, 0.75),
        "boot": ("#512F22", 0.06, 0.55),
        "wool": ("#18172A", 0, 0.91),
        "cuff": ("#383550", 0, 0.84),
        "lining": ("#121122", 0, 0.95),
        "cloth_braid": ("#D4A15D", 0.56, 0.39),
        "smoke": ("#625953", 0, 0.84),
        "salt": ("#C6C2BB", 0, 0.81),
        "darkhair": ("#685957", 0, 0.78),
        "white": ("#DDC6B6", 0, 0.33),
        "iris": ("#365955", 0.02, 0.19),
        "ink": ("#130E10", 0, 0.31),
        "wood": ("#482416", 0.04, 0.52),
        "gem": ("#289FA4", 0.26, 0.16),
        "highlight": ("#B2FFFF", 0.12, 0.13),
    }
    for p in parts.values():
        materials["cloth" if p.id == "cape" else p.id] = (
            p.paint,
            0.26 if p.id == "staff" else 0.0,
            0.18 if p.id == "staff" else 0.82,
        )
    return materials


def _head_geometry(root):
    raw = {}
    for name in FILES:
        data = (root / name).read_bytes()
        check_file(name, data)
        raw[name] = data.decode().splitlines()
    points, quads = [], []
    body = False
    for line in raw["base.obj"]:
        if line.startswith("v "):
            points.append([float(v) for v in line.split()[1:]])
        elif line.startswith("g "):
            body = line == "g body"
        elif body and line.startswith("f "):
            quads.append([int(i.split("/")[0]) - 1 for i in line.split()[1:]])
    points = np.asarray(points)
    for line in raw["old.target"]:
        if line and line[0].isdigit():
            i, *delta = line.split()
            points[int(i)] += np.array(delta, float)
    # Keep the head down to the concealed neckline. Drop body, helpers and internal joint markers.
    faces = np.array(quads)
    faces = faces[points[faces, 1].min(axis=1) > 6.50]
    tri = np.vstack((faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]))
    ids, mapped = np.unique(tri, return_inverse=True)
    v = (points[ids] - [0, 7.854, 1.215]) * [0.108, 0.107, 0.106]
    return v, mapped.reshape(-1, 3)


def _strand(g, mat, path, radius, sides=6):
    # Taper a curved lock or braid along an ordered path.
    for i, (a, b) in enumerate(itertools.pairwise(path)):
        g.bar(
            mat,
            a,
            b,
            radius * (1 - 0.82 * i / (len(path) - 1)),
            radius * (1 - 0.82 * (i + 1) / (len(path) - 1)),
            sides=sides,
        )


def _face(scene, root, parts):
    head = scene.node("head", "head", "body", (0, EYE - HIP, FACE_Z))
    head.surface("head", *_head_geometry(root), smooth=True)
    rng = np.random.default_rng(4719)
    for side, s in SIDES:
        eye = scene.node(side + "_eye", "head", "head", (0.0317 * s, -0.001, 0.0076))
        eye.orb("white", (0, 0, 0), (0.0127, 0.006, 0.0127), sides=22)
        eye.orb("iris", (-s * 0.0005, 0, 0.012), (0.0058, 0.0058, 0.0013))
        eye.orb("ink", (-s * 0.0005, 0, 0.0131), (0.0028, 0.0028, 0.0006))
        eye.orb("highlight", (-0.002, 0.0019, 0.0134), (0.00088,) * 3, sides=8)
        for i in range(13):
            f = i / 12
            _strand(
                head,
                "smoke" if i % 2 else "darkhair",
                [
                    (s * 0.011, 0.014 + f * 0.005, 0.026),
                    (s * 0.034, 0.020 + f * 0.004, 0.022),
                    (s * 0.055, 0.017 + f * 0.002, 0.012),
                    (s * 0.063, 0.012, 0.002),
                ],
                0.0012,
            )
    if "beard" in parts:
        beard = scene.node("beard", "beard", "head")
        for s in (-1, 1):
            for i in range(65):
                f = (i + 0.2) / 65
                x = 0.002 + 0.060 * f
                height = 0.136 + 0.058 * cos(f * 2) + rng.uniform(-0.02, 0.02)
                z = 0.032 - 0.040 * f * f
                base = -0.081 + 0.054 * f
                phase = rng.random() * 6
                path = []
                for j in range(10):
                    t = j / 9
                    path.append(
                        (
                            s
                            * (
                                x * (1 - 0.68 * t * t)
                                + 0.005 * sin(phase + 8 * t)
                                + 0.007 * t
                            ),
                            base - t * height,
                            z
                            + 0.033 * sin(t * pi)
                            + 0.01 * t
                            + 0.004 * sin(phase + 10 * t),
                        )
                    )
                _strand(
                    beard,
                    ("beard", "salt", "darkhair", "beard", "beard")[i % 5],
                    path,
                    0.0054,
                )
            for i in range(18):
                f = i / 17
                _strand(
                    beard,
                    "salt" if i % 3 == 0 else "beard",
                    [
                        (0.001 * s, -0.046 - 0.011 * f, 0.034),
                        (0.024 * s, -0.052 - 0.01 * f, 0.037),
                        (0.037 * s, -0.064 - 0.009 * f, 0.029),
                        (0.041 * s, -0.085 - 0.012 * f, 0.021),
                    ],
                    0.0023,
                )
    hood = scene.node("hood", "hood", "head")
    hood.rings(
        "hood",
        (0, 0, 0),
        [
            (-0.204, 0.192, 0.135, 0, -0.125),
            (-0.165, 0.168, 0.146, 0, -0.116),
            (-0.114, 0.142, 0.118, 0, -0.116),
            (-0.058, 0.126, 0.115, 0, -0.117),
            (0.022, 0.114, 0.128, 0, -0.127),
            (0.101, 0.088, 0.102, 0, -0.11),
            (0.154, 0.027, 0.045, 0, -0.10),
            (0.161, 0, 0, 0, -0.095),
        ],
        36,
        smooth=True,
    )

    # Front arch of the cowl. Keep the nose and the face opening clear.
    def arch(u, t):
        a = pi * u
        top = sin(a)
        x = -cos(a) * (0.175 - 0.040 * top + 0.011 * sin(t * 10 + top * 4))
        y = (
            -0.17
            + 0.21 * top
            + 0.031 * top**9
            + 0.073 * sin(min(1, t * 1.8) * pi / 2) * top
        )
        z = 0.06 - 0.07 * (1 - top) - 0.154 * t + 0.012 * sin(5 * a) * sin(pi * t)
        return x, y, z

    _panel(hood, "hood", arch, 48, 16)
    for offset, rad, mat in (
        (0, 0.004, TRIM),
        (0.045, 0.002, GOLD),
        (0.094, 0.0018, GOLD),
    ):
        _seam(hood, mat, [arch(i / 60, offset) for i in range(61)], rad)
    for i in range(44):
        u = (i + 0.5) / 44
        _seam(
            hood,
            GOLD,
            [arch(u - 0.009, 0.05), arch(u, 0.095), arch(u + 0.009, 0.05)],
            0.0011,
        )


def _seam(g, mat, path, radius):
    for a, b in itertools.pairwise(path):
        g.bar(mat, a, b, radius, sides=6)


def _panel(g, mat, surface, nu, nv):
    vertices, triangles = [], []
    for j in range(nv + 1):
        for i in range(nu + 1):
            k = len(vertices)
            vertices.append(surface(i / nu, j / nv))
            if i and j:
                triangles.extend(
                    ((k - nu - 2, k - 1, k - nu - 1), (k - nu - 1, k - 1, k))
                )
    g.surface(mat, vertices, triangles, smooth=True)


def _brooch(g, point, scale=1):
    x, y, z = point
    for mat, size, d in (
        (GOLD, 0.034, 0),
        (TRIM, 0.030, 0.005),
        ("wood", 0.025, 0.008),
    ):
        g.rim(mat, (x, y, z + d), (size * scale,) * 2, 0.009, FRONT, 24)
    for j in range(10):
        a = j * pi / 5
        g.bar(
            TRIM,
            (x, y, z + 0.013),
            (x + 0.024 * scale * sin(a), y + 0.024 * scale * cos(a), z + 0.013),
            0.003 * scale,
            0.001 * scale,
        )
    g.orb("gem", (x, y, z + 0.015), (0.009 * scale,) * 3)


def _clothing(scene, parts):
    body = scene.node("body", "body", at=(0, HIP, 0))
    body.rings(
        "body",
        (0, 0, 0),
        [
            (-0.10, 0.178, 0.138),
            (0.018, 0.19, 0.136),
            (0.15, 0.157, 0.118),
            (0.185, 0.166, 0.122),
            (0.20, 0.162, 0.119),
            (0.26, 0.184, 0.131),
            (0.296, 0.181, 0.127),
            (0.407, 0.212, 0.141),
            (0.5, 0.239, 0.136),
            (0.56, 0.248, 0.126),
            (0.59, 0.22, 0.124),
            (0.627, 0.136, 0.105),
            (0.659, 0.094, 0.083),
        ],
        36,
        smooth=True,
    )
    body.rings(
        "head",
        (0, 0.615, 0.031),
        [(0, 0.078, 0.09), (0.115, 0.068, 0.071)],
        24,
        smooth=True,
    )
    # Form standing folds and a wide split front. Two flaps follow the thighs below the belt.
    for side, s in SIDES:

        def lapel(u, t, s=s):
            y = 0.147 + t * 0.44
            width = 0.107 - 0.062 * t + 0.026 * sin(t * 4)
            return (
                s * (width + 0.037 * u),
                y,
                0.103 + 0.02 * sin(t * pi) + 0.007 * sin(4 * pi * t + u * 3),
            )

        _panel(body, "cuff", lapel, 7, 28)
        for u in (0.05, 0.92):
            _seam(body, GOLD, [lapel(u, j / 36) for j in range(37)], 0.0027)
        _seam(
            body,
            TRIM,
            [lapel(0.5 + 0.30 * sin(j * pi / 3), j / 90) for j in range(91)],
            0.0012,
        )
        leg = scene.node("thigh_" + side, "body", "body", (0.091 * s, 0, 0))
        leg.rings(
            "wool",
            (0, 0, 0),
            [
                (-0.47, 0.063, 0.072),
                (-0.41, 0.081, 0.082),
                (-0.39, 0.076, 0.077),
                (-0.19, 0.088, 0.102),
                (-0.043, 0.106, 0.113),
                (0.05, 0.097, 0.105),
            ],
            20,
            smooth=True,
        )
        shin = scene.node("shin_" + side, "body", "thigh_" + side, (0, -LEG, 0))
        shin.rings(
            "boot",
            (0, 0, 0),
            [
                (-0.455, 0.064, 0.072),
                (-0.41, 0.065, 0.076),
                (-0.38, 0.059, 0.072),
                (-0.36, 0.066, 0.074),
                (-0.345, 0.059, 0.07),
                (-0.20, 0.072, 0.086),
                (-0.167, 0.073, 0.083),
                (-0.15, 0.082, 0.093),
                (-0.105, 0.082, 0.092),
            ],
            24,
            smooth=True,
        )
        for h, r in ((-0.357, 0.068), (-0.149, 0.083), (-0.127, 0.082)):
            shin.rim(DARK, (0, h, 0), (r, r + 0.012), 0.016)
        boot = scene.node("foot_" + side, "body", "shin_" + side, (0, -LEG, 0))
        boot.rings(
            "boot",
            (0, 0, 0),
            [
                (-0.073, 0.076, 0.156, 0, 0.063),
                (-0.03, 0.073, 0.154, 0, 0.062),
                (0.003, 0.068, 0.12, 0, 0.03),
                (0.028, 0.062, 0.081),
                (0.049, 0.06, 0.068),
            ],
            24,
            smooth=True,
        )
        boot.rim("sole", (0, -0.082, 0.063), (0.078, 0.158), 0.026, sides=24)
        boot.rim("boot", (0, -0.047, 0.063), (0.077, 0.155), 0.030, sides=24)
        boot.rim(DARK, (0, -0.065, 0.063), (0.077, 0.158), 0.009, sides=24)

        # Skirt panels are elliptical half shells. Fold ridges widen towards the hem.
        def flap(u, t, s=s):
            a = (0.016 + 0.115 * t * t) + u * (pi - 0.015)
            dx = 0.19 + 0.118 * t**1.6
            dz = 0.163 + 0.134 * t + 0.066 * sin(pi * t)
            fold = 0.009 * (0.4 + 1.8 * t) * sin(31 * u + 2 * t) + 0.007 * sin(
                47 * u - 2 * t
            )
            return (
                s * ((dx + fold) * sin(a) - 0.091),
                0.104
                - 0.850 * t
                + 0.025 * t * sin(4 * pi * u)
                + 0.068 * t**5 * cos(2 * pi * u),
                (dz + fold) * cos(a) - 0.04 * t,
            )

        leg = scene.node("panel_" + side, "body", "thigh_" + side)
        _panel(leg, "body", flap, 50, 28)
        for u in (0.009, 0.043):
            _seam(leg, GOLD, [flap(u, t / 38) for t in range(39)], 0.0026)
        _seam(
            leg,
            TRIM,
            [flap(0.026 + 0.010 * sin(j * pi / 4), j / 144) for j in range(145)],
            0.0016,
        )
        for h in (0.952, 0.967, 0.998):
            _seam(leg, GOLD, [flap(j / 72, h) for j in range(73)], 0.0022)
    for y, rad, depth, mat in (
        (0.123, 0.181, 0.09, DARK),
        (0.147, 0.186, 0.037, "boot"),
        (0.087, 0.185, 0.024, "boot"),
        (0.167, 0.183, 0.006, TRIM),
        (0.077, 0.183, 0.005, GOLD),
    ):
        body.rim(mat, (0, y, 0), (rad, rad * 0.81), depth, sides=40)
    for mat, r, z in (
        (TRIM, 0.067, 0.159),
        (DARK, 0.053, 0.165),
        (GOLD, 0.04, 0.171),
        ("gem", 0.022, 0.178),
    ):
        body.rim(mat, (0, 0.123, z), (r, r), 0.01, FRONT, 4)
    for s in (-1, 1):
        for j in range(3):
            body.orb(
                GOLD, (s * (0.083 + 0.031 * j), 0.12, 0.139 - j * 0.017), (0.006,) * 3
            )
    if "cape" in parts:
        for s in (-1, 1):

            def wrap(u, t, s=s):
                a = -0.12 + u * 3.57
                # Extra fabric over the extended staff arm. Leave the throat edge in place.
                ease = (
                    t**1.5 * max(0.0, sin(a)) if s == -1 and "staff" in parts else 0.0
                )
                r = 0.108 + 0.213 * t + 0.007 * sin(t * 12 + u * 5) + 0.060 * ease
                return (
                    s * (0.126 + r * sin(a)),
                    0.672
                    - 0.21 * t**2
                    - 0.085 * t**4 * sin(a)
                    + 0.049 * ease
                    + 0.014 * sin(t * 11 + u),
                    (0.131 + 0.091 * t + 0.008 * sin(t * 20 + u * 8)) * cos(a)
                    - 0.023 * sin(a)
                    + 0.087 * ease,
                )

            _panel(body, "cloth", wrap, 32, 18)
            _seam(body, TRIM, [wrap(0.002, j / 24) for j in range(25)], 0.0045)
            _seam(body, GOLD, [wrap(j / 42, 1) for j in range(43)], 0.003)
            _seam(body, GOLD, [wrap(j / 60, 0.948) for j in range(61)], 0.0025)
            _seam(body, GOLD, [wrap(0.029, j / 30) for j in range(31)], 0.0025)
            _brooch(body, (s * 0.117, 0.531, 0.209))
            _seam(
                body,
                TRIM,
                [wrap(j / 100, 0.948 + 0.032 * abs(sin(j * 1.5))) for j in range(101)],
                0.0016,
            )
        for h in (0.060, 0.083):
            _seam(
                body,
                TRIM,
                [
                    (0.117 * x, 0.529 - h * (1 - x * x), 0.181 + 0.033 * x * x)
                    for x in np.linspace(-1, 1, 32)
                ],
                0.0023,
            )
        _brooch(body, (0, 0.433, 0.171), 0.61)


def _staff(g):
    g.rings(
        "wood",
        (0, 0, 0),
        [
            (-1.142, 0.017, 0.017),
            (-1.1, 0.021, 0.021),
            (-0.56, 0.016, 0.017),
            (-0.085, 0.019, 0.019),
            (0.28, 0.017, 0.018),
            (0.508, 0.02, 0.02),
            (0.576, 0.031, 0.031),
        ],
        18,
        smooth=True,
    )
    for y, r, h in (
        (-1.135, 0.021, 0.041),
        (-0.90, 0.022, 0.032),
        (-0.46, 0.021, 0.038),
        (-0.115, 0.023, 0.017),
        (0.119, 0.023, 0.016),
        (0.376, 0.024, 0.045),
        (0.52, 0.031, 0.04),
        (0.559, 0.044, 0.03),
    ):
        g.rim(GOLD, (0, y, 0), (r, r), h, sides=18)
        for s in (-1, 1):
            g.rim(TRIM, (0, y + h * 0.42 * s, 0), (r + 0.002, r + 0.002), 0.004)
    for j in range(6):
        a = 2 * pi * j / 6
        path = []
        for h, r, d in (
            (0.548, 0.02, 0),
            (0.60, 0.050, 0.08),
            (0.656, 0.078, 0.24),
            (0.696, 0.077, 0.43),
            (0.733, 0.059, 0.54),
        ):
            path.append((r * sin(a + d), h, r * cos(a + d)))
        _strand(g, GOLD, path, 0.011, 10)
        g.orb(TRIM, path[2], (0.009,) * 3)
    g.rings(
        "staff",
        (0, 0, 0),
        [
            (0.56, 0, 0),
            (0.641, 0.047, 0.047),
            (0.682, 0.045, 0.045),
            (0.746, 0.022, 0.022),
            (0.817, 0, 0),
        ],
        7,
        twist=0.22,
    )


def _arms(scene, parts):
    for side, s in SIDES:
        grip = side == "right" and "staff" in parts
        spread = 0.105 if grip else 0.038
        arm = scene.node("arm_" + side, "body", "body", (0.263 * s, SHOULDER - HIP, 0))
        elbow = scene.node(
            "forearm_" + side, "body", "arm_" + side, (spread * s, -ARM, 0)
        )
        hand = scene.node(
            "hand_" + side, "body", "forearm_" + side, (0.018 * s, -FOREARM, 0)
        )
        arm.rings(
            "body",
            (0, 0, 0),
            [
                (-0.382, 0.078, 0.089, s * spread, 0),
                (-0.303, 0.093, 0.099, s * spread, 0),
                (-0.253, 0.082, 0.09, s * spread * 0.77, 0),
                (-0.229, 0.098, 0.093, s * spread * 0.73, 0),
                (-0.141, 0.089, 0.104, s * spread * 0.47, 0),
                (-0.04, 0.080, 0.098),
                (0.000, 0.075, 0.076),
                (0.022, 0.046, 0.056),
                (0.030, 0, 0),
            ],
            22,
            smooth=True,
        )
        # Bell sleeves widen at the wrist.
        elbow.rings(
            "body",
            (0, 0, 0),
            [
                (-0.279, 0.099, 0.125),
                (-0.26, 0.103, 0.128),
                (-0.196, 0.093, 0.111),
                (-0.15, 0.082, 0.10),
                (-0.12, 0.086, 0.104),
                (-0.09, 0.079, 0.098),
                (-0.013, 0.073, 0.087),
                (0.055, 0.067, 0.066),
            ],
            22,
            smooth=True,
        )
        for mat, h, r, w in (
            (TRIM, -0.273, 0.104, 0.007),
            (GOLD, -0.253, 0.105, 0.006),
            ("cuff", -0.282, 0.085, 0.028),
        ):
            elbow.rim(mat, (0, h, 0), (r, r + 0.024), w, sides=26)
        hand.orb(
            "head", (s * 0.019, 0.002, 0), (0.035 if grip else 0.026, 0.061, 0.047)
        )
        for j in range(4):
            if grip:
                hand.orb(
                    "head",
                    (0, 0.034 - j * 0.022, 0.027),
                    (0.042, 0.012, 0.018),
                    rz(-0.13),
                )
            else:
                z = (j - 1.5) * 0.019
                reach = (0.046, 0.058, 0.065, 0.061)[j]
                hand.orb(
                    "head",
                    (s * 0.015, -0.026 - reach * 0.44, z),
                    (0.0115, reach * 0.63, 0.010),
                    rz(-0.24 * s),
                )
                hand.orb(
                    "head",
                    (s * 0.001, -0.025 - reach, z),
                    (0.010, 0.021, 0.009),
                    rz(-0.67 * s),
                )
        hand.orb(
            "head",
            (-s * (0.036 if grip else 0.006), 0.012, 0.021 if grip else 0.035),
            (0.017, 0.039, 0.016),
            rz(-0.42 * s),
        )
        if grip:
            _staff(scene.node("staff", "staff", "hand_right"))


def _cape(scene):
    # The two top rows stay near the shoulders. The hem has progressively more lag.
    top, length = 1.509, 1.115
    parent = "body"
    ids, matrices = [], []
    for i in range(7):
        name = f"hem_{i}"
        scene.node(
            name,
            "cape",
            parent,
            (0, top - HIP, -0.157) if i == 0 else (0, -length / 6, 0),
        )
        ids.append(scene.ids[name])
        inv = np.eye(4)
        inv[:3, 3] = [0, -top + length * i / 6, 0.157]
        matrices.append(inv.T.ravel())
        parent = name
    scene.doc["skins"] = [
        {
            "name": "mantle",
            "joints": ids,
            "skeleton": ids[0],
            "inverseBindMatrices": scene.store(matrices, "MAT4"),
        }
    ]
    cape = scene.node("cape", "cape", "body")
    # Keep the skin in world space. Its joint matrices already include the moving body.
    cape_id = scene.ids["cape"]
    scene.doc["nodes"][0]["children"].remove(cape_id)
    scene.doc["scenes"][0]["nodes"].append(cape_id)

    def drape(u, t):
        f = 2 * u - 1
        fold = (0.016 + 0.019 * t) * sin(8 * pi * f + t * 0.6) + 0.014 * sin(
            5 * pi * f + t
        )
        return (
            f * (0.246 + 0.238 * t**0.64),
            top - length * t - 0.036 * f * f - 0.014 * sin(6 * pi * f),
            -0.158 + 0.083 * f * f + fold - 0.145 * t,
        )

    _panel(cape, "cloth", drape, 92, 24)
    for u in (0.003, 0.023, 0.977, 0.997):
        _seam(cape, "cloth_braid", [drape(u, t / 40) for t in range(41)], 0.003)
    for t in (0.968, 0.983, 0.999):
        _seam(cape, "cloth_braid", [drape(j / 120, t) for j in range(121)], 0.0028)

    def bind(p):
        key = np.clip((top - p[:, 1]) / length * 6, 0, 6)
        lo = np.minimum(key.astype(int), 5)
        a = np.round(key - lo, 7)
        zero = np.zeros_like(a)
        joints = np.column_stack((lo, lo + 1, zero, zero))
        weights = np.column_stack((1 - a, a, zero, zero))
        return np.where(weights == 0, 0, joints), weights

    return {"mesh": "cape", "bind": bind}


def _pose(u, steps, start, parts):
    feet = {s: [start, 0] for side, s in SIDES}
    z, bob, swing, wave = start, 0.0, 0.0, 0.0
    if steps:
        i = min(int(u * steps), steps - 1)
        t = u * steps - i
        m = -1 if not i % 2 else 1
        a, b = max(i - 1, 0), min(steps - 1, i + 1)
        feet[-m] = [start + i * STEP, 0]
        feet[m] = [
            start + (a + (b - a) * t * t * (3 - 2 * t)) * STEP,
            0.065 * sin(pi * t) ** 2,
        ]
        center = i + t - 0.5
        if not i:
            center = 0.5 * t * t
        elif i == steps - 1:
            center = steps - 1 - 0.5 * (1 - t) ** 2
        z += center * STEP
        bob = 0.016 * sin(t * pi) ** 2
        swing = sin((i + t - 0.5) * pi) * min(1.0, 2 * u * steps, 2 * (1 - u) * steps)
        wave = sin(pi * u)
    y = HIP + bob
    pose = {("body", "translation"): [0, y, z]}

    def pitch(name, r):
        pose[name, "rotation"] = [sin(0.5 * r), 0.0, 0.0, cos(0.5 * r)]

    pitch("head", 0.042 + 0.009 * swing - 0.2 * bob)
    for side, s in SIDES:
        target, height = feet[s]
        vertical, horizontal = y - ANKLE - height, target - z
        knee = 2 * acos(hypot(vertical, horizontal) / (2 * LEG))
        hip = -atan2(horizontal, vertical) - knee / 2
        pitch("thigh_" + side, hip)
        pitch("shin_" + side, knee)
        pitch("foot_" + side, -hip - knee)
        pitch("panel_" + side, 0.31 * knee)
        if side == "right" and "staff" in parts:
            arm = -0.095 + 0.182 * swing
            absolute = -1.61 - 0.8 * bob
            pitch("arm_right", arm)
            pitch("forearm_right", absolute - arm)
            pitch("hand_right", -absolute)
        else:
            arm = 0.154 + 0.26 * swing * s
            pitch("arm_" + side, arm)
            pitch("forearm_" + side, -0.433)
            pitch("hand_" + side, 0.13)
    if "cape" in parts:
        for i in range(7):
            pitch(
                f"hem_{i}",
                (0.18 if not i else -0.021) + wave * (0.023 + 0.017 * cos(9 * u + i)),
            )
    return pose


def _weave(scene):
    """Tile a neutral woven finish in local coordinates, under the part's editable tint."""
    from .timing import _accessor

    doc = scene.doc
    rng = np.random.default_rng(18338)
    y, x = np.indices((256, 256))
    fibre = (0.65 * np.sin((x + y) * pi / 2) + 0.35 * np.cos((x - y) * pi / 3.2)) * 17
    flecks = rng.normal(0, 22, size=x.shape)
    noise = sum(
        rng.normal(0, s, size=(256 // n, 256 // n)).repeat(n, 0).repeat(n, 1)
        for n, s in [(2, 12), (4, 9), (8, 6), (16, 3)]
    )
    tile = np.clip(203 + fibre + flecks + noise, 35, 255).astype("uint8")
    stream = io.BytesIO()
    Image.fromarray(np.repeat(tile[:, :, None], 3, axis=2)).save(stream, format="PNG")
    pixel_data = stream.getvalue()
    view = len(doc["bufferViews"])
    doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(scene.binary), "byteLength": len(pixel_data)}
    )
    scene.binary.extend(pixel_data)
    scene.binary.extend(bytes(-len(scene.binary) % 4))
    doc["images"] = [{"name": "weave", "bufferView": view, "mimeType": "image/png"}]
    doc["textures"] = [{"source": 0}]
    blob = bytes(scene.binary)
    doc["buffers"] = [{"byteLength": len(blob)}]
    # For this kit the surface panels, sleeves and cowl have no existing texture maps.
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            mat = doc["materials"][prim["material"]]
            if mat["name"] not in {"body", "hood", "cloth", "cuff", "wool"}:
                continue
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
            attr = prim["attributes"]
            positions = _accessor(doc, blob, attr["POSITION"], "VEC3")
            uv = positions @ np.array([[2.7, 0.16], [0.19, 2.65], [1.3, 1.14]])
            attr["TEXCOORD_0"] = scene.store(uv, "VEC2", 34962)


def build(program, root):
    program.require_unscored("robed")
    parts = _check(program)
    scene = Scene(program, _palette(parts))
    scene.doc["asset"]["extras"].update(kit="robed-v1", head_source=REVISION)
    _clothing(scene, parts)
    _face(scene, root, parts)
    _arms(scene, parts)
    skin = _cape(scene) if "cape" in parts else None
    scene.meshes(skin)
    _weave(scene)
    for material in scene.doc["materials"]:
        if material["name"] in {"body", "hood", "cuff"}:
            material["doubleSided"] = True
        if material["name"] in {"staff", "gem"}:
            material["emissiveFactor"] = [
                v * 0.23
                for v in material["pbrMetallicRoughness"]["baseColorFactor"][:3]
            ]
    clock, intervals = [], []
    tracks = defaultdict(list)
    at = z = 0.0
    for beat in program.phases:
        length = beat.seconds / beat.rate
        frames = ceil(60 * length)
        steps = max(2, min(16, round(beat.seconds * 2))) if beat.action == "walk" else 0
        for i in range(1 if clock else 0, frames + 1):
            clock.append(at + i * length / frames)
            for k, v in _pose(i / frames, steps, z, parts).items():
                tracks[k].append(v)
        end_z = z + max(0, steps - 1) * STEP
        intervals.append(
            {
                "phase": beat.id,
                "action": beat.action,
                "start_s": at,
                "end_s": at + length,
                "start_z": z,
                "end_z": end_z,
                "steps": steps,
            }
        )
        z = end_z
        at += length
    if clock:
        scene.animate(clock, tracks)
    for (name, channel), v in _pose(0, 0, 0, parts).items():
        scene.doc["nodes"][scene.ids[name]][channel] = v
    data = scene.pack()
    return data, {
        "revision": program.revision,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "kit": "robed-v1",
        "parts": dict(scene.bindings),
        "intervals": intervals,
        "clip": program.asset if intervals else None,
        "triangles": sum(
            scene.doc["accessors"][p["indices"]]["count"] // 3
            for m in scene.doc["meshes"]
            for p in m["primitives"]
        ),
        "status": "unreviewed preview",
    }
