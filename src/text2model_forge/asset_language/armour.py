"""Parametric plate armour, facial features and equipment for the biped example."""

from math import cos, pi, sin

import numpy as np

from .kit_mesh import rx, rz

GOLD = "brass"
DARK = "undercoat"
HIDE = "leather"
STEEL = "edge"
FRONT = rx(pi / 2)
HIP_Y, ANKLE_Y, LEG = 0.705, 0.118, 0.335
CAPE_TOP, CAPE_LENGTH = 1.225, 0.94


def palette(parts):
    from .folk import BUILDS, HEADS, SHIELDS, WEAPONS, finishes

    result = {
        GOLD: ("#F8B94B", 0.58, 0.33),
        "light": ("#FFE097", 0.44, 0.29),
        DARK: ("#172334", 0.18, 0.54),
        "boot": ("#302436", 0.05, 0.72),
        HIDE: ("#733D2D", 0.04, 0.65),
        "strap": ("#AB6133", 0.05, 0.57),
        STEEL: ("#BBD6E3", 0.66, 0.24),
        "iron": ("#57728D", 0.6, 0.36),
        "ivory": ("#FFF2CF", 0.02, 0.4),
        "ink": ("#181328", 0.0, 0.57),
        "ice": ("#38EBD5", 0.22, 0.22),
        "hazel": ("#71432C", 0.03, 0.45),
        "skin": ("#E19A6B", 0.01, 0.67),
        "nose": ("#EF895A", 0.01, 0.62),
        "hair": ("#712918", 0.01, 0.72),
        "copper": ("#B7441E", 0.06, 0.58),
        "strand": ("#DC6725", 0.06, 0.6),
        "cloth_trim": ("#F4B34C", 0.27, 0.47),
        "brocade": ("#A31E35", 0.03, 0.58),
    }
    if parts["body"].shape in BUILDS or parts["head"].shape in HEADS or {p.shape for p in parts.values()} & {*WEAPONS, *SHIELDS}:
        result.update(finishes(parts["body"].paint, parts["head"].paint))
    for part in parts.values():
        result["cloth" if part.kind == "cloth" else part.id] = (
            part.paint,
            0.0 if part.kind in ("cloth", "skin") and part.parent else 0.42,
            0.44,
        )
    return result


def crest(g, at, r, mat=GOLD):
    x, y, z = at
    for i in range(4):
        a = i * pi / 2
        g.rings(
            mat,
            (x, y, z),
            [(0.18 * r, 0.23 * r, 0.09 * r), (0.54 * r, 0.25 * r, 0.1 * r), (r, 0, 0)],
            4,
            rz(a),
        )
    g.rim(DARK, (x, y, z + 0.05 * r), (0.29 * r, 0.29 * r), 0.19 * r, FRONT, 8)
    g.orb(
        "ice",
        (x, y, z + 0.14 * r),
        (0.19 * r, 0.19 * r, 0.105 * r),
        sides=8,
        smooth=False,
    )


def face(g, style, hair):
    g.orb("skin", (0, 0.13, 0), (0.218, 0.233, 0.208), sides=24)
    for s in (-1, 1):
        g.orb("nose", (s * 0.207, 0.12, 0), (0.048, 0.062, 0.037))
        g.orb(GOLD, (s * 0.229, 0.075, 0.013), (0.015, 0.022, 0.013))
    if style == "visor":
        g.rim(DARK, (0, 0.116, 0), (0.235, 0.227), 0.195)
        g.rim(hair, (0, 0.076, 0), (0.245, 0.235), 0.133)
        for i in range(-3, 4):
            g.bar(
                DARK,
                (i * 0.031, 0.05, 0.239 - 0.003 * i * i),
                (i * 0.031, 0.108, 0.239 - 0.003 * i * i),
                0.008,
            )
        return
    g.orb("hair", (0, 0.101, -0.042), (0.23, 0.248, 0.196))
    g.orb("hair", (0, -0.033, 0.109), (0.215, 0.207, 0.142), sides=20)
    for s in (-1, 1):
        g.orb("nose", (s * 0.132, 0.084, 0.144), (0.056, 0.039, 0.039))
        g.orb(hair, (s * 0.19, 0.065, 0.082), (0.042, 0.126, 0.052), rz(-s * 0.16))
        for i in range(3):
            x = s * (0.036 + 0.054 * i)
            y = -0.228 + i * 0.041
            z = 0.235 - i * i * 0.011
            g.rings(
                hair if i != 1 else "copper",
                (x, 0, z),
                [
                    (y, 0, 0, -s * 0.022, -0.018),
                    (y + 0.058, 0.046, 0.044),
                    (-0.073, 0.06, 0.061),
                    (0.031, 0.043, 0.03, s * 0.01, -0.027),
                ],
                10,
                smooth=True,
            )
        g.orb("hair", (s * 0.081, 0.025, 0.231), (0.109, 0.054, 0.047), rz(-s * 0.34))
        g.orb("strand", (s * 0.078, 0.038, 0.248), (0.095, 0.04, 0.05), rz(-s * 0.34))
        g.orb(hair, (s * 0.076, 0.028, 0.261), (0.094, 0.037, 0.04), rz(-s * 0.34))
        g.orb("hair", (s * 0.087, 0.194, 0.177), (0.085, 0.027, 0.034), rz(s * 0.26))
        g.orb(hair, (s * 0.088, 0.202, 0.182), (0.085, 0.022, 0.034), rz(s * 0.26))
    g.orb("nose", (0, 0.092, 0.224), (0.055, 0.052, 0.058))
    g.rim(GOLD, (0, -0.18, 0.233), (0.065, 0.064), 0.052, sides=10)
    g.rings(
        hair,
        (0, -0.2, 0.23),
        [(-0.095, 0, 0), (-0.05, 0.055, 0.048), (0, 0.046, 0.04)],
        10,
    )


def eye(g, s, visor):
    if visor:
        g.orb("ice", (s * 0.085, 0.173, 0.214), (0.066, 0.016, 0.017), rz(s * 0.16))
        return
    g.orb("ink", (s * 0.085, 0.139, 0.184), (0.056, 0.047, 0.033))
    g.orb("ivory", (s * 0.085, 0.136, 0.191), (0.052, 0.042, 0.032))
    g.orb("hazel", (s * 0.08, 0.135, 0.217), (0.029, 0.035, 0.014))
    g.orb("ink", (s * 0.08, 0.135, 0.225), (0.02, 0.027, 0.01))
    g.orb("ivory", (s * 0.08 - 0.007, 0.148, 0.235), (0.0075, 0.008, 0.003), sides=10)


def helm(g, style, mat):
    g.rings(
        mat,
        (0, 0, 0),
        [
            (0.207, 0.247, 0.229),
            (0.28, 0.246, 0.226),
            (0.366, 0.195, 0.193),
            (0.417, 0.101, 0.095),
            (0.434, 0, 0),
        ],
        24,
    )
    g.rim(GOLD, (0, 0.241, 0), (0.26, 0.243), 0.056, sides=24)
    g.rim(DARK, (0, 0.245, 0), (0.261, 0.244), 0.022, sides=24)
    for i in range(14):
        t = i * pi / 7
        g.orb(
            "light",
            (0.26 * sin(t), 0.245, 0.242 * cos(t)),
            (0.009, 0.009, 0.009),
            sides=8,
        )
    g.rim(GOLD, (0, 0.308, 0.219), (0.05, 0.06), 0.03, FRONT, 4)
    g.rim("ice", (0, 0.31, 0.238), (0.028, 0.038), 0.013, FRONT, 4)
    for s in (-1, 1):
        g.rim(GOLD, (s * 0.221, 0.295, 0), (0.081, 0.076), 0.063, rz(s * -1.19), 10)
        if style == "horned":
            g.rings(
                "ivory",
                (s * 0.243, 0.302, 0),
                [
                    (0, 0.065, 0.065),
                    (0.039, 0.066, 0.063, s * 0.049, -0.005),
                    (0.104, 0.056, 0.047, s * 0.099, -0.018),
                    (0.19, 0.032, 0.027, s * 0.113, -0.04),
                    (0.269, 0, 0, s * 0.072, -0.067),
                ],
                12,
                smooth=True,
            )
    if style == "spiked":
        for i in range(-2, 3):
            a = 0.49 * i
            x, y = 0.214 * sin(a), 0.227 + 0.198 * cos(a)
            g.rim(GOLD, (x, y, 0), (0.061, 0.061), 0.039, rz(-a), 10)
            g.bar(
                STEEL,
                (x, y, 0),
                (x + 0.167 * sin(a), y + 0.167 * cos(a), 0),
                0.049,
                0,
                10,
            )


def torso(g, mat):
    # Raised collar and rear cape rail.
    g.rim(DARK, (0, 0.519, 0), (0.247, 0.201), 0.081)
    g.bar(GOLD, (-0.256, 0.517, -0.173), (0.256, 0.517, -0.173), 0.035, sides=12)
    for s in (-1, 1):
        g.orb(
            GOLD,
            (s * 0.225, 0.517, -0.176),
            (0.047, 0.048, 0.047),
            sides=10,
            smooth=False,
        )
        g.orb(
            "ice",
            (s * 0.225, 0.517, -0.218),
            (0.024, 0.024, 0.014),
            sides=10,
            smooth=False,
        )
    g.rings(
        DARK,
        (0, 0, 0),
        [
            (-0.111, 0.205, 0.14),
            (0.103, 0.233, 0.17),
            (0.4, 0.28, 0.183),
            (0.5, 0.23, 0.144),
        ],
        16,
    )
    for i in range(3):
        y = 0.121 + 0.085 * i
        g.rim(mat, (0, y, 0), (0.249 + i * 0.012, 0.185 + i * 0.01), 0.109)
        g.rim("iron", (0, y - 0.041, 0), (0.251 + i * 0.012, 0.187 + i * 0.01), 0.018)
    g.rings(
        mat,
        (0, 0, 0),
        [
            (0.297, 0.272, 0.205),
            (0.394, 0.313, 0.221),
            (0.486, 0.294, 0.185),
            (0.526, 0.212, 0.16),
        ],
        16,
    )
    g.rim(GOLD, (0, 0.32, 0), (0.287, 0.215), 0.025)
    g.rim(HIDE, (0, 0.073, 0), (0.26, 0.205), 0.102)
    for z, scale, color in [
        (0.204, 0.064, GOLD),
        (0.216, 0.046, DARK),
        (0.225, 0.031, "light"),
    ]:
        g.rim(color, (0, 0.074, z), (scale * 1.37, scale), 0.018, FRONT, 8)
    for s in (-1, 1):
        g.rim(GOLD, (s * 0.238, 0.475, 0.143), (0.05, 0.05), 0.025, FRONT, 10)
        g.orb(
            "ice",
            (s * 0.238, 0.475, 0.157),
            (0.029, 0.029, 0.015),
            sides=8,
            smooth=False,
        )
        for i in (1, 2):
            g.orb(
                GOLD,
                (s * 0.091 * i, 0.073, 0.206 - 0.018 * i * i),
                (0.015, 0.015, 0.01),
                sides=8,
            )
        g.rim(mat, (s * 0.219, -0.037, 0.007), (0.093, 0.149), 0.149, rz(s * 0.23), 10)
    crest(g, (0, 0.204, 0.205), 0.092)


def legs(thigh, shin, foot, mat):
    thigh.bar(DARK, (0, 0.04, 0), (0, -LEG, 0), 0.112, 0.093)
    thigh.rim(HIDE, (0, -0.177, 0), (0.114, 0.115), 0.046)
    shin.orb(DARK, (0, 0.004, 0), (0.108, 0.108, 0.102))
    shin.orb(mat, (0, 0.002, 0.061), (0.113, 0.114, 0.073), sides=10, smooth=False)
    shin.rim(GOLD, (0, 0.002, 0.134), (0.045, 0.058), 0.016, FRONT, 4)
    shin.rings(
        mat,
        (0, 0, 0),
        [(-0.297, 0.088, 0.091), (-0.236, 0.099, 0.099), (-0.06, 0.112, 0.113)],
    )
    for y, r in [(-0.084, 0.122), (-0.254, 0.109)]:
        shin.rim(GOLD, (0, y, 0), (r, r), 0.029)
    foot.rings(
        "boot",
        (0, 0, 0.041),
        [
            (-ANKLE_Y, 0.115, 0.179),
            (-0.09, 0.125, 0.187),
            (-0.024, 0.119, 0.171),
            (0.026, 0.096, 0.105, 0, -0.043),
        ],
        12,
    )
    foot.rim(HIDE, (0, -0.075, 0.046), (0.126, 0.185), 0.039, sides=12)
    foot.orb("iron", (0, -0.035, 0.125), (0.117, 0.055, 0.112), sides=12, smooth=False)
    foot.rim(DARK, (0, 0.026, 0), (0.099, 0.103), 0.077)


def arms(arm, elbow, fist, mat, s):
    arm.bar(DARK, (0, 0.015, 0), (0, -0.264, 0), 0.101, 0.083)
    arm.rim("iron", (0, -0.17, 0), (0.113, 0.116), 0.059)
    arm.rings(
        mat,
        (0, 0, 0),
        [
            (-0.125, 0.145, 0.154),
            (-0.036, 0.161, 0.176),
            (0.066, 0.116, 0.13),
            (0.093, 0.067, 0.075),
        ],
        12,
    )
    arm.rim(GOLD, (0, -0.104, 0), (0.161, 0.173), 0.036, sides=12)
    arm.rim(GOLD, (s * 0.121, 0.009, 0), (0.057, 0.057), 0.023, rz(-s * pi / 2), 10)
    elbow.orb(DARK, (0, -0.013, 0), (0.097, 0.099, 0.102))
    elbow.bar("boot", (0, -0.208, 0), (0, -0.281, 0), 0.066, 0.044)
    elbow.rings(
        mat,
        (0, 0, 0),
        [(-0.236, 0.082, 0.084), (-0.18, 0.102, 0.098), (-0.048, 0.114, 0.114)],
    )
    for y, r in [(-0.19, 0.103), (-0.06, 0.121)]:
        elbow.rim(GOLD, (0, y, 0), (r, r), 0.029)
    fist.orb("boot", (0, 0, 0), (0.092, 0.099, 0.094))
    for j in range(4):
        fist.orb(HIDE, (0, 0.053 - 0.034 * j, 0.058), (0.081, 0.023, 0.045), sides=10)
    fist.orb("strap", (-s * 0.053, 0.032, 0.056), (0.044, 0.066, 0.038), rz(-s * 0.44))


def weapon(g, style, mat):
    g.bar("boot", (0, -0.185, 0), (0, 0.184, 0), 0.027)
    for i in range(-4, 5):
        g.rim(HIDE, (0, i * 0.035, 0), (0.031, 0.031), 0.028, sides=10)
    g.rim(GOLD, (0, -0.181, 0), (0.049, 0.049), 0.053, sides=10)
    g.orb("ice", (0, -0.215, 0), (0.029, 0.034, 0.029), sides=8, smooth=False)
    if style == "mace":
        g.bar("iron", (0, 0.145, 0), (0, 0.647, 0), 0.031, 0.044)
        for y in (0.162, 0.406, 0.468, 0.688):
            g.rim(GOLD, (0, y, 0), (0.064, 0.064), 0.044)
        g.rim(mat, (0, 0.575, 0), (0.092, 0.092), 0.207, sides=8)
        for i in range(8):
            t = i * pi / 4
            c, s = cos(t), sin(t)
            g.rings(
                mat,
                (0, 0, 0),
                [
                    (y, a, b, r, 0)
                    for y, a, b, r in [
                        (0.462, 0.037, 0.02, 0.058),
                        (0.545, 0.055, 0.026, 0.126),
                        (0.653, 0.055, 0.026, 0.119),
                        (0.714, 0.031, 0.015, 0.053),
                    ]
                ],
                4,
                rot=np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]),
            )
        g.bar(GOLD, (0, 0.69, 0), (0, 0.796, 0), 0.067, 0)
    else:
        g.rim(GOLD, (0, 0.161, 0), (0.067, 0.047), 0.073, sides=8)
        for s in (-1, 1):
            g.bar(GOLD, (0, 0.154, 0), (s * 0.164, 0.193, 0), 0.039, 0.016, 6)
            g.orb(
                "light",
                (s * 0.164, 0.193, 0),
                (0.031, 0.033, 0.031),
                sides=8,
                smooth=False,
            )
        g.orb("ice", (0, 0.161, 0.049), (0.036, 0.036, 0.017), sides=8, smooth=False)
        profile = [(0.193, 0.055, 0.022), (0.305, 0.069, 0.024)]
        if style == "flamberge":
            profile += [
                (0.305 + i * 0.045, 0.058 - i * 0.0015, 0.022, 0.024 * sin(i * 1.42), 0)
                for i in range(1, 12)
            ]
        g.rings(mat, (0, 0, 0), [*profile, (0.831, 0.048, 0.018), (0.966, 0, 0)], 4)
        if style == "sword":
            g.rings(
                "ice",
                (0, 0, 0.022),
                [(0.248, 0, 0), (0.305, 0.009, 0.004), (0.731, 0, 0)],
                4,
            )


def shield(g, mat):
    g.rim("boot", (0, 0, 0), (0.332, 0.332), 0.063, FRONT, 32)
    g.rim(GOLD, (0, 0, 0.031), (0.343, 0.343), 0.043, FRONT, 32)
    g.rim(DARK, (0, 0, 0.054), (0.304, 0.304), 0.023, FRONT, 32)
    g.rim(mat, (0, 0, 0.066), (0.286, 0.286), 0.023, FRONT, 32)
    crest(g, (0, 0, 0.079), 0.248)
    for i in range(12):
        a = i * pi / 6
        g.orb(
            "light",
            (0.318 * sin(a), 0.318 * cos(a), 0.056),
            (0.013, 0.013, 0.01),
            sides=8,
        )
