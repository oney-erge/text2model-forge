"""Lighter and larger bodies for the armoured biped, with their heads and equipment.

Every shape is opt-in. The plate bodies keep their own measurements in armour.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import cos, pi, sin

import numpy as np

from .armour import ANKLE_Y, DARK, FRONT, GOLD, HIDE, HIP_Y, LEG, STEEL
from .kit_mesh import rx, rz
from .warrior import _horn


@dataclass(frozen=True)
class Build:
    """Joint measurements in metres. The defaults are the plate bodies."""

    hip: float = HIP_Y
    ankle: float = ANKLE_Y
    leg: float = LEG
    hips: float = 0.139
    shoulder: tuple[float, float] = (0.38, 0.439)
    upper: float = 0.257
    fore: float = 0.353
    palm: float = 0.0  # from the wrist to the middle of a fist that is skinned and holds things there
    neck: tuple[float, float, float] = (0, 0.598, 0.023)
    step: float = 0.30
    # Posture carried through every action, in radians.
    lean: float = 0.0
    sway: float = 0.0
    # Size of the head and of held equipment relative to the plate bodies.
    head: float = 1.0
    gear: float = 1.0


PLATE = Build()
OGRE = Build(hip=0.66, ankle=0.13, leg=0.31, hips=0.205, shoulder=(0.50, 0.60), upper=0.33, fore=0.42,
             neck=(0, 0.74, 0.15), step=0.27, lean=0.10, sway=0.085, head=1.02, gear=1.45)
BUILDS = {
    "leather": Build(hips=0.105, shoulder=(0.275, 0.415), upper=0.25, fore=0.31, neck=(0, 0.545, 0.012),
                     lean=0.03, sway=0.03, gear=0.95),
    "scrap": Build(hip=0.47, ankle=0.085, leg=0.215, hips=0.105, shoulder=(0.225, 0.315), upper=0.20, fore=0.25,
                   neck=(0, 0.40, 0.055), step=0.22, lean=0.16, sway=0.07, head=1.06, gear=0.92),
    "hide": OGRE,
    "siege": OGRE,
}


def shade(color, factor):
    """Scale a hex colour, moving towards white above one."""
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    if factor > 1:
        channels = [c + (1 - c) * (factor - 1) for c in channels]
    else:
        channels = [c * factor for c in channels]
    return "#" + "".join(f"{round(255 * c):02X}" for c in channels)


def finishes(body, head):
    """Matte cloth and skin derived from the two paints, plus the materials shared by the rough kit."""
    return {
        "garb": (body, 0.0, 0.78),
        "garb_dark": (shade(body, 0.62), 0.0, 0.82),
        "garb_light": (shade(body, 1.25), 0.0, 0.74),
        "flesh": (head, 0.0, 0.62),
        "flesh_dark": (shade(head, 0.66), 0.0, 0.68),
        "flesh_light": (shade(head, 1.28), 0.0, 0.58),
        "cloth_hood": (head, 0.0, 0.8),
        "cloth_hood_lining": (shade(head, 0.45), 0.0, 0.85),
        "timber": ("#8A5A34", 0.0, 0.76),
        "timber_dark": ("#54331F", 0.0, 0.8),
        "bone": ("#EBDDB8", 0.0, 0.5),
        "fur": ("#7A5638", 0.0, 0.9),
        "fur_dark": ("#4B3323", 0.0, 0.92),
        "bandage": ("#C9AE86", 0.0, 0.85),
        "soot": ("#3A3D48", 0.62, 0.42),
        "soot_light": ("#666C7C", 0.62, 0.36),
        "maw": ("#3B0F16", 0.0, 0.7),
        "amber": ("#FFC22E", 0.0, 0.35, 0.55),
        "ember": ("#FF6A1A", 0.0, 0.4, 1.6),
    }


def _path(g, material, points, radius, sides=8):
    """Round a strap or cord through its corners."""
    for a, b in pairwise(points):
        g.bar(material, a, b, radius, sides=sides)
    for p in points[1:-1]:
        g.orb(material, p, (radius, radius, radius), sides=8)


def _tatters(g, material, radius, top, drop, count, width, start=0.0, end=2 * pi, uneven=0.3):
    """Pointed strips around the waist. The points are fixed, so the same program gives the same mesh."""
    x, z = radius
    for i in range(count):
        t = start + (end - start) * (i + 0.5) / count
        length = drop * (1 - uneven * (0.5 + 0.5 * cos(i * 2.4)))
        c, s = cos(t), sin(t)
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        g.rings(
            material,
            (x * s, top, z * c),
            [(-length, 0, 0, 0, 0.05), (-0.55 * length, 0.8 * width, 0.014, 0, 0.03), (0, width, 0.022)],
            6,
            turn,
        )


def _knuckles(g, material, size):
    x, y, z = size
    g.orb(material, (0, 0, 0), size)
    for j in range(4):
        g.orb(material, (0, (0.62 - 0.41 * j) * y, 0.62 * z), (0.86 * x, 0.25 * y, 0.5 * z), sides=8)


def _toes(foot, material, build, width, length):
    a = build.ankle
    foot.rings(
        material,
        (0, 0, 0.3 * length),
        [(-a, 0.86 * width, 0.92 * length), (-0.6 * a, width, length), (0.05 * a, 0.72 * width, 0.5 * length, 0, -0.27 * length)],
        14,
        smooth=True,
    )
    for i in (-1, 0, 1):
        foot.orb("flesh_light", (0.56 * width * i, -0.72 * a, 1.2 * length), (0.27 * width, 0.24 * a, 0.19 * length), sides=8)


# Leather body: a slim adult for archers, scouts and rogues.


def _leather_torso(g):
    g.rings("garb_dark", (0, 0, 0), [(-0.22, 0.225, 0.185), (-0.06, 0.2, 0.158), (0.07, 0.172, 0.132)], 12)
    g.rim(GOLD, (0, -0.212, 0), (0.231, 0.191), 0.028, sides=12)
    g.rings(
        "garb",
        (0, 0, 0),
        [(0.03, 0.172, 0.13), (0.15, 0.172, 0.127), (0.3, 0.218, 0.148), (0.41, 0.228, 0.142), (0.47, 0.14, 0.105)],
        18,
        smooth=True,
    )
    g.rings(HIDE, (0, 0, 0), [(0.12, 0.183, 0.138), (0.25, 0.212, 0.156), (0.375, 0.236, 0.157), (0.4, 0.222, 0.143)], 14)
    g.rim("strap", (0, 0.385, 0), (0.239, 0.16), 0.022, sides=14)
    g.rim("strap", (0, 0.062, 0), (0.19, 0.147), 0.062, sides=14)
    g.rim(GOLD, (0, 0.062, 0.148), (0.04, 0.036), 0.018, FRONT, 8)
    for i in range(4):
        for s in (-1, 1):
            g.bar("bandage", (s * 0.03, 0.17 + 0.05 * i, 0.158 + 0.003 * i), (-s * 0.03, 0.2 + 0.05 * i, 0.16 + 0.002 * i), 0.007, sides=5)
    # Baldric from the left shoulder to the right hip, front and back.
    for z in (1, -1):
        _path(g, "strap", [(0.17, 0.435, 0.09 * z), (0.09, 0.33, 0.167 * z), (-0.03, 0.22, 0.163 * z), (-0.16, 0.085, 0.085 * z)], 0.021)
    g.rim(GOLD, (0.045, 0.285, 0.176), (0.036, 0.036), 0.016, FRONT, 10)
    for s in (-1, 1):
        g.orb(HIDE, (s * 0.168, 0.02, 0.09), (0.052, 0.056, 0.042), sides=10)
        g.orb(GOLD, (s * 0.172, 0.026, 0.131), (0.012, 0.012, 0.009), sides=8)


def _leather_limbs(thigh, shin, foot, arm, elbow, fist, build, s):
    leg = build.leg
    thigh.bar(DARK, (0, 0.03, 0), (0, -leg, 0), 0.094, 0.078)
    shin.orb(DARK, (0, 0, 0), (0.08, 0.08, 0.08))
    shin.rings("boot", (0, 0, 0), [(-0.31, 0.066, 0.07), (-0.2, 0.082, 0.086), (-0.075, 0.09, 0.094)], 12, smooth=True)
    shin.rim("strap", (0, -0.075, 0), (0.102, 0.105), 0.05, sides=12)
    shin.rim(GOLD, (0, -0.19, 0), (0.088, 0.092), 0.018, sides=12)
    foot.rings(
        "boot",
        (0, 0, 0.036),
        [(-build.ankle, 0.082, 0.15), (-0.085, 0.09, 0.157), (-0.02, 0.083, 0.128, 0, -0.012), (0.03, 0.068, 0.076, 0, -0.036)],
        14,
        smooth=True,
    )
    foot.rim("strap", (0, -0.103, 0.038), (0.094, 0.163), 0.026, sides=14)
    arm.bar("garb", (0, 0.02, 0), (0, -build.upper, 0), 0.082, 0.068)
    arm.rings(HIDE, (0, 0, 0), [(-0.105, 0.108, 0.115), (-0.02, 0.116, 0.124), (0.05, 0.088, 0.095), (0.075, 0.04, 0.045)], 12)
    arm.rim(GOLD, (0, -0.095, 0), (0.116, 0.122), 0.023, sides=12)
    elbow.orb("garb", (0, 0, 0), (0.07, 0.07, 0.07))
    elbow.rings(HIDE, (0, 0, 0), [(-0.27, 0.052, 0.054), (-0.18, 0.068, 0.07), (-0.055, 0.074, 0.076)], 12)
    for y, r in ((-0.245, 0.061), (-0.075, 0.079)):
        elbow.rim(GOLD, (0, y, 0), (r, r), 0.022, sides=12)
    _knuckles(fist, "strap", (0.062, 0.068, 0.064))


def _cowl(g, rows, columns=26):
    """A hood is open at the front. Each row gives height, radii, depth offset and half opening."""
    outer, faces = [], []
    for j, (y, rx_, rz_, dz, opening) in enumerate(rows):
        for i, t in enumerate(np.linspace(opening, 2 * pi - opening, columns + 1)):
            outer.append((rx_ * sin(t), y, dz + rz_ * cos(t)))
            if i and j:
                k = len(outer) - 1
                faces.extend(((k - columns - 2, k - columns - 1, k), (k - columns - 2, k, k - 1)))
    g.surface("cloth_hood", outer, faces, smooth=True)
    inner = np.array(outer) * (0.955, 1, 0.955) + (0, -0.004, 0)
    g.surface("cloth_hood_lining", inner, faces, smooth=True)
    # The gilt edge runs up one side, over the brow and down the other.
    first = [outer[j * (columns + 1)] for j in range(len(rows))]
    last = [outer[j * (columns + 1) + columns] for j in reversed(range(len(rows) - 1))]
    _path(g, GOLD, first + last, 0.013, 6)


def _hood(g, bare):
    g.orb("skin", (0, 0.12, 0.012), (0.196, 0.218, 0.192), sides=24)
    g.orb("nose", (0, 0.09, 0.205), (0.034, 0.038, 0.036), sides=12)
    for s in (-1, 1):
        g.orb("copper", (s * 0.082, 0.194, 0.182), (0.052, 0.014, 0.021), rz(-s * 0.12), 10)
        g.orb("nose", (s * 0.118, 0.06, 0.151), (0.043, 0.028, 0.024), sides=10)
        g.orb("copper", (s * 0.084, 0.258, 0.128), (0.09, 0.043, 0.056), rz(s * 0.46), 12)
        g.orb("hair", (s * 0.163, 0.17, 0.098), (0.034, 0.105, 0.04), rz(-s * 0.1), 12)
    g.orb("maw", (0, 0.026, 0.188), (0.037, 0.009, 0.012), sides=10)
    _cowl(g, [
        (-0.075, 0.232, 0.2, -0.012, 0.82),
        (0.0, 0.236, 0.226, -0.01, 0.8),
        (0.1, 0.25, 0.26, -0.01, 0.86),
        (0.2, 0.252, 0.268, -0.01, 0.84),
        (0.29, 0.226, 0.262, -0.01, 0.7),
        (0.358, 0.162, 0.218, -0.02, 0.4),
        (0.402, 0.07, 0.12, -0.05, 0.001),
    ])
    g.orb("cloth_hood", (0, 0.398, -0.05), (0.078, 0.026, 0.128), sides=14)
    _horn(g, [(0, 0.355, -0.09), (0, 0.375, -0.175), (0, 0.35, -0.255), (0, 0.29, -0.31)], [0.1, 0.075, 0.042, 0.004], "cloth_hood", 14)
    g.rings("cloth_hood", (0, 0, 0), [(-0.165, 0.27, 0.215), (-0.1, 0.25, 0.2), (-0.03, 0.205, 0.17)], 18, smooth=True)
    g.rim(GOLD, (0, -0.158, 0), (0.277, 0.221), 0.02, sides=18)
    g.orb("ice", (0, -0.1, 0.205), (0.031, 0.031, 0.018), sides=8, smooth=False)


# Small raider with a large head, long ears and thin limbs.


def _scrap_torso(g):
    g.rings(
        "flesh",
        (0, 0, 0),
        [(-0.06, 0.122, 0.1), (0.06, 0.156, 0.143, 0, 0.018), (0.19, 0.158, 0.13), (0.31, 0.168, 0.112), (0.37, 0.09, 0.078)],
        16,
        smooth=True,
    )
    g.rings("garb", (0, 0, 0), [(0.085, 0.171, 0.152, 0, 0.012), (0.2, 0.175, 0.146), (0.315, 0.185, 0.128), (0.355, 0.122, 0.1)], 12)
    _tatters(g, "garb_dark", (0.15, 0.13), 0.115, 0.08, 9, 0.05)
    g.rim(HIDE, (0, 0.045, 0.012), (0.172, 0.158), 0.052, sides=14)
    g.rim("bone", (0, 0.047, 0.172), (0.037, 0.034), 0.018, FRONT, 7)
    _tatters(g, "garb", (0.13, 0.115), 0.03, 0.2, 7, 0.055)
    _path(g, HIDE, [(-0.15, 0.335, 0.075), (-0.06, 0.25, 0.152), (0.06, 0.15, 0.163), (0.145, 0.07, 0.1)], 0.017)
    for i in range(3):
        g.orb(STEEL, (-0.06 + 0.06 * i, 0.25 - 0.05 * i, 0.172), (0.012, 0.012, 0.008), sides=6)
    for i in range(11):
        t = 2 * pi * i / 11
        g.orb("fur" if i % 2 else "fur_dark", (0.142 * sin(t), 0.348 + 0.006 * cos(3 * t), 0.105 * cos(t)), (0.056, 0.044, 0.05), sides=8, smooth=False)


def _scrap_limbs(thigh, shin, foot, arm, elbow, fist, build, s):
    leg = build.leg
    thigh.bar("garb_dark", (0, 0.03, 0), (0, -leg, 0), 0.079, 0.06)
    shin.orb("flesh", (0, 0, 0), (0.062, 0.062, 0.06))
    shin.bar("flesh", (0, 0, 0), (0, -leg, 0), 0.055, 0.045)
    for y in (-0.06, -0.1, -0.14):
        shin.rim("bandage", (0, y, 0), (0.063, 0.065), 0.028, rz(0.16 * s), 10)
    _toes(foot, "flesh", build, 0.082, 0.128)
    foot.rim("bandage", (0, 0.0, -0.012), (0.066, 0.075), 0.034, sides=10)
    arm.bar("flesh", (0, 0.015, 0), (0, -build.upper, 0), 0.06, 0.047)
    elbow.orb("flesh", (0, 0, 0), (0.052, 0.052, 0.052))
    elbow.bar("flesh", (0, 0, 0), (0, -build.fore + 0.02, 0), 0.047, 0.048)
    elbow.rings(HIDE, (0, 0, 0), [(-0.205, 0.06, 0.062), (-0.085, 0.063, 0.065)], 10)
    elbow.rim("bone", (0, -0.145, 0), (0.07, 0.072), 0.018, sides=10)
    _knuckles(fist, "flesh", (0.066, 0.07, 0.066))
    if s < 0:
        arm.rings("soot", (0, 0, 0), [(-0.075, 0.096, 0.1), (-0.005, 0.104, 0.108), (0.062, 0.066, 0.07), (0.08, 0.02, 0.02)], 9)
        arm.rim("soot_light", (0, -0.066, 0), (0.104, 0.108), 0.022, sides=9)
        for z in (-0.045, 0.045):
            arm.bar("bone", (-0.055, 0.05, z), (-0.11, 0.135, 1.6 * z), 0.024, 0, 7)
    else:
        arm.rim("bandage", (0, -0.085, 0), (0.063, 0.064), 0.05, rz(0.2), 10)


def _goblin(g, bare):
    g.orb("flesh", (0, 0.155, -0.008), (0.232, 0.205, 0.205), sides=24)
    g.orb("flesh", (0, 0.045, 0.05), (0.196, 0.118, 0.158), sides=20)
    for s in (-1, 1):
        ear = rz(-s * 1.18)
        g.rings("flesh", (s * 0.19, 0.16, -0.03), [(0, 0.062, 0.03), (0.1, 0.098, 0.032, 0, -0.012), (0.24, 0.055, 0.02, 0, -0.045), (0.39, 0, 0, 0, -0.075)], 10, ear, True)
        g.rings("flesh_dark", (s * 0.2, 0.16, -0.004), [(0.02, 0.034, 0.014), (0.1, 0.064, 0.016, 0, -0.01), (0.22, 0.032, 0.012, 0, -0.042), (0.31, 0, 0, 0, -0.06)], 8, ear, True)
        g.rim(GOLD, (s * 0.342, 0.182, -0.052), (0.024, 0.024), 0.014, FRONT, 8)
        g.orb("flesh_dark", (s * 0.098, 0.242, 0.158), (0.094, 0.032, 0.05), rz(s * 0.34), 12)
        g.orb("flesh_light", (s * 0.13, 0.085, 0.158), (0.058, 0.042, 0.04), sides=12)
        g.rings("bone", (s * 0.078, 0.008, 0.186), [(0, 0.019, 0.016), (0.03, 0.017, 0.014), (0.072, 0, 0, s * 0.008, 0.008)], 7)
    # Long hooked nose, broad grin and a chin that carries it.
    _horn(g, [(0, 0.17, 0.18), (0, 0.142, 0.25), (0, 0.098, 0.308), (0, 0.048, 0.322)], [0.05, 0.055, 0.041, 0.006], "flesh_light", 12)
    g.orb("maw", (0, 0.014, 0.176), (0.128, 0.032, 0.034), sides=14)
    for i in range(-2, 3):
        g.rings("bone", (i * 0.037, 0.022, 0.202 - 0.004 * i * i), [(-0.026, 0, 0), (0.006, 0.013, 0.009)], 5)
    g.orb("flesh", (0, -0.044, 0.148), (0.1, 0.046, 0.06), sides=14)
    g.orb("flesh_dark", (0.12, 0.3, 0.075), (0.026, 0.02, 0.022), sides=8)


def goblin_eye(g, s):
    g.orb("ink", (s * 0.09, 0.178, 0.168), (0.063, 0.055, 0.04), rz(s * 0.22), 14)
    g.orb("amber", (s * 0.09, 0.177, 0.179), (0.052, 0.045, 0.036), rz(s * 0.22), 14)
    g.orb("ink", (s * 0.083, 0.174, 0.21), (0.014, 0.034, 0.011), sides=10)
    g.orb("ivory", (s * 0.083 - 0.018, 0.192, 0.212), (0.008, 0.008, 0.004), sides=8)


def hooded_eye(g, s):
    g.orb("ink", (s * 0.08, 0.136, 0.174), (0.047, 0.044, 0.028), sides=14)
    g.orb("ivory", (s * 0.08, 0.134, 0.179), (0.043, 0.039, 0.029), sides=14)
    g.orb("hazel", (s * 0.076, 0.134, 0.2), (0.025, 0.032, 0.013), sides=12)
    g.orb("ink", (s * 0.076, 0.134, 0.208), (0.016, 0.023, 0.009), sides=10)
    g.orb("ivory", (s * 0.076 - 0.007, 0.147, 0.215), (0.0075, 0.008, 0.003), sides=8)


# Large brawler. The belly, long arms and small head make the silhouette.


def _ogre_torso(g, plated):
    k = 0.93 if plated else 1
    g.rings(
        "flesh",
        (0, 0, 0),
        [
            (-0.1, 0.24, 0.2),
            (0.06, k * 0.33, k * 0.31, 0, 0.045),
            (0.21, k * 0.355, k * 0.335, 0, 0.055),
            (0.38, k * 0.35, k * 0.275, 0, 0.03),
            (0.55, k * 0.385, k * 0.245),
            (0.67, 0.33, 0.215),
            (0.755, 0.17, 0.15, 0, 0.03),
        ],
        24,
        smooth=True,
    )
    g.rim(HIDE, (0, 0.028, 0.03), (0.35, 0.325), 0.115, sides=20)
    g.rim("strap", (0, 0.028, 0.03), (0.358, 0.333), 0.035, sides=20)
    _tatters(g, "garb", (0.3, 0.27), 0.0, 0.3, 11, 0.105)
    _tatters(g, "fur", (0.33, 0.31), 0.015, 0.12, 14, 0.085)
    # A skull holds the belt.
    g.orb("bone", (0, 0.043, 0.366), (0.079, 0.07, 0.044), sides=14)
    g.rings("bone", (0, -0.036, 0.366), [(-0.022, 0.03, 0.018), (0.035, 0.049, 0.03)], 8)
    for s in (-1, 1):
        g.orb("ink", (s * 0.031, 0.041, 0.402), (0.02, 0.023, 0.011), sides=8)
    if plated:
        _siege_plate(g)
        return
    g.orb("flesh_light", (0, 0.2, 0.27), (0.235, 0.19, 0.135), sides=20)
    g.orb("flesh_dark", (0, 0.165, 0.401), (0.018, 0.022, 0.01), sides=8)
    for s in (-1, 1):
        g.orb("flesh", (s * 0.158, 0.52, 0.168), (0.18, 0.118, 0.105), rz(-s * 0.12), 18)
    for z in (1, -1):
        _path(g, HIDE, [(0.3, 0.655, 0.12 * z), (0.17, 0.53, 0.292 * z if z > 0 else -0.25), (-0.03, 0.34, 0.385 * z if z > 0 else -0.265), (-0.23, 0.16, 0.345 * z if z > 0 else -0.25), (-0.335, 0.06, 0.1 * z)], 0.036)
    for x, y, z in ((0.17, 0.53, 0.33), (0.07, 0.435, 0.383), (-0.03, 0.34, 0.424), (-0.13, 0.25, 0.413)):
        g.rings(STEEL, (x, y, z), [(0, 0.029, 0.029), (0.02, 0.026, 0.026), (0.062, 0, 0)], 8, FRONT)
    for i in range(13):
        t = 2 * pi * i / 13
        g.orb("fur" if i % 2 else "fur_dark", (0.26 * sin(t), 0.7 + 0.01 * cos(2 * t), 0.02 + 0.185 * cos(t)), (0.1, 0.068, 0.085), sides=8, smooth=False)


def _siege_plate(g):
    g.rings(
        "body",
        (0, 0, 0),
        [(0.13, 0.368, 0.35, 0, 0.055), (0.3, 0.375, 0.325, 0, 0.045), (0.5, 0.41, 0.285, 0, 0.012), (0.62, 0.385, 0.25), (0.7, 0.26, 0.19)],
        12,
    )
    for y, x, z, dz in ((0.145, 0.38, 0.362, 0.055), (0.345, 0.388, 0.33, 0.04), (0.6, 0.402, 0.268, 0)):
        g.rim("soot", (0, y, dz), (x, z), 0.045, sides=12)
    for i in range(12):
        t = 2 * pi * (i + 0.5) / 12
        for y, x, z, dz in ((0.145, 0.38, 0.362, 0.055), (0.6, 0.402, 0.268, 0)):
            g.orb(STEEL, (x * sin(t), y, dz + z * cos(t)), (0.02, 0.02, 0.02), sides=6)
    # The furnace in the chest is the brightest thing on the figure.
    for depth, radius, finish in ((0.325, 0.148, "soot"), (0.345, 0.12, GOLD), (0.36, 0.1, "ink")):
        g.rim(finish, (0, 0.435, depth), (radius, radius), 0.045, FRONT, 10)
    g.orb("ember", (0, 0.435, 0.365), (0.084, 0.084, 0.042), sides=12)
    for i in (-1, 0, 1):
        g.bar("soot", (i * 0.046, 0.35, 0.402), (i * 0.046, 0.52, 0.402), 0.012, sides=6)
    for s in (-1, 1):
        _horn(g, [(s * 0.2, 0.68, -0.16), (s * 0.24, 0.84, -0.22), (s * 0.23, 0.98, -0.2)], [0.055, 0.045, 0.002], "bone", 10)


def _ogre_limbs(thigh, shin, foot, arm, elbow, fist, build, s, plated):
    leg = build.leg
    thigh.bar("garb_dark", (0, 0.05, 0), (0, -leg, 0), 0.158, 0.125)
    shin.orb("flesh", (0, 0, 0), (0.127, 0.12, 0.123))
    shin.bar("flesh", (0, 0, 0), (0, -leg, 0), 0.113, 0.1)
    if plated:
        shin.rings("body", (0, 0, 0), [(-0.29, 0.13, 0.135), (-0.05, 0.148, 0.153)], 10)
        shin.rim("soot", (0, -0.06, 0), (0.157, 0.162), 0.036, sides=10)
        shin.rings("soot_light", (0, -0.005, 0.12), [(0, 0.075, 0.075), (0.045, 0.055, 0.055), (0.115, 0, 0)], 6, FRONT)
    else:
        for y in (-0.105, -0.17, -0.235):
            shin.rim("bandage" if y != -0.17 else "fur", (0, y, 0), (0.124, 0.127), 0.052, rz(0.1 * s), 12)
    _toes(foot, "soot" if plated else "flesh", build, 0.142, 0.19)
    arm.orb("flesh", (0, -0.005, 0), (0.158, 0.165, 0.158), sides=18)
    arm.bar("flesh", (0, 0, 0), (0, -build.upper, 0), 0.142, 0.105, 14)
    elbow.orb("flesh", (0, 0, 0), (0.115, 0.115, 0.115))
    elbow.rings("flesh", (0, 0, 0), [(-0.36, 0.09, 0.09), (-0.16, 0.13, 0.13), (0, 0.108, 0.108)], 14, smooth=True)
    if plated:
        elbow.rings("body", (0, 0, 0), [(-0.325, 0.122, 0.124), (-0.075, 0.15, 0.152)], 10)
        for y, r in ((-0.31, 0.132), (-0.09, 0.16)):
            elbow.rim("soot", (0, y, 0), (r, r), 0.036, sides=10)
        arm.rings("body", (0, 0, 0), [(-0.14, 0.222, 0.225), (-0.02, 0.238, 0.24), (0.105, 0.17, 0.172), (0.16, 0.06, 0.06)], 10)
        arm.rim("soot", (0, -0.13, 0), (0.234, 0.236), 0.042, sides=10)
        for angle in (-0.75, 0, 0.75):
            d = np.array([s * cos(angle) * 0.62, 0.72, sin(angle) * 0.62])
            arm.bar("soot_light", 0.13 * d, 0.24 * d, 0.075, 0.062, 8)
            arm.bar("bone", 0.23 * d, 0.41 * d, 0.05, 0, 8)
    else:
        elbow.rings(HIDE, (0, 0, 0), [(-0.33, 0.112, 0.112), (-0.19, 0.139, 0.139)], 12)
        for i in range(5):
            t = 2 * pi * i / 5
            elbow.bar(STEEL, (0.12 * sin(t), -0.26, 0.12 * cos(t)), (0.185 * sin(t), -0.26, 0.185 * cos(t)), 0.024, 0, 7)
        if s < 0:
            arm.rings("soot", (0, 0, 0), [(-0.115, 0.19, 0.195), (0.01, 0.2, 0.205), (0.12, 0.13, 0.135), (0.155, 0.04, 0.04)], 9)
            arm.rim("soot_light", (0, -0.1, 0), (0.2, 0.205), 0.034, sides=9)
            for d in ((-0.5, 0.8, 0), (-0.78, 0.45, 0.3), (-0.78, 0.45, -0.3)):
                arm.bar("bone", 0.16 * np.array(d), 0.34 * np.array(d), 0.047, 0, 8)
    _knuckles(fist, "soot" if plated else "flesh", (0.118, 0.122, 0.115))


def _ogre(g, bare):
    g.orb("flesh", (0, 0.13, -0.01), (0.198, 0.2, 0.195), sides=22)
    g.orb("flesh", (0, 0.005, 0.062), (0.214, 0.128, 0.176), sides=22)
    g.orb("flesh_light", (0, 0.078, 0.198), (0.072, 0.046, 0.05), sides=14)
    g.orb("flesh_dark", (0, 0.218, 0.15), (0.17, 0.038, 0.062), sides=16)
    g.orb("maw", (0, -0.018, 0.205), (0.128, 0.022, 0.035), sides=14)
    g.orb("flesh", (0, -0.062, 0.178), (0.144, 0.046, 0.062), sides=16)
    for s in (-1, 1):
        g.orb("flesh_dark", (s * 0.03, 0.07, 0.242), (0.015, 0.012, 0.009), sides=8)
        g.orb("flesh_dark", (s * 0.103, 0.222, 0.164), (0.084, 0.031, 0.045), rz(s * 0.27), 12)
        _horn(g, [(s * 0.088, -0.045, 0.206), (s * 0.113, 0.02, 0.244), (s * 0.12, 0.085, 0.24), (s * 0.104, 0.142, 0.223)], [0.03, 0.03, 0.02, 0.001], "bone", 10)
        ear = rz(-s * 1.35)
        g.rings("flesh", (s * 0.175, 0.13, -0.02), [(0, 0.04, 0.025), (0.06, 0.056, 0.025), (0.15, 0, 0, 0, -0.03)], 8, ear, True)
    if not bare:
        return
    g.orb("hair", (0, 0.31, -0.045), (0.074, 0.06, 0.074), sides=12)
    g.rim(GOLD, (0, 0.352, -0.05), (0.05, 0.05), 0.036, sides=10)
    _horn(g, [(0, 0.36, -0.05), (0, 0.46, -0.07), (0, 0.47, -0.17), (0, 0.38, -0.235)], [0.045, 0.066, 0.05, 0.003], "hair", 12)


def ogre_eye(g, s):
    g.orb("ink", (s * 0.081, 0.158, 0.176), (0.045, 0.034, 0.03), rz(s * 0.2), 12)
    g.orb("amber", (s * 0.08, 0.156, 0.19), (0.032, 0.022, 0.022), rz(s * 0.2), 12)
    g.orb("ink", (s * 0.077, 0.156, 0.209), (0.011, 0.014, 0.006), sides=8)


# Helmets that leave the ears and brow free.


def mohawk(g):
    """Stiff crest over a leather band, with paint across the eyes."""
    g.rim(HIDE, (0, 0.268, -0.012), (0.212, 0.19), 0.04, rx(-0.12), 18)
    g.rim(STEEL, (0, 0.272, 0.178), (0.034, 0.034), 0.018, FRONT, 8)
    for i in range(8):
        t = -0.55 + 0.33 * i
        y, z = 0.15 + 0.205 * cos(t), -0.01 - 0.205 * sin(t)
        length = 0.19 - 0.018 * abs(i - 2.5)
        tip = (0, y + length * cos(t + 0.28), z - length * sin(t + 0.28))
        g.bar("helmet", (0, y, z), tip, 0.056, 0, 6)


# Held equipment. The grip crosses the hand's origin and the business end points up.


def dagger(g):
    g.bar("boot", (0, -0.075, 0), (0, 0.085, 0), 0.024)
    for i in range(-1, 3):
        g.rim(HIDE, (0, 0.036 * i, 0), (0.029, 0.029), 0.026, sides=8)
    g.orb(GOLD, (0, -0.092, 0), (0.031, 0.028, 0.031), sides=8, smooth=False)
    g.rim("soot", (0, 0.096, 0), (0.092, 0.036), 0.036, sides=8)
    g.rings("weapon", (0, 0, 0), [(0.112, 0.046, 0.016), (0.24, 0.066, 0.02, 0.008, 0), (0.37, 0.046, 0.016, 0.022, 0), (0.5, 0, 0, 0.062, 0)], 4)
    g.rings(STEEL, (0, 0, 0), [(0.118, 0.018, 0.022), (0.25, 0.024, 0.025, 0.004, 0), (0.41, 0, 0, 0.026, 0)], 4)


def club(g):
    g.rings("timber", (0, 0, 0), [(-0.2, 0.036, 0.036), (0.06, 0.034, 0.034), (0.3, 0.062, 0.062), (0.56, 0.102, 0.1), (0.68, 0.096, 0.095), (0.73, 0.055, 0.055)], 9)
    g.rim("timber_dark", (0, -0.2, 0), (0.048, 0.048), 0.04, sides=9)
    for i in range(-2, 4):
        g.rim(HIDE if i % 2 else "bandage", (0, 0.034 * i, 0), (0.042, 0.042), 0.03, sides=9)
    for y, r in ((0.4, 0.088), (0.62, 0.108)):
        g.rim("weapon", (0, y, 0), (r, r), 0.045, sides=9)
    for row, (y, r) in enumerate(((0.46, 0.082), (0.55, 0.096), (0.66, 0.095))):
        for i in range(5):
            t = 2 * pi * (i + 0.5 * (row % 2)) / 5
            d = np.array([sin(t), 0.18, cos(t)])
            g.bar("bone", np.array([0, y, 0]) + 0.8 * r * d, np.array([0, y, 0]) + (r + 0.075) * d, 0.026, 0, 7)


def maul(g):
    """A ram on a haft. The heated face points along the swing."""
    g.bar("timber_dark", (0, -0.36, 0), (0, 0.56, 0), 0.03, 0.036, 10)
    for i in range(-6, 9):
        g.rim(HIDE if i % 2 else "strap", (0, 0.036 * i, 0), (0.037, 0.037), 0.03, sides=9)
    g.rim("soot", (0, -0.36, 0), (0.05, 0.05), 0.05, sides=8)
    g.rings("weapon", (0, 0.63, 0), [(-0.2, 0.125, 0.125), (-0.15, 0.135, 0.135), (0.15, 0.135, 0.135), (0.2, 0.125, 0.125)], 8, FRONT)
    for z in (-0.205, -0.07, 0.07, 0.205):
        g.rim("soot", (0, 0.63, z), (0.146, 0.146), 0.038, FRONT, 8)
    for s in (-1, 1):
        face, side = rx(s * pi / 2), rz(-s * pi / 2)
        g.rings("ember", (0, 0.63, s * 0.215), [(0, 0.1, 0.1), (0.022, 0.085, 0.085)], 8, face)
        g.rings("soot_light", (0, 0.63, s * 0.225), [(0, 0.058, 0.058), (0.03, 0.05, 0.05), (0.1, 0, 0)], 8, face)
        g.rings("ember", (s * 0.127, 0.63, 0), [(0, 0.062, 0.04), (0.014, 0.054, 0.034)], 6, side)
    g.bar("soot_light", (0, 0.75, 0), (0, 0.86, 0), 0.05, 0, 8)


BOW_TIP = (0.47, -0.154)


def bow(g):
    """Recurve bow. The arrow leaves along +Z and the string rests behind the grip."""
    for s in (-1, 1):
        points = [(0, s * y, z) for y, z in ((0.0, 0.0), (0.12, 0.012), (0.25, -0.022), (0.36, -0.098), (0.43, -0.158), (0.49, -0.15))]
        _horn(g, points, [0.029, 0.027, 0.024, 0.02, 0.016, 0.009], "bow", 10)
        for a, b in pairwise(points[1:5]):
            g.bar(GOLD, np.add(a, (0, 0, 0.018)), np.add(b, (0, 0, 0.018)), 0.007, sides=5)
        g.rim(GOLD, (0, s * 0.13, 0.012), (0.035, 0.037), 0.03, sides=8)
        g.orb("ice", (0, s * 0.44, -0.158), (0.02, 0.026, 0.02), sides=8, smooth=False)
    for i in range(-2, 3):
        g.rim(HIDE, (0, 0.036 * i, 0), (0.035, 0.035), 0.032, sides=9)


def arrow(g):
    """Length runs from the nock at the origin along +Z."""
    g.bar("timber", (0, 0, 0), (0, 0, 0.52), 0.009, sides=6)
    g.rings(STEEL, (0, 0, 0.51), [(0, 0.028, 0.012), (0.075, 0, 0)], 4, rx(pi / 2))
    for i in range(3):
        a = 2 * pi * i / 3
        g.bar("quiver", (0.017 * sin(a), 0.017 * cos(a), 0.03), (0.017 * sin(a), 0.017 * cos(a), 0.115), 0.017, 0.006, 4)


def quiver(g):
    tilt = rz(0.42)
    # Clear of the back, so a cloak can hang underneath.
    base = np.array([0.02, 0.27, -0.33])
    g.rings(HIDE, base, [(-0.2, 0.058, 0.05), (-0.17, 0.066, 0.058), (0.2, 0.08, 0.07)], 12, tilt)
    for y, r in ((-0.17, 0.073), (0.19, 0.088)):
        g.rim(GOLD, base + tilt @ (0, y, 0), (r, 0.88 * r), 0.03, tilt, 12)
    g.rim("quiver", base + tilt @ (0, 0.02, 0), (0.081, 0.071), 0.09, tilt, 12)
    for x, z, h in ((-0.035, 0.012, 0.32), (0.0, -0.022, 0.35), (0.032, 0.015, 0.33), (0.004, 0.034, 0.3)):
        foot, top = base + tilt @ (x, 0.17, z), base + tilt @ (1.25 * x, h, 1.25 * z)
        g.bar("timber", foot, top, 0.009, sides=6)
        g.rings("quiver", top, [(-0.085, 0.006, 0.006), (-0.065, 0.027, 0.02), (0.0, 0.024, 0.018), (0.018, 0.006, 0.006)], 6, tilt)


def tower_shield(g):
    """Full-height shield. A curved face, gilt frame and a keep's crenellated top."""
    rows = [(-0.56, 0.03), (-0.44, 0.19), (-0.2, 0.262), (0.12, 0.285), (0.42, 0.285)]
    for finish, grow, depth, thick in ((GOLD, 0.028, 0.0, 0.05), ("shield", 0.0, 0.03, 0.045)):
        points, faces = [], []
        columns = 8
        for front in (1, 0):
            for y, w in rows:
                for u in np.linspace(-1, 1, columns + 1):
                    x = u * (w + grow)
                    points.append((x, y + (grow if y > 0 else -grow), depth - 0.55 * x * x + (thick if front else 0)))
        span = columns + 1
        half = len(rows) * span
        for j in range(len(rows) - 1):
            for i in range(columns):
                a, b, c, d = j * span + i, j * span + i + 1, (j + 1) * span + i, (j + 1) * span + i + 1
                faces.extend(((a, b, d), (a, d, c), (half + b, half + a, half + d), (half + a, half + c, half + d)))
            for a, b, flip in ((j * span, (j + 1) * span, 0), (j * span + columns, (j + 1) * span + columns, 1)):
                quad = [(a, b, half + b), (a, half + b, half + a)]
                faces.extend([t[::-1] for t in quad] if flip else quad)
        for i in range(columns):
            top, low = (len(rows) - 1) * span + i, i
            faces.extend(((top, top + 1, half + top + 1), (top, half + top + 1, half + top)))
            faces.extend(((low + 1, low, half + low), (low + 1, half + low, half + low + 1)))
        g.surface(finish, points, faces)
    for i in (-1, 0, 1):
        x = 0.2 * i
        g.rings(GOLD, (x, 0.44, 0.012 - 0.55 * x * x), [(-0.01, 0.06, 0.036), (0.06, 0.06, 0.036), (0.08, 0.048, 0.028)], 4, None, False, pi / 4)
    g.bar(GOLD, (0, -0.42, 0.083), (0, 0.4, 0.083), 0.02, sides=6)
    _path(g, GOLD, [(-0.25, 0.13, 0.048), (-0.12, 0.13, 0.074), (0, 0.13, 0.083), (0.12, 0.13, 0.074), (0.25, 0.13, 0.048)], 0.019, 6)
    for depth, radius, finish in ((0.09, 0.12, GOLD), (0.104, 0.095, DARK), (0.112, 0.07, "light")):
        g.rim(finish, (0, 0.13, depth), (radius, radius), 0.03, FRONT, 12)
    g.orb("ice", (0, 0.13, 0.124), (0.05, 0.05, 0.03), sides=10, smooth=False)
    for s in (-1, 1):
        for y in (-0.16, 0.35):
            g.orb("light", (s * 0.215, y, 0.058), (0.019, 0.019, 0.014), sides=8)


def plank_shield(g):
    """Boards, an iron rim and a boss. The gaps stay visible at small sizes."""
    for i in range(-2, 3):
        x = 0.108 * i
        h = 0.27 * (1 - (abs(i) / 2.75) ** 2) ** 0.5
        g.rings("timber" if i % 2 else "shield", (x, 0.012 * (i % 3 - 1), 0), [(-h, 0.062, 0.03), (h, 0.062, 0.03)], 4, None, False, pi / 4)
    for y in (-0.105, 0.105):
        g.bar("timber_dark", (-0.23, y, 0.03), (0.23, y + 0.02, 0.03), 0.021, sides=6)
        for x in (-0.18, 0, 0.18):
            g.orb(STEEL, (x, y + 0.01, 0.053), (0.013, 0.013, 0.01), sides=6)
    g.rings("soot_light", (0, 0.005, 0.03), [(0, 0.09, 0.09), (0.03, 0.082, 0.082), (0.06, 0.05, 0.05), (0.14, 0, 0)], 9, FRONT)


WEAPONS = {"dagger": dagger, "club": club, "maul": maul}
SHIELDS = {"tower": tower_shield, "plank": plank_shield}
HEADS = {"hood": (_hood, hooded_eye), "goblin": (_goblin, goblin_eye), "ogre": (_ogre, ogre_eye)}


def torso(g, shape):
    if shape == "leather":
        _leather_torso(g)
    elif shape == "scrap":
        _scrap_torso(g)
    else:
        _ogre_torso(g, shape == "siege")


def limbs(shape, build, s, *frames):
    if shape == "leather":
        _leather_limbs(*frames, build, s)
    elif shape == "scrap":
        _scrap_limbs(*frames, build, s)
    else:
        _ogre_limbs(*frames, build, s, shape == "siege")
