"""Whole-body combat actions for the armoured biped.

Each action is a short list of poses for the hands, feet and torso. A pose names where a hand is and
where the weapon points, so one swing fits every body, and the elbows and knees are solved from it.
Hand positions are in arm lengths from the middle of the shoulders: +X left, +Y up, +Z forward.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import acos, asin, atan2, cos, hypot, pi, radians, sin, tan
from types import SimpleNamespace

import numpy as np

from .blows import poses
from .folk import BOW_TIP
from .footfall import lags, step
from .footfall import smooth as _smooth
from .footfall import travel as _covered
from .program import Temper

SIDES = (("right", -1), ("left", 1))
PLATE_REACH = 0.61  # arm length of the kit's plate body in metres, which the hand spacings are given for
# Fraction of the phase at which the weapon meets its target, the arrow leaves or the shield is set.
CONTACT = {"throw": 0.46, "hurl": 0.46, "sling": 0.52, "slash": 0.40, "chop": 0.44, "smash": 0.46, "flurry": 0.36, "thrust": 0.42, "bash": 0.40, "sweep": 0.50, "slam": 0.56, "leap": 0.62,
           "skewer": 0.42, "impale": 0.56, "cleave": 0.43, "cast": 0.46, "invoke": 0.52, "roar": 0.46,
           "shoot": 0.60, "power": 0.68, "block": 0.30, "parry": 0.30, "hit": 0.20, "stagger": 0.08, "fall": 0.70}
# What is thrown is gone from the contact on. From this fraction of the phase the hand has taken the next one from the belt.
THROWN, TAKEN = {"throw", "hurl"}, 0.86
STYLE = {"sword": "slash", "flamberge": "slash", "dagger": "slash", "mace": "chop", "club": "chop", "axe": "smash", "maul": "smash"}
# Attacks a program can name on a phase, the action they belong to and a part they need.
STRIKES = {
    "throw": ("swing", "weapon"), "hurl": ("swing", "weapon"), "sling": ("swing", "weapon"),
    "slash": ("swing", None), "chop": ("swing", None), "smash": ("swing", None), "flurry": ("swing", "offhand"), "thrust": ("swing", None),
    "bash": ("swing", "shield"), "sweep": ("swing", None), "slam": ("swing", None), "leap": ("swing", None),
    "skewer": ("swing", None), "impale": ("swing", None), "cleave": ("swing", None),
    # Magic and orders. The weapon or staff is raised with the free hand, not swung.
    "cast": ("swing", None), "invoke": ("swing", None), "roar": ("swing", None),
    "shoot": ("shoot", "bow"), "power": ("shoot", "bow"),
}
# Attacks that put the left hand on the haft when it is free.
TWO_HANDED = {"smash", "slam", "sweep", "skewer", "impale", "cleave"}
# Actions that leave the left hand free even for a fighter whose stance holds the weapon with both.
ONE_HANDED = {"throw", "hurl", "sling", "cast", "invoke", "roar", "hit", "stagger"}
# Parts that fill a hand. Who carries none of them strikes with the hands themselves.
HELD = {"weapon", "offhand", "bow"}
# Metres from the right hand to the left along the weapon of a plate body. A sword's second hand sits below the first.
HAFT, HILT = 0.20, -0.15
# How far a neck turns the head against the shoulders: to a side, back or forward, and over to a shoulder.
NECK = radians(80), radians(55), radians(35)
LEVEL = -0.045  # a head that looks straight ahead is held a little up
# How far a back bends forward in a blow, and how much of the way that is asked for beyond that the hips and the knees go.
BACK, GIVE = radians(26), 0.4
# A bow leans over to the string hand by 25 degrees, which is so far across for every unit up. Upright it is a line to whoever
# stands before or behind the archer. It leans about the arrow, so the arrow still flies straight.
CANT = -tan(radians(25))


@dataclass(frozen=True)
class Stance:
    """Where the weapon rests between actions. Every action starts and ends here."""

    right: tuple[float, float, float]
    aim: tuple[float, float, float]
    both: bool
    spread: float | None = None  # between the hands, if the stance fixes it


STANCES = {
    # On guard with both hands: the weapon crosses the body with its head up and ahead.
    "ready": Stance((-0.20, -0.62, 0.40), (0.30, 0.78, 0.55), True),
    # A long shaft levelled past the hip, the left hand well forward.
    "spear": Stance((-0.42, -0.60, -0.02), (0.20, 0.44, 0.88), True, 0.42),
    # Upright beside the body with its foot on the ground.
    "staff": Stance((-0.60, -0.42, 0.38), (-0.03, 1.0, 0.05), False),
}
# Where a bow is between shots, hand and direction: low before the body, with its tips clear of the chest and the legs.
READY_BOW = np.array([0.54, -0.40, 0.62]), np.array([CANT, 0.92, 0.32])

# u, then only the channels that change. Channels missing from a key pass through it.
# right/left: hand position. aim: weapon direction. turn/lean/roll: torso, radians.
# nod/look: where the eyes go, from the way ahead. eyes: how far the head is held at all. sink/ahead: hips in leg lengths. rf/lf: foot (out, forward, up) in leg lengths.
SCORES = {
    "slash": [
        (0.24, dict(right=(-0.52, 0.52, -0.34), aim=(-0.45, 0.75, -0.55), left=(0.32, -0.28, 0.62), turn=-0.62, lean=-0.06,
                    sink=0.10, ahead=-0.10, rf=(0.1, -0.32, 0), lf=(0.1, 0.12, 0.10))),
        (0.34, dict(right=(-0.42, 0.42, 0.45), aim=(-0.30, 0.80, 0.35), turn=-0.10, lean=0.10, ahead=0.16, lf=(0.1, 0.46, 0.04))),
        (0.40, dict(right=(0.02, 0.0, 0.88), aim=(0.15, 0.05, 1.0), left=(0.45, -0.35, 0.10), turn=0.36, lean=0.22, sink=0.20,
                    ahead=0.34, rf=(0.1, -0.36, 0.0), lf=(0.1, 0.56, 0))),
        (0.50, dict(right=(0.50, -0.42, 0.52), aim=(0.95, -0.35, 0.25), left=(0.50, -0.42, -0.22), turn=0.74, lean=0.24, sink=0.22, ahead=0.36)),
        (0.66, dict(right=(0.42, -0.45, 0.50), aim=(0.85, -0.40, 0.30), turn=0.62, lean=0.18, sink=0.18, ahead=0.30, lf=(0.1, 0.56, 0), rf=(0.1, -0.34, 0))),
    ],
    # Load behind the shoulder with the free hand on the target, send it off with the arm at full length, and let the arm swing
    # out with the palm down. Then the hand goes to the chest for the next one.
    "throw": [
        (.22, dict(right=(-.66, .46, -.44), aim=(-.10, .62, -.78), left=(.22, .06, .86),
                   turn=-.72, lean=-.20, sink=.08, ahead=-.12, rf=(.10, -.30, 0), lf=(.08, .14, .14))),
        (.36, dict(right=(-.50, .66, .10), aim=(-.02, .90, -.40), turn=-.30, lean=.02, lf=(.08, .50, .06))),
        (.46, dict(right=(-.30, .34, .94), aim=(.35, .70, .62), left=(.50, -.34, -.10),
                   turn=.36, lean=.24, ahead=.34, sink=.12, lf=(.08, .58, 0), rf=(.10, -.33, 0))),
        (.58, dict(right=(-.24, -.12, .97), aim=(.90, .25, .36), turn=.52, lean=.40, sink=.20, ahead=.38)),
        (.70, dict(right=(-.30, -.44, .72), aim=(.92, -.05, .38), turn=.34, lean=.28, sink=.16, ahead=.32, lf=(.08, .58, 0), rf=(.10, -.33, 0))),
        (.86, dict(right=(-.02, -.30, .40), aim=(.55, .82, .15), left=(.44, -.42, .20), turn=-.10, lean=.06, ahead=.10)),
    ],
    # A spear beside the ear with its point on the target all the way, and the whole body behind the arm. The next one comes from
    # over the shoulder.
    "hurl": [
        (.26, dict(right=(-.50, .50, -.46), aim=(.08, .10, .99), left=(.22, .12, .88),
                   turn=-.82, lean=-.20, sink=.10, ahead=-.18, rf=(.10, -.36, 0), lf=(.08, .12, .16))),
        (.38, dict(right=(-.42, .64, .16), aim=(.03, .24, .97), turn=-.24, lean=.04, ahead=.12, lf=(.08, .52, .06))),
        (.46, dict(right=(-.28, .44, .90), aim=(0, .32, .95), left=(.50, -.34, -.12),
                   turn=.42, lean=.28, ahead=.38, sink=.16, lf=(.08, .64, 0), rf=(.10, -.42, 0))),
        (.57, dict(right=(-.08, -.14, .96), aim=(.10, -.40, .91), turn=.60, lean=.44, sink=.24, ahead=.42)),
        (.68, dict(right=(.02, -.46, .66), aim=(.10, -.20, .97), turn=.40, lean=.32, sink=.20, ahead=.36, lf=(.08, .62, 0), rf=(.10, -.40, 0))),
        (.86, dict(right=(-.58, .20, .02), aim=(.04, .98, .20), left=(.44, -.40, .24), turn=-.34, lean=.02, sink=.08, ahead=.12)),
    ],
    # Keep the launcher in the hand. The payload leaves the far end at the top of the forward arc.
    "sling": [
        (.28, dict(right=(-.42, .35, -.42), aim=(.10, .16, -.98), left=(.33, -.12, .60), turn=-.61,
                   lean=-.21, sink=.15, ahead=-.10, rf=(.10, -.31, 0))),
        (.44, dict(right=(-.36, .59, .32), aim=(0, .98, -.14), turn=-.12, lf=(.1, .45, .05))),
        (.52, dict(right=(-.28, .26, .83), aim=(-.03, .52, .85), turn=.22, lean=.19, ahead=.25,
                   left=(.43, -.24, -.19), lf=(.10, .53, 0), rf=(.10, -.31, 0))),
        (.66, dict(right=(-.15, -.25, .79), aim=(.18, -.24, .95), turn=.40, lean=.35, sink=.22, ahead=.32)),
    ],
    "chop": [
        (0.28, dict(right=(-0.42, 0.72, -0.20), aim=(-0.15, 0.45, -0.88), left=(0.35, -0.20, 0.60), turn=-0.42, lean=-0.20,
                    sink=0.02, ahead=-0.12, rf=(0.1, -0.30, 0), lf=(0.1, 0.10, 0.18))),
        (0.37, dict(right=(-0.30, 0.66, 0.52), aim=(-0.05, 0.86, 0.50), turn=-0.02, lean=0.12, ahead=0.18, lf=(0.1, 0.44, 0.05))),
        (0.44, dict(right=(-0.08, -0.22, 0.86), aim=(0.05, -0.22, 0.97), left=(0.48, -0.35, -0.05), turn=0.30, lean=0.42, sink=0.30,
                    ahead=0.36, rf=(0.1, -0.34, 0), lf=(0.1, 0.56, 0))),
        (0.54, dict(right=(0.02, -0.40, 0.76), aim=(0.10, -0.42, 0.90), turn=0.36, lean=0.46, sink=0.34, ahead=0.36)),
        (0.68, dict(right=(0.0, -0.36, 0.74), aim=(0.10, -0.30, 0.92), turn=0.30, lean=0.36, sink=0.26, ahead=0.32, lf=(0.1, 0.56, 0), rf=(0.1, -0.32, 0))),
    ],
    "smash": [
        (0.30, dict(right=(-0.30, 0.80, -0.06), aim=(-0.10, 0.30, -0.95), turn=-0.34, lean=-0.26, sink=0.0, ahead=-0.14,
                    rf=(0.16, -0.30, 0), lf=(0.16, 0.12, 0.22))),
        (0.39, dict(right=(-0.16, 0.74, 0.50), aim=(0.0, 0.92, 0.38), turn=-0.05, lean=0.10, ahead=0.16, lf=(0.16, 0.44, 0.06))),
        (0.46, dict(right=(-0.10, -0.26, 0.80), aim=(0.02, -0.18, 0.98), turn=0.10, lean=0.48, sink=0.34, ahead=0.34,
                    rf=(0.16, -0.36, 0), lf=(0.16, 0.56, 0))),
        (0.55, dict(right=(-0.08, -0.44, 0.70), aim=(0.02, -0.40, 0.92), turn=0.14, lean=0.54, sink=0.40, ahead=0.34)),
        (0.70, dict(right=(-0.08, -0.40, 0.70), aim=(0.02, -0.30, 0.95), turn=0.10, lean=0.42, sink=0.30, ahead=0.30, lf=(0.16, 0.56, 0), rf=(0.16, -0.34, 0))),
    ],
    # A diagonal cut with the whole body behind a heavy blade, from over the right shoulder to the left hip.
    "cleave": [
        (0.26, dict(right=(-0.42, 0.42, -0.10), aim=(-0.42, 0.70, -0.58), turn=-0.62, lean=-0.12, sink=0.08, ahead=-0.14,
                    rf=(0.14, -0.32, 0), lf=(0.14, 0.12, 0.14))),
        (0.35, dict(right=(-0.34, 0.38, 0.46), aim=(-0.30, 0.90, 0.30), turn=-0.15, lean=0.12, ahead=0.18, lf=(0.14, 0.46, 0.04))),
        (0.43, dict(right=(-0.02, -0.06, 0.78), aim=(0.16, 0.0, 0.98), turn=0.34, lean=0.32, sink=0.26, ahead=0.34,
                    rf=(0.14, -0.38, 0), lf=(0.14, 0.58, 0))),
        (0.54, dict(right=(0.26, -0.46, 0.50), aim=(0.82, -0.46, 0.34), turn=0.74, lean=0.36, sink=0.30, ahead=0.36)),
        (0.72, dict(right=(0.16, -0.52, 0.46), aim=(0.72, -0.18, 0.66), turn=0.52, lean=0.26, sink=0.24, ahead=0.30, lf=(0.14, 0.58, 0), rf=(0.14, -0.36, 0))),
    ],
    # A long shaft: draw it back along its own line, then lunge behind the point.
    "skewer": [
        (0.28, dict(right=(-0.46, -0.40, -0.46), aim=(0.16, 0.12, 1.0), turn=-0.62, lean=-0.02, sink=0.18, ahead=-0.18,
                    rf=(0.1, -0.36, 0), lf=(0.1, 0.12, 0.06))),
        (0.42, dict(right=(-0.14, -0.24, 0.62), aim=(0.05, 0.02, 1.0), turn=0.14, lean=0.28, sink=0.30, ahead=0.46,
                    rf=(0.1, -0.48, 0), lf=(0.1, 0.72, 0))),
        (0.54, dict(right=(-0.16, -0.26, 0.58), turn=0.12, lean=0.27, sink=0.30, ahead=0.46)),
        (0.76, dict(right=(-0.38, -0.46, 0.10), aim=(0.14, 0.24, 0.95), turn=-0.20, lean=0.10, sink=0.18, ahead=0.20, lf=(0.1, 0.62, 0), rf=(0.1, -0.40, 0))),
    ],
    # The point goes up over the shoulder, waits there, and comes down through the target.
    "impale": [
        (0.22, dict(right=(-0.44, 0.20, -0.38), aim=(0.16, 0.10, 0.98), turn=-0.72, lean=-0.14, sink=0.10, ahead=-0.20,
                    rf=(0.12, -0.36, 0), lf=(0.12, 0.10, 0.10))),
        (0.44, dict(right=(-0.42, 0.46, -0.40), aim=(0.14, -0.12, 0.98), turn=-0.78, lean=-0.20, sink=0.06, ahead=-0.24, lf=(0.12, 0.16, 0.20))),
        (0.56, dict(right=(-0.08, -0.06, 0.66), aim=(0.04, -0.44, 0.90), turn=0.24, lean=0.46, sink=0.42, ahead=0.48,
                    rf=(0.12, -0.52, 0), lf=(0.12, 0.76, 0))),
        (0.70, dict(right=(-0.10, -0.12, 0.62), turn=0.22, lean=0.48, sink=0.45, ahead=0.48)),
        (0.86, dict(right=(-0.36, -0.44, 0.16), aim=(0.14, 0.20, 0.96), turn=-0.12, lean=0.14, sink=0.20, ahead=0.22, lf=(0.12, 0.64, 0), rf=(0.12, -0.42, 0))),
    ],
    # Gather behind the shoulder, then send it forward along the staff with the open hand beside it.
    "cast": [
        (0.26, dict(right=(-0.54, -0.06, -0.10), aim=(-0.16, 0.96, -0.34), left=(0.22, -0.12, 0.42), left_aim=(0.0, 0.5, 0.86), turn=-0.50, lean=-0.10,
                    sink=0.14, ahead=-0.12, rf=(0.1, -0.30, 0), lf=(0.1, 0.10, 0.06))),
        (0.46, dict(right=(-0.20, 0.14, 0.76), aim=(0.02, 0.56, 0.84), left=(0.40, 0.20, 0.78), left_aim=(0.0, 0.9, 0.4), turn=0.22, lean=0.22,
                    sink=0.18, ahead=0.28, rf=(0.1, -0.36, 0), lf=(0.1, 0.54, 0))),
        (0.62, dict(right=(-0.22, 0.16, 0.72), aim=(0.02, 0.62, 0.79), left=(0.44, 0.24, 0.72), turn=0.20, lean=0.18, sink=0.18, ahead=0.27)),
        (0.80, dict(right=(-0.48, -0.20, 0.50), aim=(-0.02, 0.94, 0.30), left=(0.44, -0.34, 0.44), turn=0.04, lean=0.06, sink=0.10, ahead=0.14,
                    lf=(0.1, 0.48, 0), rf=(0.1, -0.32, 0))),
    ],
    # Bow over the hands, then rise with both of them to the sky and hold the light there.
    "invoke": [
        (0.28, dict(right=(-0.28, -0.44, 0.46), aim=(0.06, 0.98, 0.18), left=(0.26, -0.42, 0.46), left_aim=(0.0, 0.8, 0.6), lean=0.26, sink=0.24, nod=0.25)),
        (0.52, dict(right=(-0.44, 0.78, 0.26), aim=(-0.10, 1.0, 0.02), left=(0.50, 0.80, 0.26), left_aim=(0.15, 0.95, -0.2), lean=-0.18, sink=-0.05,
                    ahead=0.06, nod=-0.50, rf=(0.14, -0.16, 0), lf=(0.14, 0.20, 0))),
        (0.72, dict(right=(-0.46, 0.80, 0.24), left=(0.52, 0.82, 0.24), lean=-0.20, sink=-0.06, nod=-0.54)),
        (0.88, dict(right=(-0.52, 0.0, 0.42), aim=(-0.04, 1.0, 0.06), left=(0.52, -0.20, 0.36), lean=-0.02, sink=0.04, nod=0.0, rf=(0.14, -0.16, 0), lf=(0.14, 0.18, 0))),
    ],
    # Curl in, then throw chest and arms open. Nothing is hit, so the blow is the moment the arms stop.
    "roar": [
        (0.28, dict(right=(-0.36, -0.46, 0.44), aim=(-0.20, 0.55, 0.80), left=(0.30, -0.40, 0.48), lean=0.36, sink=0.28, nod=0.30, rf=(0.18, -0.14, 0), lf=(0.18, 0.12, 0))),
        (0.46, dict(right=(-0.84, 0.20, 0.20), aim=(-0.62, 0.76, 0.12), left=(0.86, 0.14, 0.22), left_aim=(0.6, 0.6, 0.5), lean=-0.26, sink=0.10, ahead=0.12,
                    nod=-0.60, rf=(0.26, -0.22, 0), lf=(0.26, 0.32, 0))),
        (0.60, dict(right=(-0.86, 0.12, 0.20), left=(0.88, 0.06, 0.22), lean=-0.22, sink=0.14, nod=-0.52, look=0.12)),
        (0.74, dict(right=(-0.84, 0.18, 0.20), left=(0.86, 0.12, 0.22), lean=-0.25, sink=0.12, nod=-0.57, look=-0.12)),
        (0.90, dict(right=(-0.40, -0.40, 0.36), aim=(0.10, 0.80, 0.55), left=(0.46, -0.40, 0.32), lean=0.02, sink=0.10, ahead=0.05, nod=0.0, look=0.0,
                    rf=(0.16, -0.14, 0), lf=(0.16, 0.16, 0))),
    ],
    # Coil behind the hip, then drive the point forward in one long lunge.
    "thrust": [
        (0.28, dict(right=(-0.50, -0.12, -0.30), aim=(0.04, 0.10, 1.0), left=(0.30, -0.02, 0.66), turn=-0.78, lean=-0.04, sink=0.16, ahead=-0.16,
                    rf=(0.1, -0.36, 0), lf=(0.1, 0.10, 0.08))),
        (0.42, dict(right=(0.04, 0.06, 1.02), aim=(0.0, 0.02, 1.0), left=(0.50, -0.30, -0.20), turn=0.46, lean=0.30, sink=0.30, ahead=0.44,
                    rf=(0.1, -0.46, 0), lf=(0.1, 0.70, 0))),
        (0.54, dict(right=(0.02, 0.02, 0.98), turn=0.42, lean=0.28, sink=0.30, ahead=0.44)),
        (0.74, dict(right=(-0.28, -0.20, 0.40), aim=(-0.10, 0.45, 0.88), turn=-0.10, lean=0.10, sink=0.18, ahead=0.20, lf=(0.1, 0.62, 0), rf=(0.1, -0.40, 0))),
    ],
    # Shoulder and shield go through the opponent together. The weapon hand stays back for balance.
    "bash": [
        (0.26, dict(guard=0.85, right=(-0.60, -0.10, -0.05), aim=(-0.50, 0.80, -0.20), turn=0.55, lean=0.10, sink=0.26, ahead=-0.20,
                    rf=(0.14, -0.20, 0), lf=(0.12, 0.16, 0.10))),
        (0.40, dict(guard=1.0, right=(-0.62, -0.02, -0.42), aim=(-0.60, 0.70, -0.40), turn=-0.62, lean=0.36, sink=0.24, ahead=0.52,
                    rf=(0.14, -0.44, 0), lf=(0.1, 0.74, 0))),
        (0.52, dict(guard=1.0, turn=-0.66, lean=0.34, sink=0.26, ahead=0.54)),
        (0.74, dict(guard=0.7, right=(-0.55, -0.12, 0.05), turn=-0.30, lean=0.14, sink=0.16, ahead=0.28, rf=(0.14, -0.34, 0), lf=(0.1, 0.60, 0))),
    ],
    # A wide, low cut from far behind one side to far behind the other. The whole body turns through it.
    "sweep": [
        (0.22, dict(right=(-0.66, 0.10, -0.10), aim=(-0.90, 0.35, -0.30), turn=-0.70, lean=0.10, sink=0.20, ahead=-0.10, rf=(0.2, -0.24, 0), lf=(0.16, 0.10, 0))),
        (0.36, dict(right=(-0.70, 0.16, -0.36), aim=(-0.78, 0.20, -0.64), turn=-1.0, lean=0.14, sink=0.30, ahead=-0.14, rf=(0.2, -0.28, 0), lf=(0.16, 0.14, 0.10))),
        (0.44, dict(right=(-0.52, -0.02, 0.50), aim=(-0.72, 0.02, 0.70), turn=-0.35, lean=0.24, sink=0.32, ahead=0.14, lf=(0.18, 0.46, 0.04))),
        (0.50, dict(right=(-0.04, -0.10, 0.86), aim=(0.05, -0.04, 1.0), turn=0.22, lean=0.30, sink=0.34, ahead=0.28, rf=(0.2, -0.36, 0), lf=(0.18, 0.58, 0))),
        (0.58, dict(right=(0.56, -0.10, 0.52), aim=(0.92, 0.05, 0.38), turn=0.82, lean=0.26, sink=0.32, ahead=0.30)),
        (0.68, dict(right=(0.62, -0.02, 0.20), aim=(0.86, 0.20, -0.46), turn=1.05, lean=0.20, sink=0.28, ahead=0.28)),
        (0.82, dict(right=(0.10, -0.30, 0.56), aim=(0.30, 0.60, 0.74), turn=0.45, lean=0.12, sink=0.16, ahead=0.16, lf=(0.18, 0.54, 0), rf=(0.2, -0.32, 0))),
    ],
    # Rise onto the toes with the weapon overhead, hang there, then drop everything into the ground.
    "slam": [
        (0.20, dict(right=(-0.34, -0.36, 0.40), aim=(-0.30, 0.30, 0.90), turn=-0.20, lean=0.30, sink=0.30, ahead=-0.04, rf=(0.18, -0.24, 0), lf=(0.18, 0.12, 0))),
        (0.38, dict(right=(-0.16, 0.96, 0.06), aim=(-0.05, 0.62, -0.78), turn=-0.24, lean=-0.30, sink=-0.06, ahead=-0.08, rf=(0.18, -0.26, 0.05), lf=(0.18, 0.14, 0.12))),
        (0.47, dict(right=(-0.14, 0.98, 0.02), aim=(-0.04, 0.50, -0.86), turn=-0.26, lean=-0.34, sink=-0.08, ahead=-0.08, lf=(0.18, 0.20, 0.26))),
        (0.515, dict(aim=(0.0, 0.95, 0.30))),
        (0.56, dict(right=(-0.06, -0.46, 0.72), aim=(0.02, -0.52, 0.85), turn=0.10, lean=0.66, sink=0.50, ahead=0.30, rf=(0.2, -0.38, 0), lf=(0.2, 0.50, 0))),
        (0.68, dict(right=(-0.06, -0.50, 0.70), aim=(0.02, -0.56, 0.82), turn=0.10, lean=0.68, sink=0.52, ahead=0.30)),
        (0.84, dict(right=(-0.14, -0.40, 0.58), aim=(-0.05, 0.20, 0.96), turn=0.04, lean=0.36, sink=0.28, ahead=0.18, lf=(0.18, 0.46, 0), rf=(0.18, -0.34, 0))),
    ],
    # Crouch, spring, and come down behind the blade.
    "leap": [
        (0.20, dict(right=(-0.56, -0.20, -0.20), aim=(-0.50, 0.60, -0.60), left=(0.52, -0.20, 0.10), turn=-0.30, lean=0.42, sink=0.52, ahead=-0.12,
                    rf=(0.12, -0.22, 0), lf=(0.12, 0.12, 0))),
        (0.40, dict(right=(-0.40, 0.80, -0.10), aim=(-0.20, 0.62, -0.76), left=(0.40, 0.70, 0.10), left_aim=(0.20, 0.62, -0.76), turn=-0.20, lean=-0.10, sink=-0.72, ahead=0.24,
                    rf=(0.14, -0.22, 0.66), lf=(0.14, 0.40, 0.86))),
        (0.52, dict(right=(-0.30, 0.84, 0.16), aim=(-0.10, 0.80, -0.50), left=(0.30, 0.76, 0.26), left_aim=(0.10, 0.80, -0.50), turn=-0.05, lean=0.10, sink=-0.58, ahead=0.46,
                    rf=(0.14, 0.04, 0.58), lf=(0.14, 0.66, 0.56))),
        (0.62, dict(right=(-0.06, -0.30, 0.86), aim=(0.05, -0.40, 0.92), left=(0.22, -0.26, 0.80), left_aim=(-0.05, -0.40, 0.92), turn=0.14, lean=0.52, sink=0.46, ahead=0.56,
                    rf=(0.14, 0.10, 0), lf=(0.14, 0.84, 0))),
        (0.74, dict(right=(-0.10, -0.42, 0.72), left=(0.24, -0.38, 0.66), turn=0.14, lean=0.54, sink=0.50, ahead=0.56)),
        (0.88, dict(right=(-0.36, -0.36, 0.40), aim=(-0.20, 0.50, 0.84), left=(0.40, -0.30, 0.40), left_aim=(0.20, 0.50, 0.84), turn=0.0, lean=0.24, sink=0.22, ahead=0.30,
                    rf=(0.12, 0.02, 0), lf=(0.12, 0.56, 0))),
    ],
    # Two short weapons: the right leads and the left follows through the same opening.
    "flurry": [
        (0.20, dict(right=(-0.58, 0.34, -0.30), aim=(-0.60, 0.55, -0.55), left=(0.42, -0.05, 0.55), left_aim=(0.40, 0.60, 0.65),
                    turn=-0.60, lean=0.10, sink=0.20, ahead=-0.06, rf=(0.12, -0.34, 0), lf=(0.12, 0.10, 0.12))),
        (0.36, dict(right=(0.10, 0.0, 0.92), aim=(0.30, 0.0, 0.95), left=(0.62, 0.30, -0.24), left_aim=(0.60, 0.55, -0.55), turn=0.55,
                    lean=0.32, sink=0.28, ahead=0.40, rf=(0.12, -0.38, 0), lf=(0.12, 0.62, 0))),
        (0.52, dict(right=(0.10, -0.42, 0.34), aim=(0.70, -0.30, 0.50), left=(-0.12, -0.05, 0.92), left_aim=(-0.35, 0.0, 0.93), turn=-0.50,
                    lean=0.34, sink=0.30, ahead=0.46)),
        (0.68, dict(right=(-0.40, -0.35, 0.36), aim=(-0.20, 0.60, 0.75), left=(-0.05, -0.38, 0.60), left_aim=(-0.60, -0.15, 0.70), turn=-0.30,
                    lean=0.26, sink=0.24, ahead=0.34, lf=(0.12, 0.62, 0), rf=(0.12, -0.34, 0))),
    ],
    "shoot": [
        (0.16, dict(left=(0.08, 0.08, 0.84), left_aim=(CANT, 1.0, 0.0), right=(0.04, 0.08, 0.55), aim=(CANT, 1.0, 0.0), turn=-0.85, lean=0.0, sink=0.06,
                    rf=(0.1, -0.30, 0.0), lf=(0.0, 0.28, 0.0))),
        (0.48, dict(left=(0.0, 0.20, 0.99), left_aim=(CANT, 1.0, 0.0), right=(-0.02, 0.20, 0.10), aim=(CANT, 1.0, 0.0), turn=-1.10, lean=-0.05, sink=0.10,
                    ahead=0.02)),
        (0.60, dict(left=(0.0, 0.20, 1.0), left_aim=(CANT, 1.0, 0.0), right=(-0.02, 0.20, 0.07), aim=(CANT, 1.0, 0.0), turn=-1.13, lean=-0.06, sink=0.11)),
        (0.66, dict(left=(0.02, 0.17, 0.98), left_aim=(CANT, 0.92, 0.38), right=(-0.30, 0.22, -0.24), turn=-1.20, lean=-0.02, ahead=-0.03)),
        (0.80, dict(left=(0.06, 0.08, 0.94), left_aim=(CANT, 0.96, 0.25), right=(-0.40, 0.02, -0.10), turn=-1.0, sink=0.08,
                    rf=(0.1, -0.30, 0), lf=(0.0, 0.28, 0))),
    ],
    # The same shot from a lower stance, drawn past the ear and held before it goes.
    "power": [
        (0.14, dict(left=(0.10, -0.04, 0.80), left_aim=(CANT, 1.0, 0.0), right=(0.04, -0.04, 0.52), aim=(CANT, 1.0, 0.0), turn=-0.80, lean=0.06, sink=0.16,
                    rf=(0.1, -0.42, 0.0), lf=(0.0, 0.34, 0.0))),
        (0.42, dict(left=(0.0, 0.24, 0.99), left_aim=(CANT, 1.0, 0.0), right=(-0.02, 0.22, 0.06), aim=(CANT, 1.0, 0.0), turn=-1.14, lean=-0.12, sink=0.26, ahead=-0.06)),
        (0.68, dict(left=(0.0, 0.24, 1.0), left_aim=(CANT, 1.0, 0.0), right=(-0.02, 0.22, 0.02), aim=(CANT, 1.0, 0.0), turn=-1.20, lean=-0.15, sink=0.30, ahead=-0.08)),
        (0.74, dict(left=(0.04, 0.20, 0.96), left_aim=(CANT, 0.84, 0.54), right=(-0.48, 0.26, -0.40), turn=-1.34, lean=-0.04, sink=0.22, ahead=-0.16)),
        (0.88, dict(left=(0.08, 0.04, 0.90), left_aim=(CANT, 0.94, 0.32), right=(-0.44, -0.02, -0.14), turn=-1.0, sink=0.12, ahead=-0.06,
                    rf=(0.1, -0.40, 0), lf=(0.0, 0.32, 0))),
    ],
    # guard: how far the shield arm has closed in front of the body.
    "block": [
        (0.30, dict(guard=1.0, right=(-0.55, -0.05, -0.05), aim=(-0.45, 0.85, 0.15), turn=-0.28, lean=0.16, sink=0.22, ahead=0.06, rf=(0.14, -0.36, 0), lf=(0.1, 0.30, 0))),
        (0.42, dict(guard=0.86, turn=-0.22, lean=0.04, sink=0.26, ahead=-0.10)),
        (0.62, dict(guard=1.0, turn=-0.28, lean=0.15, sink=0.20, ahead=0.04, rf=(0.14, -0.36, 0), lf=(0.1, 0.30, 0))),
    ],
    # Without a shield the weapon is held across the body.
    "parry": [
        (0.30, dict(right=(-0.22, 0.16, 0.60), aim=(0.88, 0.42, 0.22), turn=0.10, lean=0.10, sink=0.20, rf=(0.14, -0.36, 0), lf=(0.1, 0.30, 0))),
        (0.42, dict(right=(-0.22, 0.14, 0.46), lean=-0.04, sink=0.26, ahead=-0.12)),
        (0.62, dict(right=(-0.22, 0.16, 0.58), turn=0.10, lean=0.08, sink=0.18, ahead=0.0, rf=(0.14, -0.36, 0), lf=(0.1, 0.30, 0))),
    ],
    "hit": [
        (0.20, dict(turn=0.42, lean=-0.34, roll=0.10, sink=0.14, ahead=-0.26, eyes=0.0, nod=-0.34, look=-0.2, right=(-0.62, -0.15, 0.34), aim=(-0.70, 0.60, 0.25),
                    left=(0.66, -0.10, 0.30), rf=(0.1, -0.34, 0), lf=(0.1, 0.04, 0.08))),
        (0.48, dict(turn=0.20, lean=0.12, roll=0.0, sink=0.16, ahead=-0.20, eyes=0.3, nod=0.18, rf=(0.1, -0.34, 0), lf=(0.1, 0.06, 0))),
    ],
    # The guard is gone: thrown back, two steps to stay up, then swaying until the head clears.
    "stagger": [
        (0.08, dict(turn=0.55, lean=-0.44, roll=0.14, sink=0.12, ahead=-0.24, eyes=0.0, nod=-0.45, look=-0.30, right=(-0.78, 0.05, 0.10), aim=(-0.85, 0.50, 0.10),
                    left=(0.80, 0.10, 0.10), rf=(0.1, -0.44, 0.10), lf=(0.1, 0.02, 0))),
        (0.20, dict(turn=0.20, lean=-0.10, roll=-0.06, sink=0.26, ahead=-0.42, nod=0.20, rf=(0.12, -0.62, 0), lf=(0.12, -0.10, 0.12), right=(-0.70, -0.40, 0.10), aim=(-0.70, 0.10, 0.60),
                    left=(0.70, -0.40, 0.10))),
        (0.32, dict(turn=-0.22, lean=0.34, roll=-0.14, sink=0.30, ahead=-0.46, nod=0.50, look=0.20, rf=(0.14, -0.62, 0), lf=(0.16, -0.22, 0), right=(-0.46, -0.80, 0.24), aim=(-0.30, -0.45, 0.84),
                    left=(0.46, -0.80, 0.20))),
        (0.50, dict(turn=0.14, lean=0.38, roll=0.12, sink=0.28, ahead=-0.42, nod=0.52, look=-0.22, right=(-0.40, -0.84, 0.28), aim=(-0.20, -0.50, 0.84), left=(0.50, -0.80, 0.24))),
        (0.68, dict(turn=-0.12, lean=0.34, roll=-0.09, sink=0.26, ahead=-0.40, eyes=0.0, nod=0.44, look=0.18, right=(-0.48, -0.80, 0.28), aim=(-0.30, -0.40, 0.86), left=(0.44, -0.80, 0.26))),
        (0.86, dict(turn=0.06, lean=0.12, roll=0.0, sink=0.14, ahead=-0.24, nod=0.02, look=0.0, rf=(0.12, -0.44, 0), lf=(0.12, -0.06, 0))),
    ],
}

# Hands follow the torso here, so they stay beside it on the way down.
FALL = [
    (0.0, dict(turn=0.0, lean=0.0, roll=0.0, height=1.0, ahead=0.0, nod=0.0)),
    (0.16, dict(turn=0.40, lean=-0.30, height=0.92, ahead=-0.20, nod=-0.35, rf=(0.1, -0.30, 0), lf=(0.1, 0.10, 0.10))),
    (0.36, dict(turn=0.30, lean=-0.42, roll=0.12, height=0.66, ahead=-0.34, nod=0.30, rf=(0.2, -0.22, 0), lf=(0.2, 0.42, 0.0))),
    (0.56, dict(turn=0.14, lean=-1.02, roll=0.10, height=0.36, ahead=-0.55, nod=0.25, rf=(0.26, 0.24, 0.05), lf=(0.3, 0.70, 0.18))),
    (0.70, dict(turn=0.08, lean=-1.50, roll=0.05, height=0.20, ahead=-0.70, nod=-0.10, rf=(0.30, 0.62, 0.05), lf=(0.35, 0.82, 0.10))),
    (0.80, dict(lean=-1.42, height=0.25, ahead=-0.72, nod=0.12)),
    (0.90, dict(lean=-1.50, roll=0.05, height=0.20, ahead=-0.72, nod=-0.06, rf=(0.32, 0.66, 0.0), lf=(0.38, 0.82, 0.0))),
    (1.0, dict(turn=0.08, lean=-1.50, roll=0.05, height=0.20, ahead=-0.72, nod=-0.06, rf=(0.32, 0.66, 0.0), lf=(0.38, 0.82, 0.0))),
]


def _r(a, i):
    c, s = cos(a), sin(a)
    j, k = (i + 1) % 3, (i + 2) % 3
    m = np.eye(3)
    m[j, j] = m[k, k] = c
    m[j, k], m[k, j] = -s, s
    return m


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quaternion(m):
    """glTF order, x y z w."""
    t = np.trace(m)
    if t > 0:
        s = 2 * (t + 1) ** 0.5
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * max(1e-12, 1 + m[i, i] - m[j, j] - m[k, k]) ** 0.5
        q = [0.0] * 4
        q[i], q[j], q[k], q[3] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s, (m[k, j] - m[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def slerp(a, b, t):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + t * (b - a)
    else:
        angle = acos(d)
        q = (sin((1 - t) * angle) * a + sin(t * angle) * b) / sin(angle)
    return q / np.linalg.norm(q)


def upright_to(aim):
    """Axes of a held object pointing along `aim`. The shortest turn from upright keeps a blade's flat,
    or the front of a bow, towards the actor's heading."""
    w = _unit(aim)
    if w[1] < -0.9999:
        return _r(pi, 0)
    k = np.array([w[2], 0.0, -w[0]])
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + w[1])


def _curve(times, values, u):
    """Monotone cubic through the keys. It passes through each pose without overshooting it."""
    x, y = np.asarray(times, float), np.asarray(values, float).reshape(len(times), -1)
    if u <= x[0] or len(x) == 1:
        return y[0]
    if u >= x[-1]:
        return y[-1]
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    if len(x) > 2:
        a, b = d[:-1], d[1:]
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = a * b > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(same, (w1 + w2) / (w1 / a + w2 / b), 0.0)
    i = int(np.searchsorted(x, u, side="right")) - 1
    t = (u - x[i]) / h[i, 0]
    return (
        (1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * h[i] * m[i]
        + t * t * (3 - 2 * t) * y[i + 1] + t * t * (t - 1) * h[i] * m[i + 1]
    )


def _toward(a, b):
    """The way over the sphere from one direction to another: which way to turn, as long as the angle between them."""
    side = b - np.dot(a, b) * a
    if np.linalg.norm(side) < 1e-6:
        if np.dot(a, b) > 0:
            return np.zeros(3)
        # Two directions that are opposite have no shortest way. A blade goes round in front of its owner.
        side = np.array([0.0, 0.0, 1.0]) - a[2] * a if abs(a[2]) < 0.9 else np.array([0.0, 1.0, 0.0]) - a[1] * a
    return acos(float(np.clip(np.dot(a, b), -1, 1))) * _unit(side)


def _carried(a, b, along):
    """Something fixed to a stick that turns from direction a to direction b by the shortest way."""
    axis, c = np.cross(a, b), max(-0.9999, float(np.dot(a, b)))
    return c * along + np.cross(axis, along) + axis * np.dot(axis, along) / (1 + c)


def _turned(a, way):
    angle = float(np.linalg.norm(way))
    return a if angle < 1e-9 else cos(angle) * a + sin(angle) / angle * way


def _aimed(times, values, u):
    """`_curve` for a direction. It turns over the sphere, so a blade drawn back and one struck forward are half a turn
    apart in time too. Between the plain numbers the way led close past zero, and the blade flipped over in one frame."""
    x, y = np.asarray(times, float), [_unit(v) for v in values]
    if u <= x[0] or len(x) == 1:
        return y[0]
    if u >= x[-1]:
        return y[-1]
    h = np.diff(x)
    m = [np.zeros(3) for _ in y]
    for i in range(1, len(y) - 1):
        a, b = -_toward(y[i], y[i - 1]) / h[i - 1], _toward(y[i], y[i + 1]) / h[i]
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        same = a * b > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            m[i] = np.where(same, (w1 + w2) / (w1 / a + w2 / b), 0.0)
        m[i] = m[i] - np.dot(m[i], y[i]) * y[i]
    i = int(np.searchsorted(x, u, side="right")) - 1
    t = (u - x[i]) / h[i]
    # The same cubic, drawn with a ruler that lies on the sphere.
    line = [y[i], _turned(y[i], h[i] / 3 * m[i]), _turned(y[i + 1], -h[i] / 3 * m[i + 1]), y[i + 1]]
    while len(line) > 1:
        line = [_turned(a, t * _toward(a, b)) for a, b in zip(line, line[1:])]
    return line[0]


AIMS = {"aim", "left_aim"}


def _at(channel, times, values, u):
    return _aimed(times, values, u) if channel in AIMS else _curve(times, values, u)


ANGLES = {"turn", "lean", "roll", "nod", "look"}


def _keyed(pose):
    """A written pose in the units of this module. Angles are written in degrees."""
    return {k: tuple(v) if len(v) == 3 else v[0] * pi / 180 if k in ANGLES else v[0] for k, v in pose.items()}


def written(name):
    """A built-in attack as a program would write it, to copy and change."""
    from .program import Attack

    if STRIKES.get(name, ("",))[0] != "swing":
        raise ValueError(f"{name} is not a swing strike; use {', '.join(sorted(k for k, v in STRIKES.items() if v[0] == 'swing'))}")

    def plain(k, v):
        return [round(float(x) * (180 / pi if k in ANGLES else 1), 4) for x in np.atleast_1d(v)]

    return Attack(id=f"my_{name}", contact=CONTACT[name], both=name in TWO_HANDED,
                  keys=[{"t": t, "pose": {k: plain(k, v) for k, v in key.items()}} for t, key in SCORES[name]])


class Actor:
    """Joint measurements and the rest pose, read from the assembled scene."""

    def __init__(self, scene, build, rest, temper=None):
        self.build = build
        self.ids = scene.ids
        nodes = scene.doc["nodes"]
        self.at = {n: np.array(nodes[i]["translation"], float) for n, i in scene.ids.items()}
        self.fixed = {n: matrix(nodes[i]["rotation"]) if "rotation" in nodes[i] else np.eye(3) for n, i in scene.ids.items()}
        self.rest = rest
        self.keys = []
        self.arms = {}
        # A body with a separate chest twists at the waist. Its arms hang from the chest.
        self.waist = self.at.get("chest")
        for side, _ in SIDES:
            socket = "shoulder_" + side
            offset, turn = (self.at[socket], self.fixed[socket]) if socket in self.ids else (self.at["arm_" + side], np.eye(3))
            if self.waist is not None:
                offset = offset + self.waist
            upper = -self.at["forearm_" + side][1]
            # What a hand holds sits in the fist, so the arm reaches there with the fist and not with the wrist.
            fore = -self.at["hand_" + side][1] + build.palm
            self.arms[side] = (offset, turn, upper, fore)
        self.temper = temper or Temper()
        self.slouch = 0.05 * build.leg if build.lean or build.sway else 0.0
        self.low = 0.42 * self.temper.crouch * build.leg
        self.reach = self.arms["right"][2] + self.arms["right"][3]
        self.chest = np.array([0, self.arms["right"][0][1], 0])
        self.held = {"right": "weapon" if "weapon" in self.ids else None}
        self.held["left"] = next((n for n in ("bow", "offhand") if n in self.ids), None)
        self.stance = None
        self.carriage = None
        self.scores, self.contact, self.strikes, self.both, self.free = SCORES, CONTACT, STRIKES, TWO_HANDED, ONE_HANDED
        self.neutral = {}
        for side, _ in SIDES:
            offset, turn, upper, fore = self.arms[side]
            a = turn @ matrix(rest["arm_" + side, "rotation"])
            f = a @ matrix(rest["forearm_" + side, "rotation"])
            h = f @ matrix(rest["hand_" + side, "rotation"])
            p = offset + a @ (0, -upper, 0) + f @ (0, -fore, 0)
            self.neutral[side] = ((p - self.chest) / self.reach, self.grip(side, h)[:, 1])
        if self.held["left"] == "bow":
            self.hold("left", *READY_BOW)

    def learn(self, attacks):
        """Add the attacks a program writes itself to the ones built in."""
        for a in attacks:
            if a.id in SCORES or a.id in STRIDES:
                raise ValueError(f"{a.id} is built in; give the attack another name")
            if not a.blow and (not a.keys or not a.keys[0].t <= a.contact <= a.keys[-1].t):
                raise ValueError(f"{a.id} needs keys before and after its contact at {a.contact:g}")
        found = {a.id: poses(a.blow, a.both) if a.blow else (a.contact, [(k.t, _keyed(k.pose)) for k in a.keys]) for a in attacks}
        self.scores = {**self.scores, **{name: keys for name, (_, keys) in found.items()}}
        self.contact = {**self.contact, **{name: contact for name, (contact, _) in found.items()}}
        self.strikes = {**self.strikes, **{a.id: ("swing", None) for a in attacks}}
        self.both = self.both | {a.id for a in attacks if a.both}
        # An attack that places the left hand itself takes it off the weapon, also in a two-handed stance.
        self.free = self.free | {a.id for a in attacks if not a.both and any("left" in pose for _, pose in found[a.id][1])}

    def carry(self, name):
        """Take up a named stance in place of the kit's own carriage."""
        stance = STANCES[name]
        targets = {"right": (np.array(stance.right), _unit(stance.aim))}
        if stance.both:
            targets = self.both_hands(targets["right"], np.eye(3), stance.spread)
        for side, target in targets.items():
            self.hold(side, *target)
        self.stance = stance

    def hold(self, side, hand, aim):
        """Rest with this hand here and what it holds pointing there."""
        held = {}
        self.arm(held, side, dict(SIDES)[side], self.chest + hand * self.reach, upright_to(aim), 1.0)
        self.rest = {**self.rest, **held}
        self.neutral[side] = (hand, aim)

    def grip(self, side, hand):
        """World axes of the thing in this hand, or of the hand itself."""
        name = self.held[side]
        return hand @ self.fixed[name] if name else hand

    def key(self, name):
        if name not in self.ids:
            raise ValueError(f"this action needs the {name} part")

    def leg(self, pose, side, s, body, frame, target, yaw=0.0, pitch=0.0):
        """Two-bone leg in the turned torso's frame. The sole keeps its heading and pitch on the ground."""
        hip = body + frame @ self.at["thigh_" + side]
        v = frame.T @ (np.asarray(target, float) - hip)
        length = self.build.leg
        d = float(np.clip(np.linalg.norm(v), 0.25 * length, 1.9999 * length))
        v = _unit(v)
        knee = 2 * acos(d / (2 * length))
        # Aim the leg, then open the knee along the foot's heading.
        side_angle = atan2(v[0], -v[1]) if v[1] < 0 else 0.0
        swing = _r(side_angle, 2)
        local = swing.T @ v
        swing = swing @ _r(atan2(-local[2], -local[1]), 0)
        thigh = swing @ _r(-knee / 2, 0)
        shin = _r(knee, 0)
        sole = _r(yaw, 1) @ _r(pitch, 0)
        pose["thigh_" + side, "rotation"] = quaternion(thigh)
        pose["shin_" + side, "rotation"] = quaternion(shin)
        pose["foot_" + side, "rotation"] = quaternion((frame @ thigh @ shin).T @ sole)
        return knee

    def arm(self, pose, side, s, hand, held, blend):
        """Two-bone arm. The hand and the axes of what it holds are in the torso's frame. Without `held` the wrist follows the arm."""
        offset, turn, upper, fore = self.arms[side]
        v = turn.T @ (hand - offset)
        d = float(np.clip(np.linalg.norm(v), abs(upper - fore) + 0.02, 0.9995 * (upper + fore)))
        v = _unit(v)
        # With the hand in front, the elbow hangs down, outward and slightly behind. From there it goes along with the
        # shortest turn of the arm. No elbow can be steady for every place of the hand; this one only flips where no arm
        # reaches, behind the other shoulder. A fixed direction for it flipped whenever the hand went down and back.
        front, pole = turn.T @ _unit((0.3 * s, -0.5, 0.8)), turn.T @ np.array([0.55 * s, -0.75, -0.42])
        across = _unit(_carried(front, v, pole - np.dot(pole, front) * front))
        x = (upper**2 - fore**2 + d**2) / (2 * d)
        elbow = x * v + max(0.0, upper**2 - x * x) ** 0.5 * across
        a, f = _unit(elbow), _unit(d * v - elbow)
        hinge = np.cross(f, a)
        hinge = _unit(hinge) if np.linalg.norm(hinge) > 1e-6 else np.array([1.0, 0, 0])
        upper_frame = np.column_stack([hinge, -a, np.cross(hinge, -a)])
        fore_frame = np.column_stack([hinge, -f, np.cross(hinge, -f)])
        turns = {"arm_": upper_frame, "forearm_": upper_frame.T @ fore_frame}
        if held is None:
            pose["hand_" + side, "rotation"] = np.array(self.rest["hand_" + side, "rotation"], float)
        else:
            name = self.held[side]
            turns["hand_"] = (turn @ fore_frame).T @ (held @ self.fixed[name].T if name else held)
        for joint, m in turns.items():
            pose[joint + side, "rotation"] = slerp(np.array(self.rest[joint + side, "rotation"], float), quaternion(m), blend)


    def swing(self, pose, side, turned, bend):
        """The arm as it rests, `turned` at the shoulder in the frame of the trunk and with its elbow `bend` further closed. The
        wrist stays as it is."""
        turn = self.arms[side][1]
        upper, fore = (matrix(self.rest[joint + side, "rotation"]) for joint in ("arm_", "forearm_"))
        pose["arm_" + side, "rotation"] = quaternion(turn.T @ turned @ turn @ upper)
        # An elbow closes about its own axis, the way that brings the hand to the shoulder.
        closes = _r(bend, 0)
        if (fore @ closes @ (0, -1, 0))[1] < (fore @ closes.T @ (0, -1, 0))[1]:
            closes = closes.T
        pose["forearm_" + side, "rotation"] = quaternion(fore @ closes)
        pose["hand_" + side, "rotation"] = np.array(self.rest["hand_" + side, "rotation"], float)

    def both_hands(self, right, frame, spread=None):
        """Put the left hand on the weapon too, bringing the weapon in until that arm reaches it."""
        if spread is None:
            spread = HILT if self.shapes.get("weapon") in ("sword", "flamberge") else HAFT
        spacing = spread * max(self.build.gear, self.reach / PLATE_REACH)
        hand, aim = np.asarray(right[0], float) * self.reach, _unit(right[1])
        offset, _, upper, fore = self.arms["left"]
        shoulder = frame @ (offset - self.chest)
        for _ in range(3):
            span = hand + spacing * aim - shoulder
            over = np.linalg.norm(span) - 0.985 * (upper + fore)
            if over <= 0:
                break
            hand = hand - _unit(span) * over
        return {"right": (hand / self.reach, aim), "left": ((hand + spacing * aim) / self.reach, aim)}

    def mirrored(self, right):
        """Both empty hands do what the right one does, each on its own side. They come close and never cross."""
        hand, aim = np.asarray(right[0], float), np.asarray(right[1], float)
        out = 0.08 + 0.5 * (hypot(hand[0], 0.2) - hand[0])
        return {"right": (np.array([-out, *hand[1:]]), aim), "left": (np.array([out, *hand[1:]]), aim * (-1, 1, 1))}

    def guard(self, pose, frame, amount):
        """Close the shield arm. The forearm keeps the slope at which a mounted shield faces forward."""
        raised, slope = -1.2, -1.06
        for joint, m in (("arm_left", frame.T @ _r(-0.42, 1) @ _r(raised, 0)), ("forearm_left", _r(slope - raised, 0))):
            pose[joint, "rotation"] = slerp(np.array(self.rest[joint, "rotation"], float), quaternion(m), amount)


def score(actor, action, strike=None):
    """The pose list for an action. A named strike replaces the one the weapon would choose."""
    shapes, strikes = actor.shapes, getattr(actor, "strikes", STRIKES)
    empty = HELD.isdisjoint(shapes)
    if strike:
        if strike not in strikes or strikes[strike][0] != action:
            names = ", ".join(sorted(k for k, v in strikes.items() if v[0] == action))
            raise ValueError(f"{strike} is not a {action} strike; use {names}")
        # Two cuts in a row need a blade in each hand, or no blade at all.
        if (needs := strikes[strike][1]) and needs not in shapes and not (needs == "offhand" and empty and "shield" not in shapes):
            raise ValueError(f"{strike} needs a {needs}")
        return strike
    if action == "block" and "shield" not in shapes:
        return "parry"
    if action != "swing":
        return action
    if empty:
        return "slash" if "shield" in shapes else "flurry"
    style = STYLE[shapes["weapon"]]
    if "offhand" in shapes:
        return "flurry"
    # A smash needs both hands on the haft.
    return "chop" if style == "smash" and ("shield" in shapes or "bow" in shapes) else style


def _channels(actor, keys):
    """Collect the keyed values of each channel. Everything starts and ends in the rest pose."""
    right, left = actor.neutral["right"], actor.neutral["left"]
    zero = {"turn": 0.0, "lean": 0.0, "roll": 0.0, "nod": 0.0, "look": 0.0, "sink": 0.0, "ahead": 0.0,
            "right": right[0], "aim": right[1], "left": left[0], "left_aim": left[1], "guard": 0.0, "eyes": 1.0, "rf": (0, 0, 0), "lf": (0, 0, 0)}
    return {
        name: ([0.0, *(u for u, k in keys if name in k), 1.0], [rest, *(k[name] for _, k in keys if name in k), rest])
        for name, rest in zero.items()
        if any(name in k for _, k in keys)
    }


def _tempered(actor, name, u):
    """How far a blow has come at this part of its time. A heavy hand draws back slowly and then falls, and the moment in which it lands stays."""
    weight, lands = actor.temper.weight, actor.contact[name]
    slow = 2 ** ((0.55 if weight > 0 else 0.3) * weight)
    if u < lands:
        return lands * (u / lands) ** slow
    rest = (u - lands) / (1 - lands)
    return lands + (1 - lands) * (rest + rest ** slow) / 2


def goes_back(actor, name) -> float:
    """The part of its time at which a blow is over and the hand goes back to where it was: after the last pose of the blow."""
    last, times = actor.scores[name][-1][0], np.linspace(actor.contact[name], 1.0, 201)
    return float(np.interp(last, [_tempered(actor, name, u) for u in times], times))


def _swept(actor, name, u):
    keys = _channels(actor, actor.scores[name])
    if actor.strikes.get(name, ("",))[0] != "swing":
        return {channel: _at(channel, *track, u) for channel, track in keys.items()}
    # The same attack from another hand. The moment and the direction of the blow stay, the way to it changes.
    weight, fury = actor.temper.weight, actor.temper.fury
    u = _tempered(actor, name, u)
    more = {"turn": 1 + 0.35 * fury, "lean": 1 + 0.3 * weight + 0.2 * fury, "sink": 1 + 0.35 * weight, "ahead": 1 + 0.12 * fury}
    now = {channel: _at(channel, *track, u) * more.get(channel, 1.0) for channel, track in keys.items()}
    for side in ("right", "left"):
        if side in now:
            rest = np.asarray(actor.neutral[side][0], float)
            now[side] = rest + (now[side] - rest) * (1 + 0.18 * fury)
    if "lean" in now:
        stands = actor.build.lean
        asked = stands + np.maximum(now["lean"], 0.0)
        bends = stands + within(asked, BACK) - within(stands, BACK)
        now["lean"] = np.minimum(now["lean"], bends - stands)
        # The hips go down and forward for a part of the way that the shoulders now miss.
        part = GIVE * actor.chest[1] / actor.build.leg
        now["sink"] = now.get("sink", 0.0) + part * (np.cos(bends) - np.cos(asked))
        now["ahead"] = now.get("ahead", 0.0) + part * (np.sin(asked) - np.sin(bends))
    return now


def _cloth(pose, actor, lean, flap):
    if "cape" not in actor.ids:
        return
    # Cloth hangs, so a forward lean closes it onto the back and a fast turn or lunge opens it.
    # Someone lying down is on top of it, which leaves it flat.
    hang = max(0.08, 0.295 - 0.55 * max(lean, -0.3)) * (1 - 0.8 * _smooth((-lean - 0.4) / 0.9))
    for i in range(7):
        x = hang + 0.34 * flap if i == 0 else -0.033 + flap * (0.24 if i < 3 else 0.12)
        pose[f"mantle_{i}", "rotation"] = np.array([sin(x / 2), 0.0, 0.0, cos(x / 2)])


def _string(pose, actor, nock, loaded):
    """Bend the bowstring to the nock and keep the arrow on it until release."""
    y, z = BOW_TIP
    for name, s in (("string_upper", 1), ("string_lower", -1)):
        tip = np.array([0, s * y, z])
        span = np.array([0, 0, nock]) - tip
        pose[name, "rotation"] = np.array([sin(atan2(span[2], span[1]) / 2), 0, 0, cos(atan2(span[2], span[1]) / 2)])
        pose[name, "scale"] = np.array([1.0, float(np.linalg.norm(span)), 1.0])
    pose["arrow", "translation"] = np.array([0, 0, nock])
    pose["arrow", "scale"] = np.full(3, 1.0 if loaded else 0.001)


def joins(program) -> bool:
    """Does the left hand ever go to the weapon in the right one?"""
    shapes = {p.id: p.shape for p in program.parts}
    if "weapon" not in shapes or {"shield", "offhand", "bow"} & set(shapes):
        return False
    own = {a.id: ("swing", None) for a in program.attacks}
    actor, both = SimpleNamespace(shapes=shapes, strikes={**STRIKES, **own}), TWO_HANDED | {a.id for a in program.attacks if a.both}
    return bool(program.stance and STANCES[program.stance].both) or any(score(actor, p.action, p.strike) in both for p in program.phases if p.action == "swing")


def body_frame(turn, lean, roll):
    return _r(turn, 1) @ _r(lean, 0) @ _r(roll, 2)


def within(angle, most):
    """An angle a joint can do. Small ones stay as they are and large ones come close to the most, so nothing stops with a jerk."""
    return angle / (1 + (angle / most) ** 4) ** 0.25


def watching(frame, ahead, eyes=1.0):
    """The head on shoulders that stand like `frame`. Someone in control of himself keeps his eyes where they are, `ahead`,
    while the trunk turns and bends under them, as far as a neck goes. Without `eyes` the head goes where the trunk takes it."""
    way = frame.T @ ahead
    side, over, tilt = atan2(way[0, 2], way[2, 2]), asin(float(np.clip(-way[1, 2], -1, 1))), atan2(way[1, 0], way[1, 1])
    held = body_frame(*(within(angle, most) for angle, most in zip((side, over, tilt), NECK)))
    return slerp(quaternion(ahead), quaternion(held), eyes)


def _waist(actor, pose, chest, hips):
    """Turn the hips less than the chest when the body has a waist. Returns the frame that carries the legs."""
    if actor.waist is None:
        return chest
    pose["chest", "rotation"] = quaternion(hips.T @ chest)
    return hips


def pose(actor, action, u, seconds, start, cycles=0, strike=None):
    """Joint rotations for one instant of idle, run, swing, shoot, block, hit, stagger or fall."""
    b, leg = actor.build, actor.build.leg
    out = {}
    name = score(actor, action, strike)
    # A body with a posture of its own stands slightly bent, and every action starts and ends there.
    stand = np.array([0, b.hip - actor.slouch - actor.low, start])
    nock = BOW_TIP[1]
    loaded = True

    if name in STRIDES:
        return _stride(actor, name, u, start, cycles)
    if name == "idle":
        breath = sin(2 * pi * u) if seconds < 3 else sin(2 * pi * round(seconds / 2) * u)
        breath *= 1 + 0.5 * actor.temper.weight + 0.5 * actor.temper.fury
        sway = (1 + actor.temper.fury) * sin(2 * pi * u)
        body = stand + (0.006 * sway, -0.5 * (1 - cos(2 * pi * u)) * 0.028 * leg / 0.335, 0)
        angles = (0.03 * sway, b.lean + 0.018 * (1 - cos(2 * pi * u)), 0)
        frame = body_frame(*angles)
        right, left = actor.neutral["right"], actor.neutral["left"]
        lift = np.array([0, 0.018 * (1 - cos(2 * pi * u)), 0])
        targets = {"right": (right[0] + lift, right[1] + (0, 0, 0.05 * breath)), "left": (left[0] + lift, left[1])}
        feet = {s: (0, 0, 0) for _, s in SIDES}
        nod, look, eyes, blend, lean, flap = -0.02 * breath, 0.04 * sway, 1.0, 0.0, 0.0, 0.05 * (1 + breath)
        body_space = False
        base = True
    elif name == "fall":
        keys = {}
        for channel in ("turn", "lean", "roll", "height", "ahead", "nod", "rf", "lf"):
            rows = [(t, k[channel]) for t, k in FALL if channel in k]
            if channel in ("rf", "lf"):
                rows.insert(0, (0.0, (0, 0, 0)))
            keys[channel] = _curve([t for t, _ in rows], [v for _, v in rows], u)
        turn, lean, roll = (float(keys[c][0]) for c in ("turn", "lean", "roll"))
        upright = 1 - _smooth(u / 0.3)
        lean += b.lean * upright
        angles = (turn, lean, roll)
        frame = body_frame(*angles)
        body = np.array([0, stand[1] * float(keys["height"][0]), start + leg * float(keys["ahead"][0])])
        feet = {-1: keys["rf"], 1: keys["lf"]}
        out_u = _smooth(u / 0.7)
        right, left = actor.neutral["right"], actor.neutral["left"]
        targets = {
            "right": (right[0] + out_u * (np.array([-1.15, -0.68, -0.08]) - right[0]), right[1] + out_u * (np.array([-0.85, 0.5, 0.04]) - right[1])),
            "left": (left[0] + out_u * (np.array([1.15, -0.62, -0.08]) - left[0]), left[1] + out_u * (np.array([0.75, 0.6, 0.04]) - left[1])),
        }
        nod, look, blend = float(keys["nod"][0]), 0.0, _smooth(u / 0.15)
        eyes = 1 - blend
        flap = 0.8 * sin(pi * min(1, u / 0.7)) ** 2
        body_space, base = True, False
        loaded = u < 0.2
    else:
        now = _swept(actor, name, u)
        before = _swept(actor, name, max(0.0, u - 0.07))
        get = lambda k, default=0.0: float(now[k][0]) if k in now else default  # noqa: E731
        empty = action == "swing" and HELD.isdisjoint(actor.shapes)
        pair = empty and name in actor.both and "shield" not in actor.shapes
        # A trunk that turns takes one shoulder back. With both hands on the way it stays nearly square.
        twist = 0.4 if pair else 1.0
        turn, lean, roll = twist * get("turn"), get("lean") + b.lean, get("roll")
        frame = body_frame(turn, lean, roll)
        # Power comes from the ground up: the hips reach each pose a moment before the shoulders.
        lead = _swept(actor, name, min(1.0, u + 0.05))
        angles = tuple(float(lead[k][0]) + base_angle if k in lead else base_angle for k, base_angle in (("turn", 0.0), ("lean", b.lean), ("roll", 0.0)))
        angles = (twist * angles[0], *angles[1:])
        body = stand + (0, -leg * get("sink"), leg * get("ahead"))
        feet = {-1: now.get("rf", (0, 0, 0)), 1: now.get("lf", (0, 0, 0))}
        targets = {}
        for side, _ in SIDES:
            rest = actor.neutral[side]
            aim = now.get("aim" if side == "right" else "left_aim", rest[1])
            targets[side] = (now.get(side, rest[0]), aim)
        kept = actor.stance if actor.stance and actor.stance.both and name not in actor.free else None
        if pair:
            targets = actor.mirrored(targets["right"])
        elif kept or (name in actor.both and "shield" not in actor.shapes and actor.held["left"] is None):
            targets = actor.both_hands(targets["right"], frame, kept and kept.spread)
        nod, look, eyes = get("nod"), get("look"), get("eyes", 1.0)
        blend = _smooth(u / 0.14) * _smooth((1 - u) / 0.2)
        moved = {k: float(now[k][0] - before[k][0]) for k in ("turn", "ahead", "lean") if k in now}
        flap = min(0.8, 0.7 * abs(moved.get("turn", 0)) + 1.6 * max(0, moved.get("ahead", 0)) + 0.4 * abs(moved.get("lean", 0)))
        body_space, base = False, False
        if action == "shoot":
            release = actor.contact[name]
            loaded = u < release
            start_draw = SCORES[name][0][0]
            draw = _smooth((u - start_draw) / (SCORES[name][1][0] - start_draw)) if u < release else 0.0
            nock = BOW_TIP[1] - draw * 0.36
            if u >= release:
                # The string settles in two damped swings.
                t = (u - release) / 0.16
                nock += 0.035 * np.exp(-3 * t) * sin(4 * pi * t) if t < 1 else 0
            else:
                # The string hand travels on the nock from the moment it takes the string.
                hand, aim = targets["left"]
                on = np.asarray(hand, float) + upright_to(aim) @ (0, 0, nock * b.gear) / actor.reach
                taken = _smooth((u - start_draw + 0.10) / 0.10)
                targets["right"] = (targets["right"][0] + taken * (on - targets["right"][0]), targets["right"][1])
        if name in THROWN:
            out["weapon", "scale"] = np.full(3, 0.001 if actor.contact[name] <= u + 1e-6 and u < TAKEN else 1.0)

    # Lying down is one straight line. Everything else coils and leans from the waist.
    share = (0.95, 0.95, 0.95) if name == "fall" else (0.42, 0.45, 0.5)
    bare = not base and name != "fall" and empty
    hips = _waist(actor, out, frame, body_frame(*(k * a for k, a in zip(share, angles))))
    guarded = {} if base or name == "fall" else now
    out["body", "translation"] = body
    out["body", "rotation"] = quaternion(hips)
    out["head", "rotation"] = watching(frame, _r(look, 1) @ _r(nod + LEVEL, 0), eyes)
    for side, s in SIDES:
        foot = np.asarray(feet[s], float) * leg
        splay = s * min(0.5, 1.1 * abs(foot[0]) / leg)
        out_x = s * (actor.at["thigh_left"][0] + foot[0])
        actor.leg(out, side, s, body, hips, (out_x, b.ankle + foot[2], start + foot[1]), splay)
        if base:
            for joint in ("arm_", "forearm_", "hand_"):
                q = np.array(actor.rest[joint + side, "rotation"], float)
                out[joint + side, "rotation"] = q
            tilt = 0.03 * (1 - cos(2 * pi * u)) * (1 if s < 0 else 0.8)
            out["arm_" + side, "rotation"] = quaternion(matrix(out["arm_" + side, "rotation"]) @ _r(-tilt, 0))
            continue
        hand, aim = targets[side]
        hand, held = np.asarray(hand, float) * actor.reach, upright_to(aim)
        if not body_space:
            # Targets keep the actor's heading, so a turning torso does not drag the weapon off its line.
            hand, held = frame.T @ hand, frame.T @ held
        actor.arm(out, side, s, actor.chest + hand, None if bare else held, blend)
        if side == "left" and "guard" in guarded:
            actor.guard(out, frame, float(guarded["guard"][0]))
    _cloth(out, actor, lean, flap)
    if "bow" in actor.ids:
        _string(out, actor, nock, loaded)
    return out


@dataclass(frozen=True)
class Stride:
    """How a body covers ground. Lengths are in legs, times in cycles and angles in radians."""

    duty: float  # share of a cycle each foot is down; under a half leaves the ground
    stride: float
    bounce: float  # positive falls onto each stance leg, negative rises over it
    sink: float
    lean: float
    turn: float
    roll: float
    lift: float
    heel: float  # toe-up angle when the foot lands
    push: float  # heel-up angle when it leaves
    pump: float  # travel of the hands
    hand: tuple[float, float, float]
    aim: tuple[float, float, float]
    cycles: float  # per second for the plate body


STRIDES = {
    # Both feet leave the ground and the weapon is carried low.
    "run": Stride(0.36, 1.5, 0.13, 0.10, 0.24, 0.20, 0.0, 0.62, 0.0, 0.55, 0.42, (0.46, -0.52, 0.16), (0.55, 0.35, 0.75), 1.9),
    # A heavy advance on guard. One foot is always down, the body rises over it and the shoulders roll.
    "march": Stride(0.60, 1.18, -0.045, 0.13, 0.12, 0.17, 0.055, 0.30, 0.30, 0.50, 0.17, (0.50, -0.50, 0.26), (0.32, 0.78, 0.54), 1.15),
}


@dataclass(frozen=True)
class Carriage:
    """What a body does over its steps when it walks out of the way it stands. Lengths are in legs, angles in radians and
    times in cycles. A real walker goes over the foot that stands, lets the hip of the other leg drop, rolls each foot from
    its heel to its ball, and has a hand furthest back when its own foot lands. What a hand holds stays in the hold it
    rests in, so no wrist has to follow a place that was chosen for the march."""

    sink: float  # how far the hips stay under their standing height
    shift: float  # how far the body goes over the foot that stands, as a share of the way to it
    list: float  # how far the hips roll against the chest, toward the leg that swings
    sole: tuple[float, float]  # the ball of a foot ahead of its ankle and the heel behind it
    after: float  # how long after its own foot lands a hand is furthest back, and its shoulder with it
    carried: float  # how far an arm swings back and forth from the shoulder when its hand has something in it
    borne: float  # how far an arm with a shield does
    loose: tuple[float, float]  # how far an empty arm does, and how far its elbow closes in front


NATURAL = {
    # Who runs holds his weapon still.
    "run": Carriage(0.10, 0.12, 0.08, (0.36, 0.12), 0.05, 0.10, 0.03, (0.60, 0.70)),
    # The standing knee is nearly straight, and an empty hand goes as far as those of people who were recorded walking.
    "march": Carriage(0.06, 0.25, 0.12, (0.36, 0.12), 0.05, 0.13, 0.04, (0.36, 0.30)),
}


def _tipped(ankle, sole, angle):
    """How far an ankle rises and goes forward when its foot tips and stays on the ground: about its ball when the heel
    comes up, about its heel when the toes do."""
    far = sole[0] if angle > 0 else -sole[1]
    return abs(far) * sin(abs(angle)) - ankle * (1 - cos(angle)), far * (1 - cos(angle)) + ankle * sin(angle)


def gait(actor, name) -> Stride:
    """The stride of this figure. A heavy one falls deeper into each step, rolls more and lifts its feet less."""
    g, weight, fury = STRIDES[name], actor.temper.weight, actor.temper.fury
    return replace(g, bounce=g.bounce * (1 + 0.8 * weight), sink=g.sink + 0.05 * weight, lean=g.lean * (1 + 0.5 * fury), turn=g.turn * (1 + 0.4 * fury),
                   roll=g.roll * (1 + 0.9 * weight + 0.5 * fury), lift=g.lift * (1 - 0.25 * weight), pump=g.pump * (1 + 0.4 * fury),
                   cycles=g.cycles * (1 - 0.15 * weight))


def _stride(actor, name, u, start, cycles):
    """Alternating steps, by the rule in `footfall` for one pair of legs. Stance feet move back at the speed of the body,
    so they hold still on the ground once it is up to speed. The first and last half cycles blend from and to standing.
    """
    b, leg, g = actor.build, actor.build.leg, gait(actor, name)
    natural = NATURAL[name] if actor.carriage else None
    out = {}
    phase = u * cycles
    ramp = _smooth(min(phase, cycles - phase) / 0.5)
    duty, stride = g.duty, g.stride * leg
    body_z = start + travel(actor, u, cycles, name)
    bounce = g.bounce * leg * ramp * cos(4 * pi * (phase - duty / 2 - 0.25))
    lean = b.lean + ramp * g.lean
    half = actor.at["thigh_left"][0]
    if natural:
        over = ramp * cos(2 * pi * (phase - duty / 2))  # 1 when the right foot carries the body, -1 when the left one does
        # A shoulder is furthest back with its hand, and leans over the leg that stands.
        turn = -ramp * g.turn * cos(2 * pi * (phase - natural.after))
        tilt = (0.6 * b.sway + g.roll) * over
        frame = body_frame(turn, lean, tilt)
        hips = _waist(actor, out, frame, body_frame(-0.7 * turn, 0.45 * lean, tilt - natural.list * over))
        sink = natural.sink + g.sink - STRIDES[name].sink
        body = np.array([-natural.shift * half * over, b.hip - actor.low - actor.slouch * (1 - ramp) - sink * leg * ramp + bounce, body_z])
    else:
        turn = ramp * g.turn * sin(2 * pi * (phase - duty / 2) + pi / 2)
        tilt = ramp * (0.6 * b.sway + g.roll) * sin(2 * pi * phase)
        frame = body_frame(turn, lean, tilt)
        # The hips swing with the leading leg, against the shoulders.
        hips = _waist(actor, out, frame, body_frame(-0.7 * turn, 0.45 * lean, tilt))
        body = np.array([0, b.hip - actor.low - actor.slouch * (1 - ramp) - g.sink * leg * ramp + bounce, body_z])
    carried = {}
    # A weapon held in a stance and a bow stay there and only ride the steps.
    for side in ("right",) * bool(actor.stance) + ("left",) * ("bow" in actor.ids):
        hand, aim = actor.neutral[side]
        ride = ramp * np.array([0.02 * sin(2 * pi * phase), 0.03 * cos(4 * pi * phase), 0.05 * sin(2 * pi * phase)])
        carried[side] = (hand + ride, aim + 0.06 * ramp * np.array([sin(2 * pi * phase), 0, 0]))
    if actor.stance and actor.stance.both:
        carried = actor.both_hands(carried["right"], frame, actor.stance.spread)
    for (side, s), lag in zip(SIDES, lags(1)[0]):
        p = (phase + lag) % 1.0
        z, lift, t = step(p, duty, stride, g.lift * leg)
        if t is None:
            pitch = g.push * max(0, p / duty - 0.6) / 0.4 - g.heel * max(0, 1 - p / duty / 0.2)
        else:
            pitch = g.push + 0.45 * sin(pi * t) - (g.push + g.heel if g.heel else 0.75) * t
        rise = ahead = 0.0
        if natural:
            # A foot in the air comes off its ball and goes to its heel.
            rise, ahead = ((1 - sin(pi * t) if t else 1) * v for v in _tipped(b.ankle, (natural.sole[0] * leg, natural.sole[1] * leg), ramp * pitch))
        actor.leg(out, side, s, body, hips, (s * half, b.ankle + ramp * lift + rise, body_z + ramp * z + ahead), 0.0, ramp * pitch)
        rest = actor.neutral[side]
        if side in carried:
            hand, aim = carried[side]
        elif natural:
            # An arm swings from the shoulder as it hangs when the body stands, so what it holds stays in its hold. The trunk
            # leans, turns and rolls under it, as it does under the head.
            swing = ramp * cos(2 * pi * (p - natural.after)) * g.pump / STRIDES[name].pump
            far, bend = (natural.carried, 0.0) if actor.held[side] else (natural.borne, 0.0) if s > 0 and "shield" in actor.ids else natural.loose
            actor.swing(out, side, frame.T @ _r(far * swing, 0), bend * far * max(0.0, -swing))
            continue
        else:
            # Arms pump against the legs.
            swing = cos(2 * pi * (p - duty / 2)) * ramp
            hand = np.array([s * g.hand[0], g.hand[1], g.hand[2] - g.pump * swing])
            aim = np.array([s * g.aim[0], g.aim[1], g.aim[2] - 0.83 * g.pump * swing])
            hand = rest[0] + ramp * (hand - rest[0])
            aim = rest[1] + ramp * (aim - rest[1])
        actor.arm(out, side, s, actor.chest + frame.T @ (hand * actor.reach), frame.T @ upright_to(aim), ramp)
    out["body", "translation"] = body
    out["body", "rotation"] = quaternion(hips)
    out["head", "rotation"] = watching(frame, _r(LEVEL, 0))
    _cloth(out, actor, b.lean + 0.35 * (lean - b.lean), ramp * (0.85 + 0.12 * sin(4 * pi * phase)))
    if "bow" in actor.ids:
        _string(out, actor, BOW_TIP[1], True)
    return out


def travel(actor, u, cycles, name="run"):
    """Integrate the speed. One cycle at full speed covers stride / duty."""
    return _covered(STRIDES[name].stride * actor.build.leg / STRIDES[name].duty, u, cycles)


def posture(actor, pose, start, roll=0.0):
    """Give the stock walk or stance a body's own lean and roll, with the feet left where they were."""
    b = actor.build
    if not (b.lean or b.sway):
        return
    body = np.array(pose["body", "translation"], float)
    feet = {}
    for side, s in SIDES:
        hip = body + (s * b.hips, 0, 0)
        thigh = matrix(pose["thigh_" + side, "rotation"])
        shin = thigh @ matrix(pose["shin_" + side, "rotation"])
        feet[side] = hip + thigh @ (0, -b.leg, 0) + shin @ (0, -b.leg, 0)
    body[0] -= 0.35 * roll * b.leg
    body[1] -= actor.slouch + actor.low
    shoulders = body_frame(-0.8 * roll, b.lean, roll)
    frame = _waist(actor, pose, shoulders, body_frame(0.6 * roll, 0.45 * b.lean, roll))
    pose["body", "translation"] = body
    pose["body", "rotation"] = quaternion(frame)
    pose["head", "rotation"] = watching(shoulders, matrix(pose["head", "rotation"]))
    for side, s in SIDES:
        actor.leg(pose, side, s, body, frame, feet[side])
