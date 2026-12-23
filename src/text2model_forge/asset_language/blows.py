"""Find the poses of an attack that a program describes instead of measuring.

`attack hew from high-right to low-left both lunge weight 0.8` says where the weapon starts, where it ends, what the
feet do and how much force is behind it. Everything else follows from the path: a weapon that starts high on the right
turns the trunk to the right and leans it back, one that ends in the ground takes the hips down with it. The result is
an ordinary list of poses for `combat`, in its units, so one description fits a goblin and an ogre.
"""

from __future__ import annotations

import numpy as np

from .program import Blow

LEVEL = {"high": 1.0, "low": -1.0, "ground": -1.6}
# Leg lengths for each foot (out, forward, up) and the hips at the blow, by what the feet do.
FEET = {"planted": (0.20, -0.22, 0.12), "step": (0.56, -0.36, 0.34), "lunge": (0.74, -0.50, 0.48), "leap": (0.84, 0.08, 0.56)}


def _place(name: str) -> tuple[float, float]:
    """Side and level of a named place: the figure's left is positive, its shoulders are at 0."""
    level, _, side = name.partition("-")
    return {"left": 1.0, "right": -1.0}.get(side or level, 0.0), LEVEL.get(level, 0.0)


def _toward(*vector):
    return tuple(np.array(vector, float) / np.linalg.norm(vector))


def _mix(a, b, t):
    return tuple((1 - t) * np.asarray(a, float) + t * np.asarray(b, float))


def rhythm(blow: Blow) -> tuple[float, float, float, float, float]:
    """The moments of a blow, as shares of its time: gathered, how long it hangs there, landing, through and held.
    Heavy blows gather longer, wait at the top and then come down faster. Whatever body strikes keeps this time."""
    w, leap = blow.weight, blow.feet == "leap"
    gathered = 0.22 + 0.12 * w + 0.16 * leap
    hung = 0.10 * max(0.0, w - 0.3)
    contact = gathered + hung + 0.15 - 0.03 * w
    return gathered, hung, contact, contact + 0.10, contact + 0.17 + 0.08 * w


def poses(blow: Blow, both: bool) -> tuple[float, list[tuple[float, dict]]]:
    """When the blow lands and the poses before and after it. Hands in arm lengths, feet in leg lengths, angles in radians."""
    (a, high), (b, low) = _place(blow.start), _place(blow.end)
    w, point = blow.weight, blow.lead == "point"
    drop, ground = max(high - low, 0) / 2, low < -1
    up, down = max(high, 0), max(-high, 0)
    force = 0.75 + 0.6 * w
    step, rear, reach = FEET[blow.feet]
    leap = blow.feet == "leap"
    gathered, hung, contact, through, stay = rhythm(blow)

    if point:
        # A point stays on its target. The arm draws it back along its own line.
        cocked = (-0.46, 0.45 * up - 0.42 * (1 - up), -0.44 + 0.10 * up)
        behind = _toward(0.14, -0.20 * up + 0.12 * down, 1.0)
        struck = (-0.14, {1: 0.18, 0: -0.12}.get(max(low, -1), -0.26), 0.68)
        at = _toward(0.04, {1: 0.28, 0: 0.0}.get(low, -0.70 if ground else -0.34), 1.0)
        end, ends = _mix(struck, cocked, 0.08), at
    else:
        # An arm that starts across the body cannot also go behind it.
        cocked = (-0.10 + 0.42 * a, 0.10 + (0.60 if high > 0 else 0.50) * max(high, -1.2), 0.05 - 0.28 * max(-a, 0) + 0.30 * max(a, 0) - 0.10 * up * (a == 0))
        behind = _toward((0.35 + 0.5 * (high == 0)) * a, 0.22 + (0.40 if high > 0 else 0.55) * max(high, -1), -0.70)
        struck = (-0.06 + 0.10 * b, -0.46 if ground else 0.02 + 0.10 * high + 0.18 * max(low, -1), 0.72 if ground else 0.88)
        at = _toward(0.15 * b - 0.05 * a, -0.62 if ground else 0.12 * low - 0.06 * drop, 1.0)
        end = struck if ground else (-0.05 + 0.50 * b, {1: 0.58, 0: -0.12}.get(low, -0.44), 0.50 if b or low > 0 else 0.72)
        ends = at if ground else _toward(0.95 * b + 0.05, 0.85 if low > 0 else 0.10 * (low == 0) - 0.40 * (low < 0), 0.30 if b or low > 0 else 0.90)

    turn = 0.48 * a - 0.14 - 0.10 * point
    gather = dict(right=cocked, aim=behind, turn=turn * force, lean=(-0.06 - 0.20 * up + 0.14 * down) * force, sink=0.12 - 0.12 * up + 0.22 * down,
                  ahead=-0.12, rf=(0.12, -0.30, 0), lf=(0.12, 0.12, 0.08 + 0.12 * up), nod=-0.10 * up, look=-0.6 * turn)
    swung = 0.12 + 0.22 * b * (not point)
    strike = dict(right=struck, aim=at, turn=swung, lean=(0.18 + 0.16 * drop + 0.16 * ground + 0.08 * point) * force,
                  sink=(0.18 + 0.08 * drop + 0.16 * ground + 0.10 * (blow.feet == "lunge")) * force, ahead=reach,
                  rf=(0.13, rear, 0), lf=(0.13, step, 0), nod=-0.12 - 0.12 * drop, look=-0.1)
    rising = low > high
    follow = dict(right=end, aim=ends, turn=swung + 0.40 * b * (not point), lean=strike["lean"] * (0.35 if rising else 1.08), sink=strike["sink"] * (0.6 if rising else 1.06),
                  ahead=reach + 0.02, look=-0.3 * b * (not point))
    halfway = dict(right=(*_mix(cocked, struck, 0.45)[:2], 0.48), aim=behind if point else _toward(0.8 * behind[0], max(behind[1], 0) + 0.25 * (high != low), 0.40),
                   turn=turn * 0.25, lean=0.10, ahead=0.5 * reach, lf=(0.13, 0.8 * step, 0.05))
    settle = dict(right=(-0.34, -0.42, 0.44), aim=(0.0, 0.55, 0.80), turn=0.4 * follow["turn"], lean=0.4 * strike["lean"], sink=0.5 * strike["sink"], ahead=0.6 * reach,
                  lf=(0.12, 0.8 * step, 0), rf=(0.12, 0.9 * rear, 0), nod=0.0, look=0.0)
    if not both:
        # The free hand balances the one that strikes.
        gather["left"], strike["left"], follow["left"] = (0.34, -0.24, 0.60), (0.47, -0.35, 0.02), (0.50, -0.42, -0.18)

    keys = [(gathered, gather)]
    if leap:
        keys = [(0.5 * gathered, dict(right=_mix(cocked, (-0.5, -0.3, -0.1), 0.6), lean=0.40, sink=0.50, ahead=-0.12, rf=(0.12, -0.22, 0), lf=(0.12, 0.12, 0), nod=-0.3)),
                (gathered, {**gather, "sink": -0.70, "ahead": 0.24, "rf": (0.14, -0.20, 0.64), "lf": (0.14, 0.40, 0.84), "nod": 0.1})]
        halfway.update(sink=-0.50, rf=(0.14, 0.02, 0.50), lf=(0.14, 0.70, 0.46), ahead=0.8 * reach)
    if hung:
        # Still rising a little, so the pause is not a stop.
        keys.append((gathered + hung, {**{k: v for k, v in keys[-1][1].items() if k in ("aim", "sink", "ahead", "rf", "lf", "nod", "look")},
                                       "right": tuple(np.add(cocked, (0, 0.03 * up, -0.03))), "turn": gather["turn"] * 1.08, "lean": gather["lean"] * 1.12}))
    keys += [(contact - 0.07, halfway), (contact, strike), (through, follow), (stay, {**follow, "lean": follow["lean"] * 0.96}), ((1 + stay) / 2, settle)]
    return contact, keys
