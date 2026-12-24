"""Turn a neutral hand into editable Forge joint coordinates.

The detector supplies rest positions. One pose does not identify rotation
axes, couplings or stops. All such choices stay visible in the source.
"""
from __future__ import annotations

import numpy as np

from .joint_observations import HAND_POINTS, load_observations
from .program import key


# Preview priors in degrees, separate from all observed quantities. Each
# finger has one fan gain and three independently editable flexion gains.
_FINGERS = {
    "index": (10, (55, 75, 40)),
    "middle": (2, (58, 78, 42)),
    "ring": (-6, (62, 80, 45)),
    "little": (-13, (66, 84, 47)),
}


def _unit(v, label, floor=1.e-9):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length <= floor:
        raise ValueError(f"cannot resolve {label} from the neutral hand")
    return v / length


def _xyz(v):
    return ",".join(f"{c:.12g}" for c in v)


def hand_source(observations: dict) -> str:
    """Author the hand.forge controls from 21 metric markers in frame zero.

    Supply the anatomical side in the *input* frame. Mirror the side when
    reflecting coordinates. Rebuild for a new reference or coordinate system.
    The resulting program still needs these observations to resolve @markers.
    """
    frame = load_observations(observations)[0]
    side = observations.get("side")
    if side not in ("left", "right"):
        raise ValueError("choose hand side left or right")
    missing = [name for name in HAND_POINTS if frame.get(name) is None]
    if missing:
        raise ValueError("missing or uncertain neutral hand markers: " + ", ".join(missing))
    points = {name: np.asarray(frame[name]) for name in HAND_POINTS}
    wrist = points["wrist"]
    mcps = np.array([points[f"{name}_mcp"] for name in _FINGERS])
    palm = mcps.mean(axis=0) - wrist
    forward = _unit(palm, "palm length")
    length = np.linalg.norm(palm)
    span = mcps[-1] - mcps[0]
    lateral = _unit(span - forward * (span @ forward), "palm width", .05 * length)
    if np.any(np.diff(mcps @ lateral) <= 0):
        raise ValueError("expected an open hand with ordered knuckles")

    # The palm-facing direction is a polar vector, while each hinge is
    # axial. A reflected hand reverses the cross product and its handedness.
    fan = np.cross(lateral, forward)
    normal = fan if side == "left" else -fan
    bend = np.cross(forward, normal)
    cup = np.cross(lateral, normal)
    lines = [
        f'asset 1 palm "Neutral {side} hand with estimated axes and authored motion"',
        'part body skin - - "Open palm" graphite',
        f'skeleton body mm neutral {key([side, frame])}',
        '# Frame zero supplies the 21 @markers. Regenerate axes for a different reference.',
        '# The forearm and two palm bases are virtual pivots scaled to this hand.',
        '# All gains, limits and poses are author priors. No axis was measured in motion.',
        f'point forearm - {_xyz(1000 * (wrist - .8 * palm))}',
        'point wrist forearm @wrist',
        f'hinge wrist bend {_xyz(bend)} -35 35 25',
        f'hinge wrist deviate {_xyz(fan)} -20 20 15',
    ]
    for digit, gain in (("ring", 10), ("little", 18)):
        base = wrist + .3 * (points[digit + "_mcp"] - wrist)
        lines += [f"point {digit}_base wrist {_xyz(1000 * base)}",
                  f"hinge {digit}_base cup {_xyz(cup)} 0 25 {gain}"]

    for digit in (*_FINGERS, "thumb"):
        markers = [k for k in HAND_POINTS if k.startswith(digit + "_")]
        parent = digit + "_base" if digit in ("ring", "little") else "wrist"
        lines += ["", f"chain {parent} {digit} " + " ".join("@" + k for k in markers)]
        thumb = digit == "thumb"
        if thumb:
            # Carry the radial ray across the palm before flexing MCP and IP.
            lines += [f"hinge thumb.1 oppose {_xyz(-cup)} 0 75 65",
                      f"hinge thumb.1 sweep {_xyz(-fan)} -10 40 27"]
            gains = (None, 35, 30)
        else:
            spread, gains = _FINGERS[digit]
            lines.append(f"hinge {digit}.1 fan {_xyz(fan)} -15 15 {spread}")
        for i, (a, b, gain) in enumerate(zip(markers, markers[1:], gains), 1):
            ray = _unit(points[b] - points[a], f"{a} to {b}", .01 * length)
            if not thumb and ray @ forward <= .1:
                raise ValueError(f"{a} needs an extended neutral finger")
            # (ray x normal) x ray points into the palm-facing half-space.
            axis = _unit(np.cross(ray, normal), f"{a} flexion", .1)
            if gain is not None:
                limit = 55 if thumb else (80, 95, 65)[i-1]
                lines.append(f"hinge {digit}.{i} {digit} {_xyz(axis)} 0 {limit} {gain}")
    lines += [
        "",
        f"clearance {100*length:.5g} thumb.1 index.1 middle.1 ring.1 little.1",
        "pose spread 0.65 fan 1 bend -0.35 deviate -0.4",
        "pose fold 0.85 fan 0 bend 0 deviate 0 cup 0.7 little 1 ring 1 middle 0.95 index 0.9",
        # Sweep toward the wrist to keep the thumb outside the folded tips.
        "pose lock 0.45 oppose 0.88 sweep -0.33 thumb 0.8",
        "pose point 0.75 index 0 bend 0.25 deviate 0.2",
        "pose release 1.0 index 0 middle 0 ring 0 little 0 thumb 0 oppose 0 sweep 0 cup 0 bend 0 deviate 0",
    ]
    return "\n".join(lines) + "\n"
