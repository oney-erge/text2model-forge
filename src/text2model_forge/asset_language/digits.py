"""Rest hand shaping in physical space, using imported phalanx landmarks."""

import numpy as np

from ..articulation.motion import rest_world
from ..articulation.retarget import _rotation_between
from .controls import PERFORMANCE

ANATOMY = PERFORMANCE["anatomy"]
FINGERS = ("index", "middle", "ring", "pinky")


def hand_guides(doc, socket):
    from .humanoid_import import digit_landmarks

    points = digit_landmarks(doc, socket)
    required = {f + key for f in FINGERS for key in ("_01", "_03")} | {"thumb_02", "thumb_03"}
    return points if required <= points.keys() else {}


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-6:
        raise ValueError("degenerate finger guides")
    return v / length


def _fade(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3 - 2*t)


def _segment(p, a, b):
    axis = _unit(b - a)
    distance = np.clip((p - a) @ axis, 0., np.linalg.norm(b - a))
    return np.linalg.norm((p - a) - distance[:, None]*axis, axis=1)


def _thumb(points, guides):
    second, distal = guides["thumb_02"], guides["thumb_03"]
    length = np.linalg.norm(distal - second)
    ray = _unit(distal - second)
    separation = _segment(points, second, distal + length*ray)
    others = np.minimum.reduce([
        _segment(points, guides[name + "_01"], guides[name + "_03"]) for name in FINGERS
    ])
    # Blend the thumb base into the palm without binding a nearby index finger.
    weight = _fade((others - separation) / length + .5)
    weight *= _fade(1. - (separation / length - .45) / .5)
    weight *= _fade(((points - second) @ ray) / length + .5)
    return weight, second, ray, length


def oppose(xyz, moved, mobile, guides, centre, radius, sign):
    """Aim the thumb pad across the shaft. Keep the first joint planted."""
    weight, pivot, ray, length = _thumb(xyz, guides)
    angle = np.radians(ANATOMY["thumb_contact_deg"])
    pad = length * ANATOMY["thumb_pad_radius_fraction"]
    target = centre + (radius + pad) * np.array([-np.cos(angle), sign, np.sin(angle)])
    rotation = _rotation_between(ray, _unit(target - pivot))
    opposed = pivot + (xyz - pivot) @ rotation.T
    return moved + weight[:, None]*(opposed-moved), np.maximum(weight, mobile)


def relax_other(vertices, palm, rig, guides):
    """Curve the free fingers on a circular arc tangent to the open palm."""
    wrist = rest_world(rig)[palm.hand, :3, 3]
    knuckles = np.array([guides[f + "_01"] for f in FINGERS])
    distal = np.array([guides[f + "_03"] for f in FINGERS])
    forward = _unit((distal-knuckles).mean(axis=0))
    normal = _unit(np.cross(forward, knuckles[0] - knuckles[-1]))
    # The canonical resting palms face inward.
    if normal[0]*palm.forearm[0] > 0:
        normal = -normal
    use = palm.strength > .5
    p = vertices[use] - wrist
    weight, *_ = _thumb(p, guides)
    rel = p - knuckles.mean(axis=0)
    s = np.maximum(0., rel @ forward)
    z = rel @ normal
    length = np.quantile(s, .99)
    if length <= 0:
        raise ValueError("missing distal finger surface")
    radius = length / np.radians(ANATOMY["relaxed_finger_flex_deg"])
    theta = s / radius
    along = (radius - z)*np.sin(theta) - s
    inward = (radius - z)*(1. - np.cos(theta))
    shift = along[:, None]*forward + inward[:, None]*normal
    vertices[use] += shift*((1.-weight)*_fade(2*palm.strength[use]-1))[:, None]
