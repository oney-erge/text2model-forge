"""Landmark evidence and single-axis calibration in the observed rest frame.

A hinge requires a stationary pivot in the upstream segment and a marker
rigidly attached to the next link. An image, one pose or a straight track
cannot establish the rotation axis. Observed travel is not a mechanical stop.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from ..articulation.metrics import _kabsch_batch
from ..hashing import sha256_json

# Only these detector adapters use a hand topology. The estimator uses names.
HAND_POINTS = ("wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip") + tuple(
    f"{finger}_{part}" for finger in ("index", "middle", "ring", "little")
    for part in ("mcp", "pip", "dip", "tip")
)


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError("expected finite numeric landmark data")
    return float(x)


def _probability(x):
    x = _number(x)
    if not 0. <= x <= 1.:
        raise ValueError("expected landmark confidence between zero and one")
    return x


def _vector(value, width):
    if not isinstance(value, (list, tuple, np.ndarray)) or np.ndim(value) != 1 or len(value) != width:
        raise ValueError(f"expected {width} coordinates per landmark")
    return [_number(x) for x in value]


def _openpose(frame, side, world, scale, person, minimum):
    people = frame.get("people")
    if not isinstance(people, list):
        raise ValueError("expected OpenPose people")
    if not people:
        return {}
    if person is None:
        if len(people) > 1:
            raise ValueError("select one tracked OpenPose person")
        person = 0
    if person >= len(people) or not isinstance(people[person], dict):
        raise ValueError("selected OpenPose person unavailable")
    dim = 3 if world else 2
    key = f"hand_{side}_keypoints_{dim}d"
    raw = people[person].get(key)
    if not raw:
        return {}
    points = np.array(_vector(raw, len(HAND_POINTS)*(dim+1))).reshape(-1, dim+1)
    result = {}
    for name, row in zip(HAND_POINTS, points):
        c = _probability(row[-1])
        if world and c not in (0., 1.):
            raise ValueError("OpenPose 3D confidence must be a reconstruction flag")
        result[name] = _vector(row[:-1]*scale, dim) if c and c >= minimum else None
    return result


def _mediapipe(frame, side, world, minimum):
    key = "hand_world_landmarks" if world else "hand_landmarks"
    hands = frame.get(key)
    if not hands:
        return {}
    labels = frame.get("handedness")
    if not isinstance(hands, list) or not isinstance(labels, list) or len(hands) != len(labels):
        raise ValueError("expected MediaPipe landmarks and matching handedness")
    matches = []
    for hand, label in zip(hands, labels):
        if not isinstance(label, list) or not label or not isinstance(label[0], dict):
            raise ValueError("missing MediaPipe handedness category")
        category = label[0]
        name = category.get("category_name")
        if not isinstance(name, str) or name.lower() not in ("left", "right"):
            raise ValueError("unknown MediaPipe hand side")
        c = _probability(category.get("score"))
        if name.lower() == side and c and c >= minimum:
            matches.append(hand)
    if not matches:
        return {}
    if len(matches) > 1:
        raise ValueError("ambiguous MediaPipe hand side")
    hand = matches[0]
    if not isinstance(hand, list) or len(hand) != len(HAND_POINTS):
        raise ValueError("expected 21 MediaPipe landmarks")
    result = {}
    for name, point in zip(HAND_POINTS, hand):
        if not isinstance(point, dict):
            raise ValueError("expected named MediaPipe coordinates")
        confidence = min((_probability(point[k]) for k in ("visibility", "presence")
                          if point.get(k) is not None), default=1.)
        # Image z is wrist-relative. It cannot be mixed with metric world data.
        coords = [_number(point.get(k)) for k in ("xyz" if world else "xy")]
        result[name] = coords if confidence and confidence >= minimum else None
    return result


def _decode(data, *, world):
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list) or not data["frames"]:
        raise ValueError("expected non-empty landmark frames")
    fmt, frames = data.get("format"), data["frames"]
    if not all(isinstance(f, dict) for f in frames):
        raise ValueError("expected one object per landmark frame")
    if fmt == "named3d" and world:
        if any(not isinstance(name, str) or not name.strip() for frame in frames for name in frame):
            raise ValueError("expected non-empty landmark names")
        return [{k: None if v is None else _vector(v, 3) for k, v in f.items()} for f in frames]
    if fmt not in ("openpose", "mediapipe"):
        raise ValueError("unknown landmark format or unsupported coordinate space")
    side = data.get("side")
    if side not in ("left", "right"):
        raise ValueError("choose hand side left or right")
    minimum = _probability(data.get("min_confidence", .5))
    if fmt == "openpose":
        person = data.get("person")
        if person is not None and (type(person) is not int or person < 0):
            raise ValueError("expected a nonnegative person index")
        if world and "meters_per_unit" not in data:
            raise ValueError("OpenPose needs reconstructed 3D points and explicit meters_per_unit")
        scale = _number(data["meters_per_unit"]) if world else 1.
        if scale <= 0:
            raise ValueError("expected positive OpenPose meters_per_unit")
        rows = [_openpose(f, side, world, scale, person, minimum) for f in frames]
    else:
        rows = [_mediapipe(f, side, world, minimum) for f in frames]
    if not any(p is not None for frame in rows for p in frame.values()):
        if world:
            raise ValueError("no usable 3D landmarks. Image evidence alone cannot establish a hinge")
        raise ValueError("no usable image landmarks")
    return [{k: row.get(k) for k in HAND_POINTS} for row in rows]


def image_observations(data: dict) -> list[dict]:
    """Return detector-space xy only, retaining missing landmarks as None."""
    return _decode(data, world=False)


def load_observations(data: dict) -> list[dict]:
    """Return named xyz in metres for each ordered frame. No image-depth fallback."""
    return _decode(data, world=True)


def _registered(points):
    base = points[:, :-2]
    centered = base-base.mean(axis=1, keepdims=True)
    sigma = np.linalg.svd(centered, compute_uv=False)
    # A nearly collinear support cannot resolve rotation about its long axis.
    if np.any(sigma[:, 1] <= .01*sigma[:, 0]):
        raise ValueError("need noncollinear upstream anchors")
    r, t, residual = _kabsch_batch(base[0], base)
    # Invert the rigid fit. Scale changes are evidence of a bad registration.
    aligned = (points[:, -2:]-t[:, None]) @ r
    width = np.sqrt(np.mean(np.sum(centered[0]**2, axis=1)))
    if np.max(residual) > .05*width:
        raise ValueError("upstream anchors do not move as one rigid segment")
    return aligned[:, 0], aligned[:, 1], residual


def fit_hinge(observations, *, anchors, pivot, tip, axis_hint=None) -> dict:
    """Fit a fixed-axis circular trajectory relative to an upstream rigid frame.

    Output is in the axes of the first complete pose, which must be frame 0.
    Indices 2, 6, ... of the usable sequence test the fitted orbit independently.
    A sign hint only resolves which direction about that line is positive.
    """
    if not isinstance(anchors, (tuple, list)) or len(anchors) < 3:
        raise ValueError("need at least three upstream anchors")
    names = [*anchors, pivot, tip]
    if (not all(isinstance(n, str) and n.strip() for n in names)
            or len(set(anchors)) != len(anchors) or tip in names[:-1]):
        raise ValueError("use distinct named upstream anchors and a separate distal marker")
    frames = load_observations(dict(format="named3d", frames=observations))
    used, missing = [], []
    for i, frame in enumerate(frames):
        (used if all(frame.get(name) is not None for name in names) else missing).append(i)
    if len(used) < 4 or used[0] != 0:
        raise ValueError("need a complete rest pose at frame 0 and at least three other complete 3D poses")
    points = np.array([[frames[i][name] for name in names] for i in used])
    pivots, tips, residual = _registered(points)
    held = np.arange(len(used)) % 4 == 2
    origin = pivots[~held].mean(axis=0)
    distal = tips-origin
    train = distal[~held]
    _, sigma, vt = np.linalg.svd(train-train.mean(axis=0), full_matrices=False)
    # A moving marker on a hinge lies on a circle. Two independent in-plane
    # directions are necessary to distinguish the plane from a line.
    size = np.linalg.norm(train[0])
    support = sigma[1]/math.sqrt(len(train))
    if support <= .001*size or sigma[2] > .25*sigma[1]:
        raise ValueError("unobservable hinge plane. Supply a larger single-axis sweep")
    axis = vt[-1]
    height = distal @ axis
    radial = distal-height[:, None]*axis
    radii = np.linalg.norm(radial, axis=1)
    radius = float(radii[0])
    if radius <= .001*size or np.max(residual) > .05*radius:
        raise ValueError("insufficient rotation radius relative to upstream registration error")
    pivot_error = np.linalg.norm(pivots-origin, axis=1)
    if pivot_error.max() > .05*radius:
        raise ValueError("joint pivot moves relative to the upstream segment")
    error = np.hypot(height-height[0], radii-radius)
    if error.max() > .05*radius:
        raise ValueError("distal observations disagree with a rigid hinge orbit")
    sine = np.cross(radial[0], radial) @ axis
    cosine = radial @ radial[0]
    if axis_hint is not None:
        hint = np.array(_vector(axis_hint, 3))
        sense = hint @ axis
        if abs(sense) <= 1.e-6*np.linalg.norm(hint):
            raise ValueError("axis hint cannot determine the hinge sign")
    else:
        # Orient with the first resolvable excursion from rest.
        significant = np.flatnonzero(abs(sine) > .05*radius**2)
        if not len(significant):
            raise ValueError("ambiguous hinge direction")
        sense = sine[significant[0]]
    if sense < 0:
        axis, sine = -axis, -sine
    angle = np.degrees(np.unwrap(np.arctan2(sine, cosine)))
    angle -= angle[0]
    if np.max(np.abs(np.diff(angle))) >= 180.-1.e-6:
        raise ValueError("ambiguous half-turn. Supply intermediate observations")
    angles = [None]*len(frames)
    for index, value in zip(used, angle):
        angles[index] = float(value)
    evidence = dict(
        observations_sha256=sha256_json(frames), reference_frame=0, used_frames=used, missing_frames=missing,
        held_out_frames=np.asarray(used)[held].tolist(), held_out_max_error_m=float(error[held].max()),
        fit_max_error_m=float(error[~held].max()), max_anchor_rms_m=float(residual.max()),
        max_pivot_error_m=float(pivot_error.max()), orbit_radius_m=radius, plane_support_m=float(support),
        sign="hint" if axis_hint is not None else "first excursion", visual_approval=False,
    )
    return dict(axis=axis.tolist(), pivot=origin.tolist(), angles_deg=angles,
                observed_range_deg=[float(angle.min()), float(angle.max())], evidence=evidence)


def measured_curve(angles, gains) -> tuple[np.ndarray, dict]:
    """Fit one dimensionless command to several observed hinge excursions.

    Each row q_i contains signed degrees at the same ordered sampling times.
    Project the joint vector at each sample onto the declared gain vector.
    Preserve any holds and check the endpoint-normalized result against
    *every* coordinate. A small link must not disappear in a global RMS.
    """
    if (not isinstance(angles, (tuple, list, np.ndarray)) or not len(angles)
            or not isinstance(gains, (tuple, list, np.ndarray)) or len(angles) != len(gains)):
        raise ValueError("expected one measured trace per signed gain")
    if not isinstance(angles[0], (tuple, list, np.ndarray)) or len(angles[0]) < 4:
        raise ValueError("a measured command needs four or more samples")
    n = len(angles[0])
    g = np.asarray(_vector(gains, len(angles)))
    if np.any(abs(g) < 1.e-8) or np.any(abs(g) >= 180.):
        raise ValueError("a measured hinge needs a nonzero gain smaller than a half turn")
    if any(not isinstance(row, (tuple, list, np.ndarray)) or len(row) != n or any(a is None for a in row)
           for row in angles):
        raise ValueError("measured traces require complete synchronized frames without gaps")
    q = np.asarray([_vector(row, n) for row in angles])
    individual = q/g[:, None]
    if np.any(abs(individual[:, 0]) > 1.e-8) or np.any(individual[:, -1] <= 0.):
        raise ValueError("expected motion from neutral in the direction of each signed gain")
    if np.min(np.diff(individual, axis=1)) < -1.e-8:
        raise ValueError("a measured control must be monotonic. Split at each reversal")
    projection = (g @ q)/(g @ g)
    command = projection/projection[-1]
    # Only remove floating point noise allowed by the monotonicity check.
    command = np.maximum.accumulate(np.clip(command, 0., 1.))
    command[0] = 0.
    if not np.any((command > 1.e-8) & (command < 1.-1.e-8)):
        raise ValueError("no intermediate motion in measured poses")
    error = abs(q-g[:, None]*command)
    per_coordinate = error.max(axis=1)
    relative = float(np.max(per_coordinate/abs(g)))
    if not np.isfinite(relative) or relative > .05:
        raise ValueError(f"shared control misses a measured hinge by {relative:.2%} of its gain (limit 5%)")
    return command, dict(samples=n, coordinates=len(g), endpoint_command=float(projection[-1]),
                         rms_error_deg=float(np.sqrt(np.mean(error*error))), max_error_deg=float(error.max()),
                         max_relative_error=relative, per_coordinate_max_error_deg=per_coordinate.tolist())
