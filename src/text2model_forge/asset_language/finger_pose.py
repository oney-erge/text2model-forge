"""Articulate the fitted grip in place, retaining its skin, colors and seam.

Aperture runs from closed (0) to open (1). Absolute samples are converted
to independent position + normal offsets from the same glTF bind surface.
Interpolate only between adjacent samples, never from closed to open directly.
"""

from __future__ import annotations

import numpy as np

from ..articulation.motion import rest_world
from .anatomical_hand import _Surface
from .hand_contact import _inspect
from .hand_fit import _unit
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _unpack_glb


def _layout(size, tri):
    """Identify the finger strips by topology, including legacy fitted skins.

    The measured seam and optional hollow cuff precede the fixed topology of
    the digits. Generate the connectivity once with a normalized square cuff.
    No positions or proportions from this template enter the motion solve.
    """
    surface = _Surface(4, 1., .25)
    surface.palm(np.array([[-1, -1, -1], [-1, 1, -1], [-1, 1, 1], [-1, -1, 1]]),
                 np.arange(4), None)
    start = size - len(surface.mapping)
    if start < surface.offset or tri.min() < 0 or tri.max() >= size:
        raise ValueError("expected a complete fitted hand")
    meta = np.vstack([np.zeros((start, 4)), surface.mapping])
    expected = np.asarray(surface.faces) + start - surface.offset
    expected = expected[(meta[expected, 0] > 0).any(axis=1)]
    actual = tri[(meta[tri, 0] > 0).any(axis=1)]
    if np.array_equal(expected, actual):
        return meta, 1
    if np.array_equal(expected, actual[:, ::-1]):
        return meta, -1
    raise ValueError("unrecognized fitted finger connectivity")


def _rotate(positions, angles):
    c, s = np.cos(angles), np.sin(angles)
    x, y, z = np.moveaxis(positions, -1, 0)
    return np.stack([c*x-s*z, y, s*x+c*z], axis=-1)


def _orient(vector, turn, angle, tilt):
    """Rotate in the grip plane, then spread along the shaft without changing length."""
    turned = _rotate(vector, turn)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = np.moveaxis(turned, -1, 0)
    longitudinal = c*x + s*z
    lateral = c*z - s*x
    sn, cs = np.sin(tilt), np.cos(tilt)
    t = cs*longitudinal - sn*y
    return np.stack([c*t - s*lateral, cs*y + sn*longitudinal, s*t + c*lateral], axis=-1)


def _elevation(vector):
    return np.arctan2(vector[:, 1], np.hypot(vector[:, 0], vector[:, 2]))


def _pose(xyz, meta, level, grasp=None):
    result = xyz.copy()
    for digit in range(1, 6):
        ids = np.flatnonzero(meta[:, 0] == digit)
        width = np.count_nonzero(meta[ids, 1] == meta[ids[0], 1])
        rings = xyz[ids[:-1]].reshape(-1, width, 3)
        centers = np.vstack([rings.mean(axis=1), xyz[ids[-1]]])
        steps = np.diff(centers, axis=0)
        distance = np.r_[0., np.cumsum(np.linalg.norm(steps, axis=1))]
        progress = distance/distance[-1]
        # A closed pad has a tangent face against the handle. Its cross
        # sections rotate continuously even at sharp changes of that tangent.
        # Use the plane normal for the skin, not the pad-to-pad tangent.
        radial = rings - centers[:-1, None]
        normal = np.cross(radial, np.roll(radial, -1, axis=1)).sum(axis=1)
        normal *= np.sign(np.sum(normal*steps, axis=1, keepdims=True))
        angle = np.unwrap(np.arctan2(normal[:, 2], normal[:, 0]))
        if digit == 5:
            # Peel the opposing thumb off the index before extending the
            # fingers. The open thumb bows away from the shaft's exit line.
            drive = min(1., level/(grasp.couple[1] if grasp else .5))
            base, end, splay = grasp.oppose if grasp else (113., 76., 27.)
            flex = np.radians(base + (end-base)*progress[1:])
            spread = np.radians(splay)
        else:
            onset = grasp.couple[0] if grasp else .2
            drive = np.clip((level-onset)/(1.-onset), 0., 1.)
            # Progressive resting flexion and a fan about the two middle rays.
            curl = grasp.curl[digit-1] if grasp else 2. + 5.*digit
            flex = angle[0] + np.radians(curl*progress[:-1])
            spread = np.radians(grasp.fan[digit-1] if grasp else 3.*(2.5-digit))
        # Leave each first ring anchored and spread the bend through the knuckle.
        fade = np.clip(progress[:-1]/(.22 if digit == 5 else .24), 0., 1.)
        factor = drive*fade*fade*(3. - 2.*fade)
        turn = (factor if digit == 5 else drive)*(flex-angle)
        tangent = np.unwrap(np.arctan2(steps[:, 2], steps[:, 0]))
        rotation = factor*(flex-tangent)
        if digit == 5:
            rotation = np.r_[(turn[:-1]+turn[1:])*.5, turn[-1]]
        tilt = factor*(spread-_elevation(steps))
        rot_steps = _orient(steps, rotation, tangent+rotation, tilt)
        posed = np.vstack([centers[0], centers[0]+np.cumsum(rot_steps, axis=0)])
        tilt = factor*(spread-_elevation(normal))
        surface = posed[:-1, None] + _orient(radial, turn[:, None], (angle+turn)[:, None], tilt[:, None])
        result[ids[width:-1]] = surface[1:].reshape(-1, 3)
        result[ids[-1]] = posed[-1]
    return result


def _clearance(xyz, tri, edges, *, exit_ray=False):
    """Distance from all projected faces to the shaft line or its +Z sweep."""
    x, z = xyz[tri, 0], xyz[tri, 2]
    det = x*np.roll(z, -1, axis=1) - z*np.roll(x, -1, axis=1)
    if (np.all(det > 0, axis=1) | np.all(det < 0, axis=1)).any():
        return 0.
    a, b = xyz[:, [0, 2]][edges].transpose(1, 0, 2)
    d = b-a
    t = np.clip(-np.sum(a*d, axis=1)/np.maximum(np.sum(d*d, axis=1), 1.e-16), 0., 1.)
    gap = np.linalg.norm(a + t[:, None]*d, axis=1).min()
    if exit_ray:
        # Minimum to the ray occurs at its origin, an edge endpoint at
        # positive Z, or an edge crossing the ray.
        x, z = a.T
        forward = z >= 0
        if forward.any():
            gap = min(gap, np.abs(x[forward]).min())
        crosses = (x*b[:, 0] <= 0) & (d[:, 0] != 0)
        if np.any(z[crosses] - x[crosses]*d[crosses, 1]/d[crosses, 0] >= 0):
            return 0.
    return float(gap)


def _normals(points, tri, original, moving):
    a, b, c = points[tri].transpose(1, 0, 2)
    area = np.cross(b-a, c-a)
    normals = np.zeros_like(points)
    for k in tri.T:
        np.add.at(normals, k, area)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths[moving] < 1.e-13):
        raise ValueError("collapsed finger surface")
    normals[moving] /= lengths[moving, None]
    deltas = np.zeros_like(points)
    deltas[moving] = normals[moving] - original[moving]
    return deltas


def _audit(poses, levels, tri, meta):
    # glTF linearly interpolates the morph weights. Validate quarter steps
    # too, since a straight chord can cut inside an otherwise clear arc.
    fractions = np.arange(4)/4.
    interp = poses[:-1, None] + np.diff(poses, axis=0)[:, None]*fractions[None, :, None, None]
    samples = np.concatenate((interp.reshape(-1, *poses.shape[1:]), poses[-1:]))
    t = np.linspace(0., 1., len(samples))
    edges = np.vstack([tri[:, :2], tri[:, 1:], tri[:, [2, 0]]])
    radii = [_clearance(p, tri, edges) for p in samples]
    radius = radii[0]  # Measured contact envelope of the fitted closed grip.
    escape = _clearance(poses[-1], tri, edges, exit_ray=True)
    if radius <= 0 or min(escape, min(radii)) < radius - 1.e-6:
        raise ValueError("opening clips the grip cylinder or its exit path")
    contact = _inspect(samples, tri, t)
    if contact["max_overlapping_pairs"]:
        raise ValueError(f"grip self-contact at aperture {contact['first_overlap_s']:.3f}")
    tips = [np.flatnonzero(meta[:, 0] == digit)[-1] for digit in range(1, 6)]
    travel = np.linalg.norm(poses[-1, tips] - poses[0, tips], axis=1)
    if np.any(travel < radius):
        raise ValueError("incomplete finger extension")
    return dict(levels=levels.tolist(), tested_apertures=len(samples),
                frames_with_self_contact=contact["frames_with_self_contact"],
                max_overlapping_pairs=contact["max_overlapping_pairs"],
                closed_contact_radius_m=radius, min_cylinder_clearance_m=min(radii)-radius,
                exit_clearance_m=escape-radius, fingertip_displacement_m=travel.tolist(),
                visual_approval=False)


def sample_grip(source: bytes, rig, socket: str, *, steps=9, grasp=None) -> dict:
    """Sample one fitted grip from closed to open in the original skin.

    Deltas and normals are glTF bind-axis offsets for the returned primitive.
    Exit direction is the outward unit vector in solver hand-local coordinates.
    Clearance covers a cylinder at the measured grip radius and its straight
    exit at full aperture. Guards, end caps and other scene geometry are separate.
    """
    if not isinstance(steps, int) or not 5 <= steps <= 65:
        raise ValueError("expected 5 to 65 grip samples")
    doc, blob = _unpack_glb(source)
    frames = [n.get("extras", {}).get("forge_grasp") for n in doc["nodes"]
              if n.get("name") == socket]
    parts = [(i, j, p) for i, m in enumerate(doc["meshes"])
             for j, p in enumerate(m["primitives"]) if p.get("extras", {}).get("fitted_hand") == socket]
    if len(frames) != 1 or not frames[0] or len(parts) != 1:
        raise ValueError("expected one fitted cylindrical grasp at the requested socket")
    frame = frames[0]
    mesh_index, primitive_index, part = parts[0]
    data = _array(doc, blob, part["attributes"]["POSITION"], 3)
    normals = _array(doc, blob, part["attributes"]["NORMAL"], 3)
    tri = _array(doc, blob, part["indices"], 1).reshape(-1, 3)
    if not np.isfinite(data).all() or normals.shape != data.shape or not np.isfinite(normals).all():
        raise ValueError("invalid fitted hand surface")
    meta, sign = _layout(len(data), tri)
    slot = [j.joint_id for j in rig.joints].index(socket)
    wrist = rest_world(rig)[slot, :3, 3]
    center = wrist + frame["offset_m"]
    y = _unit(np.asarray(frame["shaft"]))
    axis = np.asarray(frame["hand_axis"])
    x = _unit(axis-y*np.dot(axis, y))
    z = np.cross(x, y)*sign
    axes = np.column_stack((x, y, z))
    xyz = (data @ BASIS.T - center) @ axes
    levels = np.linspace(0., 1., steps)
    poses = np.stack([xyz] + [_pose(xyz, meta, t, grasp) for t in levels[1:]])
    deltas = ((poses - xyz) @ axes.T @ BASIS).astype(np.float32)
    report = _audit(poses, levels, tri, meta)
    moved = np.any(deltas != 0, axis=(0, 2))
    neighborhood = np.unique(tri[moved[tri].any(axis=1)])
    changes = np.zeros_like(deltas)
    for i in range(1, steps):
        changes[i] = _normals(data.astype(float) + deltas[i], tri, normals, neighborhood)
    return dict(levels=levels, deltas=deltas, normals=changes, mesh_index=mesh_index,
                primitive_index=primitive_index, exit_direction=z, shaft_direction=y, axes=axes,
                meta=meta, report=report)
