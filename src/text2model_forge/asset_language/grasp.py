"""A bounded grasp correction for reconstructed hands with separate fingers.

This edits the skinned rest surface once. It does not invent finger bones or
infer an open/close animation. A fused hand cannot qualify as a grasp.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..articulation.motion import clip_world, matrix_to_quat, quat_to_matrix, rest_world
from ..articulation.retarget import _rotation_between
from .cape_collision import _body_triangles
from .controls import PERFORMANCE
from .rig_import import BASIS
from .timing import _pack_glb, _unpack_glb


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _edges(xyz, triangles):
    # Weld UV seams for the solve only. Exported topology and UVs never change.
    _, first, back = np.unique(xyz.round(5), axis=0, return_index=True, return_inverse=True)
    back = back.ravel()
    pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    i, k = np.unique(np.sort(back[pairs], axis=1), axis=0).T
    return first, back, i, k


def _branches(points, i, k, tip, width):
    """Count substantial laterally distinct connected fingers beyond the knuckles."""
    distal = points[:, 0] > .65 * tip
    active = distal[i] & distal[k]
    a, b = i[active], k[active]
    labels = np.arange(len(points))
    for _ in range(64):
        lo = np.minimum(labels[a], labels[b])
        hi = np.maximum(labels[a], labels[b])
        if np.array_equal(lo, hi):
            break
        np.minimum.at(labels, hi, lo)
        labels = labels[labels]
    else:
        raise ValueError("could not resolve connected fingers")
    groups, counts = np.unique(labels[distal], return_counts=True)
    # A reconstruction may have concentric inner/outer skins. Two shells
    # over one finger are still a single lateral branch.
    centres = sorted(
        np.median(points[labels == group, 1])
        for group, count in zip(groups, counts)
        if count >= max(10, .025 * distal.sum())
    )
    return 1 + int((np.diff(centres) > .12 * width).sum()) if centres else 0


def _relax(xyz, moved, edges, centre, mobile, radius):
    """Restore edge lengths while keeping fingertips outside the handle."""
    first, back, i, k = edges
    lengths = np.linalg.norm(xyz[first[i]] - xyz[first[k]], axis=1)
    counts = np.bincount(np.r_[i, k], minlength=len(first)).clip(1)
    x, weight = moved[first].copy(), mobile[first, None]
    anatomy = PERFORMANCE["anatomy"]
    for _ in range(anatomy["finger_solve_limit"]):
        previous = x.copy()
        edge = x[k] - x[i]
        distance = np.linalg.norm(edge, axis=1).clip(1e-7)
        correction = (1 - lengths / distance)[:, None] * edge
        step = np.zeros_like(x)
        np.add.at(step, i, correction)
        np.add.at(step, k, -correction)
        x += .82 * weight * step / counts[:, None]
        diff = x[:, [0, 2]] - centre[[0, 2]]
        norm = np.linalg.norm(diff, axis=1, keepdims=True).clip(1e-6)
        x[:, [0, 2]] += .5 * weight * np.maximum(0, radius / norm - 1) * diff
        if np.max(np.abs(previous - x)) < radius*anatomy["finger_convergence_radius_fraction"]:
            break
    valid = lengths > .0001
    if not valid.any():
        raise ValueError("no measurable finger edges")
    ratio = np.linalg.norm(x[k] - x[i], axis=1)[valid] / lengths[valid]
    return x[back], float(np.quantile(abs(ratio - 1), .99))


def _grip_center(palm, tip, radius):
    """Same handle line for measured surface curls and fitted fingers."""
    s0 = tip * .47
    y0 = np.median(palm[:, 1])
    band = palm[(palm[:, 0] > .42 * tip) & (palm[:, 0] < .68 * tip)]
    if not len(band):
        raise ValueError("missing knuckle surface")
    z0 = np.quantile(band[:, 2], .35)
    arc = np.clip(tip * .2, radius + .013, .05)
    return np.array([s0, y0, z0 + arc])


def _pose(xyz, strength, edges, palm, tip, width, shaft_sign, radius, *, thumb_release=1., guides=None):
    # Longitudinal, across the knuckles, palm normal. The thumb extends
    # along the shaft, opposite the fingers that wrap around it.
    s, y, z = xyz.T
    centre = _grip_center(palm, tip, radius)
    s0, y0 = centre[:2]
    arc = np.clip(tip * .2, radius + .013, .05)
    z0 = centre[2] - arc
    thumb = _smooth((shaft_sign * (y - y0) / width - .1) / .21) * _smooth((z - centre[2] + .006) / .018)
    t = np.clip((s - s0) / (tip - s0), 0, 1.1)
    end_z = np.median(palm[palm[:, 0] > .85 * tip, 2])
    base = z0 + (end_z - z0) * t * t
    r = arc - np.clip((z - base - .15 * (y - y0)) * .73, -.020, .019)
    mix = _smooth((s - s0 + .023) / .042) * _smooth((strength - .45) / .4) * (1 - thumb_release*thumb)
    if guides:
        from .digits import ANATOMY, oppose
        curl = np.radians(ANATOMY["finger_wrap_deg"])
    else:
        curl = 2.45
    target = np.column_stack([s0 + r * np.sin(curl * t), y - .1 * (y - y0), centre[2] - r * np.cos(curl * t)])
    moved = xyz + mix[:, None] * (target - xyz)
    mobile = _smooth((s - s0 + .035) / .03) * _smooth((strength - .25) / .4)
    if guides:
        moved, mobile = oppose(xyz, moved, mobile, guides, centre, radius, shaft_sign)
    result, strain = _relax(xyz, moved, edges, centre, mobile, radius)
    return result, centre, strain


def _update_surface(source, vertices, faces, changed, socket, frame):
    # Only the aligned, dense FLOAT skin written by bind_skin is supported.
    doc, blob = _unpack_glb(source)
    binary = bytearray(blob)
    tri = faces[changed[faces].any(axis=1)]
    a, b, c = vertices[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, tri[:, k], normal)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(1e-12, length)
    first = 0
    for node in doc["nodes"]:
        if node.get("name") == socket:
            node.setdefault("extras", {})["forge_grasp"] = frame
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attrs = primitive["attributes"]
            count = doc["accessors"][attrs["POSITION"]]["count"]
            section = slice(first, first + count)
            first += count
            if not changed[section].any():
                continue
            if primitive.get("targets") or "TANGENT" in attrs:
                raise ValueError("close the hand before adding morphs or tangent frames")
            for key, values in (("POSITION", vertices), ("NORMAL", normals)):
                if key not in attrs:
                    continue
                a = doc["accessors"][attrs[key]]
                view = doc["bufferViews"][a["bufferView"]]
                if a["componentType"] != 5126 or a["type"] != "VEC3" or a["count"] != count or a.get("sparse"):
                    raise ValueError("expected dense skinned float positions and normals")
                data = np.ndarray((count, 3), dtype="<f4", buffer=binary,
                                  offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
                                  strides=(view.get("byteStride", 12), 4))
                use = changed[section].copy()
                if key == "NORMAL":
                    use &= length[section, 0] > 1e-12
                data[use] = values[section][use] @ BASIS
                if "min" in a:
                    a["min"] = data.min(axis=0).tolist()
                if "max" in a:
                    a["max"] = data.max(axis=0).tolist()
    if first != len(vertices):
        raise ValueError("inconsistent grasp surface")
    return _pack_glb(doc, binary)


def _palm_basis(delta, forward, side):
    """Use the wrist solver's longitudinal axis, even on a wide or cupped hand.

    On a short visible palm the largest variance can be *across* the
    knuckles. An independent PCA there rotates the shaft into the fingers.
    Measure spread only in the plane perpendicular to wrist-to-fingers.
    """
    transverse = delta - (delta @ forward)[:, None] * forward
    values, vectors = np.linalg.eigh(np.cov(transverse.T))
    if values[-1] <= 1e-12:
        raise ValueError("no measurable palm width")
    normal = np.cross(forward, vectors[:, -1])
    # Rest palms face inward. For a perfectly frontal A-pose or a
    # palms-down T-pose, use front (-Y) and then down (-Z) to break ties.
    inward = normal[0] * side
    orientation = next(v for v in (inward, normal[1], normal[2]) if abs(v) > 1e-8)
    normal *= -np.sign(orientation)
    return np.column_stack([forward, np.cross(normal, forward), normal])


def fit_unoccupied(source, rig, socket):
    """Fit the free hand without introducing a second weapon frame."""
    from .anatomical_hand import fit_free
    from .hand_fit import _palm
    from .hand_surface import bind_hand
    from .timing import _unpack_glb

    points, joints, weights, faces = _body_triangles(source, rig)
    doc, _ = _unpack_glb(source)
    node = next(n for n in doc["nodes"] if n.get("skin") == 0 and "mesh" in n)
    prim = doc["meshes"][node["mesh"]]["primitives"][0]
    count = doc["accessors"][prim["attributes"]["POSITION"]]["count"]
    triangles = doc["accessors"][prim["indices"]]["count"] // 3
    points = points[:count, :3]
    palm = _palm(rig, socket, points, joints[:count], weights[:count])
    wrist = rest_world(rig)[palm.hand, :3, 3]
    sign = 1 if socket == "hand_l" else -1
    basis = _palm_basis(points[palm.strength >= .65] - wrist, palm.direction, sign)
    fitted = fit_free(points, faces[:triangles], palm.strength, wrist, basis, palm.height, sign)
    if set(fitted["digits"]) != set(range(6)):
        raise ValueError("incomplete relaxed hand")
    frame = {"hand_axis": palm.direction.tolist()}
    return bind_hand(source, socket, frame, fitted, held=False), fitted["report"]


def close_grip_hand(source, rig, clip, part, program, *, anatomical=False):
    """Correct only distinct fingers. Return explicit evidence for early rejection."""
    from .hand_fit import _palm, _unit

    points, joints, weights, faces = _body_triangles(source, rig)
    palm = _palm(rig, part.socket, points, joints, weights)
    wrist = rest_world(rig)[palm.hand, :3, 3]
    hand = palm.strength >= .65
    delta = points[hand, :3] - wrist
    sign = 1 if part.socket == "hand_l" else -1
    basis = _palm_basis(delta, palm.direction, sign)
    coords = delta @ basis
    tip = np.quantile(coords[:, 0], .986)
    width = np.ptp(np.quantile(coords[:, 1], [.03, .97]))
    region = palm.strength > .2
    xyz = (points[region, :3] - wrist) @ basis
    triangles = np.searchsorted(np.flatnonzero(region), faces[region[faces].all(axis=1)])
    edges = _edges(xyz, triangles)
    count = _branches(xyz[edges[0]], edges[2], edges[3], tip, width)
    report = {"finger_branches": count, "finger_closure": "unverified",
              "tip_m": float(tip), "width_m": float(width)}
    if (count < 3 and not anatomical) or not .035 < tip / palm.height < .16 or width < .035:
        return source, clip, report

    phases, duration = program.motion_phases()
    phase = next((p for p in phases if p.intent.action == "walk"),
                 next((p for p in phases if p.intent.action != "swing"), None))
    times = np.arange(clip.frames) / clip.fps
    window = ((times >= phase.start_fraction * duration) & (times <= phase.end_fraction * duration)
              if phase is not None else times == 0)
    carry = clip_world(rig, clip)[window, palm.hand, :3, :3].mean(axis=0)
    # Reserve the rear of the grip for a longer shaft after an edit.
    goal = [0, 0, 1] if part.shape == "staff" else [sign * .22, -.20, 1]
    axis = _unit(carry.T @ goal)
    shaft_sign = np.sign(basis[:, 1] @ axis)
    shaft = basis[:, 1] * shaft_sign
    report["carry_alignment"] = float(shaft @ axis)
    if abs(shaft @ axis) < .4:
        return source, clip, report
    thumb_release = 1.
    if program.motion is not None:
        from .motion_score import profile
        from ..articulation.motion import axis_angle_to_quat

        # Curl around an oblique handle, across the base of the fingers.
        # The hand surface and the fixed socket must use the very same line.
        target = PERFORMANCE["closure_deg"][profile(program)]
        angle = np.arccos(np.clip(shaft @ palm.direction, -1, 1))
        tilt = np.clip(angle - np.radians(target), *np.radians([-32, 32]))
        rotation = axis_angle_to_quat(np.cross(shaft, palm.direction), tilt)
        basis = quat_to_matrix(rotation) @ basis
        shaft = basis[:, 1] * shaft_sign
        coords = delta @ basis
        # Measure the grasp in its final frame. Rotating the aperture
        # foreshortens the finger axis and changes the thumb span.
        tip = np.quantile(coords[:, 0], .986)
        width = np.ptp(np.quantile(coords[:, 1], [.03, .97]))
        xyz = (points[region, :3] - wrist) @ basis
        # As the aperture turns, the original thumb band also includes the
        # index finger. Keep both wrapped instead of leaving a straight tip.
        thumb_release = 1 - .65*min(1., abs(tilt)/np.radians(25))
        report["handle_tilt_deg"] = float(np.degrees(tilt))
    radius = {"staff": .017, "mace": .022}.get(part.shape, .019)
    from .digits import hand_guides

    doc, _ = _unpack_glb(source)
    guides = {k: v @ basis for k, v in hand_guides(doc, part.socket).items()}
    if anatomical:
        from .anatomical_hand import fit
        from .hand_surface import bind_hand

        if guides:
            raise ValueError("preserve existing articulated hands instead of replacing their grip")
        centre = _grip_center(coords, tip, radius)
        fitted = fit(points[:, :3], faces, palm.strength, wrist, basis, centre, shaft_sign, radius, palm.height)
        report.update(source_finger_branches=count, anatomy=fitted["report"],
                      corrected_vertices=len(fitted["vertices"]), relaxed_free_fingers=False)
        count = len(set(fitted["digits"]) - {0})
        if set(fitted["digits"]) != set(range(6)):
            raise ValueError("incomplete anatomical grip")
        report.update(finger_branches=count, opposed_thumb=True)
    else:
        moved, centre, strain = _pose(xyz, palm.strength[region], edges, coords, tip, width, shaft_sign,
                                      radius, thumb_release=thumb_release, guides=guides)
        report["finger_edge_strain_p99"] = strain
        if strain > .35:
            return source, clip, report
        vertices = points[:, :3].copy()
        vertices[region] = wrist + moved @ basis.T
        free = "hand_r" if part.socket == "hand_l" else "hand_l"
        other = hand_guides(doc, free)
        if other:
            from .digits import relax_other

            relax_other(vertices, _palm(rig, free, points, joints, weights), rig, other)
        changed = np.linalg.norm(vertices - points[:, :3], axis=1) > 1e-7
        report.update(opposed_thumb=bool(guides), relaxed_free_fingers=bool(other),
                      corrected_vertices=int(changed.sum()))
    frame = {"offset_m": (basis @ centre).tolist(), "shaft": shaft.tolist(),
             "hand_axis": palm.direction.tolist(), "finger_branches": count}
    if program.motion is not None:
        from .weapon_path import solve_path
        posed, swings = solve_path(rig, clip, program, part, frame)
    else:
        from .strike import articulate_swings
        rotations = clip.rotations.copy()
        index = clip.joint_ids.index(part.socket)
        correction = _rotation_between(shaft, axis)
        rotations[:, index] = matrix_to_quat(quat_to_matrix(rotations[:, index]) @ correction)
        posed = replace(clip, rotations=rotations)
        posed, swings = articulate_swings(rig, posed, program, part, frame)
    report["swings"] = swings
    if anatomical:
        frame["finger_closure"] = "fitted fixed grip, review required"
        updated = bind_hand(source, part.socket, frame, fitted)
        free = "hand_r" if part.socket == "hand_l" else "hand_l"
        updated, free_fit = fit_unoccupied(updated, rig, free)
        report.update(relaxed_free_fingers=True, free_hand=free_fit)
    else:
        updated = _update_surface(source, vertices, faces, changed, part.socket, frame)
    report.update(finger_closure=frame.get("finger_closure", "surface curl, review required"), grip_frame=frame,
                  max_wrist_bend_deg=float(palm.bend(clip_world(rig, posed)).max()))
    return updated, posed, report
