"""Fit one rigid prop to the measured palm of a Forge-aligned humanoid."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from ..articulation.motion import (
    MotionClip, axis_angle_to_quat, clip_world, matrix_to_quat, quat_angle, quat_multiply,
    quat_slerp, quat_to_matrix, rest_world, swing_twist,
)
from ..articulation.retarget import _rotation_between
from .cape_collision import _body_triangles
from .pose_fit import _ray_depth
from .rig_import import read_rig
from .rigid_shapes import PROP_HEIGHT_FRACTIONS, make_prop
from .skin_strain import apply_body_morphs, morph_body_positions
from .strike import measure_swing, windows
from .texture_regions import _array
from .timing import _read, _unpack_glb
from .transfer import _binding, _read_view


def _unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-7:
        raise ValueError("degenerate hand direction")
    return vector / norm


def _degrees(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


@dataclass
class _Palm:
    hand: int
    elbow: int
    direction: np.ndarray
    forearm: np.ndarray
    center: np.ndarray
    strength: np.ndarray
    height: float
    wrist_basis: np.ndarray
    elbow_basis: np.ndarray

    def bend(self, world):
        axis = world[:, self.hand, :3, :3] @ (self.wrist_basis.T @ self.direction)
        arm = world[:, self.elbow, :3, :3] @ (self.elbow_basis.T @ self.forearm)
        return _degrees((axis * arm).sum(axis=1))


def _palm(rig, socket, points, joints, weights):
    ids = [j.joint_id for j in rig.joints]
    if socket not in {"hand_l", "hand_r"} or socket not in ids:
        raise ValueError("expected a reference hand socket")
    hand = ids.index(socket)
    if rig.joints[hand].parent_id != "lower_arm_" + socket[-1]:
        raise ValueError("hand must be parented to its lower arm")
    elbow = ids.index(rig.joints[hand].parent_id)
    bind = rest_world(rig)
    wrist = bind[hand, :3, 3]
    arm = _unit(wrist - bind[elbow, :3, 3])
    height = float(np.ptp(points[:, 2]))
    strength = (weights * (joints == hand)).sum(axis=1)
    # Long-distance weight leakage must never drag torso or leg vertices
    # into an inferred finger. Keep them in the collision body.
    strength[np.linalg.norm(points[:, :3] - wrist, axis=1) > .17 * height] = 0.
    # UV charts duplicate the same physical vertex once per island. A highly
    # segmented cuff must have no extra weight in the covariance or centiles.
    # Keep the full strength vector for later per-vertex skin operations.
    delta = np.unique(points[strength >= .65, :3], axis=0) - wrist
    if len(delta) < 12 or height < .1:
        raise ValueError("insufficient measured hand surface")
    # The central band excludes fingertips and the blended cuff. Orient the
    # principal axis away from the elbow, falling back to the hand centroid
    # for a near-spherical closed fist.
    values, vectors = np.linalg.eigh(np.cov(delta.T))
    direction = vectors[:, -1]
    if values[-1] < 1.35 * values[-2] or abs(direction @ arm) < .5:
        direction = _unit(delta.mean(axis=0))
    direction = direction * np.sign(direction @ arm)
    axial = delta @ direction
    low, high = np.quantile(axial, [.25, .65])
    center = delta[(low <= axial) & (axial <= high)].mean(axis=0)
    if not (.012 * height < center @ arm < .10 * height and np.linalg.norm(center) < .11 * height):
        raise ValueError("hand surface inconsistent with wrist and forearm")
    return _Palm(hand, elbow, direction, arm, center, strength, height,
                 bind[hand,:3,:3], bind[elbow,:3,:3])


def _carry_shoulder(rig, clip, palm, points, joints, weights):
    """Find the smallest fixed outward rotation that clears the moving leg."""
    ids = [j.joint_id for j in rig.joints]
    shoulder = rig.joints[palm.elbow].parent_id
    side = ids[palm.hand][-1]
    if shoulder != "upper_arm_" + side:
        return 0
    index = ids.index(shoulder)
    parent = ids.index(rig.joints[index].parent_id)
    root = next(i for i, j in enumerate(rig.joints) if not j.parent_id)
    sign = 1 if side == "l" else -1
    arms = [i for i, name in enumerate(ids) if "arm_" in name or "hand_" in name]
    lower = (weights * np.isin(joints, arms)).sum(axis=1) < .2
    level = (points[:, 2] - points[:, 2].min()) / palm.height
    lower &= (.25 < level) & (level < .62)
    if not lower.any():
        raise ValueError("no hip or legs for grip clearance")
    # Reserve room for a weapon's butt and the stride. A single adjustment
    # across the clip avoids shoulder pops at stride and phase boundaries.
    extent = (points[lower, 0] - rest_world(rig)[root, 0, 3]) * sign
    target = np.quantile(extent, .99) + .075 * palm.height
    world = clip_world(rig, clip)
    shoulder_pos = world[:, index, :3, 3]
    grip = world[:, palm.hand, :3, 3] + world[:, palm.hand, :3, :3] @ palm.center
    for angle in range(0, 33, 2):
        yaw = quat_to_matrix(axis_angle_to_quat([0, 0, 1], np.radians(sign * angle)))
        spread = quat_to_matrix(axis_angle_to_quat([0, 1, 0], np.radians(-sign * angle / 2)))
        moved = shoulder_pos + (grip - shoulder_pos) @ (yaw @ spread).T
        if np.quantile(sign * (moved[:, 0] - world[:, root, 0, 3]), .05) >= target:
            break
    clip.rotations[:, clip.joint_ids.index(shoulder)] = matrix_to_quat(
        world[:, parent, :3, :3].transpose(0, 2, 1) @ yaw @ spread @ world[:, index, :3, :3]
    )
    return angle


def _neutral_wrist(rotations, palm, limit=22):
    # The source wrist rest basis can be almost perpendicular to this skin.
    # Remove its initial bias and retain bounded relative motion.
    wrist = quat_to_matrix(rotations)
    residual = matrix_to_quat(wrist @ wrist[0].T)
    amount = np.minimum(1, np.radians(limit) / np.maximum(1e-8, quat_angle(residual)))
    local = palm.wrist_basis.T
    neutral = matrix_to_quat(_rotation_between(local @ palm.direction, local @ palm.forearm))
    return quat_multiply(quat_slerp([0, 0, 0, 1], residual, amount[:, None]), neutral)


def free_wrist_frame(rig, clip, palm):
    """Express authored wrist deltas in the neutral palm frame of this scan."""
    from ..articulation.dof import project_rotation
    bind = rest_world(rig)
    joint = rig.joints[palm.hand]
    if joint.kind != "ball":
        raise ValueError("expected a ball wrist on the free arm")
    # FK uses bind @ delta. Map both measured axes into the wrist's local
    # bind coordinates before computing the shortest swing. Preserve twist.
    local = bind[palm.hand,:3,:3].T
    rest = matrix_to_quat(_rotation_between(local @ palm.direction, local @ palm.forearm))
    rotations = clip.rotations.copy()
    i = clip.joint_ids.index(joint.joint_id)
    rotations[:, i] = project_rotation(joint, quat_multiply(rotations[:, i], rest))
    frame = dict(socket=joint.joint_id, parent=rig.joints[palm.elbow].joint_id,
                 palm_axis=(local @ palm.direction).tolist(),
                 forearm_axis=(bind[palm.elbow,:3,:3].T @ palm.forearm).tolist(),
                 bind_bend_deg=float(_degrees(palm.direction @ palm.forearm)))
    return replace(clip, rotations=rotations), frame


def align_free_hands(source, rig, clip):
    """Remove sustained folded-wrist bias on unarmed reference humanoids."""
    points, joints, weights, _ = _body_triangles(source, rig)
    world = clip_world(rig, clip)
    rotation = clip.rotations.copy()
    report, palms = {}, {}
    for socket in ("hand_l", "hand_r"):
        if socket not in clip.joint_ids:
            continue
        palms[socket] = palm = _palm(rig, socket, points, joints, weights)
        bend = palm.bend(world)
        corrected = bool(np.median(bend) > 45)
        if corrected:
            i = clip.joint_ids.index(socket)
            rotation[:, i] = _neutral_wrist(rotation[:, i], palm)
        report[socket] = {"corrected": corrected, "original_max_wrist_bend_deg": float(bend.max())}
    aligned = replace(clip, rotations=rotation)
    after = clip_world(rig, aligned)
    for socket, palm in palms.items():
        report[socket]["max_wrist_bend_deg"] = float(palm.bend(after).max())
    return aligned, report


def align_grip_hand(source, rig, clip, socket, *, program=None):
    """Correct the held side before grounding and strain correction; keep motion deltas."""
    points, joints, weights, _ = _body_triangles(source, rig)
    palm = _palm(rig, socket, points, joints, weights)
    elbow = rig.joints[palm.elbow]
    if elbow.kind != "revolute" or rig.joints[palm.hand].kind != "ball":
        raise ValueError("expected an aligned elbow hinge and ball wrist")
    world = clip_world(rig, clip)
    before = palm.bend(world)
    hand, arm = [clip.joint_ids.index(name) for name in (socket, elbow.joint_id)]
    rotation = clip.rotations.copy()
    # Reserve carrying space in front of the hip. Preserve the authored swing
    # and larger bends, rather than replacing every frame with one elbow pose.
    axis = np.asarray(elbow.axis)
    _, bend = swing_twist(rotation[:, arm], axis)
    target = np.clip(np.maximum(bend, np.radians(45)), elbow.lower, elbow.upper)
    active = np.zeros(clip.frames)
    if program is not None:
        from .strike import _ease, articulated

        part = next(p for p in program.parts if p.kind == "rigid_held" and p.socket == socket)
        for _, section in windows(program, part, np.arange(clip.frames) / clip.fps):
            if articulated(clip, section, socket):
                t = np.linspace(0, 1, section.stop - section.start)
                active[section] = _ease(t, 0, .18) * (1 - _ease(t, .82, 1))
        # Preserve the flexion range of an already animated strike. A
        # frozen source is articulated after the shaft frame is measured.
        target += active * (np.clip(bend, elbow.lower, elbow.upper) - target)
    rotation[:, arm] = quat_multiply(axis_angle_to_quat(axis, target - bend), rotation[:, arm])
    rotation[:, hand] = _neutral_wrist(rotation[:, hand], palm, 22 + 14 * active)
    free = "hand_l" if socket == "hand_r" else "hand_r"
    free_corrected = False
    if free in clip.joint_ids:
        other = _palm(rig, free, points, joints, weights)
        if np.median(other.bend(world)) > 45:
            i = clip.joint_ids.index(free)
            rotation[:, i] = _neutral_wrist(rotation[:, i], other)
            free_corrected = True
    aligned = replace(clip, rotations=rotation)
    yaw = _carry_shoulder(rig, aligned, palm, points, joints, weights)
    after = palm.bend(clip_world(rig, aligned))
    return aligned, {
        "socket": socket, "hand_vertices": int((palm.strength >= .65).sum()),
        "outward_shoulder_yaw_deg": yaw, "free_wrist_corrected": free_corrected,
        "original_max_wrist_bend_deg": float(before.max()), "max_wrist_bend_deg": float(after.max()),
        "palm_offset_m": palm.center.tolist(), "max_elbow_adjustment_deg": float(np.degrees(abs(target - bend)).max()),
    }


def _animation(program, source):
    animation = _read(source, program.asset)
    doc, blob = animation.doc, animation.blob
    rig = read_rig(doc, blob, sha256(source).hexdigest(), _read_view).spec
    nodes = _binding(doc, blob, rig)
    times = animation.grid
    roots = [j for j in rig.joints if not j.parent_id]
    if len(roots) != 1 or len(times) < 2:
        raise ValueError("need a single animated root for grip checks")
    root = roots[0]
    for node, path in animation.tracks:
        if node in nodes.values() and (path == "scale" or (path == "translation" and node != nodes[root.joint_id])):
            raise ValueError("unsupported joint transform in grip motion")
    clip = MotionClip.rest(rig, frames=len(times))
    for i, name in enumerate(clip.joint_ids):
        clip.rotations[:, i] = animation.sample(nodes[name], "rotation", times, (0, 0, 0, 1))
    clip.root_translation[:] = animation.sample(
        nodes[root.joint_id], "translation", times, root.translation
    ) - np.asarray(root.translation)
    return rig, clip, clip_world(rig, clip), times, doc


def _component_boxes(doc, blob, node):
    return _component_bounds(doc, blob, node)[0]


# 26 supporting planes per connected component. The diagonal planes rule
# out empty corners of box bounds while still enclosing every triangle.
def _directions():
    from itertools import product

    axes = np.array([v for v in product((-1, 0, 1), repeat=3) if any(v)], dtype=float)
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


_NORMALS = _directions()


def _separation(points, support):
    """Conservative signed clearance lower bound, in metres."""
    return (points @ _NORMALS.T - support).max(axis=1)


def _component_bounds(doc, blob, node):
    """Bound each connected part (hilt, guard, blade, etc.) in donor axes."""
    boxes, planes = [], []
    for primitive in doc["meshes"][node["mesh"]]["primitives"]:
        points = _array(doc, blob, primitive["attributes"]["POSITION"], 3)
        faces = (_array(doc, blob, primitive["indices"], 1).ravel() if "indices" in primitive
                 else np.arange(len(points))).reshape(-1, 3)
        if primitive.get("mode", 4) != 4 or len(points) > 10000 or not np.isfinite(points).all():
            raise ValueError("expected a small triangle prop at its grip origin")
        groups = np.arange(len(points))
        for a, b, c in faces:
            if groups[a] != groups[b]:
                groups[groups == groups[b]] = groups[a]
            if groups[a] != groups[c]:
                groups[groups == groups[c]] = groups[a]
        for group in np.unique(groups):
            vertices = points[groups == group] * node.get("scale", [1, 1, 1])
            boxes.append([vertices.min(axis=0), vertices.max(axis=0)])
            planes.append((vertices @ _NORMALS.T).max(axis=0))
    if not boxes or len(boxes) > 80:
        raise ValueError("expected connected weapon components")
    return np.asarray(boxes), np.asarray(planes)


@dataclass
class _Samples:
    palm: _Palm
    wrist: np.ndarray
    carry: np.ndarray
    bend: np.ndarray
    hand_vertices: list
    hand_faces: np.ndarray
    body: np.ndarray
    grasp: dict
    strikes: list
    motion: tuple
    boxes: np.ndarray
    planes: np.ndarray


def _shared_morph_vertices(points, joints, weights, track):
    """Share a pose calculation across texture seams, never across a moving split."""
    section, coeff, positions = track
    if section.indices(len(points)) != (0, len(points), 1):
        return None
    features = np.column_stack((points, joints, weights))
    _, first, inverse = np.unique(features, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(points):
        return None
    inverse = inverse.ravel()
    targets = positions.reshape(len(positions), len(points), 3)
    # Reject even a single different delta. Compare one target at a time
    # to avoid another full-size copy of the animation's displacement field.
    representative = first[inverse]
    if any(not np.array_equal(t, t[representative]) for t in targets):
        return None
    packed = np.ascontiguousarray(targets[:, first]).reshape(len(positions), -1)
    return first, inverse, (slice(0, len(first)), coeff, packed)


def _local_surfaces(points, joints, weights, skin, tracks):
    """Pose in small blocks. Keep the per-bone path for morphs and large rigs."""
    bones = skin.shape[1]
    if len(tracks) > 1 and len(skin) > max(len(t[2]) for t in tracks):
        # Each material is a separate glTF primitive. A newly fitted hand
        # must not disable UV seam sharing on the rest of the body or cause
        # unrelated primitives to share morph coefficients.
        groups = []
        cursor = 0
        for section, coeff, targets in tracks:
            a, b, step = section.indices(len(points))
            if a != cursor or b <= a or step != 1:
                break
            cursor = b
            track = (slice(0, b-a), coeff, targets)
            groups.append(_local_surfaces(points[section], joints[section], weights[section],
                                          skin, [track]))
        else:
            if cursor == len(points):
                for surfaces in zip(*groups, strict=True):
                    yield np.concatenate(surfaces)
                return
    if len(tracks) == 1 and len(skin) > len(tracks[0][2]):
        shared = _shared_morph_vertices(points, joints, weights, tracks[0])
        if shared is not None:
            first, inverse, morph = shared
            for posed in _morphed_surfaces(points[first], joints[first], weights[first], skin, [morph]):
                yield posed[inverse]
            return
    if not tracks and len(skin) >= 48 and len(points) * bones <= 8_000_000:
        # Precombine weighted bind positions once for dense strike checks.
        # This bounds the coefficient array to 128 MB, including UV seams.
        coeff = np.zeros((len(points), bones, 4), dtype=np.float32)
        rows = np.arange(len(points))
        for lane in range(joints.shape[1]):
            coeff[rows, joints[:, lane]] += points * weights[:, lane, None]
        coeff = coeff.reshape(len(points), -1)
        for start in range(0, len(skin), 12):
            block = skin[start:start + 12, :, :3, :].transpose(1, 3, 0, 2)
            posed = coeff @ block.reshape(bones * 4, -1).astype(np.float32)
            yield from posed.reshape(len(points), -1, 3).transpose(1, 0, 2)
        return
    yield from _morphed_surfaces(points, joints, weights, skin, tracks)


def _morphed_surfaces(points, joints, weights, skin, tracks):
    bones = skin.shape[1]
    influences = []
    for bone in range(bones):
        weight = (weights * (joints == bone)).sum(axis=1)
        rows = np.flatnonzero(weight)
        influences.append((rows, weight[rows, None].astype(float)))
    for i, frame in enumerate(skin):
        xyz = apply_body_morphs(points, tracks, i)
        local = np.zeros((len(xyz), 3))
        for transform, (rows, weight) in zip(frame, influences):
            local[rows] += weight * (xyz[rows] @ transform[:3].T)
        yield local


def _samples(program, source, part, *, donor=None, existing=None):
    rig, clip, world, times, doc = _animation(program, source)
    points, joints, weights, faces = _body_triangles(source, rig)
    palm = _palm(rig, part.socket, points, joints, weights)
    node = doc["nodes"][doc["skins"][0]["joints"][palm.hand]]
    grasp = node.get("extras", {}).get("forge_grasp", {})
    if grasp:
        # The longest principal axis of a closed fist may run across its
        # knuckles. Measure wrist bend using the pre-curl distal axis.
        axis = np.asarray(grasp.get("hand_axis"))
        if axis.shape != (3,) or _unit(axis) @ palm.forearm < .5:
            raise ValueError("missing or inconsistent pre-grasp hand axis")
        palm.direction = _unit(axis)
    wrist = world[:, palm.hand]
    phases, duration = program.motion_phases()
    carry = next((p for p in phases if p.intent.action == "walk"),
                 next((p for p in phases if p.intent.action != "swing"), None))
    window = ((times >= carry.start_fraction * duration - 1e-5) & (times <= carry.end_fraction * duration + 1e-5)
              if carry is not None else times == times[0])
    if not np.any(window):
        raise ValueError("missing grip carry phase")
    # Check every strike key on the skin, plus uniform poses, phase
    # boundaries and wrist extrema elsewhere in the performance.
    strikes = list(windows(program, part, times))
    indexes = np.unique(np.r_[
        np.linspace(0, len(times)-1, min(21, len(times))).round().astype(int),
        [np.argmin(abs(times - p.start_fraction * duration)) for p in phases],
        wrist[:, :3, 3].argmin(axis=0), wrist[:, :3, 3].argmax(axis=0),
    ])
    for _, section in strikes:
        indexes = np.union1d(indexes, np.arange(section.start, section.stop))
    if program.motion is not None:
        # A beat edit may bring the pommel close to the thigh during any
        # phase, even one which was previously just a carry.
        indexes = np.arange(len(times))
    if existing is None:
        if donor is None:
            donor = make_prop(part.shape, palm.height * PROP_HEIGHT_FRACTIONS[part.shape])
        document, blob = _unpack_glb(donor)
        meshes = [n for n in document["nodes"] if "mesh" in n]
        if len(meshes) != 1:
            raise ValueError("grip fit requires one normalized donor mesh")
        boxes, planes = _component_bounds(document, blob, meshes[0])
        origin = np.asarray(grasp.get("offset_m", palm.center))
        shaft = _unit(np.asarray(grasp.get("shaft", [0, 1, 0])))
    else:
        (boxes, planes), origin, rotation = existing
        shaft = rotation[:, 1]
    if origin.shape != (3,) or shaft.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("invalid grasp transform")
    # Keep a conservative cylinder around all candidate orientations.
    # This bounds storage across dense swings. The extra radial allowance
    # covers the search's three-degree tilt and 5 cm clearance cap.
    extent = np.max(np.abs(boxes), axis=(0, 1)) + .05
    radius = np.hypot(extent[0], extent[2]) + np.sin(np.radians(3)) * extent[1] + .001
    tracks = morph_body_positions(source, program.asset, times[indexes])
    skin = np.linalg.inv(wrist[indexes, None]) @ world[indexes] @ np.linalg.inv(rest_world(rig))
    hand = palm.strength > .5
    ids, remap = np.unique(faces[hand[faces].all(axis=1)], return_inverse=True)
    if len(ids) < 3 or np.all(hand):
        raise ValueError("cannot separate measured palm and body")
    hands, body = [], []
    for local in _local_surfaces(points, joints, weights, skin, tracks):
        hands.append(local[ids])
        delta = local - origin.astype(local.dtype)
        radial2 = np.einsum("ni,ni->n", delta, delta) - np.square(delta @ shaft.astype(local.dtype))
        body.append(local[(radial2 < radius**2) & ~hand].astype(np.float32))
    return _Samples(palm, wrist, wrist[window, :3, :3], palm.bend(world),
                    hands, remap.reshape(-1, 3), np.concatenate(body), grasp, strikes,
                    (rig, clip, world, times), boxes, planes)


def _evaluate(samples, part, offset, rotation, program=None):
    boxes = samples.boxes
    axis = rotation[:, 1]
    direction = samples.carry @ axis
    angle = _degrees(direction[:, 2])
    crossing = _degrees(abs(axis @ samples.palm.direction))
    wrist = samples.wrist
    up = wrist[:, 2, :3] @ rotation
    height = wrist[:, 2, 3] + wrist[:, 2, :3] @ offset
    # Minimum of the eight box corners under all posed transforms.
    floor = height[:, None] + np.minimum(up[:, None] * boxes[None, :, 0],
                                         up[:, None] * boxes[None, :, 1]).sum(axis=2)
    # A closed hand wraps around an empty aperture. An unposed palm can
    # only provide a coarse shaft-through-surface diagnostic.
    support, sectors, intrusion = [], [], []
    handles = [np.minimum(-low, high) for low, high in boxes
               if np.all(low < 0) and np.all(high > 0)]
    if not handles or max(h[1] for h in handles) < .025:
        raise ValueError("no measurable handle at prop origin")
    radius = max(min(h[0], h[2]) for h in handles)
    for hand in samples.hand_vertices:
        local = (hand - offset) @ rotation
        if samples.grasp:
            distance = np.linalg.norm(local[:, [0, 2]], axis=1)
            touch = local[(distance <= radius + .009) & (abs(local[:, 1]) < .08)]
            angles = np.arctan2(touch[:, 2], touch[:, 0])
            counts = np.histogram(angles, bins=12, range=(-np.pi, np.pi))[0]
            sectors.append(int((counts >= 2).sum()))
            intrusion.append(float(radius - np.quantile(distance, .01)))
            support.append(float(min(-touch[:, 1].min(), touch[:, 1].max())) if len(touch) else 0.)
        else:
            hits = _ray_depth(local, samples.hand_faces, 0, 0)
            support.append(float(min(-hits.min(), hits.max())) if len(hits) >= 2 else 0.)
    # Conservative component boxes on the donor, sampled body vertices on
    # the moving skin. This is a fast screening check, not continuous CCD.
    points = (samples.body - np.asarray(offset, dtype=np.float32)) @ rotation.astype(np.float32)
    radial = np.max(np.abs(boxes[:, :, [0, 2]]), axis=(0, 1)) + .05
    close = points[(abs(points[:, 0]) < radial[0]) & (abs(points[:, 2]) < radial[1])]
    box_gap = gap = .05
    for (low, high), support_planes in zip(boxes, samples.planes):
        if len(close):
            rough = np.maximum(low - close, close - high).max(axis=1)
            box_gap = min(box_gap, float(rough.min()))
            near = close[rough < gap]
            for begin in range(0, len(near), 8192):
                gap = min(gap, float(_separation(near[begin:begin+8192], support_planes).min()))
    reasons = []
    if samples.bend.max() > 45:
        reasons.append("wrist folded toward body; rebuild grip motion")
    if not samples.grasp or samples.grasp.get("finger_branches", 0) < 3:
        reasons.append("no verified finger grasp")
    if min(support) < .004:
        reasons.append("shaft misses measured palm")
    if samples.grasp and (min(sectors) < 8 or max(intrusion) > .005):
        reasons.append("insufficient grasp coverage or excessive handle penetration")
    if crossing < 40:
        reasons.append("shaft runs along hand")
    path = {}
    if program is not None and program.motion is not None:
        from .weapon_trace import measure

        rig, _, world, times = samples.motion
        result = measure(program, rig, world, times, offset, axis, boxes[:, 1, 1].max())
        reasons.extend(result["reasons"])
        path = {k: result[k] for k in ("profile", "peak_grip_error_m", "peak_aim_error_deg", "mean_loss")}
    elif angle.max() > (35 if part.shape == "staff" else 72):
        reasons.append("excessive carry angle")
    if floor.min() < -.002:
        reasons.append("prop below floor")
    if gap < .002:
        reasons.append("prop too close to body")
    swings = [
        measure_swing(name, section, part, *samples.motion, offset, axis, boxes[:, 1, 1].max(), samples.palm.height)
        for name, section in samples.strikes
    ]
    for swing in swings:
        reasons.extend(swing["reasons"])
    return {
        "passed": not reasons, "reasons": reasons, "shape": part.shape, "socket": part.socket,
        "keyframes": len(wrist), "surface_samples": len(support),
        "max_wrist_bend_deg": float(samples.bend.max()), "shaft_crossing_deg": float(crossing),
        "max_carry_angle_from_up_deg": float(angle.max()), "min_floor_margin_m": float(floor.min()),
        "palm_offset_error_m": float(np.linalg.norm(samples.palm.center - offset)),
        "min_shaft_support_m": min(support), "sampled_body_box_gap_m_capped_at_5cm": box_gap,
        "sampled_body_support_gap_m_capped_at_5cm": gap,
        "finger_branches": samples.grasp.get("finger_branches", 0),
        "finger_closure": (samples.grasp.get("finger_closure", "surface curl, review required")
                           if samples.grasp else "unverified"),
        "min_contact_sectors_of_12": min(sectors, default=None),
        "max_handle_intrusion_p99_m": max(intrusion, default=None),
        "swings": swings, **path,
    }


def fit_grip(program, source, part, *, donor=None):
    """Choose a shape-aware rigid frame on the delivered motion, including edits."""
    samples = _samples(program, source, part, donor=donor)
    if samples.bend.max() > 45:
        raise ValueError("folded wrist in source; rebuild grip motion before attaching or replacing")
    if not samples.grasp or samples.grasp.get("finger_branches", 0) < 3:
        raise ValueError("no measured finger grasp; rebuild the hand before attaching or replacing")
    sign = 1 if part.socket == "hand_l" else -1
    goals = ([(0., 0), (.08, 0), (-.15, -.1), (.25, -.1), (.35, .12)] if part.shape == "staff"
             else [(.55, -.72), (.75, -.4), (.25, -.52), (.25, 0), (.7, .15), (.1, -.25)])
    offset = np.asarray(samples.grasp.get("offset_m"))
    shaft = np.asarray(samples.grasp.get("shaft"))
    if offset.shape != (3,) or not np.isfinite(offset).all() or shaft.shape != (3,):
        raise ValueError("invalid grasp transform")
    shaft = _unit(shaft)
    if program.motion is not None:
        from .weapon_trace import cutting_edge

        rig, _, world, times = samples.motion
        root = next(i for i, j in enumerate(rig.joints) if not j.parent_id)
        edge = cutting_edge(program, samples.wrist, world[:, root, :3, 3], times, offset,
                            shaft, samples.boxes[:, 1, 1].max())
        rotation = np.column_stack((edge, shaft, np.cross(edge, shaft)))
        report = _evaluate(samples, part, offset, rotation, program)
        if not report["passed"]:
            raise ValueError(f"no safe {part.shape} grip: {', '.join(report['reasons'])}")
        return offset.tolist(), matrix_to_quat(rotation).tolist(), report
    carry = samples.carry.mean(axis=0)
    failures = []
    for lateral, forward in goals:
        # Donor +Y runs along the shaft. Keep the blade and guard broadside.
        axis = _unit(carry.T @ [lateral * sign, forward, 1])
        # A swap can tilt only within the existing hand aperture. The
        # per-pose contact and clearance checks below still apply.
        difference = _degrees(axis @ shaft)
        if difference > 3:
            axis = _unit(shaft + (axis - shaft) * (3 / difference))
        side = _unit(np.cross(axis, carry.T @ [0, 1, 0]))
        rotation = np.column_stack([side, axis, np.cross(side, axis)])
        report = _evaluate(samples, part, offset, rotation)
        if report["passed"]:
            return offset.tolist(), matrix_to_quat(rotation).tolist(), report
        failures.extend(report["reasons"])
    raise ValueError(f"no safe {part.shape} grip: {', '.join(sorted(set(failures)))}")


def audit_grip(program, source, part):
    """Independently evaluate an existing GLB's actual rigid node and geometry."""
    from .props import rigid_node

    doc, blob = _unpack_glb(source)
    _, node = rigid_node(doc, part.id, part.socket)
    offset = np.asarray(node.get("translation", [0, 0, 0]))
    rotation = quat_to_matrix(np.asarray(node.get("rotation", [0, 0, 0, 1])))
    samples = _samples(program, source, part, existing=(_component_bounds(doc, blob, node), offset, rotation))
    return _evaluate(samples, part, offset, rotation, program)
