"""Audit each fitted hand on the skin actually used for playback."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .cape_collision import _body_triangles
from .cape_contact import _overlap
from .hand_fit import _animation, _morphed_surfaces
from .skin_strain import morph_body_positions
from .timing import _unpack_glb


def _pairs(lower, upper, faces, moving):
    """AABB sweep, counting unordered non-neighbor pairs only once."""
    active = np.flatnonzero(moving)
    columns = np.arange(len(faces))
    for start in range(0, len(active), 160):
        rows = active[start:start+160]
        possible = ~moving[None, :] | (columns[None, :] > rows[:, None])
        for k in range(3):
            possible &= lower[rows, None, k] <= upper[None, :, k]
            possible &= upper[rows, None, k] >= lower[None, :, k]
        a, b = np.nonzero(possible)
        if len(a):
            a = rows[a]
            separate = np.all(faces[a, :, None] != faces[b, None, :], axis=(1, 2))
            if separate.any():
                yield np.column_stack((a[separate], b[separate]))


def _same_side(tri, other):
    # Early separating axis. A near-coplanar pair still receives a full test.
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    gap = np.einsum("ijk,ik->ij", other - tri[:, :1], normal)
    limit = 1.e-9 * np.linalg.norm(normal, axis=1)
    return (gap.min(axis=1) > limit) | (gap.max(axis=1) < -limit)


def _depth(a, b):
    """Smallest separating translation along a triangle test axis."""
    ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    na = np.cross(ea[:, 0], ea[:, 1])
    nb = np.cross(eb[:, 0], eb[:, 1])
    axes = np.concatenate((na[:, None], nb[:, None],
                           np.cross(ea[:, :, None], eb[:, None]).reshape(len(a), 9, 3),
                           np.cross(na[:, None], ea), np.cross(nb[:, None], eb)), axis=1)
    norm = np.linalg.norm(axes, axis=2)
    pa = np.einsum("nij,nkj->nik", axes, a)
    pb = np.einsum("nij,nkj->nik", axes, b)
    d = np.minimum(pa.max(axis=2) - pb.min(axis=2), pb.max(axis=2) - pa.min(axis=2))
    return np.maximum(0., np.divide(d, norm, out=np.full_like(d, np.inf), where=norm > 0).min(axis=1))


def _inspect(positions, triangles, times):
    """Test all sampled poses. Rigid pairs are identical in the hand frame."""
    counts = np.zeros(len(times), dtype=np.int64)
    depth = np.zeros(len(times))
    moving = np.any(positions != positions[0], axis=(0, 2))[triangles].any(axis=1)
    for begin in range(0, len(times), 32):
        pts = positions[begin:begin+32]
        a, b, c = (pts[:, i] for i in triangles.T)
        low = np.minimum(a, np.minimum(b, c))
        high = np.maximum(a, np.maximum(b, c))
        all_pairs = list(_pairs(low.min(axis=0), high.max(axis=0), triangles,
                                moving if begin else np.ones_like(moving)))
        if not all_pairs:
            continue
        left, right = np.concatenate(all_pairs).T
        mask = ((low[:, left] <= high[:, right]) & (high[:, left] >= low[:, right])).all(axis=2)
        if not begin:
            mask[1:] &= moving[left] | moving[right]
        frames, pairs = np.nonzero(mask)
        for start in range(0, len(pairs), 4096):
            f = frames[start:start+4096]
            ids = pairs[start:start+4096]
            a = pts[f[:, None], triangles[left[ids]]]
            b = pts[f[:, None], triangles[right[ids]]]
            check = ~(_same_side(a, b) | _same_side(b, a))
            if not check.any():
                continue
            a, b, f, ids = a[check], b[check], f[check], ids[check]
            hit = _overlap(a, b)
            if not hit.any():
                continue
            overlap = _depth(a[hit], b[hit])
            np.add.at(counts, begin + f[hit], 1)
            np.maximum.at(depth, begin + f[hit], overlap)
            if not begin:
                rigid = ~(moving[left[ids[hit]]] | moving[right[ids[hit]]])
                if rigid.any():
                    counts[1:] += rigid.sum()
                    depth[1:] = np.maximum(depth[1:], overlap[rigid].max())
    hits = np.flatnonzero(counts)
    return dict(triangles=len(triangles), frames_with_self_contact=len(hits),
                max_overlapping_pairs=int(counts.max()), max_separation_m=float(depth.max()),
                first_overlap_s=float(times[hits[0]]) if len(hits) else None,
                last_overlap_s=float(times[hits[-1]]) if len(hits) else None,
                worst_s=float(times[depth.argmax()]) if len(hits) else None)


def verify(program, source, *, rig=None, clip=None):
    """Evaluate pre-bake rig poses or the exported GLB including morphs."""
    if rig is None and clip is None:
        rig, _, world, times, doc = _animation(program, source)
        morphs = morph_body_positions(source, program.asset, times)
        mode = "exported"
    elif rig is not None and clip is not None:
        doc, _ = _unpack_glb(source)
        if doc.get("animations"):
            raise ValueError("pre-bake hand check expects a static skin")
        world = clip_world(rig, clip)
        times = np.arange(clip.frames)/clip.fps
        morphs = []
        mode = "pre-bake"
    else:
        raise ValueError("hand check needs both rig and clip")
    points, joints, weights, faces = _body_triangles(source, rig)
    bind = np.linalg.inv(rest_world(rig))
    joint_ids = [j.joint_id for j in rig.joints]
    hands = {}
    start = 0
    for node in doc["nodes"]:
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            end = start + doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
            section = slice(start, end)
            start = end
            socket = primitive.get("extras", {}).get("fitted_hand")
            if not socket:
                continue
            if socket not in ("hand_l", "hand_r") or socket in hands:
                raise ValueError("invalid fitted hand socket")
            selected = (faces >= section.start) & (faces < end)
            if (selected.any(axis=1) != selected.all(axis=1)).any():
                raise ValueError("inconsistent hand primitive indices")
            tri = faces[selected.all(axis=1)] - section.start
            if not len(tri) or not len(times):
                raise ValueError("empty fitted hand playback")
            hand = joint_ids.index(socket)
            skin = np.linalg.inv(world[:, hand, None]) @ world @ bind
            skin[:, hand] = bind[hand]
            local = [(slice(0, end-section.start), coeff, values)
                     for s, coeff, values in morphs if s == section]
            posed = np.stack(list(_morphed_surfaces(points[section], joints[section],
                                                   weights[section], skin, local)))
            if not np.isfinite(posed).all():
                raise ValueError("nonfinite hand playback")
            hands[socket] = _inspect(posed, tri, times)
    if not hands:
        raise ValueError("missing fitted hand surfaces")
    blockers = [f"{name} has self-contact" for name, h in hands.items() if h["frames_with_self_contact"]]
    return dict(source_sha256=hashlib.sha256(source).hexdigest(), mode=mode,
                samples=len(times), hands=hands, blockers=blockers, passed=not blockers,
                visual_approval=False)
