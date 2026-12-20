"""Pose-specific strain correction of a reconstructed skin without altering its bind mesh."""

from __future__ import annotations

import hashlib

import numpy as np

from ..articulation.motion import clip_world, rest_world
from .cape_collision import _body_triangles
from .rig_import import BASIS
from .texture_regions import _array
from .timing import _pack_glb, _read, _unpack_glb


def mesh_edges(faces, vertices):
    edges = np.unique(
        np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    valid = lengths > 1e-5
    return edges[valid], lengths[valid]


def relax_strain(posed, edges, lengths, mobility, limit, iterations=40):
    """Bound the change of each surface edge with anchored, bounded vertex motion."""
    result = posed.copy()
    a, b = edges.T
    ma, mb = mobility[a], mobility[b]
    total = np.maximum(ma + mb, 1e-8)
    for _ in range(iterations):
        delta = result[b] - result[a]
        actual = np.linalg.norm(delta, axis=1)
        desired = np.clip(actual, lengths * 0.65, lengths * 1.35)
        difference = actual - desired
        correction = delta * (difference / np.maximum(actual, 1e-10))[:, None]
        left, right = (
            correction * (ma / total)[:, None],
            -correction * (mb / total)[:, None],
        )
        active = (abs(difference) > 1e-7) & ((ma + mb) > 0)
        degree = np.maximum(
            1, np.bincount(np.r_[a[active], b[active]], minlength=len(result))
        )
        move = np.column_stack(
            [
                np.bincount(a, weights=left[:, axis], minlength=len(result))
                + np.bincount(b, weights=right[:, axis], minlength=len(result))
                for axis in range(3)
            ]
        )
        result += (
            0.65 * move / degree[:, None] + 0.012 * (posed - result) * mobility[:, None]
        )
        offset = result - posed
        distance = np.linalg.norm(offset, axis=1)
        result = (
            posed
            + offset
            * np.minimum(1.0, limit * mobility / np.maximum(distance, 1e-12))[:, None]
        )
        # Keep the old grounded clearance, even when a robe hem is corrected.
        result[:, 2] = np.maximum(result[:, 2], np.minimum(posed[:, 2], 0.001))
    return result


def _affine(skin, joints, weights):
    return np.einsum("nkij,nk->nij", skin[joints, :3, :], weights)


def _pose(affine, vertices):
    return np.einsum("nij,nj->ni", affine[:, :, :3], vertices) + affine[:, :, 3]


def _strain(positions, edges, lengths):
    return abs(
        np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
        / lengths
        - 1
    )


def _basis(deltas, rank_limit=24):
    """Compress a sampled correction field into nonnegative signed morph pairs."""
    flat = deltas.reshape(len(deltas), -1).astype(np.float32)
    gram = flat @ flat.T
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(-values)
    # Retain all useful modes up to the chosen engine budget.
    rank = min(
        rank_limit, int(np.count_nonzero(values > max(1e-12, values[order[0]] * 1e-7)))
    )
    if rank == 0:
        return (
            np.empty((0, *deltas.shape[1:]), np.float32),
            np.empty((len(deltas), 0)),
            0,
        )
    coeff = vectors[:, order[:rank]]
    scale = np.maximum(abs(coeff).max(axis=0), 1e-9)
    basis = (coeff.T @ flat) * scale[:, None]
    coeff = coeff / scale
    # Paired shapes keep every animation weight in [0,1], including runtimes
    # that cannot interpolate a negative morph influence.
    pairs = np.concatenate((basis, -basis), axis=0).reshape(2 * rank, *deltas.shape[1:])
    weights = np.concatenate((np.maximum(coeff, 0), np.maximum(-coeff, 0)), axis=1)
    return pairs.astype(np.float32), weights.astype(np.float32), rank


def morph_body_positions(source, clip_name, times):
    """Read animated POSITION morphs on skinned body primitives, in solver axes."""
    doc, blob = _unpack_glb(source)
    animation = None
    tracks = []
    offset = 0
    for index, node in enumerate(doc["nodes"]):
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        for primitive in mesh["primitives"]:
            count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
            if targets := primitive.get("targets"):
                if animation is None:
                    animation = _read(source, clip_name)
                default = tuple(
                    node.get("weights", mesh.get("weights", [0.0] * len(targets)))
                )
                coeff = animation.sample(index, "weights", times, default)
                if coeff.ndim == 1:
                    coeff = np.broadcast_to(coeff, (len(times), len(targets)))
                positions = np.stack(
                    [
                        (_array(doc, blob, target["POSITION"], 3) @ BASIS.T)
                        if "POSITION" in target
                        else np.zeros((count, 3))
                        for target in targets
                    ]
                ).astype(np.float32)
                tracks.append(
                    (
                        slice(offset, offset + count),
                        coeff.astype(np.float32),
                        positions.reshape(len(targets), -1),
                    )
                )
            offset += count
    return tracks


def apply_body_morphs(points, tracks, frame):
    if not tracks:
        return points
    result = points.copy()
    for section, coefficients, positions in tracks:
        result[section, :3] += (coefficients[frame] @ positions).reshape(-1, 3)
    return result


def screen_strain(source, rig, clip, program):
    """Screen the skinned surface at 4 Hz and phase boundaries, before cloth."""
    points, joints, weights, faces = _body_triangles(source, rig)
    edges, lengths = mesh_edges(faces, points[:, :3])
    if not len(edges):
        raise ValueError("motion review needs connected triangles")
    phases, duration = program.motion_phases()
    indices = np.unique(np.r_[
        np.arange(0, clip.frames, max(1, round(clip.fps / 4))),
        clip.frames - 1,
        [round(p.end_fraction * duration * clip.fps) for p in phases],
    ]).astype(int)
    times = indices / clip.fps
    tracks = morph_body_positions(source, program.asset, times)
    transforms = clip_world(rig, clip)[indices] @ np.linalg.inv(rest_world(rig))
    errors = []
    for i, skin in enumerate(transforms):
        rest = apply_body_morphs(points, tracks, i)
        posed = _pose(_affine(skin, joints, weights), rest[:, :3])
        errors.append(float(np.percentile(_strain(posed, edges, lengths), 99)))
    worst = int(np.argmax(errors))
    return {
        "status": "sparse diagnostic only", "source_sha256": hashlib.sha256(source).hexdigest(),
        "samples": len(indices), "worst_sampled_strain_time_s": float(times[worst]),
        "worst_body_edge_stretch_p99": errors[worst], "limit": 0.45,
        "blocked": errors[worst] > 0.45, "visual_approval": False,
    }


def correct_skin_strain(source, rig, clip, program, *, rank_limit=24):
    """Add scoped corrective body morphs and verify their actual interpolated effect."""
    points, joints, weights, faces = _body_triangles(source, rig)
    vertices = points[:, :3]
    _, first, remap = np.unique(
        np.round(vertices, 6), axis=0, return_index=True, return_inverse=True
    )
    unique, j, w = vertices[first], joints[first], weights[first]
    edges, lengths = mesh_edges(remap[faces], unique)
    if not len(edges):
        raise ValueError("strain correction requires connected surface triangles")
    height = float(np.ptp(unique[:, 2]))
    protected = [
        i
        for i, joint in enumerate(rig.joints)
        if joint.semantic in {"head", "neck", "hand_l", "hand_r", "foot_l", "foot_r"}
    ]
    strength = (w * np.isin(j, protected)).sum(axis=1)
    mobility = np.clip((0.35 - strength) / 0.25, 0, 1)
    mobility[unique[:, 2] <= unique[:, 2].min() + 0.10 * height] = 0.0
    movable = mobility > 0
    limit = 0.018 * height
    doc, blob = _unpack_glb(source)
    animation = _read(source, program.asset)
    if any(
        path == "weights" and doc["nodes"][node].get("skin") == 0
        for node, path in animation.tracks
    ):
        raise ValueError("body already carries corrective animation")
    times = animation.grid
    if len(times) != clip.frames:
        raise ValueError("body correction needs the original authored motion clock")
    phases, duration = program.motion_phases()
    sample = np.unique(
        np.r_[
            np.arange(0, clip.frames, max(1, round(clip.fps / 30))),
            clip.frames - 1,
            [round(phase.end_fraction * duration * clip.fps) for phase in phases],
        ]
    ).astype(int)
    matrices = clip_world(rig, clip) @ np.linalg.inv(rest_world(rig))
    corrections = []
    for frame in sample:
        affine = _affine(matrices[frame], j, w)
        posed = _pose(affine, unique)
        corrected = relax_strain(posed, edges, lengths, mobility, limit)
        delta = np.zeros_like(unique)
        valid = movable & (abs(np.linalg.det(affine[:, :, :3])) > 0.05)
        delta[valid] = np.linalg.solve(
            affine[valid, :, :3], (corrected[valid] - posed[valid])[..., None]
        )[..., 0]
        corrections.append(delta)
    corrections = np.asarray(corrections, dtype=np.float32)
    morphs, key_weights, rank = _basis(corrections, rank_limit=rank_limit)
    if rank == 0:
        return source, {
            "accepted_for_preview": False,
            "reason": "no measured skin correction",
        }
    morphs[:, ~movable] = 0
    full_weights = np.column_stack(
        [
            np.interp(times, times[sample], key_weights[:, k])
            for k in range(key_weights.shape[1])
        ]
    ).astype(np.float32)
    flat = morphs.reshape(len(morphs), -1)
    before, after, displacement, floor = [], [], [], []
    for frame, matrix in enumerate(matrices):
        affine = _affine(matrix, j, w)
        posed = _pose(affine, unique)
        delta = (full_weights[frame] @ flat).reshape(-1, 3)
        corrected = _pose(affine, unique + delta)
        before.append(float(np.percentile(_strain(posed, edges, lengths), 99)))
        after.append(float(np.percentile(_strain(corrected, edges, lengths), 99)))
        displacement.append(float(np.linalg.norm(corrected - posed, axis=1).max()))
        floor.append(float(corrected[:, 2].min()))
    receipt = {
        "status": "unreviewed bounded skin strain correction",
        "samples": clip.frames,
        "correction_key_samples": len(sample),
        "rank": rank,
        "morph_targets": len(morphs),
        "protected_vertices": int((~movable).sum()),
        "welded_vertices": len(unique),
        "max_p99_edge_change_before": max(before),
        "max_p99_edge_change_after": max(after),
        "max_vertex_displacement_m": max(displacement),
        "max_allowed_displacement_m": limit,
        "min_body_surface_m": min(floor),
        "normals": "original skin normals retained",
    }
    # Keep the parent if compression or interpolation invalidates the correction.
    accepted = (
        max(after) < max(before)
        and max(displacement) <= limit * 1.15
        and min(floor) >= -0.001
    )
    receipt["accepted_for_preview"] = accepted
    if not accepted:
        return source, receipt

    binary = bytearray(blob)

    def store(array, kind, bounds=False):
        value = np.asarray(array, dtype="<f4")
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": value.nbytes}
        )
        binary.extend(value.tobytes())
        entry = {
            "bufferView": view,
            "componentType": 5126,
            "count": len(value),
            "type": kind,
        }
        if bounds:
            entry.update(
                min=np.atleast_1d(value.min(axis=0)).tolist(),
                max=np.atleast_1d(value.max(axis=0)).tolist(),
            )
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    clock = store(times[sample], "SCALAR", True)
    output = store(key_weights.reshape(-1), "SCALAR")
    anim = doc["animations"][animation.index]
    sampler = len(anim["samplers"])
    anim["samplers"].append(
        {"input": clock, "output": output, "interpolation": "LINEAR"}
    )
    first_vertex = 0
    for node_index, node in enumerate(doc["nodes"]):
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        for primitive in mesh["primitives"]:
            if primitive.get("targets"):
                raise ValueError("body already has shape targets")
            count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
            ids = remap[first_vertex : first_vertex + count]
            primitive["targets"] = [
                {"POSITION": store(shape[ids] @ BASIS, "VEC3")} for shape in morphs
            ]
            first_vertex += count
        mesh["weights"] = [0.0] * len(morphs)
        anim["channels"].append(
            {"sampler": sampler, "target": {"node": node_index, "path": "weights"}}
        )
    doc["buffers"][0]["byteLength"] = len(binary)
    result = _pack_glb(doc, binary)
    _read(result, program.asset)
    receipt.update(
        source_sha256=hashlib.sha256(source).hexdigest(),
        sha256=hashlib.sha256(result).hexdigest(),
        original_geometry_preserved=True,
    )
    return result, receipt
