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
    # An edge with zero residual stays satisfied until one of its endpoints
    # moves. Keep every edge incident to any touched vertex, including the
    # initially satisfied neighbours that may stretch on a later iteration.
    touched = np.zeros(len(posed), dtype=bool)
    ids = np.empty(0, dtype=np.intp)
    index = np.empty(len(posed), dtype=np.intp)
    all_a, all_b = edges.T
    candidates = slice(None)
    for _ in range(iterations):
        a, b = all_a[candidates], all_b[candidates]
        delta = result[b] - result[a]
        actual = np.linalg.norm(delta, axis=1)
        rest = lengths[candidates]
        desired = np.clip(actual, rest * 0.65, rest * 1.35)
        difference = actual - desired
        # Tiny nonzero corrections count towards displacement even when they
        # are below the degree threshold. Preserve input order for bincount.
        residual = np.flatnonzero(difference)
        a, b = a[residual], b[residual]
        if not len(residual) and not len(ids):
            return result
        if not touched[a].all() or not touched[b].all():
            touched[a] = True
            touched[b] = True
            ids = np.flatnonzero(touched)
            index[ids] = np.arange(len(ids))
            candidates = np.flatnonzero(touched[all_a] | touched[all_b])
        actual, delta, difference = actual[residual], delta[residual], difference[residual]
        ma, mb = mobility[a], mobility[b]
        total = np.maximum(ma + mb, 1e-8)
        correction = delta * (difference / np.maximum(actual, 1e-10))[:, None]
        left, right = (
            correction * (ma / total)[:, None],
            -correction * (mb / total)[:, None],
        )
        active = (abs(difference) > 1e-7) & ((ma + mb) > 0)
        a, b = index[a], index[b]
        degree = np.maximum(
            1, np.bincount(np.r_[a[active], b[active]], minlength=len(ids))
        )
        move = np.column_stack(
            [
                np.bincount(a, weights=left[:, axis], minlength=len(ids))
                + np.bincount(b, weights=right[:, axis], minlength=len(ids))
                for axis in range(3)
            ]
        )
        origin, current, strength = posed[ids], result[ids], mobility[ids]
        current += (
            0.65 * move / degree[:, None] + 0.012 * (origin - current) * strength[:, None]
        )
        offset = current - origin
        distance = np.linalg.norm(offset, axis=1)
        projected = (
            origin
            + offset
            * np.minimum(1.0, limit * strength / np.maximum(distance, 1e-12))[:, None]
        )
        # Keep the old grounded clearance, even when a robe hem is corrected.
        projected[:, 2] = np.maximum(projected[:, 2], np.minimum(origin[:, 2], 0.001))
        result = result.astype(projected.dtype, copy=False)
        result[ids] = projected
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


def _key_strain(points, joints, weights, edges, lengths, transforms):
    """Every edge at every key, retaining only the tail needed for the 99th percentile.

    Linear blend skinning commutes with differencing the endpoints. Project
    normalized edge coefficients through blocks of joint transforms, without
    expanding a transform per vertex, influence and frame.
    """
    frames, bones = transforms.shape[:2]
    rows = transforms[:, :, :3, :].transpose(0, 2, 1, 3).reshape(-1, bones * 4)
    blend = np.zeros((len(points), bones))
    np.add.at(blend, (np.arange(len(points))[:, None], joints), weights)
    rank = (len(edges) - 1) * .01
    tail = int(np.ceil(rank)) + 1
    errors = np.empty(frames)
    # Bound the saved tail and frame-by-edge temporaries on long performances.
    chunk = max(1, 4_000_000 // tail)
    for start in range(0, frames, chunk):
        end = min(start + chunk, frames)
        top = np.zeros((end - start, tail))
        for offset in range(0, len(edges), 65536):
            section = slice(offset, offset + 65536)
            a, b = edges[section].T
            basis = blend[a, :, None] * points[a, None, :]
            basis -= blend[b, :, None] * points[b, None, :]
            basis /= lengths[section, None, None]
            flat = basis.reshape(len(a), -1)
            for i in range(start, end, 16):
                stop = min(i + 16, end)
                saved = top[i - start:stop - start]
                xyz = (rows[3*i:3*stop] @ flat.T).reshape(-1, 3, len(a))
                delta = np.abs(np.sqrt(np.einsum("fce,fce->fe", xyz, xyz)) - 1)
                merged = np.concatenate((saved, delta), axis=1)
                merged.partition(-tail, axis=1)
                saved[:] = merged[:, -tail:]
        top.sort(axis=1)
        frac = rank - int(rank)
        errors[start:end] = (1 - frac) * top[:, -1-int(rank)] + frac * top[:, 0]
    return errors


def screen_strain(source, rig, clip, program):
    """Measure the full body at every exported animation key before cloth."""
    points, joints, weights, faces = _body_triangles(source, rig)
    edges, lengths = mesh_edges(faces, points[:, :3])
    if not len(edges):
        raise ValueError("motion review needs connected triangles")
    phases, duration = program.motion_phases()
    times = np.arange(clip.frames) / clip.fps
    tracks = morph_body_positions(source, program.asset, times)
    transforms = clip_world(rig, clip) @ np.linalg.inv(rest_world(rig))
    if tracks:
        # Morph weights change the bind vertices and therefore the coefficients.
        errors = np.empty(clip.frames)
        for i, skin in enumerate(transforms):
            rest = apply_body_morphs(points, tracks, i)
            posed = _pose(_affine(skin, joints, weights), rest[:, :3])
            errors[i] = np.percentile(_strain(posed, edges, lengths), 99)
    else:
        errors = _key_strain(points, joints, weights, edges, lengths, transforms)
    if not np.isfinite(errors).all():
        raise ValueError("non-finite deformation during playback")
    summary = []
    for phase in phases:
        start = min(clip.frames - 1, round(phase.start_fraction * duration * clip.fps))
        end = round(phase.end_fraction * duration * clip.fps)
        peak = start + int(np.argmax(errors[start:end+1]))
        summary.append({"phase": phase.name, "action": phase.intent.action,
                        "peak_time_s": float(times[peak]), "p99": float(errors[peak])})
    worst = int(np.argmax(errors))
    return {
        "status": "all motion keys", "source_sha256": hashlib.sha256(source).hexdigest(),
        "samples": clip.frames, "edges": len(edges), "phases": summary,
        "worst_sampled_strain_time_s": float(times[worst]),
        "worst_body_edge_stretch_p99": float(errors[worst]), "limit": 0.45,
        "blocked": bool(errors[worst] > 0.45), "visual_approval": False,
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
        "solver_displacement_limit_m": limit,
        "max_allowed_displacement_m": limit * 1.15,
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
