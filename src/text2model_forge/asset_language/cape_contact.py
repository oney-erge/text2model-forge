"""Check the delivered cape against the animated skin, independent of the repair solver."""

import numpy as np

from ..articulation.motion import quat_to_matrix, topological_order
from .cape_collision import _body_triangles, contact_candidates
from .cape_exact import edge_strain
from .hand_fit import _local_surfaces
from .rig_import import BASIS
from .skin_strain import mesh_edges, morph_body_positions
from .texture_regions import _array
from .timing import _read
from .transfer import _binding


def _overlap(a, b):
    """Separating axes for triangle pairs, including coplanar touches and crossings."""
    ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    na = np.cross(ea[:, 0], ea[:, 1])
    nb = np.cross(eb[:, 0], eb[:, 1])
    # Face normals and edge pairs handle non-coplanar triangles. In-plane
    # edge normals also separate disjoint triangles sharing the same plane.
    axes = np.concatenate((
        na[:, None], nb[:, None],
        np.cross(ea[:, :, None], eb[:, None]).reshape(len(a), 9, 3),
        np.cross(na[:, None], ea), np.cross(nb[:, None], eb),
    ), axis=1)
    pa = np.einsum("nij,nkj->nik", axes, a)
    pb = np.einsum("nij,nkj->nik", axes, b)
    gap = np.maximum(pa.min(axis=2) - pb.max(axis=2), pb.min(axis=2) - pa.max(axis=2))
    return np.all(gap <= 1e-9 * np.linalg.norm(axes, axis=2), axis=1)


def _delivered_skin(animation, rig, times, cape_node):
    """Evaluate the GLB joint channels and inverse binds in cape-local coordinates."""
    doc, blob = animation.doc, animation.blob
    nodes = _binding(doc, blob, rig)
    skin = doc["skins"][0]
    indices = {j.joint_id: i for i, j in enumerate(rig.joints)}
    order = [skin["joints"].index(nodes[j.joint_id]) for j in rig.joints]
    inverse = _array(doc, blob, skin["inverseBindMatrices"], 16).reshape(-1, 4, 4)
    conversion = np.eye(4)
    conversion[:3, :3] = BASIS.T
    # Skin vertices have already been converted from GLB to solver axes.
    inverse = inverse[order].transpose(0, 2, 1) @ conversion
    transforms = np.tile(np.eye(4), (len(times), len(nodes), 1, 1))
    for i in topological_order(rig):
        joint = rig.joints[i]
        node = nodes[joint.joint_id]
        if joint.parent_id is None:
            # Both the surface and the cape share this root's entire transform.
            if cape_node not in doc["nodes"][node].get("children", []):
                raise ValueError("expected a root-attached cape")
            continue
        q = animation.sample(node, "rotation", times, (0, 0, 0, 1))
        scale = animation.sample(node, "scale", times, (1, 1, 1))
        transforms[:, i, :3, :3] = quat_to_matrix(q) * scale[..., None, :]
        transforms[:, i, :3, 3] = animation.sample(node, "translation", times, (0, 0, 0))
        transforms[:, i] = transforms[:, indices[joint.parent_id]] @ transforms[:, i]
    return transforms @ inverse


def _self_intersections(triangles, faces):
    """Test each nonadjacent pair once, bounding broad-phase memory by rows."""
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    hits = 0
    for start in range(0, len(faces), 256):
        end = min(len(faces), start + 256)
        mask = np.arange(start, end)[:, None] < np.arange(len(faces))
        for axis in range(3):
            mask &= low[start:end, axis, None] <= high[None, :, axis]
            mask &= high[start:end, axis, None] >= low[None, :, axis]
        a, b = np.nonzero(mask)
        a += start
        separate = np.all(faces[a, :, None] != faces[b, None, :], axis=(1, 2))
        if separate.any():
            hits += np.count_nonzero(_overlap(triangles[a[separate]], triangles[b[separate]]))
    return hits


def check_cape_contact(source, clip_name, part_id, rig, *, fps=240.0, pinned=None):
    """Sample every key and intermediate playback at 240 Hz or higher.

    Check the skinned body and nonadjacent garment triangles directly
    from the GLB. Blender checks rigid accessories separately.
    """
    animation = _read(source, clip_name)
    doc, blob = animation.doc, animation.blob
    nodes = [i for i, n in enumerate(doc["nodes"]) if n.get("name") == part_id]
    if len(nodes) != 1:
        raise ValueError("expected a single exported cape")
    node = nodes[0]
    garment = doc["nodes"][node]
    if (any(k in garment for k in ("skin", "matrix", "rotation", "translation", "scale"))
            or any(i == node and path != "weights" for i, path in animation.tracks)
            or (node, "weights") not in animation.tracks):
        raise ValueError("expected a root-local animated cape")
    primitives = doc["meshes"][garment["mesh"]]["primitives"]
    if len(primitives) != 1 or primitives[0].get("mode", 4) != 4:
        raise ValueError("expected a single triangle cape")
    primitive = primitives[0]
    faces = _array(doc, blob, primitive["indices"], 1).reshape(-1, 3)
    rest = _array(doc, blob, primitive["attributes"]["POSITION"], 3).astype(float)
    targets = np.stack([_array(doc, blob, t["POSITION"], 3) for t in primitive["targets"]])
    keys = animation.grid
    fps = max(float(fps), 240.0)
    count = max(1, round(keys[-1] * fps))
    times = np.union1d(keys, np.linspace(0., keys[-1], count + 1))
    weights = animation.sample(node, "weights", times, ())
    local = rest + (weights @ targets.reshape(len(targets), -1)).reshape(len(times), -1, 3)
    points, joints, influences, body_faces = _body_triangles(source, rig)
    skin = _delivered_skin(animation, rig, times, node)
    morphs = morph_body_positions(source, clip_name, times)
    bodies = _local_surfaces(points, joints, influences, skin, morphs)
    edges, lengths = mesh_edges(faces, rest)
    if not len(edges) or not np.isfinite(local).all():
        raise ValueError("invalid exported cape")
    strain = float(edge_strain(local, edges, lengths).max())
    collisions = np.zeros(len(times), dtype=int)
    folds = np.zeros_like(collisions)
    for i, body in enumerate(bodies):
        if not np.isfinite(body).all():
            raise ValueError("non-finite animated body")
        triangles = local[i, faces]
        folds[i] = _self_intersections(triangles, faces)
        for rows, surface in contact_candidates(triangles, body, body_faces):
            collisions[i] += np.count_nonzero(_overlap(triangles[rows], surface))
    hits = np.flatnonzero(collisions)
    report = {
        "method": "decoded GLB triangle separating axes",
        "samples": len(times),
        "fps": fps,
        "body_triangles": len(body_faces),
        "cape_triangles": len(faces),
        "frames_with_triangle_overlap": len(hits),
        "max_overlapping_triangle_pairs": int(collisions.max()),
        "first_overlap_s": float(times[hits[0]]) if len(hits) else None,
        "max_edge_stretch_fraction": strain,
        "frames_with_self_contact": int(np.count_nonzero(folds)),
        "first_self_contact_s": float(times[np.argmax(folds > 0)]) if folds.any() else None,
        "accepted_for_preview": not len(hits) and not folds.any() and strain <= 0.20,
    }
    if pinned is not None:
        root = next(j for j in rig.joints if j.parent_id is None)
        chest = next(i for i, j in enumerate(rig.joints) if j.joint_id == "chest")
        pins = rest[pinned] + np.asarray(root.translation)
        expected = pins @ skin[:, chest, :3, :3].transpose(0, 2, 1) + skin[:, chest, None, :3, 3]
        gap = float(np.linalg.norm(expected - local[:, pinned], axis=2).max())
        limit = float(0.02 * np.ptp(points[:, 2]))
        report.update(max_pin_gap_m=gap, seam_adjustment_limit_m=limit)
        report["accepted_for_preview"] &= gap <= limit
    return report
