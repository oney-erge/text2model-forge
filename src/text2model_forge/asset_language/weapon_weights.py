"""Reduce bind-weight leakage from a hanging weapon arm onto the torso."""

import hashlib

import numpy as np

from ..articulation.motion import dense_to_sparse, rest_world
from .cape_collision import _body_triangles
from .skin_import import smooth_weights, taper_weights
from .timing import _pack_glb, _unpack_glb


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _repair(rig, socket, points, joints, weights, faces):
    """Attenuate only mixed influences, then diffuse across welded surface edges."""
    ids = [j.joint_id for j in rig.joints]
    upper, lower, hand = [
        ids.index(name + socket[-1]) for name in ("upper_arm_", "lower_arm_", "hand_")
    ]
    bind = rest_world(rig)[:, :3, 3]
    shoulder, elbow, wrist = bind[[upper, lower, hand]]
    center = bind[ids.index("chest"), 0]
    span = shoulder[0] - center
    drop = shoulder[2] - elbow[2]
    # The medial corridor is only defined for an A-pose with descending arms.
    if abs(span) < 1e-6 or drop < 1e-6 or elbow[2] <= wrist[2]:
        return None
    side = (points[:, 0] - center) / span
    down = (shoulder[2] - points[:, 2]) / drop
    axis = np.interp(
        points[:, 2],
        [wrist[2], elbow[2], shoulder[2]],
        (bind[[hand, lower, upper], 0] - center) / span,
    )
    if axis.min() <= 0:
        return None
    # A voxel can bridge the gap below the armpit. Fade that influence
    # on the torso side of the projected arm centre line, leaving room
    # for a continuous transition across the shoulder and soft tissue.
    medial = _ease((0.92 - side / axis) / 0.40) * _ease((down - 0.05) / 0.73)
    patch = (
        _ease((side + 0.45) / 0.70)
        * _ease((1.70 - side) / 0.55)
        * _ease((down + 0.65) / 0.55)
        * _ease((2.50 - down) / 0.55)
    )
    region = np.flatnonzero(patch > 0)
    arm = np.isin(joints, [upper, lower])
    strength = (arm * weights).sum(axis=1)
    mixed = (strength > 1e-5) & (strength < 1 - 1e-5)
    if not np.any(mixed & (patch * medial > 0.5)):
        return None

    original = np.zeros((len(region), len(ids)))
    rows = np.arange(len(region))[:, None]
    np.add.at(original, (rows, joints[region]), weights[region])
    target = original.copy()
    target[:, [upper, lower]] *= 1 - medial[region, None]
    total = target.sum(axis=1, keepdims=True)
    np.divide(target, total, out=target, where=total > 1e-5)
    target = np.where(total > 1e-5, target, original)
    # Keep some of the original fit around ambiguous arm/body boundaries.
    target = 0.85 * target + 0.15 * original
    local = np.searchsorted(region, faces[(patch[faces] > 0).all(axis=1)])
    target = smooth_weights(points[region, :3], local, target, iterations=80)
    blend = patch[region, None]
    # Protect the measured grasp and unrelated joints even on overlapping shells.
    diffused_arm = target[:, [upper, lower]].sum(axis=1, keepdims=True)
    blend *= _ease((strength[region, None] + diffused_arm) / 0.05)
    blend *= 1 - _ease(original[:, hand, None] / 0.05)
    refined = taper_weights(original + blend * (target - original))
    changed = np.max(abs(refined - original), axis=1) > 1e-6
    if not changed.any():
        return None
    new_joints, new_weights = dense_to_sparse(refined[changed], 4)
    return region[changed], new_joints, new_weights


def refine_weapon_weights(source, rig, socket):
    """Return a separate skin and evidence. The original skin stays reusable."""
    if socket not in {"hand_l", "hand_r"} or rig.family != "humanoid":
        raise ValueError("weapon weights require a humanoid hand socket")
    points, joints, weights, faces = _body_triangles(source, rig)
    repair = _repair(rig, socket, points, joints, weights, faces)
    digest = hashlib.sha256(source).hexdigest()
    report = {
        "socket": socket,
        "source_sha256": digest,
        "sha256": digest,
        "changed_vertices": 0,
        "visual_approval": False,
    }
    if repair is None:
        return source, report
    changed, slots, values = repair
    doc, blob = _unpack_glb(source)
    binary = bytearray(blob)
    # _body_triangles remaps glTF joint slots into rig order. Undo that
    # mapping when writing to the skin, including custom joint orderings.
    names = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    remap = np.array([names.index(j.joint_id) for j in rig.joints])
    attributes = (("JOINTS_0", remap[slots]), ("WEIGHTS_0", values))
    start = 0
    for node in doc["nodes"]:
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attrs = primitive["attributes"]
            count = doc["accessors"][attrs["POSITION"]]["count"]
            selected = (changed >= start) & (changed < start + count)
            for key, data in attributes:
                a = doc["accessors"][attrs[key]]
                dtype = {5121: "u1", 5123: "<u2", 5126: "<f4"}.get(a["componentType"])
                if (
                    not dtype
                    or (key == "WEIGHTS_0") != (dtype == "<f4")
                    or a["type"] != "VEC4"
                    or a["count"] != count
                    or a.get("sparse")
                ):
                    raise ValueError("expected dense skin joints and float weights")
                view = doc["bufferViews"][a["bufferView"]]
                size = np.dtype(dtype).itemsize
                target = np.ndarray(
                    (count, 4),
                    dtype=dtype,
                    buffer=binary,
                    offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
                    strides=(view.get("byteStride", size * 4), size),
                )
                target[changed[selected] - start] = data[selected]
                if "min" in a:
                    a["min"] = target.min(axis=0).tolist()
                if "max" in a:
                    a["max"] = target.max(axis=0).tolist()
            start += count
    result = _pack_glb(doc, binary)
    report.update(
        sha256=hashlib.sha256(result).hexdigest(),
        changed_vertices=len(changed),
    )
    return result, report
