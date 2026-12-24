"""Rebind a named, already skinned glTF T pose to the solver's relaxed 20-joint humanoid."""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from ..articulation.motion import dense_to_sparse, matrix_to_quat, quat_multiply, quat_to_matrix
from ..articulation.skeletons import fit_template, normalize_bone_name, template
from .controls import PERFORMANCE
from .rig_import import BASIS, _proper_rotation, _world_matrices
from .skin_import import _write_skin
from .texture_regions import _array
from .timing import _unpack_glb


_DIGITS = {f"{name}_{i:02}" for name in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3)}


def digit_landmarks(doc, socket: str) -> dict[str, np.ndarray]:
    """Optional anatomical guides in solver metres from the canonical wrist at bind."""
    if socket not in {"hand_l", "hand_r"}:
        raise ValueError("expected a hand socket")
    for skin in doc.get("skins", []):
        for i in skin["joints"]:
            node = doc["nodes"][i]
            if node.get("name") != socket:
                continue
            values = node.get("extras", {}).get("forge_digits", {})
            points = {key: np.asarray(v, dtype=float) for key, v in values.items()}
            if any(k not in _DIGITS or v.shape != (3,) or not np.isfinite(v).all() for k, v in points.items()):
                raise ValueError("invalid wrist-relative digit landmarks")
            return points
    return {}


def _roles(nodes, bones, parents, definitions):
    """An extra finger, toe or twist joint inherits its retained ancestor's motion."""
    names = [nodes[i].get("name", "") for i in bones]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("skin needs unique named bones")
    expected = {d.name: d.parent for d in definitions}
    anchors = {}
    for i, name in zip(bones, names):
        role = normalize_bone_name(name)
        if role not in expected or any(s in name.lower() for s in ("twist", "leaf", "roll", "helper")):
            continue
        if role in anchors:
            raise ValueError(f"ambiguous humanoid role {role}")
        anchors[role] = i
    missing = expected.keys() - anchors.keys()
    if missing:
        raise ValueError(f"missing humanoid roles: {sorted(missing)}")
    by_node = {i: name for name, i in anchors.items()}

    def nearest(i):
        while i is not None and i not in by_node:
            i = parents.get(i)
        return by_node.get(i)

    for name, i in anchors.items():
        if nearest(parents.get(i)) != expected[name]:
            raise ValueError(f"wrong joint hierarchy at {name}")
    # The optional armature root above the hips becomes part of the pelvis.
    ancestor = parents.get(anchors["pelvis"])
    while ancestor is not None:
        by_node[ancestor] = "pelvis"
        ancestor = parents.get(ancestor)
    reduced = {name: nearest(i) for name, i in zip(names, bones)}
    if None in reduced.values():
        raise ValueError("skin contains an unrelated joint tree")
    return anchors, reduced


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-6:
        raise ValueError("degenerate humanoid bone")
    return vector / length


def _align(source, target):
    """Shortest rotation between unit directions, without inserting axial twist."""
    x, y, z = np.cross(source, target)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + skew + skew @ skew / (1 + source @ target)


def _relax(points, definitions, digits):
    if points["head"][2] <= points["pelvis"][2] or points["thigh_l"][0] <= points["thigh_r"][0]:
        raise ValueError("expected upright Y-up, +Z-front humanoid in metres")
    anatomy = PERFORMANCE["anatomy"]
    angle, flex = np.radians([anatomy["rest_arm_from_down_deg"], anatomy["rest_elbow_flex_deg"]])
    outward = np.array([np.sin(angle), 0., -np.cos(angle)])
    rotations = {d.name: np.eye(3) for d in definitions}
    rest = points.copy()
    palms, extras = {}, {}
    for side, sign in (("l", 1), ("r", -1)):
        upper, lower, hand = (name + "_" + side for name in ("upper_arm", "lower_arm", "hand"))
        arm = points[lower] - points[upper]
        forearm = points[hand] - points[lower]
        if min(sign*_unit(arm)[0], sign*_unit(forearm)[0]) < .8:
            raise ValueError(f"expected an outward T pose on the {side} arm")
        down = outward * [sign, 1, 1]
        bent = down * np.cos(flex) + np.array([0., -np.sin(flex), 0.])
        first = _align(_unit(arm), down)
        second = _align(first @ _unit(forearm), bent) @ first
        index, little = digits.get("index_01_" + side), digits.get("pinky_01_" + side)
        if index is not None and little is not None:
            palm = sign * _unit(np.cross(forearm, index - little))
            if palm[2] > -.5 or sign * (second @ palm)[0] > -.5:
                raise ValueError(f"expected a palm facing down on the {side} hand")
            palms[side] = "checked from index and little finger"
        else:
            palms[side] = "assumed down, no finger landmarks"
        rotations[upper], rotations[lower], rotations[hand] = first, second, second
        rest[lower] = points[upper] + first @ arm
        rest[hand] = rest[lower] + second @ forearm
        # The digits share the hand's rigid motion. Retain their original
        # knuckle pivots as unweighted guides for grasp and free-hand posing.
        guides = {
            name[:-2]: (second @ (point - points[hand])).tolist()
            for name, point in digits.items() if name.endswith("_" + side)
        }
        if guides:
            extras[hand] = {"forge_digits": guides}
    # Blend rigid transforms as dual quaternions to keep shoulder volume during
    # the large change in bind posture. Export still uses ordinary glTF skinning.
    q = matrix_to_quat(np.stack([rotations[d.name] for d in definitions]))
    q *= np.where(q[:, 3:] < 0, -1., 1.)
    shifts = [rest[d.name] - rotations[d.name] @ points[d.name] for d in definitions]
    dual = .5 * quat_multiply(np.column_stack((shifts, np.zeros(len(q)))), q)
    return rest, q, dual, palms, extras


def _surface(doc, blob, attributes, remap, real, dual):
    if any(key.startswith(("JOINTS_", "WEIGHTS_")) and not key.endswith("_0") for key in attributes):
        raise ValueError("export the source with at most four weights per vertex")
    if not {"JOINTS_0", "WEIGHTS_0", "POSITION"} <= attributes.keys():
        raise ValueError("all primitives need skin weights and positions")

    def read(name, width, types=(5126,)):
        index = attributes[name]
        accessor = doc["accessors"][index]
        if accessor["type"] != f"VEC{width}" or accessor["componentType"] not in types:
            raise ValueError(f"invalid {name} layout")
        values = _array(doc, blob, index, width)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {name}")
        return values

    indices = read("JOINTS_0", 4, (5121, 5123))
    weights = read("WEIGHTS_0", 4, (5121, 5123, 5126))
    if weights.dtype.kind == "u":
        if not doc["accessors"][attributes["WEIGHTS_0"]].get("normalized"):
            raise ValueError("expected normalized integer skin weights")
        weights = weights / np.iinfo(weights.dtype).max
    if len(indices) != len(weights) or indices.max() >= len(remap):
        raise ValueError("invalid joint references")
    if np.min(weights) < 0 or not np.allclose(weights.sum(axis=1), 1., atol=1e-4):
        raise ValueError("invalid normalized skin weights")
    # Several source influences can now share one role. Add their weights,
    # retaining every original contribution without fitting new weights.
    dense = np.zeros((len(weights), len(real)))
    np.add.at(dense, (np.arange(len(dense))[:, None], remap[indices]), weights)
    joints, values = dense_to_sparse(dense)
    q = dense @ real
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    q /= norm
    rotation = quat_to_matrix(q)
    shift = 2 * quat_multiply(dense @ dual / norm, q * [-1., -1., -1., 1.])[:, :3]
    geometry = {}
    for name, width in (("POSITION", 3), ("NORMAL", 3), ("TANGENT", 4)):
        if name not in attributes:
            continue
        vectors = read(name, width)
        if len(vectors) != len(values):
            raise ValueError("surface and weights have different vertex counts")
        result = np.einsum("nij,nj->ni", rotation, vectors[:, :3] @ BASIS.T)
        if name == "POSITION":
            result += shift
        vectors[:, :3] = result @ BASIS
        geometry[name] = vectors
    return geometry, joints, values


def canonicalize(source: bytes, *, include_digits: bool = True):
    """Return (solver rig, unanimated GLB, import receipt) for one skin in a palms-down T pose."""
    doc, blob = _unpack_glb(source)
    if len(doc.get("skins", [])) != 1 or doc.get("animations") or len(doc.get("scenes", [])) != 1:
        raise ValueError("expected one unanimated skin in one scene")
    nodes, skin = doc["nodes"], doc["skins"][0]
    parents, world = _world_matrices(nodes)
    bones = skin["joints"]
    if not bones or len(set(bones)) != len(bones) or any(not 0 <= i < len(nodes) for i in bones):
        raise ValueError("invalid skin joint list")
    if "inverseBindMatrices" not in skin:
        raise ValueError("missing inverse binds")
    bind_id = skin["inverseBindMatrices"]
    accessor = doc["accessors"][bind_id]
    if accessor["componentType"] != 5126 or accessor["type"] != "MAT4" or accessor["count"] != len(bones):
        raise ValueError("invalid inverse binds")
    inverse = _array(doc, blob, bind_id, 16).reshape(-1, 4, 4).transpose(0, 2, 1)
    error = float(np.max(abs(world[bones] @ inverse - np.eye(4))))
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError("skin must be in its original bind pose")
    _proper_rotation(world[bones, :3, :3])
    definitions = template("humanoid", "L1")
    anchors, reduced = _roles(nodes, bones, parents, definitions)
    points = {role: BASIS @ world[i, :3, 3] for role, i in anchors.items()}
    digits = {}
    for i in bones:
        name = nodes[i]["name"]
        role = normalize_bone_name(name)
        if role and role[:-2] in _DIGITS:
            if role in digits or reduced[name] != "hand_" + role[-1]:
                raise ValueError(f"ambiguous or misbound digit {name}")
            digits[role] = BASIS @ world[i, :3, 3]
    rest, real, dual, palms, extras = _relax(points, definitions, digits)
    rig, _ = fit_template(definitions, rest, source_sha256=sha256(source).hexdigest(),
                          family="humanoid", level="L1", confidences={role: 1. for role in rest})
    lookup = {d.name: i for i, d in enumerate(definitions)}
    remap = np.array([lookup[reduced[nodes[i]["name"]]] for i in bones])
    meshes = [(i, node) for i, node in enumerate(nodes) if "mesh" in node]
    if not meshes or len({n["mesh"] for _, n in meshes}) != len(meshes):
        raise ValueError("expected unshared mesh nodes")
    surfaces, geometry, slots, weights = [], [], [], []
    start = 0
    for i, node in meshes:
        if node.get("skin") != 0 or not np.allclose(world[i], np.eye(4), atol=1e-5):
            raise ValueError("all meshes must use the same skin with identity world transforms")
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4 or primitive.get("extensions") or "targets" in primitive:
                raise ValueError("expected ordinary triangles without morphs")
            vectors, indices, values = _surface(doc, blob, primitive["attributes"], remap, real, dual)
            geometry.append(vectors)
            slots.append(indices)
            weights.append(values)
            surfaces.append((primitive, slice(start, start + len(values))))
            start += len(values)
    # The original joint frames and nested armature are replaced, while material,
    # index, UV and embedded image buffers are reused without re-encoding.
    doc["nodes"] = [{k: n[k] for k in ("name", "mesh", "extras") if k in n} for _, n in meshes]
    doc["scenes"][0]["nodes"] = list(range(len(meshes)))
    data = _write_skin(doc, blob, rig, surfaces, np.concatenate(slots), np.concatenate(weights),
                       geometry=geometry, joint_extras=extras if include_digits else None)
    return rig, data, {
        "status": "unreviewed imported humanoid", "source_sha256": rig.source_sha256,
        "sha256": sha256(data).hexdigest(), "source_bones": len(bones), "bones": len(rig.joints),
        "meshes": len(meshes), "vertices": start, "inverse_bind_error": error,
        "weight_method": "sum by retained ancestor", "normalized_weights": True,
        "roles": reduced, "palms": palms,
        "digit_guides": {hand: len(v["forge_digits"]) for hand, v in extras.items()} if include_digits else {},
        "rest_arm_from_down_deg": PERFORMANCE["anatomy"]["rest_arm_from_down_deg"],
        "rest_elbow_flex_deg": PERFORMANCE["anatomy"]["rest_elbow_flex_deg"],
    }
