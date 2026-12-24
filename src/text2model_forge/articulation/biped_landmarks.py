"""A rigger's biped skeleton read as Forge's own landmarks.

Forge's biped rig has fixed bone names (hips, chest, shoulder_l, wrist_r, ankle_l, ...) that the motion bake, the grip and the
reviews all use. Its joints were placed at fixed fractions of the bounding box (shoulders at 20% of the width, wrists at 40% of
the height), which put them outside every generated body they met (W6b, 16 December: 0 of 5 characters with 90% of the joints
inside). A learned rigger (SkinTokens) places joints inside 3 of those 5, but names its bones ``bone_0`` to ``bone_27``.

``landmarks_from_skeleton`` reads such a skeleton by its shape alone: the root with a spine and two legs, the chest with a neck
and two arms. Each limb's three main joints are the ones around its two longest neighbouring bones, so a collar bone before the
shoulder, fingers after the wrist and a toe after the ankle are all allowed and none is required.

Coordinates are Blender's (z up, the front faces -y). Forge's ``_l`` names are the -x side (a legacy of the first rig; the public
sockets map it to the anatomical side)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

NAMES = ("hips", "spine", "chest", "neck", "head", "head_end",
         "shoulder_l", "elbow_l", "wrist_l", "hand_l", "hand_end_l", "shoulder_r", "elbow_r", "wrist_r", "hand_r", "hand_end_r",
         "hip_l", "knee_l", "ankle_l", "foot_l", "toe_l", "hip_r", "knee_r", "ankle_r", "foot_r", "toe_r")
SPINE_AT, CHEST_AT = 0.28, 0.64        # along hips -> neck, as the proportions rig has them (0.40, 0.50, 0.63, 0.76 of the height)


class NotABiped(ValueError):
    """The skeleton has no root with a spine and two legs, or no chest with two arms."""


def _chain(start: int, children: dict[int, list[int]]) -> list[int]:
    """``start`` and its descendants while there is exactly one child: a limb, or a spine up to where it branches."""
    out = [start]
    while len(children[out[-1]]) == 1:
        out.append(children[out[-1]][0])
    return out


def _longest(start: int, children: dict[int, list[int]], joints: np.ndarray) -> list[int]:
    """The longest path down from ``start`` (a hand's middle finger, not its thumb)."""
    best, best_length = [start], 0.0
    stack = [([start], 0.0)]
    while stack:
        path, length = stack.pop()
        kids = children[path[-1]]
        if not kids and length >= best_length:
            best, best_length = path, length
        for kid in kids:
            stack.append((path + [kid], length + float(np.linalg.norm(joints[kid] - joints[path[-1]]))))
    return best


def _main_three(path: list[int], joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """The limb's three main joints (those around its two longest neighbouring bones) and the joints after them. A limb of two
    joints gets its middle joint halfway: under a long robe a rigger gives each leg one bone, pelvis to ankle (a mage, 17
    December)."""
    if len(path) < 2:
        raise NotABiped("a limb has one joint; two are needed")
    if len(path) == 2:
        first, last = joints[path[0]], joints[path[1]]
        return first, (first + last) / 2, last, []
    lengths = [float(np.linalg.norm(joints[b] - joints[a])) for a, b in zip(path, path[1:])]
    i = max(range(len(lengths) - 1), key=lambda k: lengths[k] + lengths[k + 1])
    return joints[path[i]], joints[path[i + 1]], joints[path[i + 2]], [joints[k] for k in path[i + 3:]]


def _along(points: np.ndarray, share: float) -> np.ndarray:
    """The point at ``share`` of the polyline's length."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    target = share * float(steps.sum())
    for start, end, length in zip(points, points[1:], steps):
        if target <= length:
            return start + (end - start) * (target / max(float(length), 1e-12))
        target -= float(length)
    return points[-1]


def landmarks_from_skeleton(joints: np.ndarray, parents: list[int | None], vertices: np.ndarray) -> dict:
    """Forge's 26 biped landmarks from a skeleton (``joints`` N x 3, ``parents`` an index or None) and the body's ``vertices``.
    Raises ``NotABiped`` with the reason when the skeleton cannot be read as one."""
    joints, vertices = np.asarray(joints, dtype=np.float64), np.asarray(vertices, dtype=np.float64)
    children: dict[int, list[int]] = {i: [] for i in range(len(joints))}
    roots = []
    for index, parent in enumerate(parents):
        (roots if parent is None or parent < 0 else children[parent]).append(index)
    if len(roots) != 1:
        raise NotABiped(f"the skeleton has {len(roots)} roots")
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    height = float(high[2] - low[2])
    root = roots[0]
    while len(children[root]) == 1:                       # a placement bone above the hips
        root = children[root][0]
    if len(children[root]) != 3:
        raise NotABiped(f"the hips have {len(children[root])} branches; a spine and two legs are three")
    spine_start = max(children[root], key=lambda k: joints[_longest(k, children, joints)[-1], 2])
    legs = [k for k in children[root] if k != spine_start]
    spine = _chain(spine_start, children)
    chest = spine[-1]
    if len(children[chest]) != 3:
        raise NotABiped(f"the chest has {len(children[chest])} branches; a neck and two arms are three")
    neck_start = min(children[chest], key=lambda k: abs(joints[_longest(k, children, joints)[-1], 0] - joints[chest, 0]))
    arms = [k for k in children[chest] if k != neck_start]
    neck_chain = _longest(neck_start, children, joints)
    def side(limb_start: int) -> str:
        return "l" if joints[_longest(limb_start, children, joints)[-1], 0] < joints[root, 0] else "r"

    if {side(a) for a in arms} != {"l", "r"} or {side(leg) for leg in legs} != {"l", "r"}:
        raise NotABiped("both arms or both legs are on one side of the hips")
    def limb(start: int) -> list[int]:
        path = _longest(start, children, joints)
        # An arm that starts on the centre plane starts with a collar bone drawn from the chest: it is not the shoulder.
        if start in arms and len(path) >= 4 and abs(joints[path[0], 0] - joints[chest, 0]) < 0.03 * height:
            path = path[1:]
        return path

    limbs = {start: _main_three(limb(start), joints) for start in (*arms, *legs)}
    # The pelvis is where the legs attach. A rigger's root may sit below it (a robe's hem bone): the hips go up to the legs.
    hips = joints[root].copy()
    tops = np.stack([limbs[leg][0] for leg in legs])
    if float(tops[:, 2].min()) > hips[2] + 0.03 * height:
        hips = np.array([hips[0], float(tops[:, 1].mean()), float(tops[:, 2].mean())])
    out: dict[str, np.ndarray] = {"hips": hips}
    head = joints[neck_chain[-1]]
    neck = joints[neck_chain[0]] if len(neck_chain) > 1 else (joints[chest] + head) / 2
    above = [joints[k] for k in spine if joints[k, 2] > hips[2] + 0.02 * height]
    trunk = np.stack([hips, *above, neck])
    out.update(spine=_along(trunk, SPINE_AT), chest=_along(trunk, CHEST_AT), neck=neck, head=head)
    crown = np.array([head[0], head[1], high[2] - 0.01 * height])
    out["head_end"] = crown if crown[2] > head[2] + 0.02 * height else head + np.array([0.0, 0.0, 0.05 * height])

    for start in arms:
        s = side(start)
        shoulder, elbow, wrist, beyond = limbs[start]
        reach = (wrist - elbow) / max(float(np.linalg.norm(wrist - elbow)), 1e-9)
        hand = beyond[0] if beyond else wrist + reach * 0.035 * height
        tip = beyond[-1] if len(beyond) > 1 else hand + reach * 0.035 * height
        out.update({f"shoulder_{s}": shoulder, f"elbow_{s}": elbow, f"wrist_{s}": wrist, f"hand_{s}": hand, f"hand_end_{s}": tip})
    for start in legs:
        s = side(start)
        hip, knee, ankle, beyond = limbs[start]
        if abs(hip[0] - hips[0]) < 0.02 * height:          # both legs start at the pelvis centre: each hip goes toward its ankle
            hip = hip + np.array([0.6 * (ankle[0] - hips[0]), 0.0, 0.0])
            knee = (hip + ankle) / 2 if not beyond and len(_longest(start, children, joints)) == 2 else knee
        if beyond:
            toe = beyond[-1]
        else:                                             # no toe bone: the front of this foot on the mesh
            near = vertices[(np.abs(vertices[:, 0] - ankle[0]) < 0.06 * height) & (vertices[:, 2] < ankle[2])]
            front = float(near[:, 1].min()) if len(near) else float(ankle[1] - 0.08 * height)
            toe = np.array([ankle[0], min(front + 0.015 * height, ankle[1] - 0.02 * height), low[2] + 0.02 * height])
        out.update({f"hip_{s}": hip, f"knee_{s}": knee, f"ankle_{s}": ankle, f"foot_{s}": ankle + (toe - ankle) * 0.3, f"toe_{s}": toe})
    _pull_ends_inside(out, vertices, height)
    problems = check(out, low, high)
    if problems:
        raise NotABiped("; ".join(problems))
    return {"method": "measured_skeleton_v1", "landmarks": {name: [float(v) for v in out[name]] for name in NAMES},
            "joints": int(len(joints)), "spine_joints": len(spine), "arm_joints": [len(_longest(a, children, joints)) for a in arms],
            "leg_joints": [len(_longest(leg, children, joints)) for leg in legs]}


# A bone's far end that no joint of the rigger gave (the crown, a fingertip, a toe) and the joint it hangs from.
ENDS = (("head_end", "head"), ("hand_l", "wrist_l"), ("hand_end_l", "hand_l"), ("hand_r", "wrist_r"), ("hand_end_r", "hand_r"),
        ("foot_l", "ankle_l"), ("toe_l", "foot_l"), ("foot_r", "ankle_r"), ("toe_r", "foot_r"))


def _pull_ends_inside(out: dict[str, np.ndarray], vertices: np.ndarray, height: float) -> None:
    """Shorten a bone whose far end left the body (a crown above a tilted hood, a fingertip past a fist) until it is inside
    again, by the test the rig comparison uses (``learn.anatomy_data.joints_inside``)."""
    from ..learn.anatomy_data import joints_inside

    step = max(1, len(vertices) // 40000)
    surface = vertices[::step] / height
    for end, base in ENDS:
        for share in (1.0, 0.75, 0.5, 0.3):
            place = out[base] + (out[end] - out[base]) * share
            if joints_inside(surface, place[None] / height)[0]:
                out[end] = place
                break
        else:
            out[end] = out[base] + (out[end] - out[base]) * 0.3


def check(landmarks: dict, low: np.ndarray, high: np.ndarray) -> list[str]:
    """What is wrong with a set of landmarks as a standing biped, in words (empty when nothing is)."""
    extent = np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)
    height, problems = float(extent[2]), []
    point = {name: np.asarray(value, dtype=np.float64) for name, value in landmarks.items()}
    missing = [name for name in NAMES if name not in point]
    if missing:
        return [f"missing landmarks: {missing}"]
    margin = 0.05 * height
    outside = [name for name in NAMES if (point[name] < np.asarray(low) - margin).any() or (point[name] > np.asarray(high) + margin).any()]
    if outside:
        problems.append(f"outside the body's bounds: {outside}")
    for order in (("ankle_l", "knee_l", "hip_l"), ("ankle_r", "knee_r", "hip_r"), ("hips", "chest", "neck", "head", "head_end")):
        if any(point[a][2] >= point[b][2] for a, b in zip(order, order[1:])):
            problems.append(f"not in rising order: {order}")
    for name in ("shoulder", "wrist", "hip", "ankle"):
        if not point[f"{name}_l"][0] < point[f"{name}_r"][0]:
            problems.append(f"{name}_l is not on the -x side of {name}_r")
    return problems


def _open(path: Path):
    """A GLB's JSON document and a reader of its accessors."""
    blob = Path(path).read_bytes()
    size = struct.unpack("<I", blob[12:16])[0]
    document = json.loads(blob[20:20 + size])
    binary = blob[20 + size + 8:]

    def accessor(index: int) -> np.ndarray:
        a = document["accessors"][index]
        view = document["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
        item = np.dtype(kind).itemsize * width
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride") or item
        raw = np.frombuffer(binary, dtype=np.uint8, count=stride * (a["count"] - 1) + item, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], item), strides=(stride, 1))
        return np.ascontiguousarray(rows).view(kind).reshape(a["count"], width)

    return document, accessor


def _to_blender(points: np.ndarray) -> np.ndarray:
    """glTF's y up and +z front as Blender's z up and -y front."""
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def read_positions(path: Path) -> np.ndarray:
    """Every vertex of a GLB's meshes, in Blender's frame (node transforms are not applied: Forge's stage meshes have none)."""
    document, accessor = _open(path)
    return _to_blender(np.concatenate([accessor(primitive["attributes"]["POSITION"]).astype(np.float64)
                                       for mesh in document["meshes"] for primitive in mesh["primitives"]]))


def read_skin(path: Path) -> tuple[np.ndarray, list[int | None], np.ndarray]:
    """A skinned GLB's joints, their parents and its vertices, in Blender's frame. Joints come from the inverse bind matrices,
    so the file's node transforms cannot move them off the mesh."""
    document, accessor = _open(path)
    if not document.get("skins"):
        raise NotABiped("the file has no skin")
    skin = document["skins"][0]
    ids = list(skin["joints"])
    inverse = accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
    places = np.linalg.inv(inverse)[:, :3, 3]
    mother = {child: n for n, node in enumerate(document["nodes"]) for child in node.get("children", [])}
    position = {node: n for n, node in enumerate(ids)}
    parents: list[int | None] = [position.get(mother.get(node)) for node in ids]
    return _to_blender(places), parents, read_positions(path)
