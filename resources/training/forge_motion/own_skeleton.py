"""A person's own character in, the same character animated out (22 December).

T2 could be asked only about the Forge's own skeleton format, so nobody else could use it. Here a skeleton is read from a GLB (or
glTF) or a BVH file, stood upright facing the way the training data faces, with its bones named by the roles the model knows. The
clip then goes back into the same file: a GLB keeps its mesh, skin and materials and gains one animation; a BVH is written anew.

An artist's bones each point their own way at rest; every skeleton T2 and T3 were trained on has bones aligned with the world. So
the models see an aligned skeleton, and each bone's own direction is put back on the way out (23 December: read as they lay in the
file, a hand's turn meant another movement on every rig).

Only the standard library and numpy: no Blender, no engine."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip, clip_world, matrix_to_quat, quat_to_matrix, rest_world

NEEDED = ("pelvis", "head", "upper_arm_l", "upper_arm_r", "lower_arm_l", "lower_arm_r", "hand_l", "hand_r",
          "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r")
Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])          # a y-up world seen z-up


@dataclass
class OwnSkeleton:
    spec: ArticulationSpec                          # upright (z up), facing -y, its lowest joint on the ground
    turn: np.ndarray                                # file world -> spec world: turn @ x * scale + shift
    scale: float
    shift: np.ndarray
    names: dict[str, str]                           # joint -> the bone's name in the file
    rest: np.ndarray                                # (J, 3, 3) each bone's rotation at rest in the file's world, in spec order
    gltf: dict | None = None
    binary: bytes = b""
    nodes: dict[str, int] = field(default_factory=dict)        # joint -> node number
    parents: dict[int, int] = field(default_factory=dict)      # node -> its parent node
    moved: set[str] = field(default_factory=set)               # joints that hang under another bone here than in the file


# Bones that only steer others (the target of a leg, the pole of a knee) and the parts no limb is told from by its place.
_CONTROL = re.compile(r"(?i:pole|target|ctrl|control|(?<![a-z])ik(?![a-z]))|[a-z]IK(?![a-z])")
_NO_LIMB = re.compile(r"thumb|index|middle|ring|pinky|little|finger|twist|roll", re.I)
_LIMBS = (("upper_arm", "lower_arm", "hand"), ("thigh", "calf", "foot"))


def _roles(names: list[str], given: dict[str, str] | None) -> list[str | None]:
    """The role of each bone, each role once (the first bone that asks for it, parents first)."""
    from text2model_forge.articulation.skeletons import normalize_bone_name

    given, taken, out = given or {}, set(), []
    for name in names:
        role = given.get(name) or normalize_bone_name(name)
        out.append(role if role and role not in taken else None)
        taken.add(role)
    return out


def _mend(ids: list[str], parents: list[int], roles: list[str | None]) -> list[str | None]:
    """The roles that the names leave open, read from where the bones hang: the bone above a forearm is the upper arm, the one
    below it the hand, and the same down a leg.

    A rig that names its bones after its joints (shoulder, elbow, wrist; hip, knee, ankle) calls the upper arm a shoulder and the
    thigh a hip. The Forge's own characters are named so, and were refused (24 December)."""
    roles = list(roles)
    kids: dict[int, list[int]] = {n: [] for n in range(len(ids))}
    for n, parent in enumerate(parents):
        if parent >= 0:
            kids[parent].append(n)

    def size(n: int) -> int:
        return 1 + sum(size(c) for c in kids[n])

    def below(n: int) -> int | None:
        open_ = [c for c in kids[n] if roles[c] is None and not _NO_LIMB.search(ids[c])]
        return max(open_, key=size, default=None)

    for side in "lr":
        for chain in _LIMBS:
            top, mid, end = (f"{part}_{side}" for part in chain)
            if mid not in roles and top in roles and (found := below(roles.index(top))) is not None:
                roles[found] = mid
            if top not in roles and mid in roles:
                above = parents[roles.index(mid)]
                if above >= 0 and roles[above] in (None, f"clavicle_{side}"):
                    roles[above] = top
            if end not in roles and mid in roles and (found := below(roles.index(mid))) is not None:
                roles[found] = end
    return roles


def _hips_carry_the_legs(parents: list[int], roles: list[str | None], heights: np.ndarray) -> list[str | None]:
    """The roles with "pelvis" at the bone that both legs hang from, where the bone named so does not carry them.

    Some characters have a bone "Hips" beside their legs, all three under a bone "Body". Turned there, the body went round and its legs
    stayed behind, crossed; the turn read from the thighs was 0 degrees, and every clip was refused (26 December). A bone near the
    floor is no pelvis."""
    def up(n: int) -> list[int]:
        return [n, *up(parents[n])] if n >= 0 else []

    hips, left, right = (roles.index(role) for role in ("pelvis", "thigh_l", "thigh_r"))
    carrier = next((n for n in up(left) if n in up(right)), None)
    if carrier is None or hips in up(carrier) or roles[carrier] is not None or heights[carrier] < 0.25 * heights.max():
        return roles
    roles = list(roles)
    roles[hips], roles[carrier] = None, "pelvis"
    return roles


def _by_shape(ids: list[str], parents: list[int], places: np.ndarray) -> list[str | None] | None:
    """A person's body parts read from the tree alone, for bones whose names say nothing (a generated rig calls them "zv5gzc").

    The two lowest ends that mirror each other are the legs, and where they meet is the pelvis. The widest mirrored pair above it
    are the arms, and what rises between them is the neck and the head. ``places`` stand upright (z up) as the file has them. Left
    is +x: a glTF file faces +z, which is -y here. None where the tree is no person's."""
    from itertools import combinations

    count = len(ids)
    kids: dict[int, list[int]] = {n: [] for n in range(count)}
    for n, parent in enumerate(parents):
        if parent >= 0:
            kids[parent].append(n)

    def up(n: int) -> list[int]:
        out = [n]
        while parents[out[-1]] >= 0:
            out.append(parents[out[-1]])
        return out

    def meet(a: int, b: int) -> int:
        others = set(up(b))
        return next(n for n in up(a) if n in others)

    height = float(np.ptp(places[:, 2])) or 1.0
    middle = float(np.median(places[:, 0]))
    pairs = [(a, b) for a, b in combinations([n for n in range(count) if not kids[n]], 2)
             if abs(places[a, 2] - places[b, 2]) < 0.08 * height and abs(places[a, 1] - places[b, 1]) < 0.08 * height
             and abs(places[a, 0] - places[b, 0]) > 0.05 * height and abs(places[a, 0] + places[b, 0] - 2 * middle) < 0.08 * height]
    if not pairs:
        return None
    feet = min(pairs, key=lambda pair: places[list(pair), 2].mean())
    if places[list(feet), 2].mean() > places[:, 2].min() + 0.25 * height:
        return None
    pelvis = meet(*feet)
    legs = [up(tip)[:up(tip).index(pelvis)][::-1] for tip in feet]
    below = {n for leg in legs for n in leg}
    arms_of = [pair for pair in pairs if not set(pair) & below and pelvis in up(pair[0]) and pelvis in up(pair[1])
               and places[list(pair), 2].mean() > places[pelvis, 2] - 0.1 * height]
    if not arms_of or min(map(len, legs)) < 2:
        return None
    hands = max(arms_of, key=lambda pair: abs(places[pair[0], 0] - places[pair[1], 0]))
    chest = meet(*hands)
    arms = []
    for tip in hands:
        arm = up(tip)[:up(tip).index(chest)][::-1]
        split = next((k for k, n in enumerate(arm) if len(kids[n]) > 1), len(arm) - 1)        # where the fingers part: the hand
        arms.append((arm[:split + 1], split < len(arm) - 1))
    roles: list[str | None] = [None] * count
    roles[pelvis] = "pelvis"
    for leg in legs:
        side = "l" if places[leg[0], 0] > middle else "r"
        for n, part in zip(leg, ("thigh", "calf", "foot", "toe")):
            roles[n] = f"{part}_{side}"
    for arm, fingers in arms:
        if len(arm) < 2:
            return None
        side = "l" if places[arm[-1], 0] > middle else "r"
        reach = [float(np.linalg.norm(places[b] - places[a])) for a, b in zip(arm, arm[1:])]
        if len(arm) >= 4:
            parts = {arm[0]: "clavicle", arm[-3]: "upper_arm", arm[-2]: "lower_arm", arm[-1]: "hand"}
        elif len(arm) == 3 and not fingers and reach[0] < 0.6 * reach[1]:                     # a short first bone: the collar
            parts = {arm[0]: "clavicle", arm[1]: "upper_arm", arm[2]: "lower_arm"}
        elif len(arm) == 3:
            parts = {arm[0]: "upper_arm", arm[1]: "lower_arm", arm[2]: "hand"}
        else:
            parts = {arm[0]: "upper_arm", arm[1]: "lower_arm"}
        for n, part in parts.items():
            roles[n] = f"{part}_{side}"
    taken = {arm[0] for arm, _ in arms} | below
    rise, at = [], chest
    while True:
        higher = [n for n in kids[at] if n not in taken and roles[n] is None and places[n, 2] > places[at, 2] - 0.02 * height]
        if not higher:
            break
        at = max(higher, key=lambda n: max(places[m, 2] for m in range(count) if n in up(m)))
        rise.append(at)
    if not rise:
        return None
    roles[rise[0] if len(rise) == 1 else rise[1]] = "head"
    if len(rise) > 1:
        roles[rise[0]] = "neck"
    back = up(chest)[:up(chest).index(pelvis)][::-1] if chest != pelvis else []
    for n, part in zip(back[:-1], ("spine_01", "spine_02")):
        roles[n] = part
    if back:
        roles[back[-1]] = "chest"
    return roles


def _parents_first(parents: list[int]) -> list[int]:
    """The joints in an order in which each comes after its parent, otherwise as they were."""
    order, placed = [], set()
    while len(order) < len(parents):
        ready = [n for n in range(len(parents)) if n not in placed and (parents[n] < 0 or parents[n] in placed)]
        if not ready:
            raise ValueError("the bones hang in a ring")
        order += ready
        placed.update(ready)
    return order


def _named_from_the_front(ids: list[str], parents: list[int], roles: list[str | None], places: np.ndarray) -> bool:
    """Whether a person's bones call "left" what a viewer in front of them sees on the left.

    Turned by such names the body faces backwards: the Forge's own knight, whose sword hand is its "wrist_l", walked off with its back
    ahead and kicked behind itself (26 December). The feet tell: from the ankle, the toes point ahead. ``places`` stand up and face -y
    by the names."""
    height = float(np.ptp(places[:, 2])) or 1.0

    def under(n: int, top: int) -> bool:
        while n >= 0 and n != top:
            n = parents[n]
        return n == top

    ahead = []
    for side in "lr":
        foot = roles.index(f"foot_{side}")
        ends = [n for n in range(len(ids)) if n != foot and under(n, foot) and "heel" not in ids[n].lower()]
        if not ends:
            return False
        toe = roles.index(f"toe_{side}") if f"toe_{side}" in roles else max(ends, key=lambda n: float(np.linalg.norm(places[n, :2] - places[foot, :2])))
        ahead.append(float(places[foot, 1] - places[toe, 1]) / height)
    return max(ahead) < -0.01


def _upright(places: np.ndarray, roles: list[str | None], up: np.ndarray, family: str) -> np.ndarray:
    """The rotation that stands the skeleton up (``up`` -> +z) and turns it to face -y: its left thigh on +x."""
    base = Y_UP if abs(up[1]) > 0.5 else np.eye(3)
    left, right = (next((places[n] for n, role in enumerate(roles) if role == f"{part}_{side}"), None) if part else None
                   for part, side in (("thigh", "l"), ("thigh", "r")))
    if left is None or right is None:
        left, right = (next((places[n] for n, role in enumerate(roles) if role and role.endswith(f"_{side}")), None) for side in ("l", "r"))
    if left is None or right is None:
        return base
    across = base @ (left - right)
    angle = np.arctan2(across[1], across[0])
    c, s = np.cos(-angle), np.sin(-angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ base


def _build(ids: list[str], parents: list[int], places: np.ndarray, *, digest: str, family: str,
           up: np.ndarray, roles: dict[str, str] | None) -> tuple[ArticulationSpec, np.ndarray, float, np.ndarray]:
    """The aligned spec, and the way from the file's world to it."""
    found = _roles(ids, roles)
    if family == "humanoid":
        found = found if roles and all(role in found for role in NEEDED) else _mend(ids, parents, found)
        missing = [role for role in NEEDED if role not in found]
        if missing:
            raise ValueError(f"these body parts were not recognised among the bones: {', '.join(missing)}. Name them yourself: a JSON file "
                             f'like {{"MyThighBone.L": "{missing[0]}"}}, given with --bones. The bones are: {", ".join(ids[:80])}')
    turn = _upright(places, found, up, family)
    stood = places @ turn.T
    if family == "humanoid" and _named_from_the_front(ids, parents, found, stood):
        found = [role[:-1] + {"l": "r", "r": "l"}[role[-1]] if role and role[-2:] in ("_l", "_r") else role for role in found]
        turn = _upright(places, found, up, family)
        stood = places @ turn.T
    height = float(np.ptp(stood[:, 2])) or 1.0
    scale = 1.0 if 0.2 <= height <= 20.0 else 1.7 / height          # centimetres, or a file with a scaled armature
    stood = stood * scale
    root = parents.index(-1)
    shift = np.array([-stood[root, 0], -stood[root, 1], -stood[:, 2].min()])
    stood = stood + shift
    if family == "humanoid" and "pelvis" not in (roles or {}).values():
        found = _hips_carry_the_legs(parents, found, stood[:, 2])
    joints = []
    for n, name in enumerate(ids):
        parent = parents[n]
        offset = stood[n] if parent < 0 else stood[n] - stood[parent]
        joints.append(Joint(joint_id=name, parent_id=None if parent < 0 else ids[parent], kind="ball", semantic=found[n],
                            translation=tuple(map(float, offset)), rotation_xyzw=(0.0, 0.0, 0.0, 1.0), confidence=1.0))
    spec = ArticulationSpec(source_sha256=digest, family=family, coordinate_system="right-handed z-up, facing -y", joints=joints)
    return spec, turn, scale, shift


# --------------------------------------------------------------------------- glTF
_COUNTS = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_gltf(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] == b"glTF":
        gltf, binary, at = {}, b"", 12
        while at < len(data):
            length, kind = struct.unpack_from("<I4s", data, at)
            chunk = data[at + 8:at + 8 + length]
            gltf, binary = (json.loads(chunk), binary) if kind == b"JSON" else (gltf, chunk if kind == b"BIN\x00" else binary)
            at += 8 + length
        return gltf, binary
    gltf = json.loads(data)
    if len(gltf.get("buffers", [])) != 1:
        raise ValueError("a .gltf with one buffer is read; save the character as .glb")
    uri = gltf["buffers"][0].get("uri", "")
    if uri.startswith("data:"):
        return gltf, base64.b64decode(uri.split(",", 1)[1])
    beside = (path.parent / uri).resolve()
    if path.parent.resolve() not in beside.parents:
        raise ValueError(f"the file's buffer lies outside its folder: {uri}")
    return gltf, beside.read_bytes()


def _local(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    out = np.eye(4)
    out[:3, :3] = quat_to_matrix(np.array(node.get("rotation", (0, 0, 0, 1)), float)) @ np.diag(node.get("scale", (1, 1, 1)))
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out


def _turn_of(matrix: np.ndarray) -> np.ndarray:
    """The rotation of a matrix that may also scale."""
    u, _, v = np.linalg.svd(matrix[:3, :3])
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ v))]) @ v


def _node_worlds(gltf: dict, parents: dict[int, int]) -> list[np.ndarray]:
    done: dict[int, np.ndarray] = {}

    def world(n: int) -> np.ndarray:
        if n not in done:
            done[n] = (world(parents[n]) if n in parents else np.eye(4)) @ _local(gltf["nodes"][n])
        return done[n]

    return [world(n) for n in range(len(gltf["nodes"]))]


def _values(gltf: dict, binary: bytes, n: int) -> np.ndarray:
    """An accessor's rows as floats; whole numbers that stand for a share (a normalised weight) as that share."""
    accessor = gltf["accessors"][n]
    view, wide = gltf["bufferViews"][accessor["bufferView"]], _COUNTS[accessor["type"]]
    kind = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5122: "<i2", 5121: "u1", 5120: "i1"}[accessor["componentType"]]
    start, size = view.get("byteOffset", 0) + accessor.get("byteOffset", 0), np.dtype(kind).itemsize * wide
    stride = view.get("byteStride") or size
    raw = np.frombuffer(binary, np.uint8)[start:start + stride * (accessor["count"] - 1) + size]
    rows = np.lib.stride_tricks.as_strided(raw, (accessor["count"], size), (stride, 1)).copy()
    out = rows.view(kind).reshape(accessor["count"], wide).astype(float)
    if accessor.get("normalized"):
        out = np.maximum(out / {"<u2": 65535.0, "<i2": 32767.0, "u1": 255.0, "i1": 127.0}[kind], -1.0)
    return out


def _skin_weights(gltf: dict, binary: bytes, chosen: int) -> dict[int, float]:
    """How much of the surface each bone of a skin carries (node -> summed weight); empty where the file has no skinned mesh."""
    joints, total = gltf["skins"][chosen]["joints"], {}
    for node in gltf["nodes"]:
        if "mesh" not in node or node.get("skin", chosen) != chosen:
            continue
        for part in gltf["meshes"][node["mesh"]].get("primitives", []):
            for k in range(4):
                held = part.get("attributes", {})
                if f"JOINTS_{k}" not in held or f"WEIGHTS_{k}" not in held:
                    break
                bones, shares = _values(gltf, binary, held[f"JOINTS_{k}"]).astype(int), _values(gltf, binary, held[f"WEIGHTS_{k}"])
                for bone, share in zip(bones.ravel(), shares.ravel()):
                    if share > 0 and bone < len(joints):
                        total[joints[bone]] = total.get(joints[bone], 0.0) + float(share)
    return total


def _floor(gltf: dict, binary: bytes, chosen: int, worlds: list[np.ndarray]) -> float | None:
    """The height (the file's y) of the lowest point of the skinned surface as it stands at rest; None without a skinned mesh.

    Each point is placed by the bone that carries most of it: its place in that bone at bind, where the bone stands now."""
    skin, lowest = gltf["skins"][chosen], None
    binds = (_values(gltf, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) if "inverseBindMatrices" in skin
             else np.tile(np.eye(4), (len(skin["joints"]), 1, 1)))
    for node in gltf["nodes"]:
        if "mesh" not in node or node.get("skin", chosen) != chosen:
            continue
        for part in gltf["meshes"][node["mesh"]].get("primitives", []):
            held = part.get("attributes", {})
            if not {"POSITION", "JOINTS_0", "WEIGHTS_0"} <= set(held):
                continue
            points = _values(gltf, binary, held["POSITION"])
            step = max(1, len(points) // 3000)
            points = points[::step]
            most = _values(gltf, binary, held["WEIGHTS_0"])[::step].argmax(axis=1)
            bones = _values(gltf, binary, held["JOINTS_0"])[::step].astype(int)[np.arange(len(points)), most]
            for bone in np.unique(bones):
                if bone >= len(skin["joints"]):
                    continue
                carry = worlds[skin["joints"][bone]] @ binds[bone]
                height = float((points[bones == bone] @ carry[1, :3] + carry[1, 3]).min())
                lowest = height if lowest is None else min(lowest, height)
    return lowest


def _from_gltf(path: Path, family: str, roles: dict[str, str] | None) -> OwnSkeleton:
    """The skeleton as the model is to see it: one tree of the bones that carry the body.

    Characters made for games often keep bones beside that tree, and three kinds were refused (24 December). A bone that only steers
    (the target of a leg, the pole of a knee) is left as it is in the file. A foot or a paw that hangs beside its leg, as rigs that
    place it by hand do, is seen as the last bone of that leg, and is written back where the file has it. A person whose fingers
    hang on the forearm gets a hand that exists only for the model."""
    from text2model_forge.articulation.skeletons import bone_side

    gltf, binary = _read_gltf(path)
    if not gltf.get("skins"):
        raise ValueError(f"{path.name} has no skeleton: a skinned character is needed")
    chosen = max(range(len(gltf["skins"])), key=lambda n: len(gltf["skins"][n]["joints"]))
    parents = {child: n for n, node in enumerate(gltf["nodes"]) for child in node.get("children", [])}
    worlds, joints = _node_worlds(gltf, parents), set(gltf["skins"][chosen]["joints"])

    def above(n: int) -> int | None:
        while n in parents:
            n = parents[n]
            if n in joints:
                return n
        return None

    def called(n: int) -> str:
        return gltf["nodes"][n].get("name") or f"bone_{n}"

    kids: dict[int, list[int]] = {n: [] for n in joints}
    for n in sorted(joints):
        if above(n) is not None:
            kids[above(n)].append(n)
    weight = _skin_weights(gltf, binary, chosen)
    floor = _floor(gltf, binary, chosen, worlds) if weight else None

    def carried(n: int) -> float:
        return weight.get(n, 0.0) + sum(carried(c) for c in kids[n])

    def count(n: int) -> int:
        return 1 + sum(count(c) for c in kids[n])

    def idle(n: int) -> bool:                                        # carries no surface; unknown without a mesh: a bone with nothing under it
        return carried(n) == 0 if weight else not kids[n]

    tops = [n for n in sorted(joints) if above(n) is None]
    main = max(tops, key=lambda n: (carried(n), count(n)))
    apart: set[int] = set()

    def leave(n: int) -> None:
        apart.add(n)
        for child in kids[n]:
            leave(child)

    for n in sorted(joints):
        if n != main and n not in apart and idle(n) and (above(n) is None or _CONTROL.search(called(n))):
            leave(n)
    seen = {n: above(n) for n in joints if n not in apart}
    body: set[int] = set()

    def gather(n: int) -> None:
        if n not in apart:
            body.add(n)
            for child in kids[n]:
                gather(child)

    gather(main)
    ends = [n for n in sorted(body) if (weight.get(n, 0.0) > 0 or not weight) and all(idle(c) or c in apart for c in kids[n])]
    for top in tops:
        if top == main or top in apart:
            continue
        side = bone_side(called(top))
        near = [n for n in ends if bone_side(called(n)) == side] if side in "lr" else []
        if not (near or ends):
            raise ValueError(f"the bone {called(top)} is not joined to the rest of the skeleton; join it under one bone")
        seen[top] = min(near or ends, key=lambda n: float(np.linalg.norm(worlds[n][:3, 3] - worlds[top][:3, 3])))

    order: list[int] = []
    waiting = sorted(seen)
    while waiting:                                                  # parents first
        ready = [n for n in waiting if seen[n] is None or seen[n] in order]
        if not ready:
            raise ValueError("the bones hang in a ring")
        order += ready
        waiting = [n for n in waiting if n not in ready]
    ids, used = [], set()
    for n in order:
        name = base = called(n)
        k = 1
        while name in used:
            k += 1
            name = f"{base}.{k}"
        used.add(name)
        ids.append(name)
    held: list[int | None] = list(order)                             # the node of each joint; None for one that only the model sees
    hang = [order.index(seen[n]) if seen[n] is not None else -1 for n in order]
    places = [worlds[n][:3, 3] for n in order]
    rotations = [_turn_of(worlds[n]) for n in order]
    found = _roles(ids, roles)
    if family == "humanoid":
        found = _mend(ids, hang, found)
        if any(role not in found for role in NEEDED if role[:4] not in ("hand", "foot")):
            shaped = _by_shape(ids, hang, np.array(places) @ Y_UP.T)
            if shaped is not None:                                   # the names say too little: the tree says the rest
                roles = {**{ids[n]: role for n, role in enumerate(shaped) if role}, **(roles or {})}
                found = _roles(ids, roles)

    def under(n: int, top: int) -> bool:
        while n >= 0:
            if n == top:
                return True
            n = hang[n]
        return False

    for side in "lr":
        for top, mid, end in _LIMBS:
            if f"{mid}_{side}" not in found:
                continue
            limb = found.index(f"{mid}_{side}")
            if f"{end}_{side}" in found:                             # a foot that hangs beside its leg is its last bone
                tip = found.index(f"{end}_{side}")
                if not under(tip, limb) and not under(limb, tip):
                    hang[tip] = limb
            elif family == "humanoid":                               # a limb of two bones, or fingers on the forearm: an end only the model sees
                name = f"{end}_{side}"
                while name in used:
                    name += "_"
                used.add(name)
                parts = [n for n, parent in enumerate(hang) if parent == limb]
                reach = places[limb] - places[hang[limb]] if hang[limb] >= 0 else np.zeros(3)
                ids.append(name)
                held.append(None)
                hang.append(limb)
                far = float(np.linalg.norm(reach))
                if end == "hand" and far > 0:                        # a bone that reaches to the wrist already gets a short hand, not a second arm
                    tall = 1.1 * float(np.ptp(np.array(places) @ Y_UP.T, axis=0)[2])
                    reach = reach / far * float(np.clip(0.38 * tall - far, 0.1 * far, 0.95 * far)) / 0.95
                spot = np.mean([places[n] for n in parts], axis=0) if parts and end == "hand" else places[limb] + 0.95 * reach
                if end == "foot" and floor is not None and 0.15 * far < places[limb][1] - floor < 0.95 * far:
                    spot = np.array([places[limb][0], floor, places[limb][2]])       # a short shin: the sole is where the surface ends
                places.append(spot)
                rotations.append(rotations[limb])
                found.append(name)
    again = _parents_first(hang)
    back = {old: new for new, old in enumerate(again)}
    ids, held = [ids[n] for n in again], [held[n] for n in again]
    places, rotations = [places[n] for n in again], [rotations[n] for n in again]
    hang = [back[hang[n]] if hang[n] >= 0 else -1 for n in again]
    spec, turn, scale, shift = _build(ids, hang, np.array(places), digest=hashlib.sha256(path.read_bytes()).hexdigest(), family=family,
                                      up=np.array([0.0, 1.0, 0.0]), roles=roles)
    nodes = {name: node for name, node in zip(ids, held) if node is not None}
    moved = {name for name, node, parent in zip(ids, held, hang) if node is not None and above(node) != (held[parent] if parent >= 0 else None)}
    return OwnSkeleton(spec, turn, scale, shift, dict(zip(ids, ids)), np.array(rotations), gltf, binary, nodes, parents, moved)


def _from_bvh(path: Path, family: str, roles: dict[str, str] | None) -> OwnSkeleton:
    from text2model_forge.learn.mocap_formats import read_bvh

    read = read_bvh(path, scale=1.0, family=family)
    names = {joint: source for source, joint in read.joint_ids_by_source_name.items()}
    ids = [joint.joint_id for joint in read.spec.joints]
    world = rest_world(read.spec)
    spread = np.ptp(world[:, :3, 3], axis=0)
    up = np.array([0.0, 0.0, 1.0]) if spread[2] > 1.3 * spread[1] else np.array([0.0, 1.0, 0.0])
    given = {joint: (roles or {}).get(names[joint]) for joint in ids if (roles or {}).get(names[joint])}
    spec, turn, scale, shift = _build(ids, [ids.index(j.parent_id) if j.parent_id else -1 for j in read.spec.joints], world[:, :3, 3],
                                      digest=read.spec.source_sha256, family=family, up=up, roles=given)
    return OwnSkeleton(spec, turn, scale, shift, names, world[:, :3, :3])


def load_skeleton(path: Path | str, *, family: str = "humanoid", roles: dict[str, str] | None = None) -> OwnSkeleton:
    """The skeleton of a .glb, .gltf, .bvh or Forge .json file. ``roles``: {bone name: role} for bones the reader does not know."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind in (".glb", ".gltf"):
        return _from_gltf(path, family, roles)
    if kind == ".bvh":
        return _from_bvh(path, family, roles)
    if kind == ".json":
        spec = ArticulationSpec.model_validate_json(path.read_text(encoding="utf-8"))
        return OwnSkeleton(spec, np.eye(3), 1.0, np.zeros(3), {j.joint_id: j.joint_id for j in spec.joints}, rest_world(spec)[:, :3, :3])
    raise ValueError(f"{path.suffix or 'a file without an ending'} is not read; use .glb, .gltf, .bvh or .json (from FBX: Blender exports all of these)")


# --------------------------------------------------------------------------- a root bone on the floor
# Most game skeletons hang the hips under a bone on the floor that says where the character stands. A clip has no place of its own for
# the hips, so inside it that bone goes down with them. A game reads it as the character's place: a crouch sank into the ground
# (24 December). In a file it stays on the floor and only travels and turns, and the hips carry the height and the tilt.
def under_marker(spec: ArticulationSpec) -> int | None:
    """The bone that carries the whole body under a parentless bone with no body part; None where the skeleton has no such bone."""
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    if spec.joints[root].semantic:
        return None
    carriers = set()
    for n, joint in enumerate(spec.joints):
        if joint.semantic:
            while joint.parent_id is not None and index[joint.parent_id] != root:
                n = index[joint.parent_id]
                joint = spec.joints[n]
            carriers.add(n)
    return carriers.pop() if len(carriers) == 1 else None


def root_on_the_floor(spec: ArticulationSpec, clip: MotionClip) -> MotionClip:
    """The same motion of the body with the bone on the floor staying there; the clip as it is for a skeleton without one."""
    body = under_marker(spec)
    if body is None or clip.translations is not None:
        return clip
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    if spec.joints[root].joint_id not in clip.joint_ids or spec.joints[body].joint_id not in clip.joint_ids:
        return clip
    world, rest = clip_world(spec, clip), rest_world(spec)
    turned = matrix_to_quat(world[:, root, :3, :3] @ rest[root, :3, :3].T)
    turn = turned * [0.0, 0.0, 1.0, 1.0]                                  # the part of its turning that is about the vertical
    sure = np.linalg.norm(turn, axis=1) > 0.05                            # upside down it has none: the last one is kept
    at = np.maximum.accumulate(np.where(sure, np.arange(len(turn)), 0))
    turn = np.where(sure.any(), turn[at], [0.0, 0.0, 0.0, 1.0])
    norm = np.linalg.norm(turn, axis=1, keepdims=True)
    heading = quat_to_matrix(np.where(norm > 1e-9, turn / np.maximum(norm, 1e-9), [0.0, 0.0, 0.0, 1.0]))
    stands = world[:, body, :3, 3] - heading @ (rest[body, :3, 3] - rest[root, :3, 3])
    stands[:, 2] = rest[root, 2, 3]
    now = heading @ rest[root, :3, :3]                                    # the root's new rotation in the world
    back, bind = np.swapaxes(now, -1, -2), np.linalg.inv(rest[root]) @ rest[body]
    rotations, moved = clip.rotations.copy(), np.zeros((clip.frames, len(clip.joint_ids), 3))
    top, hips = (clip.joint_ids.index(spec.joints[n].joint_id) for n in (root, body))
    rotations[:, top] = matrix_to_quat(rest[root, :3, :3].T @ now)
    rotations[:, hips] = matrix_to_quat(bind[:3, :3].T @ back @ world[:, body, :3, :3])
    moved[:, hips] = ((back @ (world[:, body, :3, 3] - stands)[..., None])[..., 0] - bind[:3, 3]) @ bind[:3, :3]
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=stands - rest[root, :3, 3],
                      translations=moved, name=clip.name, source=clip.source, licence=clip.licence)


# --------------------------------------------------------------------------- the motion a file holds
def _clip_from_world(own: OwnSkeleton, turns: np.ndarray, tops: np.ndarray, fps: float, name: str, hips: np.ndarray | None = None) -> MotionClip:
    """A clip from every joint's rotation (T, J, 3, 3) and the top joint's place (T, 3) in the file's world. ``hips``: the place of
    the bone ``under_marker`` names. A file that keeps its root bone on the floor moves that one, and the clip's root goes with it."""
    index = {joint.joint_id: n for n, joint in enumerate(own.spec.joints)}
    world, rest = own.turn @ turns @ np.swapaxes(own.rest, -1, -2) @ own.turn.T, rest_world(own.spec)      # each bone's turn since rest
    local = np.empty_like(world)
    root = next(n for n, joint in enumerate(own.spec.joints) if joint.parent_id is None)
    for n, joint in enumerate(own.spec.joints):
        above = np.eye(3) if joint.parent_id is None else world[:, index[joint.parent_id]]
        local[:, n] = np.swapaxes(np.broadcast_to(above, world[:, n].shape), -1, -2) @ world[:, n]
    travel = tops @ own.turn.T * own.scale + own.shift - rest[root, :3, 3]
    body = under_marker(own.spec) if hips is not None else None
    if body is not None:
        travel = hips @ own.turn.T * own.scale + own.shift - world[:, root] @ (rest[body, :3, 3] - rest[root, :3, 3]) - rest[root, :3, 3]
    return MotionClip(fps=fps, joint_ids=[joint.joint_id for joint in own.spec.joints], rotations=matrix_to_quat(local), root_translation=travel, name=name)


def _between(times: np.ndarray, values: np.ndarray, at: np.ndarray, *, turns: bool, step: bool) -> np.ndarray:
    late = np.clip(np.searchsorted(times, at, side="right"), 1, max(len(times) - 1, 1))
    if len(times) == 1:
        return np.repeat(values[:1], len(at), axis=0)
    early = late - 1
    if step:
        return values[np.where(at >= times[-1], len(times) - 1, early)]
    share = np.clip((at - times[early]) / np.maximum(times[late] - times[early], 1e-9), 0.0, 1.0)[:, None]
    first, second = values[early], values[late]
    if turns:
        second = np.where((first * second).sum(1, keepdims=True) < 0, -second, second)
    out = first * (1 - share) + second * share
    return out / np.linalg.norm(out, axis=1, keepdims=True) if turns else out


def animations(own: OwnSkeleton) -> list[str]:
    return [move.get("name", f"animation {n}") for n, move in enumerate((own.gltf or {}).get("animations", []))]


def read_animation(own: OwnSkeleton, name: str | None = None, *, fps: float = 30.0) -> MotionClip:
    """An animation of the person's GLB (the first, or the one named) as a clip on ``own.spec``."""
    held = animations(own)
    if not held:
        raise ValueError("this file holds no animation")
    if name is not None and name not in held:
        raise ValueError(f"no animation {name!r}; the file holds {', '.join(held)}")
    gltf, move = own.gltf, own.gltf["animations"][held.index(name) if name is not None else 0]

    def values(n: int) -> np.ndarray:
        accessor = gltf["accessors"][n]
        view, wide = gltf["bufferViews"][accessor["bufferView"]], _COUNTS[accessor["type"]]
        kind = {5126: "<f4", 5122: "<i2", 5120: "i1"}[accessor["componentType"]]
        start, size = view.get("byteOffset", 0) + accessor.get("byteOffset", 0), np.dtype(kind).itemsize * wide
        stride = view.get("byteStride") or size
        raw = np.frombuffer(own.binary, np.uint8)[start:start + stride * (accessor["count"] - 1) + size]
        rows = np.lib.stride_tricks.as_strided(raw, (accessor["count"], size), (stride, 1)).copy()
        out = rows.view(kind).reshape(accessor["count"], wide).astype(float)
        return out if kind == "<f4" else np.maximum(out / {"<i2": 32767.0, "i1": 127.0}[kind], -1.0)

    tracks, end = {}, 0.0
    for channel in move["channels"]:
        target, sampler = channel["target"], move["samplers"][channel["sampler"]]
        if target.get("node") is None or target["path"] == "weights":
            continue
        times, held_values, how = values(sampler["input"])[:, 0], values(sampler["output"]), sampler.get("interpolation", "LINEAR")
        if how == "CUBICSPLINE":
            held_values = held_values.reshape(len(times), 3, -1)[:, 1]           # the keys themselves, joined by straight lines
        tracks[target["node"], target["path"]] = (times, held_values, how == "STEP")
        end = max(end, float(times[-1]))
    at = np.arange(max(2, int(round(end * fps)) + 1)) / fps
    done: dict[int, np.ndarray] = {}

    def world(n: int) -> np.ndarray:
        if n not in done:
            still = _local(gltf["nodes"][n])
            parts = {}
            for path, rest_value in (("translation", still[:3, 3]), ("rotation", matrix_to_quat(_turn_of(still)[None])[0]),
                                     ("scale", np.linalg.norm(still[:3, :3], axis=0))):
                track = tracks.get((n, path))
                parts[path] = (np.tile(rest_value, (len(at), 1)) if track is None
                               else _between(track[0], track[1], at, turns=path == "rotation", step=track[2]))
            local = np.tile(np.eye(4), (len(at), 1, 1))
            local[:, :3, :3] = quat_to_matrix(parts["rotation"]) * parts["scale"][:, None, :]
            local[:, :3, 3] = parts["translation"]
            done[n] = world(own.parents[n]) @ local if n in own.parents else local
        return done[n]

    index = {joint.joint_id: joint for joint in own.spec.joints}

    def node(joint) -> int:                                          # a joint that only the model sees turns with the bone it hangs on
        while joint.joint_id not in own.nodes:
            joint = index[joint.parent_id]
        return own.nodes[joint.joint_id]

    turns = np.stack([np.stack([_turn_of(frame) for frame in world(node(joint))]) for joint in own.spec.joints], axis=1)
    top = next(joint.joint_id for joint in own.spec.joints if joint.parent_id is None)
    body = under_marker(own.spec)
    return _clip_from_world(own, turns, world(own.nodes[top])[:, :3, 3], fps, name or held[0],
                            None if body is None else world(own.nodes[own.spec.joints[body].joint_id])[:, :3, 3])


def read_bvh_motion(own: OwnSkeleton, path: Path | str) -> MotionClip:
    """The motion of the BVH file ``own`` was read from."""
    from text2model_forge.learn.mocap_formats import read_bvh

    read = read_bvh(Path(path), scale=1.0, family=own.spec.family)
    world = clip_world(read.spec, read.clip)
    root = next(n for n, joint in enumerate(read.spec.joints) if joint.parent_id is None)
    return _clip_from_world(own, world[..., :3, :3], world[:, root, :3, 3], read.clip.fps, Path(path).stem)


# --------------------------------------------------------------------------- back into the file
def _steady(quats: np.ndarray) -> np.ndarray:
    """One turn has two quaternions: keep to one side, so that a player does not go the long way round."""
    signs = np.cumprod(np.r_[1.0, np.where((quats[:-1] * quats[1:]).sum(axis=1) < 0, -1.0, 1.0)])
    return quats * signs[:, None]


def add_animation(own: OwnSkeleton, clip: MotionClip, path: Path | str, *, name: str) -> None:
    """The character's own GLB with one more animation: every bone's rotation, the top bone's place, and the hips' own where the top
    bone is a marker on the floor."""
    if own.gltf is None:
        raise ValueError("this skeleton did not come from a GLB")
    gltf = json.loads(json.dumps(own.gltf))
    data = bytearray(own.binary)
    clip = root_on_the_floor(own.spec, clip)
    moves = {joint for n, joint in enumerate(clip.joint_ids) if clip.translations is not None and np.abs(clip.translations[:, n]).max() > 1e-9}
    world = clip_world(own.spec, clip)
    back = own.turn.T
    turned = back @ world[..., :3, :3] @ own.turn @ own.rest        # each bone's rotation in the file's world, its own direction put back
    places = ((world[..., :3, 3] - own.shift) / own.scale) @ own.turn
    index = {joint.joint_id: n for n, joint in enumerate(own.spec.joints)}
    worlds = _node_worlds(own.gltf, own.parents)
    joint_of = {node: joint for joint, node in own.nodes.items()}
    views, accessors = gltf.setdefault("bufferViews", []), gltf.setdefault("accessors", [])

    def store(values: np.ndarray, kind: str, bounds: bool = False) -> int:
        values = np.asarray(values, "<f4")
        data.extend(b"\0" * (-len(data) % 4))
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": values.nbytes})
        data.extend(values.tobytes())
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(values), "type": kind,
                          **({"min": [float(values.min())], "max": [float(values.max())]} if bounds else {})})
        return len(accessors) - 1

    clock = store(np.arange(clip.frames) / clip.fps, "SCALAR", True)
    samplers, channels = [], []
    for joint, node in own.nodes.items():
        above, between = own.parents.get(node), np.eye(3)
        while above is not None and above not in joint_of:           # a node between two bones does not move by itself
            above = own.parents.get(above)
        parent = own.parents.get(node)
        if above is None:
            holder = np.broadcast_to(_turn_of(worlds[parent]) if parent is not None else np.eye(3), (clip.frames, 3, 3))
        else:
            between = _turn_of(worlds[above]).T @ _turn_of(worlds[parent])
            holder = turned[:, index[joint_of[above]]] @ between
        local = np.swapaxes(holder, -1, -2) @ turned[:, index[joint]]
        tracks = [("rotation", _steady(matrix_to_quat(local)), "VEC4")]
        if above is None:
            into = np.linalg.inv(worlds[parent]) if parent is not None else np.eye(4)
            tracks.append(("translation", places[:, index[joint]] @ into[:3, :3].T + into[:3, 3], "VEC3"))
        elif joint in moves or joint in own.moved:                   # its place in its parent, which has moved since rest as ``above`` has
            carried, first = index[joint_of[above]], worlds[above]
            since = turned[:, carried] @ _turn_of(first).T
            seen = (np.swapaxes(since, -1, -2) @ (places[:, index[joint]] - places[:, carried])[..., None])[..., 0] + first[:3, 3]
            into = np.linalg.inv(worlds[parent])
            tracks.append(("translation", seen @ into[:3, :3].T + into[:3, 3], "VEC3"))
        if "matrix" in gltf["nodes"][node]:                          # an animated node must not carry a matrix
            still = _local(gltf["nodes"][node])
            del gltf["nodes"][node]["matrix"]
            gltf["nodes"][node].update(translation=still[:3, 3].tolist(), rotation=matrix_to_quat(_turn_of(still)[None])[0].tolist(),
                                       scale=np.linalg.norm(still[:3, :3], axis=0).tolist())
        for part, values, kind in tracks:
            samplers.append({"input": clock, "output": store(values, kind), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": part}})
    gltf.setdefault("animations", []).append({"name": name, "samplers": samplers, "channels": channels})
    gltf["buffers"] = [{"byteLength": len(data)}]
    header = json.dumps(gltf, ensure_ascii=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    data.extend(b"\0" * (-len(data) % 4))
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(data)) + struct.pack("<I4s", len(header), b"JSON") + header
                           + struct.pack("<I4s", len(data), b"BIN\x00") + bytes(data))


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:60] or "motion"
