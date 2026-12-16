"""Animated creature files as reference rigs for the motion generator (plan step P2c).

A GLB from a game pack becomes what ``synth.reference`` calls a reference: a skeleton in Forge's frame (z up, facing -y,
world-aligned binds), its clips at 30 fps, and a map from our template's joint roles to its bones. The map is read from
the body's shape, so a pack needs no hand-written table:

- legs are the side chains whose tips reach the ground; wings the side chains that do not;
- head and tail are the middle chains furthest forward and back (a bone's name decides first where it says so);
- along a leg, wing, neck, spine or tail, a template joint takes the bone at the same share of the chain's length.

Game rigs often move the hooves with separate IK control bones that sit at the root. Each such bone is hung under the
nearest end of the body's own tree, keeping its world motion, so the foot turns as the mesh shows it.

Refused: files without a skin or animation, and Mixamo skeletons (data plan rule 1.1).
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.motion import MotionClip, matrix_to_quat
from ..articulation.skeletons import mixamo_skeleton

FPS = 30.0
MIN_LEG_JOINTS = 2                     # a one-bone leg cannot show a step (Gobkit's animals, 15 December)
TO_FORGE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])          # glTF: y up, +z forward

_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# --------------------------------------------------------------------------- reading


def _document(data: bytes) -> tuple[dict, bytes]:
    if data[:4] != b"glTF":
        raise ValueError("not a binary glTF file")
    length = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + length]), data[20 + length + 8:]


def _accessor(doc: dict, blob: bytes, number: int) -> np.ndarray:
    accessor = doc["accessors"][number]
    if "bufferView" not in accessor or "sparse" in accessor:
        raise ValueError("sparse or empty accessors are not supported")
    view, kind, width = doc["bufferViews"][accessor["bufferView"]], _TYPES[accessor["componentType"]], _WIDTH[accessor["type"]]
    size = np.dtype(kind).itemsize * width
    stride, start = view.get("byteStride") or size, view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"]
    if start + stride * (count - 1) + size > len(blob):
        raise ValueError("an accessor runs past the end of the file")
    raw = np.frombuffer(blob, np.uint8, offset=start, count=stride * (count - 1) + size)
    rows = np.lib.stride_tricks.as_strided(raw, (count, size), (stride, 1))
    out = np.frombuffer(rows.tobytes(), kind).reshape(count, width).astype(np.float64)
    return out / np.iinfo(kind).max if accessor.get("normalized") and kind is not np.float32 else out


def _rotation(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _sample(times: np.ndarray, values: np.ndarray, mode: str, at: np.ndarray, rotation: bool) -> np.ndarray:
    if mode == "CUBICSPLINE":
        values = values[1::3]                                                         # the key values, without tangents
    if len(times) == 1:
        return np.repeat(values[:1], len(at), 0)
    k = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    u = np.clip((at - times[k]) / np.maximum(times[k + 1] - times[k], 1e-9), 0, 1)[:, None]
    if mode == "STEP":
        u = (u >= 1.0).astype(float)
    a, b = values[k], values[k + 1]
    if rotation:
        b = np.where((a * b).sum(1, keepdims=True) < 0, -b, b)
        mixed = a * (1 - u) + b * u
        return mixed / np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-12)
    return a * (1 - u) + b * u


def read_glb(path: Path | str) -> dict:
    """Bones (names, parents, rest heads and rotations) and every action's world matrices at 30 fps, in Forge's axes."""
    data = Path(path).read_bytes()
    doc, blob = _document(data)
    if not doc.get("skins") or not doc.get("animations"):
        raise ValueError("no skeletal animation in the file")
    nodes, parent = doc["nodes"], {}
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            parent[child] = i
    bones = list(dict.fromkeys(j for skin in doc["skins"] for j in skin["joints"]))
    names = [nodes[j].get("name") or f"bone_{j}" for j in bones]
    actions = [a.get("name") or f"action_{n}" for n, a in enumerate(doc["animations"])]
    if mixamo_skeleton(names) or any("mixamo" in text.lower() for text in (*names, *actions)):
        raise ValueError("Mixamo skeleton (data plan rule 1.1)")
    order: list[int] = []
    for j in range(len(nodes)):                                                       # parents before children
        chain, k = [], j
        while k is not None and k not in order and k not in chain:
            chain.append(k)
            k = parent.get(k)
        order += reversed(chain)

    def world(moved: dict[int, dict[str, np.ndarray]], frames: int) -> np.ndarray:
        out = np.zeros((frames, len(nodes), 4, 4))
        for j in order:
            node, change = nodes[j], moved.get(j, {})
            local = np.tile(np.eye(4), (frames, 1, 1))
            if "matrix" in node and not change:
                local[:] = np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
            else:
                scale = change.get("scale", np.array([node.get("scale", (1, 1, 1))], dtype=np.float64))
                turn = change.get("rotation", np.array([node.get("rotation", (0, 0, 0, 1))], dtype=np.float64))
                local[:, :3, :3] = _rotation(turn) * scale[:, None, :]
                local[:, :3, 3] = change.get("translation", np.array([node.get("translation", (0, 0, 0))], dtype=np.float64))
            out[:, j] = out[:, parent[j]] @ local if j in parent else local
        return out

    def pure(matrices: np.ndarray) -> np.ndarray:
        """Rotations without scale, in Forge's axes."""
        u, _, vt = np.linalg.svd(matrices[..., :3, :3])
        u[..., -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
        return TO_FORGE @ (u @ vt) @ TO_FORGE.T

    binds = {}
    for skin in doc["skins"]:                                                         # the bind pose is the rest pose
        if "inverseBindMatrices" in skin:
            stored = _accessor(doc, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
            for j, matrix in zip(skin["joints"], stored):
                binds.setdefault(j, np.linalg.inv(matrix))
    still = world({}, 1)[0]
    # A bind matrix is in the mesh's own axes and scale, which exporters rotate and scale against the skeleton's world.
    # The transform between them is the same for every bone that the file stores in its bind pose: the one most bones
    # agree on is taken.
    rest = np.stack([binds.get(j, still[j]) for j in bones])
    if binds:
        offers = [still[j] @ np.linalg.inv(binds[j]) for j in bones if j in binds]
        size = max(float(np.linalg.norm(np.ptp(still[bones][:, :3, 3], axis=0))), 1e-9)
        probe = np.stack([binds[j][:, 3] for j in bones if j in binds])                  # bind heads, homogeneous
        placed = np.stack([(offer @ probe.T).T[:, :3] for offer in offers])
        agree = [(np.abs(placed - one[None]).max(axis=(1, 2)) < 0.02 * size).sum() for one in placed]
        chosen = offers[int(np.argmax(agree))]
        rest = np.stack([chosen @ binds[j] if j in binds else still[j] for j in bones])
    bone_parent = []
    for j in bones:
        k = parent.get(j)
        while k is not None and k not in bones:
            k = parent.get(k)
        bone_parent.append(bones.index(k) if k is not None else -1)
    clips = {}
    for name, action in zip(actions, doc["animations"]):
        moved: dict[int, dict] = {}
        tracks, end = [], 0.0
        for channel in action["channels"]:
            target, sampler = channel["target"], action["samplers"][channel["sampler"]]
            if "node" not in target or target["path"] == "weights":
                continue
            times = _accessor(doc, blob, sampler["input"])[:, 0]
            tracks.append((target["node"], target["path"], times, _accessor(doc, blob, sampler["output"]), sampler.get("interpolation", "LINEAR")))
            end = max(end, float(times[-1]))
        at = np.arange(int(round(end * FPS)) + 1) / FPS
        if len(at) < 3:
            continue
        for node, channel_path, times, values, mode in tracks:
            moved.setdefault(node, {})[channel_path] = _sample(times, values, mode, at, channel_path == "rotation")
        matrices = world(moved, len(at))[:, bones]
        clips[name] = {"rotation": pure(matrices), "position": matrices[..., :3, 3] @ TO_FORGE.T}
    return {"names": names, "parents": bone_parent, "heads": rest[:, :3, 3] @ TO_FORGE.T, "rest": pure(rest), "clips": clips,
            "sha256": hashlib.sha256(data).hexdigest()}


def from_spec(spec: ArticulationSpec, clips: dict[str, MotionClip]) -> dict:
    """``read_glb``'s result for takes already converted (a BVH, a UniML3D object), so they go through the same body reading."""
    from ..articulation.motion import clip_world, rest_world

    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    names = [j.joint_id for j in spec.joints]
    if mixamo_skeleton(names):
        raise ValueError("Mixamo skeleton (data plan rule 1.1)")
    out = {}
    for name, clip in clips.items():
        clip = clip.resampled(FPS) if abs(clip.fps - FPS) > 1e-6 else clip
        world = clip_world(spec, clip)
        out[name] = {"rotation": world[..., :3, :3], "position": world[..., :3, 3]}
    return {"names": names, "parents": [index[j.parent_id] if j.parent_id is not None else -1 for j in spec.joints],
            "heads": rest_world(spec)[:, :3, 3], "rest": np.tile(np.eye(3), (len(names), 1, 1)), "clips": out,
            "sha256": spec.source_sha256}


def stand_as_rest(raw: dict, still: tuple[str, ...], forward: tuple[str, str]) -> dict:
    """The same takes measured from a standing pose: captured skeletons often rest in whatever pose the solver began with.

    The frame is the most even one, left against right, of the ``still`` clips; ``forward`` names a hip and a head bone,
    and everything is turned so that the standing animal faces -y."""
    names = raw["names"]
    hip, head = (names.index(n) for n in forward)
    sides = [(j, names.index(other)) for j, name in enumerate(names)
             for other in [name.replace("Left", "Right").replace("_l", "_r").replace(".L", ".R")] if other != name and other in names]
    best = None
    for clip in still:
        position = raw["clips"][clip]["position"]
        way = position[:, head, :2] - position[:, hip, :2]
        way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        uneven = np.zeros(len(position))
        for a, b in sides:                                                            # fore-aft and height difference of each pair
            gap = position[:, a] - position[:, b]
            uneven += np.abs((gap[:, :2] * way).sum(1)) + np.abs(gap[:, 2])
        k = int(np.argmin(uneven))
        if best is None or uneven[k] < best[0]:
            best = (uneven[k], clip, k, way[k])
    _, clip, frame, way = best
    angle = float(np.arctan2(-1.0, 0.0) - np.arctan2(way[1], way[0]))
    turn = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    pose = raw["clips"][clip]
    return {**raw, "heads": pose["position"][frame] @ turn.T, "rest": turn @ pose["rotation"][frame] @ turn.T,
            "clips": {n: {"rotation": turn @ c["rotation"] @ turn.T, "position": c["position"] @ turn.T} for n, c in raw["clips"].items()}}


# --------------------------------------------------------------------------- one tree, facing -y


def _tidy(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for name in names:
        n = seen[name] = seen.get(name, 0) + 1
        out.append(name if n == 1 else f"{name}~{n}")
    return out


def _depths(parents: list[int]) -> list[int]:
    out = []
    for j in range(len(parents)):
        depth, k = 0, j
        while parents[k] >= 0:
            depth, k = depth + 1, parents[k]
        out.append(depth)
    return out


HELPERS = re.compile(r"pole|(?:_|\.|\b)end(?:_|\.|\b|$)|ctrl|control|target(?!.*foot)", re.I)      # never a body part
CONTROL_ROOT = re.compile(r"^(root|all|main|master|armature|ground|base|origin|global|body)\b|_?rootjoint", re.I)


SIDED = re.compile(r"(?:[._ -](?:l|r|left|right)(?:[._ -]\d+)?$|left|right|^[lr][._])", re.I)


def _subset(raw: dict, keep: list[int], parents: list[int]) -> dict:
    """The joints in ``keep``, each under its nearest kept ancestor."""
    index = {old: new for new, old in enumerate(keep)}

    def above(j: int) -> int:
        k = parents[j]
        while k >= 0 and k not in index:
            k = parents[k]
        return index[k] if k >= 0 else -1

    return {**raw, "names": [raw["names"][j] for j in keep], "heads": raw["heads"][keep], "rest": raw["rest"][keep],
            "parents": [above(j) for j in keep],
            "clips": {n: {k: v[:, keep] for k, v in c.items()} for n, c in raw["clips"].items()}}


def one_tree(raw: dict) -> dict:
    """The body alone, as one tree: helpers dropped, a control root dropped, and IK feet hung under their shins.

    Game rigs hang the hooves, and sometimes the whole body, from a bone at ground level that only moves the rest. Every
    bone's motion is kept in the world, so re-hanging it changes no pose."""
    raw = _subset(raw, [j for j, name in enumerate(raw["names"]) if not HELPERS.search(name)], list(raw["parents"]))
    while True:
        names, parents, heads = raw["names"], list(raw["parents"]), raw["heads"]
        count = len(names)
        children = [[k for k in range(count) if parents[k] == j] for j in range(count)]

        def below(j: int) -> list[int]:
            out = [j]
            for k in children[j]:
                out += below(k)
            return out

        roots = [j for j in range(count) if parents[j] < 0]
        if len(roots) == 1:
            top, under = roots[0], children[roots[0]]
            weight = sorted((len(below(k)) for k in under), reverse=True)
            # A root with one real subtree (the body) beside single feet, or with one child, is a control bone.
            if not under or not (len(under) == 1 or (CONTROL_ROOT.search(names[top]) and weight[0] >= 0.5 * count)):
                break
            raw = _subset({**raw, "parents": parents}, [j for j in range(count) if j != top], parents)
            continue
        main = max(roots, key=lambda r: len(below(r)))
        body = below(main)
        leaves = [j for j in body if not children[j]]
        size = float(np.linalg.norm(np.ptp(heads[body], axis=0)))
        keep = set(body)
        for r in roots:
            if r == main:
                continue
            gap = np.linalg.norm(heads[leaves] - heads[r], axis=1) + 2.0 * np.abs(heads[leaves][:, 0] - heads[r, 0])     # its own side
            near = int(np.argmin(gap))
            if gap[near] < 0.35 * size:
                parents[r] = leaves[near]
                keep.update(below(r))
        raw = _subset({**raw, "parents": parents}, sorted(keep), parents)
    return {**raw, "names": _tidy(raw["names"])}


def _find(names: list[str], pattern: str) -> list[int]:
    return [j for j, name in enumerate(names) if re.search(pattern, name, re.I)]


def face_forward(raw: dict) -> dict:
    """Turned about the vertical, in quarter turns, so the head (or the far end from the tail) looks along -y."""
    heads, names = raw["heads"], raw["names"]
    front, back = _find(names, r"head(?!.*(low|end))|skull|jaw|mouth|snout"), _find(names, r"tail")
    centre = heads.mean(0)
    ahead, behind = _find(names, r"front|fore(?!arm)"), _find(names, r"back(?!$)|hind|rear")
    if ahead and behind:                                                              # legs named front and back say it best
        front, back = ahead, behind
    if front and back:
        way = heads[front].mean(0) - heads[back].mean(0)
    elif front:
        way = heads[front].mean(0) - centre
    elif back:
        way = centre - heads[back].mean(0)
    else:
        return raw
    way = way[:2]
    if np.linalg.norm(way) < 1e-6:
        return raw
    quarter = int(np.round((np.arctan2(-1.0, 0.0) - np.arctan2(way[1], way[0])) / (np.pi / 2))) % 4
    if quarter == 0:
        return raw
    c, s = int(np.round(np.cos(quarter * np.pi / 2))), int(np.round(np.sin(quarter * np.pi / 2)))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    return {**raw, "heads": heads @ turn.T, "rest": turn @ raw["rest"] @ turn.T,
            "clips": {n: {"rotation": turn @ v["rotation"] @ turn.T, "position": v["position"] @ turn.T} for n, v in raw["clips"].items()}}


# --------------------------------------------------------------------------- body plan


def _chain(parents: list[int], j: int) -> list[int]:
    out = [j]
    while parents[out[-1]] >= 0:
        out.append(parents[out[-1]])
    return out[::-1]


def _share(points: np.ndarray) -> np.ndarray:
    """Each point's distance along the line through them, 0 at the first and 1 at the last."""
    steps = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return steps / steps[-1] if steps[-1] > 1e-9 else np.linspace(0, 1, len(points))


REUSE = 0.3                            # sharing one bone between two joints costs as much as being this far off


def _along(roles: list[str], wanted: np.ndarray, joints: list[int], shares: np.ndarray) -> dict[str, int]:
    """Each role's bone along the chain: in order, close to its share of the length, and one bone each where there are
    enough bones (a short shoulder bone would otherwise lose the upper leg to the shin)."""
    n, m = len(roles), len(joints)
    cost = np.full((n, m), np.inf)
    came = np.zeros((n, m), dtype=int)
    gap = np.abs(np.asarray(wanted, dtype=float)[:, None] - np.asarray(shares)[None, :])
    cost[0] = gap[0]
    for i in range(1, n):
        for j in range(m):
            options = cost[i - 1, :j + 1] + np.where(np.arange(j + 1) == j, REUSE, 0.0)
            came[i, j] = int(np.argmin(options))
            cost[i, j] = options[came[i, j]] + gap[i, j]
    j = int(np.argmin(cost[-1]))
    picks = [j]
    for i in range(n - 1, 0, -1):
        j = came[i, j]
        picks.append(j)
    return {role: joints[pick] for role, pick in zip(roles, reversed(picks))}


LEG_ROLES = {"front_no_shoulder": (["front_upper_leg", "front_lower_leg", "front_foot", "front_toe"], (0.0, 0.40, 0.84, 0.97)),
             "quadruped_front": (["front_shoulder", "front_upper_leg", "front_lower_leg", "front_foot", "front_toe"], (0.0, 0.16, 0.50, 0.86, 0.97)),
             "quadruped_back": (["back_thigh", "back_calf", "back_foot", "back_toe"], (0.0, 0.39, 0.77, 0.97)),
             "bird": (["thigh", "calf", "foot", "toe"], (0.0, 0.35, 0.68, 0.97)),
             "kaiju": (["thigh", "calf", "ankle", "foot", "toe"], (0.0, 0.38, 0.65, 0.87, 0.97)),
             "arthropod": (["coxa", "femur", "tibia", "tarsus"], (0.0, 0.26, 0.66, 0.97))}
WING_ROLES = (["wing_shoulder", "wing_upper", "wing_fore", "wing_hand", "wing_tip"], (0.0, 0.12, 0.4, 0.65, 0.88))
ARM_ROLES = (["clavicle", "upper_arm", "lower_arm", "hand"], (0.0, 0.2, 0.55, 0.9))


def body_plan(names: list[str], parents: list[int], heads: np.ndarray) -> dict:
    """Legs, wings or arms, head and tail chains of a rest pose that faces -y with z up."""
    count = len(names)
    low, high = heads[:, 2].min(), heads[:, 2].max()
    size = np.ptp(heads, axis=0)
    middle = 0.04 * max(size)
    children = [[k for k in range(count) if parents[k] == j] for j in range(count)]
    heads_named = _find(names, r"head(?!.*(low|end))|skull")
    tails_named = _find(names, r"tail")
    skip = set(_find(names, r"ear|jaw|mouth|eye|mandib|teeth|tooth|tongue|horn|antler|antenna|mane|whisker|finger|thumb|pole|beard|feather|hair"))
    leaves = [j for j in range(count) if j not in skip and all(k in skip for k in children[j])]       # ears and feathers aside
    centre = float(np.median(heads[:, 0]))
    side_leaves = [j for j in leaves if abs(heads[j, 0] - centre) > middle and j not in skip and j not in tails_named]

    def limb(leaf: int) -> list[int]:
        """From the first joint off the middle line down to the leaf."""
        chain = _chain(parents, leaf)
        first = next((n for n, j in enumerate(chain) if abs(heads[j, 0] - centre) > 0.5 * middle), len(chain) - 1)
        return chain[first:]

    limbs: dict[int, list[int]] = {}
    for leaf in side_leaves:                                                          # one chain per attachment: the longest
        chain = limb(leaf)
        top = chain[0]
        if top not in limbs or len(chain) > len(limbs[top]) or (len(chain) == len(limbs[top]) and heads[leaf, 2] < heads[limbs[top][-1], 2]):
            limbs[top] = chain
    ground = low + 0.3 * (high - low)
    legs = [c for c in limbs.values() if heads[c[-1], 2] < ground and heads[c[0], 2] > heads[c[-1], 2] + 0.08 * (high - low)]
    uppers = [c for c in limbs.values() if c not in legs and len(c) >= 2]
    pairs = lambda chains: [sorted((c for c in chains if (heads[c[-1], 0] > centre) == left), key=lambda c: heads[c[0], 1] + 1e-3 * heads[c[-1], 1])  # noqa: E731
                            for left in (True, False)]
    head = max(heads_named, key=lambda j: -len(_chain(parents, j)) * 0 - heads[j, 1]) if heads_named else None
    if head is None:
        candidates = [j for j in range(count) if abs(heads[j, 0] - centre) < middle and j not in tails_named]
        head = min(candidates, key=lambda j: heads[j, 1]) if candidates else None
    tail = max((_chain(parents, j) for j in tails_named), key=len, default=[])
    tail = [j for j in tail if j in tails_named]
    return {"legs": pairs(legs), "uppers": pairs(uppers), "head": head, "tail": tail, "centre": centre, "low": low, "children": children}


def _to_ground(heads: np.ndarray, chain: list[int], low: float) -> np.ndarray:
    """Shares along a leg that ends on the ground, whether or not a bone stands there."""
    points = heads[chain]
    tip = points[-1].copy()
    if tip[2] - low > 0.02 * np.ptp(heads[:, 2]):
        tip[2] = low
        return _share(np.vstack([points, tip]))[:-1]
    shares = _share(points)
    return shares * 0.97


def _path(parents: list[int], a: int, b: int) -> list[int]:
    up, down = _chain(parents, a), _chain(parents, b)
    common = 0
    while common < min(len(up), len(down)) and up[common] == down[common]:
        common += 1
    return up[:common - 1:-1] + [up[common - 1]] + down[common:]


def _attachment(parents: list[int], chains: list[list[int]]) -> int:
    """The middle bone a pair of limbs hangs from."""
    above = [parents[c[0]] if parents[c[0]] >= 0 else c[0] for c in chains]
    if len(set(above)) == 1:
        return above[0]
    paths = [_chain(parents, j) for j in above]
    common = 0
    while common < min(map(len, paths)) and len({p[common] for p in paths}) == 1:
        common += 1
    return paths[0][max(common - 1, 0)]


def role_map(names: list[str], parents: list[int], heads: np.ndarray, family: str) -> dict[str, str]:
    """Template semantic -> bone name, for a body of ``family``. Raises where the body does not have that plan."""
    plan = body_plan(names, parents, heads)
    roles: dict[str, int] = {}
    left, right = plan["legs"]
    tail, head = plan["tail"], plan["head"]

    def leg_of(chain: list[int]) -> list[int]:
        """The leg without its hip connector: many rigs start a leg with a bone that only runs sideways from the middle to the
        hip. Read as the thigh, it shifts every bone below it by one and the retargeted leg folds under the body."""
        while len(chain) > 2:
            step = heads[chain[1]] - heads[chain[0]]
            if np.linalg.norm(step) < 1e-9 or abs(step[0]) > 0.75 * np.linalg.norm(step):
                chain = chain[1:]
            else:
                break
        return chain

    def limb(kind: tuple[list[str], tuple], chain: list[int], side: str, shares: np.ndarray, prefix: str = "") -> None:
        if len(kind[0]) <= len(chain) <= len(kind[0]) + 2 and kind in LEG_ROLES.values():
            # A bone for every joint: they go in order from the hip. A wolf's hock sits higher up its leg than our template's,
            # so matching by length alone took the paw for the hock. Bones below the toe are not needed.
            found = dict(zip(kind[0], chain))
        else:
            found = _along(list(kind[0]), np.array(kind[1]), chain, shares)
        roles.update({f"{prefix}{role}_{side}": j for role, j in found.items()})

    root = parents.index(-1)
    control = {j for j in (root, *plan["children"][root]) if CONTROL_ROOT.search(names[j]) and len(plan["children"][j]) > 1}
    middle = [j for j in range(len(names)) if abs(heads[j, 0] - plan["centre"]) < 0.06 * max(np.ptp(heads, axis=0))
              and j not in tail and j not in control and not SIDED.search(names[j])
              and not re.search(r"jaw|mouth|tongue|eye|ear|mane|horn|tail|feather|nose|face|leg|arm|foot|paw|wing", names[j], re.I)]

    def line(start: int, end: int) -> list[int]:
        """The bones along the middle from one to the other: the tree's own path, or, where the rig hangs spine pieces and
        legs side by side from one bone, the middle bones that lie between them."""
        path = _path(parents, start, end)
        if all(j in middle for j in path) and len(path) > 1 and np.all(np.diff(heads[path][:, 1]) * np.sign(heads[end, 1] - heads[start, 1]) > -1e-6):
            return path
        a, b = sorted((heads[start, 1], heads[end, 1]))
        between = [j for j in middle if j not in (start, end) and a < heads[j, 1] < b]
        return [start, *sorted(between, key=lambda j: (heads[j, 1] - heads[start, 1]) * np.sign(heads[end, 1] - heads[start, 1])), end]

    def holder(chains: list[list[int]], other: list[list[int]] | None = None) -> int:
        """The middle bone a pair of limbs belongs to: the one they hang from, unless another pair hangs there too."""
        found = _attachment(parents, chains)
        if found in middle and (other is None or _attachment(parents, other) != found):
            return found
        top = heads[[c[0] for c in chains]].mean(0)
        choices = [j for j in middle if j != head] or [found]
        return min(choices, key=lambda j: abs(heads[j, 1] - top[1]) + 0.5 * abs(heads[j, 2] - top[2]))

    def spine(start: int, end: int, template: tuple[str, ...]) -> None:
        path = line(start, end)
        roles.update(_along(list(template), np.linspace(0, 1, len(template)), path, _share(heads[path])))

    if family == "dragon" and len(left) == 1 and len(right) == 1:
        # A wyvern: wings and one pair of legs, which drive the hind legs. Its front legs keep their rest (flight only).
        for side, legs in (("l", left), ("r", right)):
            if len(legs[0]) < MIN_LEG_JOINTS:
                raise ValueError("a leg has one bone")
            limb(LEG_ROLES["quadruped_back"], leg_of(legs[0]), side, _to_ground(heads, leg_of(legs[0]), plan["low"]))
        pelvis = _attachment(parents, [left[0], right[0]])
        chest = _attachment(parents, [plan["uppers"][0][0], plan["uppers"][1][0]]) if all(plan["uppers"]) else pelvis
        spine(pelvis, chest, ("pelvis", "spine_01", "spine_02", "chest"))
    elif family in ("quadruped", "dragon"):
        if len(left) < 2 or len(right) < 2:
            raise ValueError(f"not four legs: {len(left)} left, {len(right)} right")
        for side, legs in (("l", left), ("r", right)):
            front, back = leg_of(legs[0]), leg_of(legs[-1])
            if min(len(front), len(back)) < MIN_LEG_JOINTS:
                raise ValueError("a leg has one bone")
            reach = _to_ground(heads, front, plan["low"])
            if len(front) >= 5 or (len(front) == 4 and reach[1] < 0.25):                # a short first bone is the shoulder blade
                limb(LEG_ROLES["quadruped_front"], front, side, _to_ground(heads, front, plan["low"]))
            else:                                                                     # no shoulder blade: it follows the chest
                limb(LEG_ROLES["front_no_shoulder"], front, side, _to_ground(heads, front, plan["low"]))
            limb(LEG_ROLES["quadruped_back"], back, side, _to_ground(heads, back, plan["low"]))
        back, front = [left[-1], right[-1]], [left[0], right[0]]
        pelvis, chest = holder(back, front), holder(front, back)
        if pelvis == chest:
            raise ValueError("front and back legs hang from one bone")
        spine(pelvis, chest, ("pelvis", "spine_01", "spine_02", "chest"))
    elif family == "bird" and (not left or not right) and all(plan["uppers"]):
        # Wings and no legs (many flying models leave them out): flight only, the legs keep their rest.
        pelvis = chest = _attachment(parents, [plan["uppers"][0][0], plan["uppers"][1][0]])
        roles.update(pelvis=pelvis, chest=chest)
    elif family in ("bird", "kaiju"):
        if not left or not right:
            raise ValueError("no pair of legs")
        kind = LEG_ROLES[family]
        for side, legs in (("l", left), ("r", right)):
            leg = leg_of(max(legs, key=lambda c: heads[c[0], 2] - heads[c[-1], 2]))
            if len(leg) < MIN_LEG_JOINTS:
                raise ValueError("a leg has one bone")
            limb(kind, leg, side, _to_ground(heads, leg, plan["low"]))
        arms = [plan["uppers"][0][0], plan["uppers"][1][0]] if all(plan["uppers"]) else None
        pelvis = holder([left[-1], right[-1]], arms)
        chest = holder(arms, [left[-1], right[-1]]) if arms else (parents[head] if head is not None and parents[head] >= 0 else pelvis)
        if family == "kaiju":
            spine(pelvis, chest, ("pelvis", "spine_01", "spine_02", "chest"))
        else:
            roles.update(pelvis=pelvis, chest=chest)
    elif family == "arthropod":
        pairs = min(len(left), len(right))
        if pairs < 3:
            raise ValueError(f"not six or eight legs: {len(left)} left, {len(right)} right")
        for side, legs in (("l", left), ("r", right)):
            for n, leg in enumerate(legs[:min(pairs, 4)], start=1):
                if len(leg) < MIN_LEG_JOINTS:
                    raise ValueError("a leg has one bone")
                limb(LEG_ROLES["arthropod"], leg, side, _to_ground(heads, leg, plan["low"]), f"leg_{n}_")
        roles["pelvis"] = _attachment(parents, [left[0], right[0]])
        abdomen = tail or _find(names, r"abdomen|thorax2|butt")
        if abdomen:
            roles["abdomen"] = abdomen[0]
    elif family in ("serpent", "marine"):
        if head is None:
            raise ValueError("no head")
        ends = [j for j in range(len(names)) if not plan["children"][j] and abs(heads[j, 0] - plan["centre"]) < 0.08 * max(np.ptp(heads, axis=0))
                and not re.search(r"jaw|mouth|tongue|eye|fin|dorsal|head|nose|face", names[j], re.I)]
        last = (tail or [max(ends, key=lambda j: heads[j, 1])] if (tail or ends) else [None])[-1]
        if last is None:
            raise ValueError("no tail end")
        body = [j for j in _path(parents, head, last) if j not in control or j in (head, last)]        # head first, along the body
        if len(body) < 4:
            raise ValueError("no chain of four bones along the body")
        template = ("head", "neck_03", "neck_02", "neck_01", "pelvis", *(f"spine_{k:02d}" for k in range(1, 9))) if family == "serpent" else \
            ("head", "pelvis", *(f"tail_{k:02d}" for k in range(1, 9)))
        roles.update(_along(list(template), np.linspace(0, 1, len(template)), body, _share(heads[body])))
        head = roles["head"]
    else:
        raise ValueError(f"no body plan for {family}")

    if family in ("quadruped", "dragon", "bird", "kaiju") and head is not None:
        count = 4 if family in ("dragon", "bird") else 2
        path = line(roles["chest"], head)
        wanted = np.linspace(0, 1, count + 2)[1:]
        shares = _share(heads[path]) if len(path) > 1 else np.array([1.0])
        roles.update(_along([f"neck_{k:02d}" for k in range(1, count + 1)] + ["head"], wanted, path, shares))
    if family in ("dragon", "bird") and all(plan["uppers"]):
        for side, chains in (("l", plan["uppers"][0]), ("r", plan["uppers"][1])):
            wing = max(chains, key=lambda c: abs(heads[c[-1], 0] - plan["centre"]))
            limb(WING_ROLES, wing, side, _share(heads[wing]))
    elif family in ("dragon", "bird"):
        raise ValueError("no wings")
    if family == "kaiju" and all(plan["uppers"]):
        for side, chains in (("l", plan["uppers"][0]), ("r", plan["uppers"][1])):
            limb(ARM_ROLES, chains[0], side, _share(heads[chains[0]]))
    if tail and family not in ("serpent", "marine", "arthropod"):
        wanted = np.linspace(0, 1, 8)
        roles.update(_along([f"tail_{k:02d}" for k in range(1, 9)], wanted, tail, _share(heads[tail]) if len(tail) > 1 else np.array([0.0])))
    for role, pattern in (("jaw", r"jaw|mouth(?!.*upper)"), ("ear_l", r"ear.*(l$|left)|left.*ear|l_ear"), ("ear_r", r"ear.*(r$|right)|right.*ear|r_ear")):
        found = [j for j in _find(names, pattern) if not re.search(r"rear|near|bear", names[j], re.I)]
        if found:
            roles[role] = found[0]
    return {role: names[j] for role, j in roles.items()}


# --------------------------------------------------------------------------- people

# A game character's bones by name -> our role. Its tree cannot be used: the legs hang beside the hips, the feet from a floor bone.
PERSON = (("pelvis", r"^(hips?|pelvis)$"), ("abdomen", r"^(abdomen|spine)$"), ("torso", r"^torso$"), ("chest", r"^chest$"), ("neck", r"^neck$"),
          ("head", r"^head$"), ("clavicle", r"^(shoulder|clavicle)$"), ("upper_arm", r"^upper_?arm$"), ("lower_arm", r"^lower_?arm$"),
          ("hand", r"^(wrist|palm|fist|hand)$"), ("thigh", r"^upper_?leg$"), ("calf", r"^lower_?leg$"), ("foot", r"^foot$"), ("toe", r"^toes?$"))
PERSON_LIMBS = (("clavicle", "upper_arm", "lower_arm", "hand"), ("thigh", "calf", "foot", "toe"))


def a_person(raw: dict) -> tuple[dict, dict[str, str]]:
    """(the body's own bones as one human tree, role -> bone) for a character whose bones say what they are.

    The bind pose is turned upright, facing -y, and brought to the size of the moving skeleton: some exports bind the mesh
    lying on its side or at another scale."""
    found: dict[str, int] = {}
    for j, name in enumerate(raw["names"]):
        side = re.search(r"[._ ](l|r|left|right)$", name, re.I)
        core = name[:side.start()] if side else name
        for role, pattern in PERSON:
            if re.match(pattern, core, re.I):
                found.setdefault(f"{role}_{side[1][0].lower()}" if side else role, j)
    needed = ["pelvis", "head", *(f"{part}_{s}" for s in "lr" for part in ("upper_arm", "lower_arm", "thigh", "calf", "foot"))]
    missing = [role for role in needed if role not in found]
    if missing:
        raise ValueError(f"not a person's skeleton: no {', '.join(missing[:4])}")
    spine = [r for r in ("pelvis", "abdomen", "torso", "chest") if r in found]
    middle = [*spine, *(r for r in ("neck", "head") if r in found)]
    above = {b: a for a, b in zip(middle, middle[1:])}
    for s in "lr":
        for limb, top in zip(PERSON_LIMBS, (spine[-1], "pelvis")):
            chain = [top, *(f"{part}_{s}" for part in limb if f"{part}_{s}" in found)]
            above.update({b: a for a, b in zip(chain, chain[1:])})
    order = [*middle, *(f"{part}_{s}" for limb in PERSON_LIMBS for s in "lr" for part in limb if f"{part}_{s}" in found)]
    keep = [found[r] for r in order]
    heads, rest = raw["heads"][keep], raw["rest"][keep]
    at = {role: i for i, role in enumerate(order)}
    up = heads[at["head"]] - heads[at["pelvis"]]
    left = heads[at["thigh_l"]] - heads[at["thigh_r"]]
    up = up / np.linalg.norm(up)
    left = left - up * (left @ up)
    left = left / np.linalg.norm(left)
    turn = np.stack([left, np.cross(up, left), up])                                  # left -> +x, up -> +z: it faces -y
    a, b = at["thigh_l"], at["calf_l"]
    clips = {n: {k: v[:, keep] for k, v in c.items()} for n, c in raw["clips"].items()}
    bones = [float(np.median(np.linalg.norm(c["position"][:, a] - c["position"][:, b], axis=1))) for c in clips.values()]
    scale = float(np.median(bones)) / max(float(np.linalg.norm(heads[a] - heads[b])), 1e-9)
    heads = heads @ turn.T * scale
    feet = [at["foot_l"], at["foot_r"]]                                              # it stands where the clips begin
    starts = np.median([[*c["position"][0, at["pelvis"], :2], c["position"][0, feet, 2].min()] for c in clips.values()], axis=0)
    heads = heads + starts - np.array([*heads[at["pelvis"], :2], heads[feet, 2].min()])
    names = _tidy([raw["names"][j] for j in keep])
    roles = {role: names[i] for role, i in at.items() if role not in ("abdomen", "torso", "chest")}
    for role, share in (("spine_01", 0.0), ("spine_02", 0.5), ("chest", 1.0)):        # the bones there are, shared out
        if len(spine) > 1:
            roles[role] = names[at[spine[1 + round(share * (len(spine) - 2))]]]
    return {**raw, "names": names, "parents": [at[above[r]] if r in above else -1 for r in order], "heads": heads,
            "rest": turn @ rest, "clips": clips}, roles


# --------------------------------------------------------------------------- a reference


def make_reference(raw: dict, *, rig: str, family: str, licence: str) -> dict:
    """What ``synth.reference.load_reference`` returns, plus ``roles``. ``rig`` names the source ("quaternius/wolf")."""
    if not licence:
        raise ValueError("record the licence before importing (rule 1.2)")
    if family == "humanoid":
        raw, roles = a_person(raw)
    else:
        raw = face_forward(one_tree(raw))
        roles = role_map(raw["names"], raw["parents"], raw["heads"], family)
    names, parents, heads = raw["names"], raw["parents"], raw["heads"].copy()
    heads[:, :2] -= heads[parents.index(-1), :2]
    floor = heads[:, 2].min() if family not in ("marine",) else 0.0
    heads[:, 2] -= floor
    # One role per bone: the one whose bone it fits best is the first listed from the limb's end (a foot before a shin).
    role_of: dict[str, str] = {}
    for role, bone in sorted(roles.items(), key=lambda item: ("foot" not in item[0], "tarsus" not in item[0], item[0])):
        role_of.setdefault(bone, role)
    joints = [Joint(joint_id=name, kind="ball", parent_id=names[parents[j]] if parents[j] >= 0 else None,
                    translation=tuple(float(v) for v in heads[j] - (heads[parents[j]] if parents[j] >= 0 else 0.0)),
                    rotation_xyzw=(0.0, 0.0, 0.0, 1.0), semantic=role_of.get(name), side=_side_of(role_of.get(name)),
                    group=_group_of(role_of.get(name)), description=f"imported bone {name}"[:200], confidence=0.8 if name in role_of else 0.4)
              for j, name in enumerate(names)]
    spec = ArticulationSpec(coordinate_system="right_handed_z_up_m", source_sha256=raw["sha256"], family=family, joints=joints)
    root = parents.index(-1)
    clips = {}
    for name, action in raw["clips"].items():
        turned = action["rotation"] @ np.swapaxes(raw["rest"], -1, -2)[None]              # world rotation since rest
        local = np.empty_like(turned)
        for j, p in enumerate(parents):
            local[:, j] = turned[:, j] if p < 0 else np.swapaxes(turned[:, p], -1, -2) @ turned[:, j]
        travel = action["position"][:, root] - raw["heads"][root]
        clips[name] = MotionClip(fps=FPS, joint_ids=list(names), rotations=matrix_to_quat(local), root_translation=travel,
                                 name=name, source=f"{rig}:{name}", licence=licence)
    # A skeleton fit to train on as it is: rooted in the body. A rig still hung from a control bone moves well on other
    # bodies, but its own tree (legs, spine and tail side by side under a bone above the back) is no animal's.
    tidy = roles.get("pelvis") in (names[root], *(names[j] for j in range(len(names)) if parents[j] == root)) and not (
        CONTROL_ROOT.search(names[root]) and sum(p == root for p in parents) > 2)
    return {"rig": rig, "spec": spec, "clips": clips, "licence": licence, "source_sha256": raw["sha256"], "roles": roles, "tidy": tidy, "family": family}


def _side_of(role: str | None) -> str | None:
    return role[-1] if role and role.endswith(("_l", "_r")) else None


def _group_of(role: str | None) -> str | None:
    if role is None:
        return None
    from ..articulation.skeletons import vocabulary  # noqa: F401  (documents where the roles come from)

    side = _side_of(role)
    for start, group in (("front_", "front_leg"), ("back_", "back_leg"), ("wing_", "wing"), ("tail_", "tail"), ("neck_", "neck"), ("spine_", "spine")):
        if role.startswith(start):
            return f"{group}_{side}" if side else group
    if role.startswith("leg_") and side:
        return f"{role[:5]}_{side}"
    if role.split("_")[0] in ("thigh", "calf", "ankle", "foot", "toe") and side:
        return f"leg_{side}"
    return None
