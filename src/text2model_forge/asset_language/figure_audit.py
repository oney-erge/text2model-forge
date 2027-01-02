"""Look at every movement of a finished figure the way a player would, and name what cannot be.

A GLB with a skin, clips and things hanging under its joints goes in. What comes out is a list of faults: a weapon that goes
through the body, a forearm inside the trunk, feet under the ground or above it, skin that is pulled apart, a hand that
does not touch what it holds. Nothing is rendered, so the whole set of a game can be checked after every change.
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .figure_clear import Solid

_WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


@dataclass(frozen=True)
class Limits:
    """All lengths are shares of the height of the figure."""

    deep: float = 0.014
    """A point this far under the skin is inside; less is cloth, or a closed hand."""
    grip: float = 0.035
    """The same inside a hand, which closes around what it holds."""
    share: float = 0.03
    """So much of a weapon may be inside the body."""
    limb: float = 0.1
    """So much of a forearm and its hand may be inside the trunk or a leg."""
    sunk: float = 0.02
    floats: float = 0.05
    torn: float = 0.05
    """An edge of the skin that is longer than this, and more than `pull` times as long as at rest, is torn."""
    pull: float = 5.0
    gap: float = 0.012
    """So far may a hand be away from what it holds."""


@dataclass(frozen=True)
class Fault:
    clip: str
    kind: str
    what: str
    time: float
    much: float
    limit: float

    def __str__(self) -> str:
        return f"{self.clip} at {self.time:.2f} s: {self.kind} ({self.what}), {self.much:.3f} where {self.limit:.3f} is allowed"


class Figure:
    """The parts of a GLB that move: one skinned mesh, and things that hang under joints."""

    def __init__(self, data: bytes):
        size = struct.unpack("<I", data[12:16])[0]
        self.doc, self.blob = json.loads(data[20:20 + size]), data[28 + size:]
        nodes = self.doc["nodes"]
        self.parent = [-1] * len(nodes)
        for number, node in enumerate(nodes):
            for child in node.get("children", []):
                self.parent[child] = number
        self.order = sorted(range(len(nodes)), key=self._deep)
        skinned = [n for n in range(len(nodes)) if "skin" in nodes[n] and "mesh" in nodes[n]]
        if not skinned:
            raise ValueError("the file has no skinned mesh")
        skin = self.doc["skins"][nodes[skinned[0]]["skin"]]
        self.joints = skin["joints"]
        self.inverse = self.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
        points, faces, joints, weights, start = [], [], [], [], 0
        for number in skinned:
            for part in self.doc["meshes"][nodes[number]["mesh"]]["primitives"]:
                at = part["attributes"]
                points.append(self.read(at["POSITION"]).astype(float))
                joints.append(self.read(at["JOINTS_0"]).astype(int))
                weights.append(self.read(at["WEIGHTS_0"]).astype(float))
                faces.append(self.read(part["indices"]).reshape(-1, 3).astype(np.int64) + start)
                start += len(points[-1])
        self.points, self.faces = np.concatenate(points), np.concatenate(faces)
        self.of, self.weight = np.concatenate(joints), np.concatenate(weights)
        self.weight /= np.maximum(self.weight.sum(1, keepdims=True), 1e-9)
        self.main = np.take_along_axis(self.of, self.weight.argmax(1)[:, None], 1)[:, 0]
        self.things = [n for n in range(len(nodes)) if "mesh" in nodes[n] and "skin" not in nodes[n]]
        self.clips = {clip["name"]: clip for clip in self.doc.get("animations", [])}

    def _deep(self, node: int) -> int:
        deep = 0
        while self.parent[node] >= 0:
            node, deep = self.parent[node], deep + 1
        return deep

    def read(self, index: int) -> np.ndarray:
        about = self.doc["accessors"][index]
        view = self.doc["bufferViews"][about["bufferView"]]
        kind, wide = _TYPES[about["componentType"]], _WIDE[about["type"]]
        start, step = view.get("byteOffset", 0) + about.get("byteOffset", 0), np.dtype(kind).itemsize * wide
        stride = view.get("byteStride") or step
        raw = np.frombuffer(self.blob, np.uint8, stride * (about["count"] - 1) + step, start)
        rows = np.lib.stride_tricks.as_strided(raw, (about["count"], step), (stride, 1))
        out = np.ascontiguousarray(rows).view(kind).reshape(about["count"], wide)
        return np.maximum(out / np.iinfo(kind).max, -1) if about.get("normalized") else out

    def name(self, node: int) -> str:
        return self.doc["nodes"][node].get("name", str(node))

    def under(self, node: int) -> set[int]:
        """The joint and everything that hangs under it, as numbers of the skin."""
        return {at for at, joint in enumerate(self.joints) if self._hangs(joint, node)}

    def _hangs(self, node: int, above: int) -> bool:
        while node >= 0:
            if node == above:
                return True
            node = self.parent[node]
        return False

    def world(self, clip: str | None, time: float) -> np.ndarray:
        """Where every node is, as matrices."""
        local = [{"translation": np.array(n.get("translation", [0, 0, 0]), float), "rotation": np.array(n.get("rotation", [0, 0, 0, 1]), float),
                  "scale": np.array(n.get("scale", [1, 1, 1]), float)} for n in self.doc["nodes"]]
        if clip is not None:
            for channel in self.clips[clip]["channels"]:
                path, sampler = channel["target"]["path"], self.clips[clip]["samplers"][channel["sampler"]]
                if path not in ("translation", "rotation", "scale"):
                    continue
                times, values = self._keys(sampler["input"])[:, 0], self._keys(sampler["output"])
                at = int(np.clip(np.searchsorted(times, time) - 1, 0, max(0, len(times) - 2)))
                after = min(at + 1, len(times) - 1)
                share = float(np.clip((time - times[at]) / max(times[after] - times[at], 1e-9), 0, 1))
                one, two = values[at], values[after]
                if path == "rotation" and one @ two < 0:
                    two = -two
                value = one * (1 - share) + two * share
                local[channel["target"]["node"]][path] = value / np.linalg.norm(value) if path == "rotation" else value
        out = np.zeros((len(local), 4, 4))
        for node in self.order:
            own = np.eye(4)
            own[:3, :3] = _turn(local[node]["rotation"]) * local[node]["scale"]
            own[:3, 3] = local[node]["translation"]
            out[node] = out[self.parent[node]] @ own if self.parent[node] >= 0 else own
        return out

    def _keys(self, index: int) -> np.ndarray:
        held = self.__dict__.setdefault("_held", {})
        if index not in held:
            held[index] = self.read(index).astype(float)
        return held[index]

    def length(self, clip: str) -> float:
        return max(float(self._keys(s["input"])[-1, 0]) for s in self.clips[clip]["samplers"])

    def moves(self, world: np.ndarray) -> np.ndarray:
        """What the joints do to every point, as one matrix a point."""
        bones = world[self.joints] @ self.inverse
        return np.einsum("nk,nkij->nij", self.weight, bones[self.of])

    def skin(self, moves: np.ndarray) -> np.ndarray:
        return np.einsum("nij,nj->ni", moves[:, :3, :3], self.points) + moves[:, :3, 3]

    def thing(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        points, faces, start = [], [], 0
        for part in self.doc["meshes"][self.doc["nodes"][node]["mesh"]]["primitives"]:
            points.append(self.read(part["attributes"]["POSITION"]).astype(float))
            faces.append(self.read(part["indices"]).reshape(-1, 3).astype(np.int64) + start)
            start += len(points[-1])
        return np.concatenate(points), np.concatenate(faces)


def _turn(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _scatter(points: np.ndarray, faces: np.ndarray, many: int, seed: int = 1) -> np.ndarray:
    """Places spread evenly over a surface, so that a dense corner does not count more than a long plain shaft."""
    a, b, c = points[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    luck = np.random.default_rng(seed)
    which = luck.choice(len(faces), many, p=area / area.sum())
    u, v = luck.random((2, many))
    over = u + v > 1
    u, v = np.where(over, 1 - u, u)[:, None], np.where(over, 1 - v, v)[:, None]
    return a[which] * (1 - u - v) + b[which] * u + c[which] * v


def audit(
    source: bytes | str | Path,
    *,
    both: tuple[str, ...] = (),
    from_ground: tuple[str, ...] = (),
    flies: tuple[str, ...] = (),
    lets_go: tuple[str, ...] = (),
    limits: Limits = Limits(),
    frames: int = 12,
) -> tuple[list[Fault], dict]:
    """
    Faults of every clip, the worst moment of each kind, and the numbers they were found in.

    `both` names clips in which two hands hold the first thing, `from_ground` those that begin under the ground, `flies`
    those in which no foot has to stand, and `lets_go` those in which a weapon leaves the hand.
    """
    figure = Figure(source if isinstance(source, bytes) else Path(source).read_bytes())
    used = np.unique(figure.faces)
    rest = figure.points
    tall, ground = float(np.ptp(rest[used, 1])), float(rest[used, 1].min())
    solid = Solid(rest, figure.faces)
    edges = figure.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    long = np.maximum(np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1), 0.003 * tall)
    hands = {at for at, joint in enumerate(figure.joints) if "hand" in figure.name(joint).lower()}
    fingers = set().union(*(figure.under(figure.joints[at]) for at in hands)) if hands else set()
    arms = [figure.under(joint) for joint in figure.joints if any(word in figure.name(joint).lower() for word in ("lowerarm", "forearm"))]
    cloth = {at for at, joint in enumerate(figure.joints) if "cloth" in figure.name(joint).lower()}
    uppers = {at for at, joint in enumerate(figure.joints) if any(word in figure.name(joint).lower() for word in ("upperarm", "clavicle"))}
    things = []
    for node in figure.things:
        points, faces = figure.thing(node)
        things.append((node, _scatter(points, faces, 700), figure.name(figure.parent[node])))
    flesh = used[~np.isin(figure.main[used], list(cloth))]  # a hem that lies on the ground may sink into it
    still = figure.world(None, 0.0)
    at_rest = {node: (np.linalg.inv(still[figure.parent[node]]) @ still[node])[:3, 3] for node in figure.things}
    worst: dict[tuple[str, str, str], tuple[float, float, float]] = {}

    def note(clip, kind, what, time, much, limit):
        key = (clip, kind, what)
        if key not in worst or much > worst[key][1]:
            worst[key] = (time, much, limit)

    for clip in figure.clips:
        end = figure.length(clip)
        for time in np.linspace(0, end, frames):
            world = figure.world(clip, time)
            moves = figure.moves(world)
            body = figure.skin(moves)
            tree = cKDTree(body[used])
            low = float(body[flesh, 1].min() - ground) / tall
            if clip not in from_ground:
                note(clip, "under the ground", "the body", time, -low, limits.sunk)
                if clip not in flies:
                    note(clip, "above the ground", "the body", time, low, limits.floats)
            now = np.linalg.norm(body[edges[:, 0]] - body[edges[:, 1]], axis=1)
            note(clip, "torn skin", "edges", time, float(((now > limits.torn * tall) & (now > limits.pull * long)).sum()), 0.5)
            for side, arm in enumerate(arms):
                own = np.isin(figure.main, list(arm))
                trunk = used[~own[used] & ~np.isin(figure.main[used], list(uppers | fingers | cloth))]
                part = used[own[used]][::3]
                if len(part) and len(trunk):
                    deep, _ = solid.under(body[part], cKDTree(body[trunk]), trunk, moves[trunk])
                    note(clip, "an arm in the body", str(side), time, float((deep > limits.deep * tall).mean()), limits.limb)
            for number, (node, where, place) in enumerate(things):
                at = world[node]
                if np.linalg.norm(at[:3, :3]) < 1e-2 * np.linalg.norm(world[figure.joints[0]][:3, :3]):
                    continue  # it is made so small that nobody sees it: an arrow that is not there yet
                spots = where @ at[:3, :3].T + at[:3, 3]
                held = world[figure.parent[node]]
                stays = np.linalg.inv(held) @ at
                loose = clip in lets_go and np.linalg.norm(stays[:3, 3] - at_rest[node]) > 0.002 * tall
                deep, next_to = solid.under(spots, tree, used, moves[used])
                next_to = used[next_to]
                hand = np.isin(figure.main[next_to], list(fingers))
                through = np.where(hand, deep > limits.grip * tall, deep > limits.deep * tall) & ~np.isin(figure.main[next_to], list(cloth))
                bone = np.bincount(figure.main[next_to[through]]).argmax() if through.any() else 0
                note(clip, "a weapon in the body", f"{figure.name(node)} under {place}, in {figure.name(figure.joints[bone])}" if through.any() else place,
                     time, float(through.mean()), limits.share)
                if loose or number > 0 and clip in both:
                    continue
                for joint in hands:
                    grips = figure.joints[joint] == figure.parent[node] or (clip in both and number == 0 and 0.25 * end < time < 0.75 * end)
                    mine = used[np.isin(figure.main[used], list(figure.under(figure.joints[joint])))]
                    if grips and len(mine):
                        away = float(cKDTree(body[mine]).query(spots)[0].min()) / tall
                        note(clip, "a hand beside the weapon", figure.name(figure.joints[joint]), time, away, limits.gap)
    faults = [Fault(clip, kind, what, round(float(time), 3), round(float(much), 4), limit)
              for (clip, kind, what), (time, much, limit) in worst.items() if much > limit]
    numbers = {"tall": tall, "clips": {clip: {} for clip in figure.clips}}
    for (clip, kind, _), (_, much, _) in worst.items():
        numbers["clips"][clip][kind] = max(round(float(much), 4), numbers["clips"][clip].get(kind, 0.0))
    return sorted(faults, key=lambda one: -one.much / one.limit), numbers


def review(source: Path, *, frames: int = 12, **named: list[str]) -> dict:
    """What the command answers. A clip that the file does not have is an error, so that a slip of the pen excuses nothing."""
    data = Path(source).read_bytes()
    clips = Figure(data).clips
    missing = sorted({clip for names in named.values() for clip in names} - set(clips))
    if missing:
        raise ValueError(f"no such clip: {', '.join(missing)}. The file has: {', '.join(clips) or 'none'}")
    faults, numbers = audit(data, frames=frames, **{how: tuple(names) for how, names in named.items()})
    return {"status": "blocked" if faults else "unreviewed", "faults": [asdict(one) for one in faults], **numbers}
