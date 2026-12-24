"""Measure a delivered character: the file a user gets, played frame by frame.

The stage checks look at a rig in one test pose, and the exam looks at library skeletons. Nothing looked at the delivered
GLB in motion, so a bent weapon was found by eye (18 December). This reads a skinned, animated GLB with numpy alone,
poses its vertices at evenly spaced times of every action, and reports:

* ``stretch``: the largest share of edges longer than twice their rest length in any frame (a web between a hand and a belt);
* ``pieces``: for everything an arm carries (found on the rest pose as D4 finds it, ``welds.carried_pieces``), the residual
  of the best rigid fit, as a share of the piece's diagonal, at its worst frame. F3's limit for a rigid part is 0.004.

Separate props retain material IDs across export. Only fused characters need the anatomical piece finder."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from . import welds
from .biped_landmarks import _open, _to_blender
from .sides import PROP_BONES, WEAPON_HAND

RIGID_LIMIT = 0.004      # metrics.DEFAULT_THRESHOLDS["rigidity_residual"]
STRETCH = 2.0            # an edge past this many rest lengths is stretched, as in D4's deformation report
TWO_HANDS = re.compile(r"\b(?:two[- ]handed|both hands|two hands)\b", re.I)


def _matrix(translation, rotation, scale) -> np.ndarray:
    x, y, z, w = rotation
    out = np.eye(4)
    out[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.asarray(scale)[None, :]
    out[:3, 3] = translation
    return out


def _sample(times: np.ndarray, values: np.ndarray, at: float, rotation: bool) -> np.ndarray:
    if at <= times[0]:
        return values[0]
    if at >= times[-1]:
        return values[-1]
    k = int(np.searchsorted(times, at) - 1)
    share = (at - times[k]) / max(times[k + 1] - times[k], 1e-12)
    a, b = values[k], values[k + 1]
    if rotation:
        if float(a @ b) < 0:
            b = -b
        mixed = a + share * (b - a)
        return mixed / np.linalg.norm(mixed)
    return a + share * (b - a)


class Delivered:
    """A skinned GLB: rest vertices, triangles, weights by joint, joint names, and its actions."""

    def __init__(self, path: Path):
        self.document, self._accessor = _open(Path(path))
        doc = self.document
        if not doc.get("skins"):
            raise ValueError("the file has no skin")
        skin = doc["skins"][0]
        self.joint_nodes = list(skin["joints"])
        self.names = [doc["nodes"][n].get("name", str(n)) for n in self.joint_nodes]
        self.inverse_bind = self._accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        positions, triangles, weights, base = [], [], [], 0
        tagged = {}
        for mesh in doc["meshes"]:
            for primitive in mesh["primitives"]:
                attributes = primitive["attributes"]
                if "JOINTS_0" not in attributes:
                    continue
                v = self._accessor(attributes["POSITION"]).astype(np.float64)
                joints = self._accessor(attributes["JOINTS_0"]).astype(np.int64)
                w = self._accessor(attributes["WEIGHTS_0"]).astype(np.float64)
                dense = np.zeros((len(v), len(self.joint_nodes)))
                for k in range(joints.shape[1]):
                    np.add.at(dense, (np.arange(len(v)), joints[:, k]), w[:, k])
                positions.append(v)
                weights.append(dense / np.maximum(dense.sum(axis=1, keepdims=True), 1e-12))
                triangles.append(self._accessor(primitive["indices"]).reshape(-1, 3).astype(np.int64) + base)
                if "material" in primitive:
                    label = doc["materials"][primitive["material"]].get("name", "")
                    # Older textured exports used Blender's numbered prop paint materials.
                    match = re.fullmatch(r"forge_equipment_(\d+)|prop paint(?:\.(\d+))?", label)
                    if match:
                        slot = int(match[1] or match[2] or 0)
                        tagged.setdefault(slot, []).append(triangles[-1])
                base += len(v)
        rest, weight = np.concatenate(positions), np.concatenate(weights)
        # An exporter writes a vertex once per face corner when colours or normals differ. Corners at one place with one
        # set of weights are one vertex again; the two sides of a weld cut share a place and differ in weights, and stay two.
        size = float(np.ptp(rest, axis=0).max()) or 1.0
        key = np.concatenate([np.round(rest / (size * 1e-6)), np.round(weight * 1e4)], axis=1).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        self.rest = rest[first]
        self.weights = weight[first]
        self.prop_vertices = {
            slot: np.unique(inverse.ravel()[np.concatenate(parts)]) for slot, parts in tagged.items()
        }
        self.triangles = inverse.ravel()[np.concatenate(triangles)]
        self.triangles = self.triangles[(self.triangles[:, 0] != self.triangles[:, 1]) & (self.triangles[:, 1] != self.triangles[:, 2])
                                        & (self.triangles[:, 2] != self.triangles[:, 0])]
        self.parent = {child: n for n, node in enumerate(doc["nodes"]) for child in node.get("children", [])}
        self.actions = [animation.get("name", str(i)) for i, animation in enumerate(doc.get("animations", []))]

    def _world(self, local: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        done: dict[int, np.ndarray] = {}

        def world(n: int) -> np.ndarray:
            if n not in done:
                done[n] = local[n] if n not in self.parent else world(self.parent[n]) @ local[n]
            return done[n]

        return {n: world(n) for n in self.joint_nodes}

    def _locals(self, overrides: dict[int, dict[str, np.ndarray]]) -> dict[int, np.ndarray]:
        out = {}
        for n, node in enumerate(self.document["nodes"]):
            if "matrix" in node:
                out[n] = np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
                continue
            pose = overrides.get(n, {})
            out[n] = _matrix(pose.get("translation", node.get("translation", (0, 0, 0))),
                             pose.get("rotation", node.get("rotation", (0, 0, 0, 1))),
                             pose.get("scale", node.get("scale", (1, 1, 1))))
        return out

    def frames(self, action: str, count: int = 24) -> np.ndarray:
        """The vertices at ``count`` evenly spaced times of an action: (count, vertices, 3)."""
        animation = self.document["animations"][self.actions.index(action)]
        channels = []
        for channel in animation["channels"]:
            sampler = animation["samplers"][channel["sampler"]]
            times = self._accessor(sampler["input"]).astype(np.float64).ravel()
            values = self._accessor(sampler["output"]).astype(np.float64)
            if sampler.get("interpolation") == "CUBICSPLINE":      # in-tangent, value, out-tangent: keep the values
                values = values.reshape(len(times), 3, -1)[:, 1]
            channels.append((channel["target"]["node"], channel["target"]["path"], times, values))
        start = min(times[0] for _, _, times, _ in channels)
        end = max(times[-1] for _, _, times, _ in channels)
        hom = np.c_[self.rest, np.ones(len(self.rest))]
        out = np.empty((count, len(self.rest), 3))
        for f, at in enumerate(np.linspace(start, end, count)):
            overrides: dict[int, dict[str, np.ndarray]] = {}
            for node, path, times, values in channels:
                if path in ("translation", "rotation", "scale"):
                    overrides.setdefault(node, {})[path] = _sample(times, values, float(at), path == "rotation")
            world = self._world(self._locals(overrides))
            posed = np.zeros((len(self.rest), 3))
            for j, node in enumerate(self.joint_nodes):
                column = self.weights[:, j]
                moving = column > 0
                if moving.any():
                    skin = world[node] @ self.inverse_bind[j]
                    posed[moving] += column[moving, None] * (hom[moving] @ skin.T)[:, :3]
            out[f] = posed
        return out

    def segments(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Each joint's bone at rest, in Blender's frame: from its head to its first child joint (a leaf continues its parent's
        direction for half the parent's length)."""
        heads = _to_blender(np.linalg.inv(self.inverse_bind)[:, :3, 3])
        index = {node: j for j, node in enumerate(self.joint_nodes)}
        children: dict[int, list[int]] = {}
        for node, j in index.items():
            if self.parent.get(node) in index:
                children.setdefault(index[self.parent[node]], []).append(j)
        out = {}
        for j, name in enumerate(self.names):
            if children.get(j):
                tail = heads[children[j][0]]
            else:
                mother = index.get(self.parent.get(self.joint_nodes[j]))
                tail = heads[j] + (0.5 * (heads[j] - heads[mother]) if mother is not None else np.array([0.0, 0.0, 0.05]))
            out[name] = (heads[j], tail)
        return out


def rigid_residual(rest: np.ndarray, posed: np.ndarray) -> float:
    """RMS distance of ``posed`` from the best rigid placement of ``rest``, as a share of the rest's diagonal."""
    a, b = rest - rest.mean(axis=0), posed - posed.mean(axis=0)
    u, _, vh = np.linalg.svd(a.T @ b)
    fix = np.eye(3)
    fix[-1, -1] = np.sign(np.linalg.det(u @ vh)) or 1.0
    error = a @ (u @ fix @ vh) - b
    return float(np.sqrt((error ** 2).sum(axis=1).mean()) / (np.linalg.norm(np.ptp(rest, axis=0)) or 1.0))


def _carried_masks(asset: Delivered) -> list[dict]:
    """Measure explicit grip joints separately from body-based equipment guesses."""
    names = list(asset.names)
    pieces = []
    body = []
    for column, name in enumerate(names):
        if name == "grip_socket" or name.startswith("grip_socket_"):
            # Include even partially weighted vertices so a blended shaft still fails the bend test.
            vertices = np.flatnonzero(asset.weights[:, column] > 0)
            if len(vertices) >= 3:
                pieces.append({"bone": name, "kind": "held", "vertices": vertices})
        else:
            body.append(column)
    if {"elbow_l", "wrist_l", "hand_l", "elbow_r", "wrist_r", "hand_r"} <= set(names):
        # An attachment has no anatomical envelope. Its vertices remain in the full stretch test.
        weights = asset.weights if len(body) == len(names) else asset.weights[:, body]
        faces = asset.triangles
        if len(body) != len(names):
            faces = faces[(weights.sum(axis=1)[faces] > 0).all(axis=1)]
        pieces.extend(welds.carried_pieces(_to_blender(asset.rest), faces, weights,
                                          [names[i] for i in body], asset.segments()))
    return pieces


def _attachment_masks(asset: Delivered, attachments: list[dict]) -> tuple[list[dict], list[str]]:
    """Verify exported influences, then locate a grip witness and its carrier on the delivered skin."""
    from .props import grip, kind_of

    issues, pieces = [], []
    body = np.ones(len(asset.rest), dtype=bool)
    for vertices in asset.prop_vertices.values():
        body[vertices] = False
    if set(asset.prop_vertices) != set(range(len(attachments))):
        issues.append("Exported prop material slots differ from the equipment list. Rebuild the D9 joins.")
    if not body.any():
        return [], [*issues, "Cannot isolate the body. Rebuild the D9 joins."]
    height = float(np.ptp(asset.rest[body, 1]))
    for index, item in enumerate(attachments):
        bone = item["bone"]
        label = item.get("equipment_id") or item["description"]
        vertices = asset.prop_vertices.get(index, [])
        kind = kind_of(item["description"])
        if len(vertices) < 3 or bone not in asset.names or kind is None or height <= 0:
            issues.append(f"{label} has no measurable exported grip on {bone}. Rebuild its D9 attachment.")
            continue
        influence = asset.weights[:, asset.names.index(bone)]
        if not np.allclose(influence[vertices], 1, atol=1e-6, rtol=0):
            issues.append(f"{label} is not rigidly weighted to {bone}. Bind every prop vertex to that joint.")
        support = np.flatnonzero(body & (influence > 0.35))
        if len(support) < 3:
            issues.append(f"{label} has no measured body region on {bone}. Check the arm weights at D4.")
            continue
        surface = asset.rest[vertices]
        anchor = grip(surface, kind)["point"]
        if not np.isfinite(anchor).all():
            issues.append(f"Could not locate the grip of {label}. Check the isolated prop.")
            continue
        witness = vertices[np.argmin(np.linalg.norm(surface - anchor, axis=1))]
        pieces.append({
            "bone": bone, "kind": "held" if item["mode"] == "hand" else "mounted",
            "vertices": vertices, "support": support, "witness": witness, "height": height, "equipment_id": label,
        })
        if item["mode"] == "hand" and TWO_HANDS.search(item["description"]):
            other = next((hand["bone"] for hand in WEAPON_HAND.values() if hand["bone"] != bone), None)
            if other in asset.names:
                support = np.flatnonzero(body & (asset.weights[:, asset.names.index(other)] > 0.35))
                if len(support) >= 3:
                    pieces[-1]["second_hand"] = support
    return pieces, issues


def delivery_blockers(measured: dict, equipment, *, separate: bool) -> list[str]:
    """Require positive motion evidence for each requested rigid hand or forearm item."""
    issues = list(measured.get("attachment_issues", []))
    if not measured["actions"]:
        issues.append("No delivered actions. Re-export the animated GLB at D9.")
    pieces = measured["pieces"]
    used = set()
    for item in equipment:
        if item.category not in {"weapon", "shield"} or not item.rigid:
            continue
        target = PROP_BONES.get((item.category, item.side))
        bones = {target[0]} if target else set()
        if not separate and item.category == "weapon" and item.side in WEAPON_HAND:
            bones.add(WEAPON_HAND[item.side]["grip_socket_bone"])
        matches = [
            i for i, piece in enumerate(pieces)
            if i not in used and piece["bone"] in bones
            and (not separate or piece.get("equipment_id") == item.equipment_id)
        ]
        if not matches:
            issues.append(f"No measured attachment for {item.equipment_id} at {item.socket}. "
                          "Build the prop separately and verify its D9 socket.")
            continue
        if len(matches) != 1:
            issues.append(f"{len(matches)} possible pieces for {item.equipment_id} at {item.socket}. "
                          "Make the prop separately so its entire surface can be verified.")
        used.add(matches[0])
        for action, values in measured["actions"].items():
            bends = values["pieces"]
            if item.category == "weapon" and TWO_HANDS.search(item.description):
                gap = values.get("second_hand_gap_lower_bound_h", {}).get(item.equipment_id)
                if gap is None or not np.isfinite(gap) or gap > 0.01:
                    issues.append(f"{item.equipment_id} lacks a close second hand during {action}. "
                                  "Refit the supporting hand to the handle.")
            # The fused finder can split a single weapon into several pieces.
            if any(i >= len(bends) or not np.isfinite(bends[i]) or bends[i] > RIGID_LIMIT for i in matches):
                issues.append(f"{item.equipment_id} has missing or excessive bending during {action}. "
                              "Bind it rigidly and rebuild D9.")
    return issues


def measure(path: Path, frames: int = 24, *, carried: bool = True, attachments: list[dict] | None = None) -> dict:
    """The delivered file's actions measured: {actions: {name: {stretch, pieces}}, pieces, worst_stretch, worst_piece}."""
    asset = Delivered(path)
    edges = np.concatenate([asset.triangles[:, [0, 1]], asset.triangles[:, [1, 2]], asset.triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    rest_length = np.linalg.norm(asset.rest[edges[:, 0]] - asset.rest[edges[:, 1]], axis=1)
    edges, rest_length = edges[rest_length > 1e-6], rest_length[rest_length > 1e-6]
    issues = []
    if attachments:
        pieces, issues = _attachment_masks(asset, attachments)
    else:
        pieces = _carried_masks(asset) if carried else []
    report = {"actions": {}, "pieces": [{"bone": p["bone"], "kind": p["kind"], "vertices": len(p["vertices"])} for p in pieces]}
    if attachments:
        report["attachment_issues"] = issues
        for entry, piece in zip(report["pieces"], pieces):
            entry["equipment_id"] = piece["equipment_id"]
    for action in asset.actions:
        posed = asset.frames(action, frames)
        length = np.linalg.norm(posed[:, edges[:, 0]] - posed[:, edges[:, 1]], axis=2)
        stretch = float((length > STRETCH * rest_length).mean(axis=1).max())
        bends = [max(rigid_residual(asset.rest[p["vertices"]], frame[p["vertices"]]) for frame in posed) for p in pieces]
        report["actions"][action] = {"stretch": round(stretch, 5), "pieces": [round(b, 5) for b in bends]}
        if attachments:
            gaps = []
            for piece in pieces:
                # Distance to the carrier's bounds is a lower bound on separation.
                # A positive gap proves separation; zero alone cannot prove contact.
                support = posed[:, piece["support"]]
                grip = posed[:, piece["witness"]]
                nearest = np.clip(grip, support.min(axis=1), support.max(axis=1))
                gap = float(np.linalg.norm(grip - nearest, axis=1).max() / piece["height"])
                gaps.append(round(gap, 6))
                # Allow the shield standoff in attach_props.py and 1% socket tolerance.
                allowed = 0.045 if piece["kind"] == "mounted" else 0.01
                if not np.isfinite(gap) or gap > allowed:
                    issues.append(f"{piece['equipment_id']} grip outside {piece['bone']} by {gap:.2%} of height "
                                  f"during {action}. Refit the grip and check the arm weights.")
                if "second_hand" in piece:
                    other = posed[:, piece["second_hand"]]
                    shape = posed[:, piece["vertices"]]
                    nearest = np.clip(shape, other.min(axis=1)[:, None], other.max(axis=1)[:, None])
                    secondary = np.linalg.norm(shape - nearest, axis=2).min(axis=1).max() / piece["height"]
                    report["actions"][action].setdefault("second_hand_gap_lower_bound_h", {})[
                        piece["equipment_id"]
                    ] = round(float(secondary), 6)
            report["actions"][action]["grip_gap_lower_bound_h"] = gaps
    report["worst_stretch"] = max((a["stretch"] for a in report["actions"].values()), default=0.0)
    report["worst_piece"] = max((b for a in report["actions"].values() for b in a["pieces"]), default=None)
    return report
