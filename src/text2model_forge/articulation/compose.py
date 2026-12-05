"""Bind a typed asset and evaluate a clip on it: skin, sockets, physics (plan §4 steps 3-5).

Animation drives only the skeleton. Skin follows weights; rigid parts follow exactly one socket
joint (so a sword cannot bend whatever the motion does); cloth and rods are simulated; spring
chains move their bones; jiggle parts lag their parent. The result is an ``AnimatedAsset`` that
F3 measures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .capsules import Capsules, fit_capsules, segment_distance
from .contracts import ArticulationSpec
from .metrics import AnimatedAsset, RIGID_BEHAVIOURS, mesh_edges
from .motion import MotionClip, clip_world, dense_to_sparse, lbs, rest_world
from .physics import build_soft_body, jiggle_offsets, secondary_joint_motion, simulate_soft_bodies


@dataclass
class Binding:
    """Sparse skin weights in spec joint order."""

    index: np.ndarray      # (N, K) spec joint indices
    weights: np.ndarray    # (N, K) rows sum to one

    @classmethod
    def from_dense(cls, spec: ArticulationSpec, weights: np.ndarray, joint_ids: list[str], k: int = 4) -> "Binding":
        order = {j.joint_id: i for i, j in enumerate(spec.joints)}
        missing = [j for j in joint_ids if j not in order]
        if missing:
            raise ValueError(f"weights name joints the rig does not have: {missing[:5]}")
        local, values = dense_to_sparse(weights, k)
        mapping = np.array([order[j] for j in joint_ids])
        return cls(index=mapping[local], weights=values)

    def dense(self, joint_count: int) -> np.ndarray:
        result = np.zeros((len(self.index), joint_count))
        np.add.at(result, (np.repeat(np.arange(len(self.index)), self.index.shape[1]), self.index.ravel()), self.weights.ravel())
        return result


def proximity_weights(spec: ArticulationSpec, rest_world_t: np.ndarray, vertices: np.ndarray, *, k: int = 4,
                      falloff: float = 6.0) -> np.ndarray:
    """Dense fallback weights from distance to bone segments (used only for skin regions).

    Each bone segment belongs to its parent joint (the joint that rotates it). Weights decay as
    exp(-falloff * d / d_min) relative to the nearest segment, keeping the k largest.
    """
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    positions = rest_world_t[:, :3, 3]
    starts, ends, owners = [], [], []
    children = spec.children()
    for joint in spec.joints:
        i = index[joint.joint_id]
        kids = children[joint.joint_id]
        if kids:
            for kid in kids:
                starts.append(positions[i])
                ends.append(positions[index[kid]])
                owners.append(i)
        else:
            starts.append(positions[i])
            ends.append(positions[i])
            owners.append(i)
    a, b, owner = np.asarray(starts), np.asarray(ends), np.asarray(owners)
    vertices = np.asarray(vertices, dtype=np.float64)
    result = np.zeros((len(vertices), len(spec.joints)))
    for start in range(0, len(vertices), 4000):
        block = vertices[start:start + 4000]
        d = segment_distance(block, a, b)
        nearest = d.min(axis=1, keepdims=True)
        score = np.exp(-falloff * (d - nearest) / np.maximum(nearest, 1e-4))
        per_joint = np.zeros((len(block), len(spec.joints)))
        for column, joint in enumerate(owner):
            per_joint[:, joint] = np.maximum(per_joint[:, joint], score[:, column])
        top = np.argsort(-per_joint, axis=1)[:, :k]
        capped = np.zeros_like(per_joint)
        np.put_along_axis(capped, top, np.take_along_axis(per_joint, top, axis=1), axis=1)
        result[start:start + len(block)] = capped / capped.sum(axis=1, keepdims=True)
    return result


def _nearest(points: np.ndarray, candidates: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Index into ``candidates`` of each point's nearest candidate, and the distance."""
    index = np.empty(len(points), dtype=np.int64)
    distance = np.empty(len(points))
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        d = np.linalg.norm(block[:, None, :] - candidates[None, :, :], axis=2)
        index[start:start + chunk] = d.argmin(axis=1)
        distance[start:start + chunk] = d.min(axis=1)
    return index, distance


def _near_region(points: np.ndarray, region: np.ndarray, margin: float) -> np.ndarray:
    low, high = region.min(axis=0) - margin, region.max(axis=0) + margin
    return np.all((points >= low) & (points <= high), axis=1)


def typed_binding(spec: ArticulationSpec, rest_vertices: np.ndarray, faces: np.ndarray,
                  part_masks: dict[str, np.ndarray], initial: np.ndarray | None = None, *,
                  smooth_iterations: int = 10, k: int = 4, collar_fraction: float = 0.025) -> Binding:
    """Weights that respect the Behaviour Sheet.

    Rigid parts are one-hot to their owner. Cloth and rod vertices copy the weights of the nearest
    skin vertex, so their pinned seam moves exactly with the skin it is attached to (physics moves
    the rest). Skin is diffused only across skin edges, limited to a part's allowed joints when it
    declares them, and skin within ``collar_fraction`` of the body height of a rigid prop blends
    toward the prop's socket so the grip seam does not stretch.
    """
    from .binding import bind_weights

    joints = len(spec.joints)
    order = {j.joint_id: i for i, j in enumerate(spec.joints)}
    world = rest_world(spec)
    weights = proximity_weights(spec, world, rest_vertices, k=k) if initial is None else np.asarray(initial, dtype=np.float64)
    if weights.shape != (len(rest_vertices), joints):
        raise ValueError("initial weights must be vertex-by-joint in spec order")
    owners = -np.ones(len(rest_vertices), dtype=np.int64)
    allowed = np.ones((len(rest_vertices), joints), dtype=bool)
    soft = np.zeros(len(rest_vertices), dtype=bool)
    rest_vertices = np.asarray(rest_vertices, dtype=np.float64)
    for part in spec.parts:
        mask = part_masks.get(part.part_id)
        if mask is None:
            continue
        mask = np.asarray(mask, bool)
        b = part.behaviour
        kind = b.behaviour if b is not None else {"rigid": "rigid_mounted", "deformable": "skin", "fixed": "static"}[part.kind]
        owner = spec.part_owner(part)
        if kind in RIGID_BEHAVIOURS and owner is not None:
            owners[mask] = order[owner]
        elif kind in {"cloth", "rod"}:
            soft[mask] = True
        elif kind == "jiggle":
            owners[mask] = order[b.parent_joint_id]
        elif kind == "static":
            root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
            owners[mask] = root
        elif kind == "skin" and b is not None and b.allowed_joint_ids:
            allowed[mask] = False
            allowed[np.ix_(np.flatnonzero(mask), [order[j] for j in b.allowed_joint_ids])] = True
        elif kind == "spring_chain":
            allowed[mask] = False
            allowed[np.ix_(np.flatnonzero(mask), [order[j] for j in [b.root_joint_id, *b.joint_ids]])] = True
    # Make sure every vertex has an allowed nonzero starting weight.
    starting = np.where(allowed, weights, 0.0)
    empty = starting.sum(axis=1) <= 0
    if empty.any():
        fallback = proximity_weights(spec, world, np.asarray(rest_vertices)[empty], k=joints)
        starting[empty] = np.where(allowed[empty], fallback, 0.0) + 1e-9 * allowed[empty]
    rigid = owners >= 0
    allowed[rigid] = False
    allowed[rigid, owners[rigid]] = True
    starting[rigid] = 0.0
    starting[rigid, owners[rigid]] = 1.0
    # Diffuse only across skin-to-skin edges so weights never bleed between body and props.
    edges = mesh_edges(np.asarray(faces, dtype=np.int64))
    skin_edges = edges[~(rigid | soft)[edges].any(axis=1)]
    dense = bind_weights(starting, skin_edges, owners, allowed_influences=allowed,
                         iterations=smooth_iterations, maximum_influences=k)
    skin = ~(rigid | soft)
    height = float(np.ptp(rest_vertices, axis=0).max()) or 1.0
    # Cloth and rods: copy the nearest skin vertex's weights (the seam follows the skin).
    for part in spec.parts:
        mask = part_masks.get(part.part_id)
        if mask is None or part.behaviour is None or part.behaviour.behaviour not in {"cloth", "rod"}:
            continue
        mask = np.asarray(mask, bool)
        candidates = np.flatnonzero(skin & _near_region(rest_vertices, rest_vertices[mask], 0.1 * height))
        if not len(candidates):
            candidates = np.flatnonzero(skin)
        nearest, _ = _nearest(rest_vertices[mask], rest_vertices[candidates])
        copied = dense[candidates[nearest]].copy()
        # The seam may follow only its declared pin or anchor joints, never a swinging limb nearby.
        b = part.behaviour
        pins = [order[j] for j in (b.pin_joint_ids if b.behaviour == "cloth" else [b.anchor_joint_id])]
        restricted = np.zeros_like(copied)
        restricted[:, pins] = copied[:, pins]
        total = restricted.sum(axis=1, keepdims=True)
        anchors = world[pins, :3, 3]
        fallback = np.argmin(np.linalg.norm(rest_vertices[mask][:, None] - anchors[None], axis=2), axis=1)
        empty = total[:, 0] <= 1e-6
        restricted[empty] = 0.0
        restricted[np.flatnonzero(empty), np.asarray(pins)[fallback[empty]]] = 1.0
        total = restricted.sum(axis=1, keepdims=True)
        dense[np.flatnonzero(mask)] = restricted / total
    # Grip collars: skin near a rigid prop blends toward its socket.
    collar = collar_fraction * height
    for part in spec.parts:
        mask = part_masks.get(part.part_id)
        owner = spec.part_owner(part)
        if mask is None or owner is None or collar <= 0:
            continue
        mask = np.asarray(mask, bool)
        near = np.flatnonzero(skin & _near_region(rest_vertices, rest_vertices[mask], collar))
        if not len(near):
            continue
        _, distance = _nearest(rest_vertices[near], rest_vertices[mask])
        blend = np.clip(1.0 - distance / collar, 0.0, 1.0)[:, None]
        onehot = np.zeros((len(near), joints))
        onehot[:, order[owner]] = 1.0
        dense[near] = (1 - blend) * dense[near] + blend * onehot
    order_ids = [j.joint_id for j in spec.joints]
    return Binding.from_dense(spec, dense, order_ids, k=k)


def animate(spec: ArticulationSpec, rest_vertices: np.ndarray, faces: np.ndarray, binding: Binding, clip: MotionClip, *,
            part_masks: dict[str, np.ndarray] | None = None, pin_masks: dict[str, np.ndarray] | None = None,
            physics: bool = True, capsules: Capsules | None = None, substeps: int = 24) -> AnimatedAsset:
    """Evaluate a clip on the typed asset and return it ready for F3."""
    rest_vertices = np.asarray(rest_vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    part_masks = {k: np.asarray(v, bool) for k, v in (part_masks or {}).items()}
    pin_masks = {k: np.asarray(v, bool) for k, v in (pin_masks or {}).items()}
    rest = rest_world(spec)
    world = clip_world(spec, clip)
    if physics:
        world = secondary_joint_motion(spec, world, rest, clip.fps)
    frames = lbs(rest_vertices, binding.index, binding.weights, rest, world)
    bind_pose = lbs(rest_vertices, binding.index, binding.weights, rest, rest[None])[0]
    order = {j.joint_id: i for i, j in enumerate(spec.joints)}
    skin = world @ np.linalg.inv(rest)[None]
    body = np.ones(len(rest_vertices), dtype=bool)
    soft = []
    excluded: dict[str, set[int]] = {}
    for part in spec.parts:
        mask = part_masks.get(part.part_id)
        if mask is None:
            continue
        b = part.behaviour
        kind = b.behaviour if b is not None else None
        owner = spec.part_owner(part)
        if (kind in RIGID_BEHAVIOURS or (b is None and part.kind == "rigid")) and owner is not None:
            m = skin[:, order[owner]]
            frames[:, mask] = np.einsum("tij,nj->tni", m[:, :3, :3], rest_vertices[mask]) + m[:, None, :3, 3]
            body &= ~mask
        elif kind in {"cloth", "rod"}:
            body &= ~mask
            if physics:
                soft.append(build_soft_body(part.part_id, b, rest_vertices, faces, mask, pin_masks.get(part.part_id), spec, rest))
                refs = list(b.pin_joint_ids) if kind == "cloth" else [b.anchor_joint_id]
                excluded[part.part_id] = {order[r] for r in refs} | {order[spec.joint(r).parent_id] for r in refs if spec.joint(r).parent_id}
        elif kind == "jiggle" and physics:
            parent = order[b.parent_joint_id]
            offsets = jiggle_offsets(world[:, parent, :3, 3], clip.fps, b)
            frames[:, mask] += offsets[:, None, :]
    if soft:
        if capsules is None:
            capsules = fit_capsules(spec, rest, rest_vertices[body])
        targets = {b.part_id: frames[:, b.vertices[b.pinned]].copy() for b in soft}
        simulated = simulate_soft_bodies(soft, world, rest, clip.fps, capsules=capsules, substeps=substeps,
                                         excluded_capsule_joints=excluded, pin_targets=targets)
        for body_part in soft:
            frames[:, body_part.vertices] = simulated[body_part.part_id]
        pin_targets = {b.part_id: (b.vertices[b.pinned], targets[b.part_id]) for b in soft}
    else:
        pin_targets = {}
    return AnimatedAsset(spec=spec, rest_vertices=rest_vertices, faces=faces, frames=frames, world=world, rest_world=rest,
                         fps=clip.fps, part_masks=part_masks, pin_masks=pin_masks, bind_vertices=bind_pose,
                         contacts=clip.contacts, contact_ids=list(clip.contact_ids), pin_targets=pin_targets)
