"""Secondary motion: cloth, rods, spring chains and jiggle, driven by the skeleton (plan §4 J).

* Cloth and rods are particle systems solved with small-step XPBD (Macklin et al. 2019). Distance
  constraints on mesh edges keep stretch inside the material's band; constraints across each
  interior edge give bending stiffness; pinned vertices follow the skin they are attached to (so
  the seam never tears); particles are pushed out of body capsules, but never further than they
  already were at rest.
* Spring chains (hair, tassels, ears) act on joint transforms, the way game spring bones do, so
  the skinned mesh follows them. Jiggle parts (pouches, belly) lag their parent joint on a damped spring.

Deterministic, NumPy only. Constraints are projected Gauss-Seidel style in colour classes: a
greedy edge colouring makes every class vertex-disjoint, so each class is applied at once without
averaging, which converges far faster than Jacobi on large sheets.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .capsules import Capsules
from .contracts import ArticulationSpec
from .metrics import mesh_edges

GRAVITY = np.array([0.0, 0.0, -9.81])


@dataclass
class SoftBody:
    part_id: str
    vertices: np.ndarray          # (n,) indices into the mesh
    rest: np.ndarray              # (n, 3)
    edges: np.ndarray             # (m, 2) local
    edge_length: np.ndarray       # (m,)
    bends: np.ndarray             # (k, 2) local
    bend_length: np.ndarray       # (k,)
    inverse_mass: np.ndarray      # (n,) zero for pinned
    pinned: np.ndarray            # (n,) bool
    pin_joint: np.ndarray         # (n,) spec joint index each pinned vertex follows when no skin target is given
    stretch_compliance: float     # relative: a projection removes 1 / (1 + r) of the error
    bend_compliance: float
    damping: float
    margin: float
    edge_colours: list[np.ndarray] | None = None
    bend_colours: list[np.ndarray] | None = None
    tether_anchor: np.ndarray | None = None   # (n,) local index of the nearest pinned particle along the sheet
    tether_length: np.ndarray | None = None   # (n,) rest geodesic distance to it
    collide: bool = True


def tethers(rest: np.ndarray, edges: np.ndarray, pinned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Long-range attachments (Kim, Chentanez and Muller-Fischer 2012): nearest pin by rest geodesic distance.

    A particle may never be farther from that pin than this distance, which stops hanging cloth
    from sagging however few solver iterations run.
    """
    import heapq

    count = len(rest)
    lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    for (a, b), length in zip(edges.tolist(), lengths.tolist()):
        neighbours[a].append((b, length))
        neighbours[b].append((a, length))
    distance = np.full(count, np.inf)
    anchor = -np.ones(count, dtype=np.int64)
    heap = []
    for p in np.flatnonzero(pinned).tolist():
        distance[p] = 0.0
        anchor[p] = p
        heap.append((0.0, p))
    heapq.heapify(heap)
    while heap:
        d, node = heapq.heappop(heap)
        if d > distance[node]:
            continue
        for other, length in neighbours[node]:
            candidate = d + length
            if candidate < distance[other]:
                distance[other] = candidate
                anchor[other] = anchor[node]
                heapq.heappush(heap, (candidate, other))
    unreachable = anchor < 0
    if unreachable.any() and pinned.any():
        pins = np.flatnonzero(pinned)
        nearest = pins[np.argmin(np.linalg.norm(rest[unreachable, None] - rest[pins][None], axis=2), axis=1)]
        anchor[unreachable] = nearest
        distance[unreachable] = np.linalg.norm(rest[unreachable] - rest[nearest], axis=1)
    return anchor, distance


def colour_pairs(pairs: np.ndarray, vertex_count: int) -> list[np.ndarray]:
    """Greedy colouring of constraint pairs into vertex-disjoint classes."""
    used: list[set[int]] = [set() for _ in range(vertex_count)]
    colour = np.empty(len(pairs), dtype=np.int64)
    for k, (a, b) in enumerate(pairs.tolist()):
        taken = used[a] | used[b]
        c = 0
        while c in taken:
            c += 1
        colour[k] = c
        used[a].add(c)
        used[b].add(c)
    return [np.flatnonzero(colour == c) for c in range(int(colour.max()) + 1)] if len(pairs) else []


def _vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    result = np.zeros(len(vertices))
    for column in range(3):
        np.add.at(result, faces[:, column], area / 3.0)
    return result


def build_soft_body(part_id: str, behaviour, rest_vertices: np.ndarray, faces: np.ndarray, mask: np.ndarray,
                    pin_mask: np.ndarray | None, spec: ArticulationSpec, rest_world: np.ndarray) -> SoftBody:
    """Particles, constraints and pins for a cloth or rod part.

    Without a recorded pin region, vertices within 6% of the part's extent of the nearest pin
    joint are pinned (a rod pins at its anchor end).
    """
    index = np.flatnonzero(mask)
    if len(index) < 3:
        raise ValueError(f"part {part_id} has too few vertices to simulate")
    local = -np.ones(len(rest_vertices), dtype=np.int64)
    local[index] = np.arange(len(index))
    region_local = local[faces[mask[faces].all(axis=1)]]
    rest = rest_vertices[index].astype(np.float64)
    edges = mesh_edges(region_local)
    edge_length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    pair_map: dict[tuple[int, int], list[int]] = {}
    for f in region_local.tolist():
        for a, b, c in ((f[0], f[1], f[2]), (f[1], f[2], f[0]), (f[2], f[0], f[1])):
            pair_map.setdefault((min(a, b), max(a, b)), []).append(c)
    bends = np.array([opposite[:2] for opposite in pair_map.values() if len(opposite) >= 2], dtype=np.int64).reshape(-1, 2)
    bend_length = np.linalg.norm(rest[bends[:, 0]] - rest[bends[:, 1]], axis=1) if len(bends) else np.zeros(0)

    joint_index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    kind = behaviour.behaviour
    pin_ids = list(behaviour.pin_joint_ids) if kind == "cloth" else [behaviour.anchor_joint_id]
    pin_joints = np.array([joint_index[j] for j in pin_ids], dtype=int)
    anchors = rest_world[pin_joints, :3, 3]
    if pin_mask is not None and np.any(np.asarray(pin_mask)[index]):
        pinned = np.asarray(pin_mask, bool)[index]
    else:
        distance = np.linalg.norm(rest[:, None] - anchors[None], axis=2).min(axis=1)
        extent = float(np.ptp(rest, axis=0).max()) or 1.0
        pinned = distance <= distance.min() + 0.06 * extent
    nearest = np.argmin(np.linalg.norm(rest[:, None] - anchors[None], axis=2), axis=1)
    pin_joint = np.where(pinned, pin_joints[nearest], -1)

    if kind == "cloth":
        areas = _vertex_areas(rest, region_local)
        mass = np.maximum(areas * behaviour.density_kg_m2 / 2.0, 1e-9)
        stretch, bend = behaviour.stretch, behaviour.bend
        margin = behaviour.collision_margin_m
    else:
        length = float(np.ptp(rest, axis=0).max()) or 1.0
        mass = np.full(len(rest), behaviour.density_kg_m * length / len(rest))
        stretch, bend = 0.002, behaviour.bend
        margin = 0.005
    inverse_mass = np.where(pinned, 0.0, 1.0 / mass)
    # Relative compliance: a projection removes 1 / (1 + r) of a constraint's error, so the 0..1
    # material settings mean the same at any mesh resolution, mass scale or time step.
    stretch_compliance = float(stretch) * 10.0
    bend_compliance = (1.0 - float(bend)) ** 2 * 8.0 + 0.2
    return SoftBody(part_id=part_id, vertices=index, rest=rest, edges=edges, edge_length=edge_length, bends=bends,
                    bend_length=bend_length, inverse_mass=inverse_mass, pinned=pinned, pin_joint=pin_joint,
                    stretch_compliance=stretch_compliance, bend_compliance=bend_compliance,
                    damping=float(behaviour.damping), margin=float(margin),
                    edge_colours=colour_pairs(edges, len(rest)), bend_colours=colour_pairs(bends, len(rest)),
                    **dict(zip(("tether_anchor", "tether_length"), tethers(rest, edges, pinned) if pinned.any() else (None, None))))


def _project_coloured(x: np.ndarray, w: np.ndarray, pairs: np.ndarray, length: np.ndarray, colours: list[np.ndarray],
                      relative: float) -> np.ndarray:
    for members in colours:
        i, j = pairs[members, 0], pairs[members, 1]
        d = x[j] - x[i]
        current = np.linalg.norm(d, axis=1)
        normal = d / np.maximum(current, 1e-12)[:, None]
        denominator = (w[i] + w[j]) * (1.0 + relative)
        scale = np.where(denominator > 0, (current - length[members]) / np.maximum(denominator, 1e-30), 0.0)
        x[i] += (w[i] * scale)[:, None] * normal
        x[j] -= (w[j] * scale)[:, None] * normal
    return x


def push_out(x: np.ndarray, free: np.ndarray, a: np.ndarray, b: np.ndarray, radius: np.ndarray, margin: float,
             allowance: np.ndarray) -> np.ndarray:
    """Push free particles out of capsules, but never past how deep they already were at rest."""
    if not len(radius) or not free.any():
        return x
    points = x[free]
    ab = b - a
    denom = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(axis=2) / denom[None], 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    offset = points[:, None, :] - closest
    distance = np.linalg.norm(offset, axis=2)
    depth = radius[None] + margin - distance - allowance
    worst = np.argmax(depth, axis=1)
    rows = np.arange(len(points))
    push = depth[rows, worst]
    inside = push > 0
    if inside.any():
        direction = offset[rows, worst] / np.maximum(distance[rows, worst], 1e-9)[:, None]
        x[free] = points + np.where(inside[:, None], direction * push[:, None], 0.0)
    return x


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    h = (source - mu_s).T @ (target - mu_t)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, d]) @ u.T
    return rotation, mu_t - rotation @ mu_s


def simulate_soft_bodies(bodies: list[SoftBody], world: np.ndarray, rest_world: np.ndarray, fps: float, *,
                         capsules: Capsules | None = None, substeps: int = 24, iterations: int = 2,
                         settle_seconds: float = 0.3, pin_targets: dict[str, np.ndarray] | None = None,
                         tether_slack: float = 0.02,
                         excluded_capsule_joints: dict[str, set[int]] | None = None,
                         external_acceleration: dict[str, np.ndarray] | None = None,
                         surface_projectors: dict[str, Callable[[np.ndarray, np.ndarray, int, float], np.ndarray]] | None = None) -> dict[str, np.ndarray]:
    """Simulate each soft body through the clip; returns part_id -> (T, n, 3) positions.

    ``pin_targets[part_id]`` is (T, pinned, 3), normally the skinned positions of the pinned
    vertices; without it pins follow their nearest pin joint rigidly.
    Each external acceleration is a world-space vector in m/s² at every substep boundary,
    shaped ((T - 1) * substeps + 1, 3). During initial settling the first value is held.
    Optional surface projectors constrain free positions against the moving geometry at each substep.
    """
    frames = world.shape[0]
    skin = world @ np.linalg.inv(rest_world)[None]
    dt = 1.0 / (fps * substeps)
    results: dict[str, np.ndarray] = {}
    for body in bodies:
        pinned = body.pinned
        free = ~pinned
        acceleration = (external_acceleration or {}).get(body.part_id)
        if acceleration is not None:
            acceleration = np.asarray(acceleration, dtype=float)
            if acceleration.shape != ((frames - 1) * substeps + 1, 3) or not np.isfinite(acceleration).all():
                raise ValueError(f"invalid external acceleration for {body.part_id}")
        if pin_targets and body.part_id in pin_targets:
            track = np.asarray(pin_targets[body.part_id], dtype=np.float64)
        else:
            m = skin[:, body.pin_joint[pinned]]
            track = np.einsum("tnij,nj->tni", m[..., :3, :3], body.rest[pinned]) + m[..., :3, 3]
        if capsules is not None and len(capsules):
            excluded = (excluded_capsule_joints or {}).get(body.part_id, set())
            keep = np.array([c for c in range(len(capsules))
                             if capsules.joint_index[c] not in excluded and capsules.child_index[c] not in excluded], dtype=int)
        else:
            keep = np.zeros(0, dtype=int)
        positions = world[..., :3, 3]
        rest_positions = rest_world[:, :3, 3]

        def capsule_ends(frame: int, s: float) -> tuple[np.ndarray, np.ndarray]:
            nxt = min(frame + 1, frames - 1)
            p = positions[frame] * (1 - s) + positions[nxt] * s
            return p[capsules.joint_index[keep]], p[capsules.child_index[keep]]

        allowance = np.zeros((int(free.sum()), len(keep)))
        if len(keep):
            a_rest, b_rest = rest_positions[capsules.joint_index[keep]], rest_positions[capsules.child_index[keep]]
            points = body.rest[free]
            ab = b_rest - a_rest
            t = np.clip(((points[:, None] - a_rest[None]) * ab[None]).sum(axis=2) / np.maximum((ab * ab).sum(axis=1), 1e-12)[None], 0, 1)
            gap = np.linalg.norm(points[:, None] - (a_rest[None] + t[..., None] * ab[None]), axis=2)
            allowance = np.maximum(capsules.radius[keep][None] + body.margin - gap, 0.0)
        # Start in the rest shape carried rigidly by the pinned region's frame-0 placement.
        if pinned.sum() >= 3:
            rotation, translation = _kabsch(body.rest[pinned], track[0])
            x = body.rest @ rotation.T + translation
        else:
            x = body.rest + (track[0].mean(axis=0) - body.rest[pinned].mean(axis=0) if pinned.any() else 0.0)
        v = np.zeros_like(x)
        trajectory = np.empty((frames, len(x), 3))
        decay = (1.0 - body.damping) ** (dt * 30.0)
        edge_colours = body.edge_colours if body.edge_colours is not None else colour_pairs(body.edges, len(x))
        bend_colours = body.bend_colours if body.bend_colours is not None else colour_pairs(body.bends, len(x))

        projector = (surface_projectors or {}).get(body.part_id)

        def step(x: np.ndarray, v: np.ndarray, target: np.ndarray, a: np.ndarray | None, b: np.ndarray | None,
                 frame: int, fraction: float, projector=projector):
            previous = x.copy()
            force = GRAVITY
            if acceleration is not None:
                i = frame * substeps + round(fraction * substeps)
                force = GRAVITY + .5 * (acceleration[max(i - 1, 0)] + acceleration[i])
            v[free] += force * dt
            x[free] += v[free] * dt
            x[pinned] = target
            for _ in range(iterations):
                x = _project_coloured(x, body.inverse_mass, body.edges, body.edge_length, edge_colours,
                                      body.stretch_compliance)
                x = _project_coloured(x, body.inverse_mass, body.bends, body.bend_length, bend_colours,
                                      body.bend_compliance)
                if projector:
                    x = projector(x, free, frame, fraction)
            x[pinned] = target
            if body.tether_anchor is not None:
                offset = x - x[body.tether_anchor]
                length = np.linalg.norm(offset, axis=1)
                limit = body.tether_length * (1.0 + tether_slack)
                over = length > limit
                if over.any():
                    x[over] = x[body.tether_anchor[over]] + offset[over] * (limit[over] / length[over])[:, None]
            if a is not None and body.collide:
                x = push_out(x, free, a, b, capsules.radius[keep], body.margin, allowance)
            if projector:
                x = projector(x, free, frame, fraction)
            return x, (x - previous) / dt * decay

        a0, b0 = capsule_ends(0, 0.0) if len(keep) else (None, None)
        for _ in range(int(settle_seconds * fps * substeps)):
            x, v = step(x, v, track[0], a0, b0, 0, 0.0)
        trajectory[0] = x
        for frame in range(frames - 1):
            for s in range(1, substeps + 1):
                fraction = s / substeps
                a, b = capsule_ends(frame, fraction) if len(keep) else (None, None)
                x, v = step(x, v, track[frame] * (1 - fraction) + track[frame + 1] * fraction, a, b, frame, fraction)
            trajectory[frame + 1] = x
        results[body.part_id] = trajectory
    return results


# ---------------------------------------------------------------------------------------------
# Joint-level secondary motion


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * k @ k
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _descendants(spec: ArticulationSpec, joint_id: str) -> list[int]:
    children = spec.children()
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    out, stack = [], list(children[joint_id])
    while stack:
        current = stack.pop()
        out.append(index[current])
        stack.extend(children[current])
    return out


def _apply_world_delta(world_frame: np.ndarray, spec: ArticulationSpec, joint_id: str, delta: np.ndarray,
                       index: dict[str, int]) -> None:
    """Pre-multiply a world-space transform about the joint's origin into it and its descendants."""
    i = index[joint_id]
    pivot = world_frame[i, :3, 3].copy()
    move = np.eye(4)
    move[:3, :3] = delta[:3, :3]
    move[:3, 3] = pivot - delta[:3, :3] @ pivot + delta[:3, 3]
    for j in [i, *_descendants(spec, joint_id)]:
        world_frame[j] = move @ world_frame[j]


def secondary_joint_motion(spec: ArticulationSpec, world: np.ndarray, rest_world: np.ndarray, fps: float, *,
                           substeps: int = 4) -> np.ndarray:
    """Apply spring-chain behaviours to joint transforms; returns a new (T, J, 4, 4)."""
    world = world.copy()
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    children = spec.children()
    frames = world.shape[0]
    dt = 1.0 / (fps * substeps)
    for part in spec.parts:
        b = part.behaviour
        if b is None:
            continue
        if b.behaviour == "spring_chain":
            chain = [j for j in b.joint_ids if j in index]
            tails: list[np.ndarray] = []
            lengths: list[float] = []
            for joint_id in chain:
                kids = children[joint_id]
                if kids:
                    tail = rest_world[index[kids[0]], :3, 3]
                else:
                    parent = spec.joint(joint_id).parent_id
                    direction = rest_world[index[joint_id], :3, 3] - (rest_world[index[parent], :3, 3] if parent else 0)
                    tail = rest_world[index[joint_id], :3, 3] + direction
                tails.append(tail)
                lengths.append(float(np.linalg.norm(tail - rest_world[index[joint_id], :3, 3])))
            state = None
            velocity = None
            for t in range(frames):
                frame = world[t]
                if state is None:
                    state = [frame[index[j]] @ np.linalg.inv(rest_world[index[j]]) @ np.append(tail, 1.0) for j, tail in zip(chain, tails)]
                    state = [s[:3] for s in state]
                    velocity = [np.zeros(3) for _ in chain]
                for _ in range(substeps):
                    for k, joint_id in enumerate(chain):
                        i = index[joint_id]
                        head = frame[i, :3, 3]
                        kinematic = (frame[i] @ np.linalg.inv(rest_world[i]) @ np.append(tails[k], 1.0))[:3]
                        force = (kinematic - state[k]) * (20.0 + 400.0 * b.stiffness) + GRAVITY * b.gravity
                        velocity[k] = velocity[k] * (1.0 - b.drag) ** (dt * 30) + force * dt
                        candidate = state[k] + velocity[k] * dt
                        direction = candidate - head
                        state[k] = head + direction / max(np.linalg.norm(direction), 1e-9) * lengths[k]
                for k, joint_id in enumerate(chain):
                    i = index[joint_id]
                    head = frame[i, :3, 3]
                    kinematic = (frame[i] @ np.linalg.inv(rest_world[i]) @ np.append(tails[k], 1.0))[:3]
                    rotation = _rotation_between(kinematic - head, state[k] - head)
                    delta = np.eye(4)
                    delta[:3, :3] = rotation
                    _apply_world_delta(frame, spec, joint_id, delta, index)
    return world


def jiggle_offsets(anchor: np.ndarray, fps: float, behaviour, *, substeps: int = 4) -> np.ndarray:
    """(T, 3) damped-spring lag of a jiggle part behind its parent joint's world position."""
    anchor = np.asarray(anchor, dtype=np.float64)
    dt = 1.0 / (fps * substeps)
    offset = np.zeros(3)
    velocity = np.zeros(3)
    result = np.zeros_like(anchor)
    k = 30.0 + 300.0 * behaviour.stiffness
    for t in range(1, len(anchor)):
        acceleration = (anchor[t] - 2 * anchor[t - 1] + anchor[max(t - 2, 0)]) * fps * fps
        for _ in range(substeps):
            force = -k * offset - acceleration
            velocity = velocity * (1.0 - behaviour.damping) ** (dt * 30) + force * dt
            offset = offset + velocity * dt
            length = np.linalg.norm(offset)
            if length > behaviour.max_offset_m:
                offset *= behaviour.max_offset_m / length
                velocity *= 0.5
        result[t] = offset
    return result
