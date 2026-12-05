"""Part Behaviour Sheet: the property values each part of an articulated asset declares.

Game engines describe an animated asset as a skinned body plus props on sockets, simulated
garments and secondary chains. This module records the same declarations for Forge (plan §4,
"Any asset, any motion", F1). A behaviour says *what moves a part*; a material preset supplies
physical defaults. Every number is bounded, so a model may choose a behaviour and scale a
property only inside these bounds. Geometry confirmation (``confirm_part``) can only confirm a
declaration or mark it unknown; it never turns a contradiction into a pass.
"""
from __future__ import annotations

import hashlib
import math
from typing import Annotated, Literal, Union

import numpy as np
from pydantic import Field, model_validator

from ..schemas import StrictModel

Vector3 = tuple[float, float, float]


def _finite(values) -> bool:
    return all(math.isfinite(float(value)) for value in values)


class SkinBehaviour(StrictModel):
    """Deformed by weighted bones (body, face)."""

    behaviour: Literal["skin"] = "skin"
    allowed_joint_ids: list[str] = Field(default_factory=list, max_length=256)
    detail: Literal["L1", "L2", "L3"] = "L2"
    preserve_volume: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)


class RigidHeldBehaviour(StrictModel):
    """A prop held in a hand: one owner (the hand socket), never deformed (sword, hammer, staff)."""

    behaviour: Literal["rigid_held"] = "rigid_held"
    socket_joint_id: str = Field(min_length=1)
    grip_point: Vector3
    grip_axis: Vector3
    contact_finger_ids: list[str] = Field(default_factory=list, max_length=32)
    mass_kg: float = Field(default=1.0, gt=0, le=500, allow_inf_nan=False)

    @model_validator(mode="after")
    def unit_axis(self) -> "RigidHeldBehaviour":
        if not _finite((*self.grip_point, *self.grip_axis)):
            raise ValueError("grip point and axis must be finite")
        if not math.isclose(sum(v * v for v in self.grip_axis), 1.0, abs_tol=1e-4):
            raise ValueError("grip axis must be a unit vector")
        return self


class RigidMountedBehaviour(StrictModel):
    """A rigid part fixed to a body joint (shield on a forearm, helmet, pauldron)."""

    behaviour: Literal["rigid_mounted"] = "rigid_mounted"
    socket_joint_id: str = Field(min_length=1)
    offset: Vector3 = (0.0, 0.0, 0.0)
    clearance_m: float = Field(default=0.01, ge=0, le=0.5, allow_inf_nan=False)
    mass_kg: float = Field(default=1.0, gt=0, le=500, allow_inf_nan=False)


class RigidJointedBehaviour(StrictModel):
    """A rigid part on its own hinge or slider (visor, chest lid, jaw)."""

    behaviour: Literal["rigid_jointed"] = "rigid_jointed"
    joint_id: str = Field(min_length=1)
    damping: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)


class ClothBehaviour(StrictModel):
    """Simulated sheet pinned to the skeleton (cape, robe, banner, skirt)."""

    behaviour: Literal["cloth"] = "cloth"
    pin_joint_ids: list[str] = Field(min_length=1, max_length=16)
    pin_region_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    stretch: float = Field(default=0.01, ge=0, le=0.2, allow_inf_nan=False)
    bend: float = Field(default=0.15, ge=0, le=1, allow_inf_nan=False)
    damping: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    density_kg_m2: float = Field(default=0.3, gt=0, le=5, allow_inf_nan=False)
    collide_with: list[str] = Field(default_factory=list, max_length=64)
    collision_margin_m: float = Field(default=0.01, ge=0, le=0.2, allow_inf_nan=False)


class RodBehaviour(StrictModel):
    """Simulated strand anchored at one end (whip, rope, chain)."""

    behaviour: Literal["rod"] = "rod"
    anchor_joint_id: str = Field(min_length=1)
    anchor_end: Literal["start", "end"] = "start"
    segments: int = Field(default=16, ge=2, le=128)
    bend: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)
    twist: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)
    density_kg_m: float = Field(default=0.1, gt=0, le=10, allow_inf_nan=False)
    damping: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)


class SpringChainBehaviour(StrictModel):
    """A simulated bone chain (hair, tassels, ears, antennae)."""

    behaviour: Literal["spring_chain"] = "spring_chain"
    root_joint_id: str = Field(min_length=1)
    joint_ids: list[str] = Field(min_length=1, max_length=64)
    stiffness: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    gravity: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)
    drag: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    collision_radius_m: float = Field(default=0.02, ge=0, le=0.5, allow_inf_nan=False)


class JiggleBehaviour(StrictModel):
    """A damped spring offset on a parent joint (belly, pouches)."""

    behaviour: Literal["jiggle"] = "jiggle"
    parent_joint_id: str = Field(min_length=1)
    stiffness: float = Field(default=0.6, ge=0.05, le=1, allow_inf_nan=False)
    damping: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    max_offset_m: float = Field(default=0.03, ge=0, le=0.5, allow_inf_nan=False)


class StaticBehaviour(StrictModel):
    """Nothing moves it (base, scenery)."""

    behaviour: Literal["static"] = "static"


Behaviour = Annotated[
    Union[
        SkinBehaviour, RigidHeldBehaviour, RigidMountedBehaviour, RigidJointedBehaviour, ClothBehaviour,
        RodBehaviour, SpringChainBehaviour, JiggleBehaviour, StaticBehaviour,
    ],
    Field(discriminator="behaviour"),
]

BEHAVIOUR_KINDS: tuple[str, ...] = (
    "skin", "rigid_held", "rigid_mounted", "rigid_jointed", "cloth", "rod", "spring_chain", "jiggle", "static",
)

# Part.kind each behaviour implies. Cloth, rods and chains deform; rigid parts have one owner.
BEHAVIOUR_PART_KIND: dict[str, str] = {
    "skin": "deformable", "rigid_held": "rigid", "rigid_mounted": "rigid", "rigid_jointed": "rigid",
    "cloth": "deformable", "rod": "deformable", "spring_chain": "deformable", "jiggle": "deformable",
    "static": "fixed",
}


def behaviour_joint_refs(behaviour) -> list[str]:
    """Every joint a behaviour names, so the contract can reject unknown joints."""
    kind = behaviour.behaviour
    if kind == "skin":
        return list(behaviour.allowed_joint_ids)
    if kind == "rigid_held":
        return [behaviour.socket_joint_id, *behaviour.contact_finger_ids]
    if kind == "rigid_mounted":
        return [behaviour.socket_joint_id]
    if kind == "rigid_jointed":
        return [behaviour.joint_id]
    if kind == "cloth":
        return list(behaviour.pin_joint_ids)
    if kind == "rod":
        return [behaviour.anchor_joint_id]
    if kind == "spring_chain":
        return [behaviour.root_joint_id, *behaviour.joint_ids]
    if kind == "jiggle":
        return [behaviour.parent_joint_id]
    return []


def behaviour_owner(behaviour) -> str | None:
    """The joint a rigid part follows, or None for deformable and static parts."""
    kind = behaviour.behaviour
    if kind in {"rigid_held", "rigid_mounted"}:
        return behaviour.socket_joint_id
    if kind == "rigid_jointed":
        return behaviour.joint_id
    return None


# ---------------------------------------------------------------------------------------------
# Material presets


class MaterialPreset(StrictModel):
    name: str
    kind: Literal["solid", "cloth", "strand", "tissue"]
    # kg/m^3 for solids and tissue, kg/m^2 for cloth, kg/m for strands.
    density: float = Field(gt=0, allow_inf_nan=False)
    youngs_modulus_pa: float = Field(gt=0, allow_inf_nan=False)
    stretch: float = Field(default=0.0, ge=0, le=0.2, allow_inf_nan=False)
    bend: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)
    damping: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)


def _preset(name, kind, density, modulus, stretch=0.0, bend=1.0, damping=0.05) -> MaterialPreset:
    return MaterialPreset(name=name, kind=kind, density=density, youngs_modulus_pa=modulus, stretch=stretch,
                          bend=bend, damping=damping)


# Engineering-handbook order-of-magnitude values; they set defaults, they are not measurements of an asset.
MATERIALS: dict[str, MaterialPreset] = {preset.name: preset for preset in (
    _preset("steel", "solid", 7850, 2.0e11),
    _preset("iron", "solid", 7870, 1.9e11),
    _preset("bronze", "solid", 8800, 1.1e11),
    _preset("gold", "solid", 19300, 7.9e10),
    _preset("silver", "solid", 10490, 8.3e10),
    _preset("wood", "solid", 600, 1.1e10),
    _preset("bone", "solid", 1900, 1.8e10),
    _preset("stone", "solid", 2600, 5.0e10),
    _preset("crystal", "solid", 2650, 7.0e10),
    _preset("plastic", "solid", 1200, 2.5e9),
    _preset("leather", "solid", 860, 1.0e8, bend=0.4),
    _preset("flesh", "tissue", 1050, 1.0e5),
    _preset("scale", "tissue", 1100, 1.0e7),
    _preset("membrane", "cloth", 0.4, 5.0e6, stretch=0.03, bend=0.05, damping=0.08),
    _preset("wool", "cloth", 0.3, 2.0e6, stretch=0.01, bend=0.15, damping=0.05),
    _preset("cotton", "cloth", 0.15, 5.0e6, stretch=0.008, bend=0.08, damping=0.05),
    _preset("linen", "cloth", 0.2, 8.0e6, stretch=0.006, bend=0.12, damping=0.05),
    _preset("silk", "cloth", 0.08, 1.0e7, stretch=0.004, bend=0.02, damping=0.03),
    _preset("canvas", "cloth", 0.4, 1.5e7, stretch=0.004, bend=0.3, damping=0.06),
    _preset("chainmail", "cloth", 8.0, 1.0e8, stretch=0.002, bend=0.05, damping=0.12),
    _preset("rope", "strand", 0.08, 1.0e9, stretch=0.01, bend=0.2, damping=0.06),
    _preset("chain", "strand", 1.2, 2.0e11, stretch=0.0, bend=0.02, damping=0.1),
    _preset("hair", "strand", 0.002, 3.0e9, stretch=0.0, bend=0.3, damping=0.2),
    _preset("fur", "strand", 0.004, 3.0e9, stretch=0.0, bend=0.5, damping=0.3),
)}


def material(name: str | None) -> MaterialPreset | None:
    return None if name is None else MATERIALS.get(name)


# ---------------------------------------------------------------------------------------------
# Region hashing and mass


def region_digest(mask: np.ndarray) -> str:
    """SHA-256 of a boolean vertex mask, so a part's region is bound to its declaration."""
    mask = np.asarray(mask)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("a region mask must be a one-dimensional boolean array")
    return hashlib.sha256(len(mask).to_bytes(8, "little") + np.packbits(mask).tobytes()).hexdigest()


def _region_faces(faces: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return faces[mask[faces].all(axis=1)]


def surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    if not len(faces):
        return 0.0
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def enclosed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Absolute signed volume of a face set; meaningful only for closed regions."""
    if not len(faces):
        return 0.0
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def estimate_mass(vertices: np.ndarray, faces: np.ndarray, mask: np.ndarray, preset: MaterialPreset) -> dict:
    """Mass from geometry and a material preset, with how it was estimated."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    region = _region_faces(faces, mask)
    area = surface_area(vertices, region)
    if preset.kind == "cloth":
        # A generated sheet is two-sided slab; half its area is one side.
        return {"mass_kg": float(preset.density * area / 2.0), "method": "areal density x half surface area"}
    if preset.kind == "strand":
        points = vertices[mask]
        length = float(np.ptp(points, axis=0).max()) if len(points) else 0.0
        return {"mass_kg": float(preset.density * length), "method": "linear density x extent"}
    volume = enclosed_volume(vertices, region)
    method = "density x enclosed volume"
    boundary = _boundary_edge_count(region)
    if boundary or volume <= 0:
        points = vertices[mask]
        extents = np.ptp(points, axis=0) if len(points) else np.zeros(3)
        volume = float(np.prod(extents) * 0.35)
        method = "density x 0.35 bounding box (region is not closed)"
    return {"mass_kg": float(preset.density * volume), "method": method}


def _boundary_edge_count(faces: np.ndarray) -> int:
    if not len(faces):
        return 0
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts == 1))


# ---------------------------------------------------------------------------------------------
# Geometry confirmation


class PartConfirmation(StrictModel):
    part_id: str
    behaviour: str
    status: Literal["confirmed", "unknown"]
    measurements: dict[str, float] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for column in range(3):
        np.add.at(normals, faces[:, column], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length > 0, length, 1.0)


def sheet_thickness(vertices: np.ndarray, normals: np.ndarray, *, sample: int = 3000, seed: int = 0) -> float:
    """Median distance from a vertex to the nearest vertex facing the other way.

    A thin slab has a near opposite-facing vertex everywhere; an open single-sided sheet has none,
    which reports zero thickness.
    """
    count = len(vertices)
    if count < 4:
        return 0.0
    rng = np.random.default_rng(seed)
    picks = rng.choice(count, size=min(sample, count), replace=False)
    points, directions = vertices[picks], normals[picks]
    best = np.full(len(picks), np.inf)
    for start in range(0, len(picks), 512):
        block = slice(start, start + 512)
        distance = np.linalg.norm(points[block, None, :] - points[None, :, :], axis=2)
        opposite = (directions[block] @ directions.T) < -0.3
        distance = np.where(opposite, distance, np.inf)
        best[block] = distance.min(axis=1)
    finite = best[np.isfinite(best)]
    if len(finite) < 0.25 * len(best):
        return 0.0
    return float(np.median(finite))


def _components(faces: np.ndarray, vertex_count: int) -> int:
    parent = np.arange(vertex_count)

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    used = np.zeros(vertex_count, dtype=bool)
    for a, b, c in faces:
        used[[a, b, c]] = True
        for x, y in ((a, b), (b, c)):
            rx, ry = find(int(x)), find(int(y))
            if rx != ry:
                parent[rx] = ry
    return len({find(int(i)) for i in np.flatnonzero(used)})


def _geodesic_length(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Two-sweep approximation of a region's longest surface path."""
    import heapq

    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    neighbours: dict[int, list[tuple[int, float]]] = {}
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    for (a, b), length in zip(edges.tolist(), lengths.tolist()):
        neighbours.setdefault(a, []).append((b, length))
        neighbours.setdefault(b, []).append((a, length))

    def farthest(start: int) -> tuple[int, float]:
        distance = {start: 0.0}
        heap = [(0.0, start)]
        while heap:
            d, node = heapq.heappop(heap)
            if d > distance.get(node, np.inf):
                continue
            for other, length in neighbours.get(node, ()):
                candidate = d + length
                if candidate < distance.get(other, np.inf):
                    distance[other] = candidate
                    heapq.heappush(heap, (candidate, other))
        node = max(distance, key=distance.get)
        return node, distance[node]

    if not neighbours:
        return 0.0
    first, _ = farthest(next(iter(neighbours)))
    _, length = farthest(first)
    return float(length)


def confirm_part(part_id: str, behaviour, vertices: np.ndarray, faces: np.ndarray, mask: np.ndarray, *,
                 joint_positions: dict[str, np.ndarray] | None = None, body_height: float | None = None,
                 pin_mask: np.ndarray | None = None, socket_surface: np.ndarray | None = None,
                 attach_surface: np.ndarray | None = None) -> PartConfirmation:
    """Check a declared behaviour against the part's geometry.

    ``joint_positions`` are rest-pose world positions. ``socket_surface`` (points of the skin the
    socket joint owns) and ``attach_surface`` (body points) let grips and pins be checked against
    the surface they touch rather than a joint buried inside the body. Returns ``unknown`` with
    reasons whenever the geometry contradicts the declaration or cannot be measured; it never
    reports a pass on doubt.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(vertices),):
        raise ValueError("part mask must have one entry per vertex")
    region = _region_faces(faces, mask)
    kind = behaviour.behaviour
    measurements: dict[str, float] = {"vertices": float(mask.sum()), "faces": float(len(region))}
    reasons: list[str] = []
    points = vertices[mask]
    if len(region) < 2 or len(points) < 4:
        return PartConfirmation(part_id=part_id, behaviour=kind, status="unknown", measurements=measurements,
                                reasons=["part has too little geometry to measure"])
    height = body_height or float(np.ptp(vertices, axis=0).max())
    joints = joint_positions or {}
    area = surface_area(vertices, region)
    measurements["area"] = area

    if kind == "cloth":
        local = {int(v): i for i, v in enumerate(np.flatnonzero(mask))}
        remapped = np.vectorize(local.get)(region)
        normals = vertex_normals(points, remapped)
        thickness = sheet_thickness(points, normals)
        extent = math.sqrt(max(area, 1e-12) / 2.0)
        measurements.update(thickness=thickness, extent=extent, thickness_ratio=thickness / extent)
        if thickness / extent > 0.12:
            reasons.append(f"not thin enough for cloth: thickness/extent {thickness / extent:.3f} > 0.12")
        pins = [joints[j] for j in behaviour.pin_joint_ids if j in joints]
        if len(pins) != len(behaviour.pin_joint_ids):
            reasons.append("a pin joint has no rest position")
        elif pin_mask is not None and np.any(pin_mask & mask) and attach_surface is not None and len(attach_surface):
            pinned = vertices[pin_mask & mask]
            sample = pinned[:: max(1, len(pinned) // 400)]
            gap = float(min(np.linalg.norm(attach_surface[i:i + 4000, None] - sample[None], axis=2).min()
                            for i in range(0, len(attach_surface), 4000)))
            measurements["pin_gap_to_body"] = gap
            if gap > 0.03 * height:
                reasons.append(f"pinned region is {gap:.3f} from the body surface (> 3% of height)")
        elif pin_mask is not None and np.any(pin_mask & mask):
            pinned = vertices[pin_mask & mask]
            gap = float(min(np.linalg.norm(pinned - pin, axis=1).min() for pin in pins))
            measurements["pin_gap"] = gap
            if gap > 0.35 * height:
                reasons.append(f"pinned region is {gap:.3f} from its pin joints (> 35% of height)")
        elif pin_mask is None:
            reasons.append("no pinned region recorded")
    elif kind == "rod":
        local = {int(v): i for i, v in enumerate(np.flatnonzero(mask))}
        remapped = np.vectorize(local.get)(region)
        length = _geodesic_length(points, remapped)
        radius = area / (2 * math.pi * max(length, 1e-9))
        measurements.update(length=length, radius=radius, slenderness=length / max(radius, 1e-9))
        if length / max(radius, 1e-9) < 12:
            reasons.append(f"not elongated enough for a rod: length/radius {length / max(radius, 1e-9):.1f} < 12")
    elif kind in {"rigid_held", "rigid_mounted", "rigid_jointed"}:
        local = {int(v): i for i, v in enumerate(np.flatnonzero(mask))}
        remapped = np.vectorize(local.get)(region)
        components = _components(remapped, len(points))
        measurements["components"] = float(components)
        if components != 1:
            reasons.append(f"rigid part is {components} separate pieces, not one")
        if kind == "rigid_held":
            socket = joints.get(behaviour.socket_joint_id)
            if socket is None:
                reasons.append("socket joint has no rest position")
            elif socket_surface is not None and len(socket_surface):
                gap = float(np.linalg.norm(socket_surface - np.asarray(behaviour.grip_point), axis=1).min())
                measurements["grip_to_hand_surface"] = gap
                if gap > 0.04 * height:
                    reasons.append(f"grip point is {gap:.3f} from the hand's surface (> 4% of height)")
            else:
                gap = float(np.linalg.norm(np.asarray(behaviour.grip_point) - socket))
                measurements["grip_to_socket"] = gap
                if gap > max(0.06 * height, 0.06):
                    reasons.append(f"grip point is {gap:.3f} from the hand socket")
                nearest = float(np.linalg.norm(points - np.asarray(behaviour.grip_point), axis=1).min())
                measurements["grip_to_surface"] = nearest
                if nearest > 0.05 * height:
                    reasons.append("grip point is not on the prop")
    elif kind == "spring_chain":
        missing = [j for j in [behaviour.root_joint_id, *behaviour.joint_ids] if joints and j not in joints]
        if missing:
            reasons.append(f"chain joints without rest positions: {missing}")
    elif kind == "jiggle":
        if joints and behaviour.parent_joint_id not in joints:
            reasons.append("jiggle parent joint has no rest position")
    status = "unknown" if reasons else "confirmed"
    return PartConfirmation(part_id=part_id, behaviour=kind, status=status, measurements=measurements, reasons=reasons)
