"""Behaviour labels read off rigged, animated assets, with no hand labelling (plan §4 T1 data).

For each connected component of the mesh (and each material group inside it):

* follows one bone with a zero rigid-fit residual over the asset's own clips -> rigid; held if
  that bone is a hand, mounted otherwise;
* driven by secondary chains (cape, hair, skirt, rope... bones outside the main skeleton) ->
  cloth when it is a thin sheet, rod when it is slender, spring chain otherwise;
* weights blended across joints of the main skeleton -> skin.

Joint names are normalised to the vocabulary (``skeletons.normalize_bone_name``); names the rules
cannot map are returned for the 9B to map as a text-only task.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..articulation.behaviour import sheet_thickness, surface_area, vertex_normals
from ..articulation.contracts import ArticulationSpec
from ..articulation.metrics import mesh_edges
from ..articulation.motion import MotionClip, clip_world, dense_to_sparse, lbs, rest_world
from ..articulation.skeletons import AUX_CHAIN, normalize_bone_name

BEHAVIOUR_CLASSES = ("skin", "rigid_held", "rigid_mounted", "rigid_jointed", "cloth", "rod", "spring_chain", "jiggle", "static")


@dataclass
class PartLabel:
    part_id: str
    behaviour: str
    vertices: int
    dominant_joint: str
    residual: float
    evidence: dict = field(default_factory=dict)


@dataclass
class AssetLabels:
    vertex_behaviour: np.ndarray            # (N,) index into BEHAVIOUR_CLASSES
    vertex_part: np.ndarray                 # (N,) part index
    parts: list[PartLabel]
    joint_semantics: dict[str, str | None]  # joint id -> vocabulary name (None: ask the 9B)
    unmapped_joints: list[str]


def components(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Connected-component id per vertex (isolated vertices get their own id)."""
    parent = np.arange(vertex_count)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in mesh_edges(np.asarray(faces, dtype=np.int64)).tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(vertex_count)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def _is_hand(semantic: str | None) -> bool:
    return bool(semantic) and (semantic.startswith("hand") or any(semantic.startswith(f) for f in
                                                                  ("thumb", "index", "middle", "ring", "pinky")))


def label_asset(spec: ArticulationSpec, vertices: np.ndarray, faces: np.ndarray, weights: np.ndarray,
                clips: list[MotionClip], *, material_ids: np.ndarray | None = None, rigid_tolerance: float = 0.003,
                min_vertices: int = 20, sample: int = 400, seed: int = 0) -> AssetLabels:
    """Label every vertex with a behaviour class and a part id."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(vertices), len(spec.joints)):
        raise ValueError("weights must be vertex-by-joint in spec order")
    semantics = {j.joint_id: (j.semantic or normalize_bone_name(j.joint_id)) for j in spec.joints}
    aux = {j.joint_id for j in spec.joints if AUX_CHAIN.search(j.joint_id)}
    unmapped = [j for j, s in semantics.items() if s is None and j not in aux]
    part_of = components(faces, len(vertices))
    if material_ids is not None:
        combined = part_of.astype(np.int64) * (int(np.max(material_ids)) + 1) + np.asarray(material_ids, dtype=np.int64)
        _, part_of = np.unique(combined, return_inverse=True)
    world0 = rest_world(spec)
    index, values = dense_to_sparse(np.where(weights.sum(axis=1, keepdims=True) > 0, weights, 1.0 / weights.shape[1]))
    rng = np.random.default_rng(seed)
    worlds = [clip_world(spec, clip) for clip in clips if clip.frames > 1]
    vertex_behaviour = np.zeros(len(vertices), dtype=np.int64)
    parts: list[PartLabel] = []
    names = [j.joint_id for j in spec.joints]
    for part in np.unique(part_of):
        members = np.flatnonzero(part_of == part)
        totals = weights[members].sum(axis=0)
        dominant = int(np.argmax(totals))
        share = float(totals[dominant] / max(totals.sum(), 1e-12))
        joint = names[dominant]
        residual = float("nan")
        if len(members) >= min_vertices and worlds:
            picks = members if len(members) <= sample else rng.choice(members, sample, replace=False)
            rest = vertices[picks]
            diagonal = float(np.linalg.norm(np.ptp(rest, axis=0))) or 1.0
            worst = 0.0
            for world in worlds:
                frames = world[:: max(1, world.shape[0] // 24)]
                posed = lbs(rest, index[picks], values[picks], world0, frames)
                for frame in posed:
                    a = rest - rest.mean(axis=0)
                    b = frame - frame.mean(axis=0)
                    u, _, vt = np.linalg.svd(a.T @ b)
                    d = np.sign(np.linalg.det(u @ vt))
                    rotation = u @ np.diag([1, 1, d]) @ vt
                    worst = max(worst, float(np.sqrt(np.mean(np.sum((a @ rotation - b) ** 2, axis=1)))) / diagonal)
            residual = worst
        driven_by_aux = sum(totals[names.index(a)] for a in aux) / max(totals.sum(), 1e-12) if aux else 0.0
        evidence = {"dominant_share": round(share, 4), "aux_share": round(float(driven_by_aux), 4)}
        if len(members) < min_vertices:
            behaviour = "skin"
            evidence["reason"] = "too small to classify"
        elif driven_by_aux > 0.5:
            region = faces[np.isin(faces, members).all(axis=1)]
            local = -np.ones(len(vertices), dtype=np.int64)
            local[members] = np.arange(len(members))
            area = surface_area(vertices, region)
            thickness = sheet_thickness(vertices[members], vertex_normals(vertices[members], local[region])) if len(region) else 0.0
            extent = float(np.sqrt(max(area, 1e-12) / 2))
            length = float(np.ptp(vertices[members], axis=0).max())
            radius = area / (2 * np.pi * max(length, 1e-9))
            evidence.update(thickness_ratio=round(thickness / max(extent, 1e-12), 4), slenderness=round(length / max(radius, 1e-9), 2))
            if thickness / max(extent, 1e-12) < 0.12:
                behaviour = "cloth"
            elif length / max(radius, 1e-9) > 12:
                behaviour = "rod"
            else:
                behaviour = "spring_chain"
        elif not np.isnan(residual) and residual < rigid_tolerance and share > 0.9:
            behaviour = "rigid_held" if _is_hand(semantics.get(joint)) else "rigid_mounted"
        else:
            behaviour = "skin"
        vertex_behaviour[members] = BEHAVIOUR_CLASSES.index(behaviour)
        parts.append(PartLabel(part_id=f"part_{int(part)}", behaviour=behaviour, vertices=int(len(members)),
                               dominant_joint=joint, residual=residual, evidence=evidence))
    return AssetLabels(vertex_behaviour=vertex_behaviour, vertex_part=part_of, parts=parts, joint_semantics=semantics,
                       unmapped_joints=unmapped)


def transfer_labels(source_vertices: np.ndarray, target_vertices: np.ndarray, labels: np.ndarray, *,
                    chunk: int = 2048) -> np.ndarray:
    """Nearest-point label transfer from an asset onto its fused statue (fusion augmentation)."""
    source = np.asarray(source_vertices, dtype=np.float64)
    target = np.asarray(target_vertices, dtype=np.float64)
    result = np.empty((len(target),) + np.asarray(labels).shape[1:], dtype=np.asarray(labels).dtype)
    cell = float(np.ptp(source, axis=0).max()) / 64 or 1.0
    keys = np.floor(source / cell).astype(np.int64)
    buckets: dict[tuple, list[int]] = {}
    for i, key in enumerate(map(tuple, keys)):
        buckets.setdefault(key, []).append(i)
    for start in range(0, len(target), chunk):
        block = target[start:start + chunk]
        for row, point in enumerate(block):
            base = np.floor(point / cell).astype(np.int64)
            candidates: list[int] = []
            radius = 1
            while not candidates and radius < 64:
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        for dz in range(-radius, radius + 1):
                            candidates.extend(buckets.get((base[0] + dx, base[1] + dy, base[2] + dz), ()))
                radius *= 2
            candidates_a = np.asarray(candidates)
            nearest = candidates_a[np.argmin(np.linalg.norm(source[candidates_a] - point, axis=1))]
            result[start + row] = labels[nearest]
    return result
