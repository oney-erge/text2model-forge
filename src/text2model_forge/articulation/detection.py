"""Detect the anatomy: triangulate 2D keypoints and grow a curve skeleton (plan §4 G).

* ``triangulate`` turns per-view keypoints (from any detector: whole-body, hand or animal pose
  models) into 3D points with confidence-weighted DLT and RANSAC over views, reporting the
  reprojection error and inliers.
* ``keypoints_to_landmarks`` maps a detector's named keypoints onto the skeleton vocabulary so
  ``skeletons.fit_template`` and ``joint_fit.centre_joints`` can finish the rig.
* ``reeb_skeleton`` is the template-free fallback for unknown creatures: geodesic distance from a
  root vertex, cut into level sets, connected components per level become nodes, adjacent levels
  link them. Branch tips are limbs, tails, wings or heads for the Labeller to name.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .metrics import mesh_edges

# COCO-WholeBody body keypoints (first 17) and the 21-point hand layout, mapped onto the vocabulary.
COCO_BODY = {5: "upper_arm_l", 6: "upper_arm_r", 7: "lower_arm_l", 8: "lower_arm_r", 9: "hand_l", 10: "hand_r",
             11: "thigh_l", 12: "thigh_r", 13: "calf_l", 14: "calf_r", 15: "foot_l", 16: "foot_r", 0: "head"}
HAND_21 = {1: "thumb_01", 2: "thumb_02", 3: "thumb_03", 5: "index_01", 6: "index_02", 7: "index_03", 9: "middle_01",
           10: "middle_02", 11: "middle_03", 13: "ring_01", 14: "ring_02", 15: "ring_03", 17: "pinky_01", 18: "pinky_02",
           19: "pinky_03", 0: "hand"}


@dataclass
class Observation:
    projection: np.ndarray   # (3, 4)
    pixel: np.ndarray        # (2,)
    confidence: float


def _dlt(observations: list[Observation]) -> np.ndarray:
    rows = []
    for o in observations:
        p = o.projection
        w = max(o.confidence, 1e-6)
        rows.append(w * (o.pixel[0] * p[2] - p[0]))
        rows.append(w * (o.pixel[1] * p[2] - p[1]))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    x = vt[-1]
    return x[:3] / x[3] if abs(x[3]) > 1e-12 else x[:3]


def _reprojection(point: np.ndarray, o: Observation) -> float:
    projected = o.projection @ np.append(point, 1.0)
    if projected[2] <= 1e-12:
        return float("inf")
    return float(np.linalg.norm(projected[:2] / projected[2] - o.pixel))


def triangulate(observations: list[Observation], *, threshold_px: float = 8.0, min_confidence: float = 0.2) -> dict | None:
    """RANSAC over pairs of views, then a weighted DLT on the inliers."""
    usable = [o for o in observations if o.confidence >= min_confidence]
    if len(usable) < 2:
        return None
    best: list[Observation] = []
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            point = _dlt([usable[i], usable[j]])
            inliers = [o for o in usable if _reprojection(point, o) <= threshold_px]
            if len(inliers) > len(best) or (len(inliers) == len(best) and best and
                                            sum(o.confidence for o in inliers) > sum(o.confidence for o in best)):
                best = inliers
    if len(best) < 2:
        return None
    point = _dlt(best)
    errors = [_reprojection(point, o) for o in best]
    confidence = float(np.mean([o.confidence for o in best]) * len(best) / len(usable))
    return {"point": point, "inliers": len(best), "views": len(usable), "mean_error_px": float(np.mean(errors)),
            "confidence": confidence}


def keypoints_to_landmarks(per_view: list[tuple[np.ndarray, np.ndarray, np.ndarray]], *, layout: str = "coco_body",
                           side: str | None = None, threshold_px: float = 8.0) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """per_view: (projection (3,4), keypoints (K,2), confidences (K,)) for every view.

    Returns vocabulary landmarks and their confidences. For a hand layout pass ``side``.
    """
    mapping = COCO_BODY if layout == "coco_body" else HAND_21
    landmarks, confidences = {}, {}
    for index, name in mapping.items():
        if layout != "coco_body":
            name = f"{name}_{side}"
        observations = [Observation(p, k[index], float(c[index])) for p, k, c in per_view if index < len(k)]
        result = triangulate(observations, threshold_px=threshold_px)
        if result is not None:
            landmarks[name] = result["point"]
            confidences[name] = result["confidence"]
    if layout == "coco_body" and "thigh_l" in landmarks and "thigh_r" in landmarks:
        landmarks["pelvis"] = (landmarks["thigh_l"] + landmarks["thigh_r"]) / 2
        confidences["pelvis"] = min(confidences["thigh_l"], confidences["thigh_r"])
    return landmarks, confidences


def geodesic_from(vertices: np.ndarray, edges: np.ndarray, sources: list[int]) -> np.ndarray:
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(len(vertices))]
    for (a, b), length in zip(edges.tolist(), lengths.tolist()):
        neighbours[a].append((b, length))
        neighbours[b].append((a, length))
    distance = np.full(len(vertices), np.inf)
    heap = []
    for s in sources:
        distance[s] = 0.0
        heap.append((0.0, s))
    heapq.heapify(heap)
    while heap:
        d, node = heapq.heappop(heap)
        if d > distance[node]:
            continue
        for other, length in neighbours[node]:
            if d + length < distance[other]:
                distance[other] = d + length
                heapq.heappush(heap, (d + length, other))
    return distance


def bridge_components(vertices: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Add one edge from every disconnected piece to the growing main piece (nearest vertex pair).

    Generated meshes often have floating pieces and stylised bodies are sometimes separate shells;
    without bridges geodesic distance never leaves the first piece.
    """
    from ..learn.autolabel import components

    faces_like = np.column_stack([edges, edges[:, 1]])
    labels = components(faces_like, len(vertices))
    pieces = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    pieces.sort(key=len, reverse=True)
    main = pieces[0]
    extra = []
    for piece in pieces[1:]:
        sample_main = main if len(main) <= 4000 else main[np.linspace(0, len(main) - 1, 4000).astype(int)]
        sample_piece = piece if len(piece) <= 400 else piece[np.linspace(0, len(piece) - 1, 400).astype(int)]
        d = np.linalg.norm(vertices[sample_piece][:, None] - vertices[sample_main][None], axis=2)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        extra.append((int(sample_piece[a]), int(sample_main[b])))
        main = np.concatenate([main, piece])
    return np.concatenate([edges, np.asarray(extra, dtype=np.int64).reshape(-1, 2)]) if extra else edges


def reeb_skeleton(vertices: np.ndarray, faces: np.ndarray, *, root: int | None = None, levels: int = 24) -> dict:
    """Curve skeleton from geodesic level sets. Returns nodes (positions), parent links and branch tips.

    ``root`` defaults to the vertex nearest the centroid of the largest cross-section's middle,
    approximated by the vertex closest to the mesh centroid.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    edges = bridge_components(vertices, mesh_edges(np.asarray(faces, dtype=np.int64)))
    if root is None:
        root = int(np.argmin(np.linalg.norm(vertices - vertices.mean(axis=0), axis=1)))
    distance = geodesic_from(vertices, edges, [root])
    finite = np.isfinite(distance)
    top = float(distance[finite].max()) or 1.0
    band = np.minimum((distance / top * levels).astype(np.int64), levels - 1)
    band[~finite] = -1
    parent = np.arange(len(vertices))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    same = edges[(band[edges[:, 0]] == band[edges[:, 1]]) & (band[edges[:, 0]] >= 0)]
    for a, b in same.tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(vertices))])
    node_of_root: dict[int, int] = {}
    nodes, node_band, members = [], [], []
    for vertex in np.flatnonzero(band >= 0):
        r = int(roots[vertex])
        if r not in node_of_root:
            node_of_root[r] = len(nodes)
            nodes.append([])
            node_band.append(int(band[vertex]))
        nodes[node_of_root[r]].append(int(vertex))
    positions = np.array([vertices[m].mean(axis=0) for m in nodes])
    links: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    cross = edges[(band[edges[:, 0]] != band[edges[:, 1]]) & (band[edges[:, 0]] >= 0) & (band[edges[:, 1]] >= 0)]
    for a, b in cross.tolist():
        na, nb = node_of_root[int(roots[a])], node_of_root[int(roots[b])]
        links[na].add(nb)
        links[nb].add(na)
    node_parent = -np.ones(len(nodes), dtype=np.int64)
    for i in range(len(nodes)):
        lower = [n for n in links[i] if node_band[n] < node_band[i]]
        if lower:
            node_parent[i] = min(lower, key=lambda n: np.linalg.norm(positions[n] - positions[i]))
    children = {i: [c for c in range(len(nodes)) if node_parent[c] == i] for i in range(len(nodes))}
    tips = [i for i in range(len(nodes)) if not children[i] and node_band[i] > 0]
    del members
    return {"positions": positions, "parents": node_parent, "bands": np.asarray(node_band), "tips": tips,
            "sizes": np.array([len(m) for m in nodes]), "root_vertex": root}


def branches(skeleton: dict) -> list[dict]:
    """Summaries of each root-to-tip branch, for the Labeller (length and direction from the root)."""
    positions, parents = skeleton["positions"], skeleton["parents"]
    root_nodes = [i for i in range(len(parents)) if parents[i] < 0]
    origin = positions[root_nodes].mean(axis=0) if root_nodes else positions.mean(axis=0)
    result = []
    for number, tip in enumerate(skeleton["tips"]):
        path = [tip]
        while parents[path[-1]] >= 0:
            path.append(int(parents[path[-1]]))
        length = float(np.sum(np.linalg.norm(np.diff(positions[path], axis=0), axis=1)))
        direction = positions[tip] - origin
        direction = direction / max(np.linalg.norm(direction), 1e-12)
        result.append({"branch": number, "tip": tip, "nodes": len(path), "length": round(length, 4),
                       "direction": [round(float(x), 3) for x in direction]})
    return result
