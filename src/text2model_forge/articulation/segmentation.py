"""Take a fused mesh apart: vote 2D part masks onto faces, then refine (plan §4 F, steps 2-3).

Any 2D segmenter (text-prompted masks such as "sword", "cape", "shield") produces label images for
calibrated views. Each face's centroid is projected into every view; a view votes only where the
face is visible (its depth matches the view's depth buffer within a tolerance). Votes are
accumulated per label, then a Potts-model smoothing (iterated conditional modes) over the face
adjacency graph cleans the boundaries, with weaker smoothing across sharp creases where parts
usually meet. Labels are only proposals: geometry confirmation and the Typer decide behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class View:
    projection: np.ndarray        # (3, 4) camera matrix: pixel ~ P @ [x, y, z, 1]
    labels: np.ndarray            # (H, W) int label image, -1 = background / unknown
    depth: np.ndarray | None = None   # (H, W) camera depth of the first surface, for visibility
    confidence: np.ndarray | None = None  # (H, W) optional per-pixel confidence


def face_centres_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return (a + b + c) / 3.0, normal


def face_adjacency(faces: np.ndarray) -> np.ndarray:
    """(E, 2) pairs of faces that share an edge."""
    edges: dict[tuple[int, int], int] = {}
    pairs = []
    for f, (a, b, c) in enumerate(np.asarray(faces).tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            if key in edges:
                pairs.append((edges[key], f))
            else:
                edges[key] = f
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def vote(vertices: np.ndarray, faces: np.ndarray, views: list[View], label_count: int, *,
         depth_tolerance: float = 0.01) -> np.ndarray:
    """(F, label_count) accumulated votes; invisible faces get none from that view."""
    centres, _ = face_centres_normals(np.asarray(vertices, float), np.asarray(faces, int))
    homogeneous = np.concatenate([centres, np.ones((len(centres), 1))], axis=1)
    scores = np.zeros((len(centres), label_count))
    extent = float(np.ptp(vertices, axis=0).max()) or 1.0
    for view in views:
        projected = homogeneous @ view.projection.T
        depth = projected[:, 2]
        pixel = projected[:, :2] / np.where(np.abs(depth[:, None]) > 1e-12, depth[:, None], 1e-12)
        h, w = view.labels.shape
        u = np.round(pixel[:, 0]).astype(int)
        v = np.round(pixel[:, 1]).astype(int)
        inside = (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rows = np.flatnonzero(inside)
        label = view.labels[v[rows], u[rows]]
        ok = label >= 0
        if view.depth is not None:
            ok &= np.abs(view.depth[v[rows], u[rows]] - depth[rows]) <= depth_tolerance * extent
        weight = view.confidence[v[rows], u[rows]] if view.confidence is not None else np.ones(len(rows))
        np.add.at(scores, (rows[ok], label[ok]), weight[ok])
    return scores


def refine(scores: np.ndarray, faces: np.ndarray, vertices: np.ndarray, *, smoothness: float = 0.6,
           crease_degrees: float = 50.0, iterations: int = 10, unknown_label: int = -1) -> np.ndarray:
    """Potts smoothing (ICM) of face labels; faces with no votes take their neighbours' labels."""
    adjacency = face_adjacency(faces)
    _, normals = face_centres_normals(np.asarray(vertices, float), np.asarray(faces, int))
    cos = np.sum(normals[adjacency[:, 0]] * normals[adjacency[:, 1]], axis=1)
    weight = np.where(cos < np.cos(np.radians(crease_degrees)), 0.25, 1.0) * smoothness
    totals = scores.sum(axis=1, keepdims=True)
    unary = np.where(totals > 0, scores / np.maximum(totals, 1e-12), 0.0)
    labels = np.where(totals[:, 0] > 0, unary.argmax(axis=1), unknown_label)
    count = scores.shape[1]
    for _ in range(iterations):
        neighbour = np.zeros_like(unary)
        valid = labels >= 0
        for a, b in ((0, 1), (1, 0)):
            src, dst = adjacency[:, a], adjacency[:, b]
            keep = valid[src]
            np.add.at(neighbour, (dst[keep], labels[src[keep]]), weight[keep])
        energy = unary + neighbour
        updated = np.where(energy.sum(axis=1) > 0, energy.argmax(axis=1), unknown_label)
        if np.array_equal(updated, labels):
            break
        labels = updated
    return labels.astype(np.int64) if count else labels


def faces_to_vertex_masks(labels: np.ndarray, faces: np.ndarray, vertex_count: int, label_count: int) -> dict[int, np.ndarray]:
    """Vertex masks per label: a vertex belongs to a label when most of its faces do."""
    counts = np.zeros((vertex_count, label_count + 1))
    shifted = labels + 1
    for column in range(3):
        np.add.at(counts, (faces[:, column], shifted), 1)
    majority = counts.argmax(axis=1) - 1
    return {label: majority == label for label in range(label_count)}
