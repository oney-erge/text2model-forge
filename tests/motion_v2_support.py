"""Tiny synthetic caches for the T2 v2 tests (no CLIP, no GPU): a manifest-style cache with prompt token states."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.features import CHANNELS, SKELETON_CHANNELS  # noqa: E402

WINDOW = 12
TOKENS = 6          # stored token length (the longest prompt's)


def tree(parents: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(hop-distance matrix, depth) of a skeleton given as parent indices (root: -1)."""
    count = len(parents)
    depth = np.zeros(count, dtype=np.int64)
    for joint in range(count):
        k = joint
        while parents[k] >= 0:
            depth[joint] += 1
            k = parents[k]
    graph = np.full((count, count), count, dtype=np.int64)
    neighbours = [[] for _ in range(count)]
    for joint, parent in enumerate(parents):
        if parent >= 0:
            neighbours[joint].append(parent)
            neighbours[parent].append(joint)
    for start in range(count):
        graph[start, start] = 0
        frontier = [start]
        while frontier:
            following = []
            for node in frontier:
                for other in neighbours[node]:
                    if graph[start, other] > graph[start, node] + 1:
                        graph[start, other] = graph[start, node] + 1
                        following.append(other)
            frontier = following
    return graph, depth


def spider(legs: int, segments: int, toes: int) -> list[int]:
    """Parents of a root (0) with a spine joint (1) and a head (2), and ``legs`` limbs of ``segments`` joints that each
    end in ``toes`` end effectors: ``1 + 2 + legs * (segments + toes)`` joints."""
    parents = [-1, 0, 1]
    for _ in range(legs):
        parent = 0
        for _ in range(segments):
            parents.append(parent)
            parent = len(parents) - 1
        parents += [parent] * toes
    return parents


def write_cache(path: Path, *, parents: list[int], clips: list[dict], seed: int = 0) -> Path:
    """A manifest cache of ``clips`` (each: split, family, loop, caption) on one skeleton, with token states.

    Per-clip motion is random but fixed; the root's position channels carry a family-specific offset so the family
    statistics differ."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    graph, depth = tree(parents)
    joints = len(parents)
    skeleton = rng.normal(size=(joints, SKELETON_CHANNELS)).astype(np.float32)
    skeleton[:, 6] = depth / 16.0                     # as skeleton_features stores it (depth over 16)
    np.savez(path / "skel_a.npz", skeleton=skeleton, graph=graph.astype(np.int16),
             names=np.array([f"joint {i}" for i in range(joints)]))
    entries = []
    for n, spec in enumerate(clips):
        features = rng.normal(size=(WINDOW, joints, CHANNELS)).astype(np.float32)
        features[:, 0, 6:9] += spec.get("root_offset", 0.0)
        np.save(path / f"clip_{n}.npy", features)
        entries.append({"clip": f"c{n}", "file": f"clip_{n}.npy", "skeleton": "a", "frames": WINDOW, "split": spec["split"],
                        "caption": spec["caption"], "paraphrases": [], "family": spec.get("family"),
                        "loop": spec.get("loop", False), "persona_captions": list(spec.get("persona_captions", [])),
                        **{k: spec[k] for k in ("style_token", "performance_id", "style") if k in spec}})
    captions = sorted({c["caption"] for c in clips} | {p for c in clips for p in c.get("persona_captions", [])})
    index = {"split_source": "manifest", "window": WINDOW, "clips": entries,
             "skeletons": {"a": {"file": "skel_a.npz", "joints": joints}},
             "licence": {"use": "research", "sources": {"test": "synthetic"}}}
    (path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    np.savez(path / "captions.npz", texts=np.array(captions), embeddings=rng.normal(size=(len(captions), 512)).astype(np.float32))
    np.savez(path / "joint_names.npz", texts=np.array([f"joint {i}" for i in range(joints)]),
             embeddings=rng.normal(size=(joints, 512)).astype(np.float32))
    np.save(path / "caption_tokens.npy", rng.normal(size=(len(captions), TOKENS, 512)).astype(np.float16))
    np.save(path / "caption_token_lengths.npy", np.array([3 + i % 3 for i in range(len(captions))]))
    return path
