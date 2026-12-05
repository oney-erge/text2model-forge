"""Assemble the arrays the GLB exporter (resources/adapters/articulation_export_glb.py) writes.

Base joints keep their per-frame world transforms; simulated parts are baked into extra bones
(``bake.bake_part``) whose weights replace those parts' rows; rigid props stay one-hot on their
sockets. Everything an engine needs is then ordinary skinning and keyframes.
"""
from __future__ import annotations

import numpy as np

from .bake import BakedPart, bake_part
from .compose import Binding
from .contracts import ArticulationSpec
from .metrics import AnimatedAsset


def bake_soft_parts(asset: AnimatedAsset, *, bones: dict[str, int] | None = None) -> list[BakedPart]:
    baked = []
    for part in asset.spec.parts:
        b = part.behaviour
        if b is None or b.behaviour not in {"cloth", "rod", "jiggle"} or part.part_id not in asset.part_masks:
            continue
        mask = np.asarray(asset.part_masks[part.part_id], bool)
        ids = np.flatnonzero(mask)
        parent = b.pin_joint_ids[0] if b.behaviour == "cloth" else b.anchor_joint_id if b.behaviour == "rod" else b.parent_joint_id
        count = (bones or {}).get(part.part_id, 12 if b.behaviour == "cloth" else 8 if b.behaviour == "rod" else 1)
        baked.append(bake_part(part.part_id, asset.rest_vertices[ids], asset.frames[:, ids], ids, parent,
                               bones=max(count, 2) if b.behaviour != "jiggle" else 2))
    return baked


def rig_arrays(spec: ArticulationSpec, asset: AnimatedAsset, binding: Binding, baked: list[BakedPart]) -> dict:
    names = [j.joint_id for j in spec.joints]
    index = {n: i for i, n in enumerate(names)}
    parents = [index[j.parent_id] if j.parent_id else -1 for j in spec.joints]
    heads = asset.rest_world[:, :3, 3].copy()
    world = asset.world.copy()
    weight_index = binding.index.copy()
    weights = binding.weights.copy()
    k = max(weight_index.shape[1], max((b.weight_index.shape[1] for b in baked), default=0))
    if weight_index.shape[1] < k:
        pad = k - weight_index.shape[1]
        weight_index = np.concatenate([weight_index, np.zeros((len(weight_index), pad), int)], axis=1)
        weights = np.concatenate([weights, np.zeros((len(weights), pad))], axis=1)
    for part in baked:
        offset = len(names)
        names += part.bone_names
        parents += [index[part.parent_joint]] * len(part.bone_names)
        heads = np.concatenate([heads, part.rest_heads])
        world = np.concatenate([world, part.world], axis=1)
        rows = np.zeros((len(part.vertex_ids), k), int)
        values = np.zeros((len(part.vertex_ids), k))
        rows[:, :part.weight_index.shape[1]] = part.weight_index + offset
        values[:, :part.weights.shape[1]] = part.weights
        weight_index[part.vertex_ids] = rows
        weights[part.vertex_ids] = values
    return {"joint_names": np.array(names), "parents": np.array(parents), "heads": heads, "world": world,
            "weight_index": weight_index, "weights": weights, "vertices": asset.rest_vertices, "faces": asset.faces,
            "fps": np.array(asset.fps)}
