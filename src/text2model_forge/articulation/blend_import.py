"""Load an exported rigged asset (articulation_blend_export.py) into the articulation kernel.

Bones become joints at their heads with world-aligned bind frames; known bone names get their
semantic vocabulary name and template limits; Blender pose matrices become per-joint delta
rotations and a root translation, so donor clips run through the same FK, physics and F3 as
every other motion source.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .contracts import ArticulationSpec, Joint
from .motion import MotionClip, matrix_to_quat
from .skeletons import FAMILIES, JointDef, normalize_bone_name, template


def _template_defs() -> dict[str, JointDef]:
    defs: dict[str, JointDef] = {}
    for family in FAMILIES:
        for d in template(family, "L3"):
            defs.setdefault(d.name, d)
    return defs


# Some rigs name each bone after the joint at its head (shoulder, elbow, wrist, hip, knee, ankle).
JOINT_NAMED = {"shoulder": "upper_arm", "elbow": "lower_arm", "wrist": "hand", "hip": "thigh", "knee": "calf",
               "ankle": "foot", "foot": "toe", "hand": None, "spine": "spine_01", "chest": "chest", "hips": "pelvis",
               "neck": "neck", "head": "head"}


def joint_named_overrides(names: list[str]) -> dict[str, str]:
    """Semantic names for a joint-named rig, or {} when the rig does not follow that convention."""
    lowered = {n.lower() for n in names}
    if not ({"elbow_l", "knee_l", "ankle_l", "wrist_l"} <= lowered or {"elbow.l", "knee.l", "ankle.l", "wrist.l"} <= lowered):
        return {}
    result: dict[str, str] = {}
    for name in names:
        base, _, side = name.lower().replace(".", "_").rpartition("_")
        if side in {"l", "r"} and base in JOINT_NAMED:
            semantic = JOINT_NAMED[base]
            result[name] = f"{semantic}_{side}" if semantic else f"{base}_end_{side}"
        elif name.lower() in JOINT_NAMED and JOINT_NAMED[name.lower()]:
            result[name] = JOINT_NAMED[name.lower()]
    return result


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def main_root_subset(parents: list[int], heads: np.ndarray) -> tuple[list[int], dict[int, int]]:
    """The bones under the rig's main root (the one with the largest subtree) and, for every other bone, the kept bone
    whose head is nearest. Some animal rigs carry IK controllers as extra roots (Quaternius's Animated Animal Pack:
    ``IKFrontLeg.L``, ``FF.L``, pole targets), which a single-rooted skeleton cannot hold."""
    children: list[list[int]] = [[] for _ in parents]
    for bone, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(bone)

    def subtree(root: int) -> list[int]:
        out, stack = [], [root]
        while stack:
            bone = stack.pop()
            out.append(bone)
            stack.extend(children[bone])
        return out

    roots = [b for b, p in enumerate(parents) if p < 0]
    main = max(roots, key=lambda r: (len(subtree(r)), -r))
    keep = sorted(subtree(main))
    kept = set(keep)
    nearest = {b: min(keep, key=lambda k: float(np.linalg.norm(heads[b] - heads[k])))
               for b in range(len(parents)) if b not in kept}
    return keep, nearest


def load_export(path: Path | str, *, family: str = "humanoid", forward: tuple[float, float, float] = (0.0, -1.0, 0.0),
                semantic_overrides: dict[str, str] | None = None, main_root_only: bool = False,
                drop_unweighted_leaves: bool = False) -> dict:
    """``main_root_only`` keeps only the bones under the main root (``main_root_subset``): the clips come from the baked
    chain, and each dropped controller's skin weights go to the nearest kept bone, so the mesh stays skinnable."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) if path.with_suffix(".json").exists() else {}
    names = [str(n) for n in data["bone_names"]]
    parents = [int(p) for p in data["bone_parents"]]
    heads = np.asarray(data["bone_heads"], dtype=np.float64)
    tails = np.asarray(data["bone_tails"], dtype=np.float64)
    rest = np.asarray(data["bone_rest"], dtype=np.float64)
    weights = np.asarray(data["weights"], dtype=np.float64)
    keep = list(range(len(names)))
    if main_root_only and sum(p < 0 for p in parents) > 1:
        keep, nearest = main_root_subset(parents, heads)
        folded = weights[:, keep].copy()
        for dropped, target in nearest.items():
            folded[:, keep.index(target)] += weights[:, dropped]
        weights = folded
        new_index = {old: new for new, old in enumerate(keep)}
        names = [names[b] for b in keep]
        parents = [new_index[parents[b]] if parents[b] >= 0 else -1 for b in keep]
        heads, tails, rest = heads[keep], tails[keep], rest[keep]
    if drop_unweighted_leaves:
        # Bones no vertex follows, with none below them that one does: IK pole targets and other helpers, which swing
        # through the floor and the body's own space (Quaternius's animals: PoleTarget.L/R under the root). A root no
        # vertex follows, with one child left, is a control bone too (the animals' "Body" drops 0.4 h below its rest
        # while the skinned "Back" walks): its child becomes the root, from its own world matrices.
        weighted = weights.sum(axis=0) > 1e-6
        children: dict[int, list[int]] = {b: [] for b in range(len(names))}
        for b, parent in enumerate(parents):
            if parent >= 0:
                children[parent].append(b)
        memo: dict[int, bool] = {}

        def carries(b: int) -> bool:
            if b not in memo:
                memo[b] = bool(weighted[b]) or any(carries(c) for c in children[b])
            return memo[b]
        sub = [b for b in range(len(names)) if parents[b] < 0 or carries(b)]
        while True:
            roots = [b for b in sub if parents[b] < 0 or parents[b] not in sub]
            below = [b for b in sub if parents[b] in roots]
            if len(roots) != 1 or weighted[roots[0]] or len(below) != 1:
                break
            sub.remove(roots[0])
        if len(sub) < len(names):
            new_index = {old: new for new, old in enumerate(sub)}
            keep = [keep[b] for b in sub]
            weights = weights[:, sub]
            names = [names[b] for b in sub]
            parents = [new_index[parents[b]] if parents[b] in new_index else -1 for b in sub]
            heads, tails, rest = heads[sub], tails[sub], rest[sub]
    defs = _template_defs()
    overrides = {**joint_named_overrides(names), **(semantic_overrides or {})}
    fwd = _unit(np.asarray(forward, dtype=np.float64))
    joints: list[Joint] = []
    semantics: dict[str, str | None] = {}
    for b, name in enumerate(names):
        semantic = overrides.get(name) or normalize_bone_name(name)
        semantics[name] = semantic
        d = defs.get(semantic) if semantic else None
        parent = parents[b]
        translation = heads[b] - (heads[parent] if parent >= 0 else 0.0)
        bone = _unit(tails[b] - heads[b])
        kwargs = dict(joint_id=name, parent_id=names[parent] if parent >= 0 else None,
                      translation=tuple(float(x) for x in translation), rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                      semantic=semantic, group=d.group if d else None, side=d.side if d else None,
                      description=(d.description if d else f"imported bone {name}")[:200],
                      confidence=0.8 if d else 0.4)
        if d is not None and d.kind == "revolute":
            if d.hinge == "lateral":
                axis = np.array([1.0, 0.0, 0.0])
            else:
                axis = _unit(np.cross(bone, fwd))
                if d.hinge == "knee":
                    axis = -axis
            kwargs.update(kind="revolute", axis=tuple(float(x) for x in axis), lower=math.radians(d.hinge_deg[0]),
                          upper=math.radians(d.hinge_deg[1]))
        else:
            swing = d.swing_deg if d else 120.0
            twist = d.twist_deg if d else (-90.0, 90.0)
            kwargs.update(kind="ball", axis=tuple(float(x) for x in bone), swing_limit=math.radians(max(swing, 0.5)),
                          twist_lower=math.radians(twist[0]), twist_upper=math.radians(twist[1]))
        joints.append(Joint(**kwargs))
    joints, sides_swapped = anatomical_sides(joints, heads, fwd, defs)
    if sides_swapped:
        semantics = {j.joint_id: j.semantic for j in joints}
    source = sidecar.get("source_sha256") or hashlib.sha256(path.read_bytes()).hexdigest()
    spec = ArticulationSpec(source_sha256=source, family=family, coordinate_system="right-handed z-up, blender world",
                            joints=joints)
    totals = weights.sum(axis=1, keepdims=True)
    weights = np.where(totals > 0, weights / np.where(totals > 0, totals, 1), 0.0)
    clips: dict[str, MotionClip] = {}
    fps = float(data["fps"]) if "fps" in data.files else 24.0
    for action in sidecar.get("actions", []):
        poses = np.asarray(data[action["key"]], dtype=np.float64)[:, keep]
        clips[action["name"]] = clip_from_poses(names, parents, rest, poses, fps=fps, name=action["name"],
                                                source=f"blend:{Path(sidecar.get('source', path)).name}")
    return {"spec": spec, "vertices": np.asarray(data["vertices"], dtype=np.float64),
            "faces": np.asarray(data["faces"], dtype=np.int64), "weights": weights, "clips": clips,
            "semantics": semantics, "fps": fps, "sidecar": sidecar, "sides_swapped": sides_swapped}


def anatomical_sides(joints: list[Joint], heads: np.ndarray, forward: np.ndarray,
                     defs: dict[str, JointDef] | None = None) -> tuple[list[Joint], bool]:
    """Semantics whose ``_l``/``_r`` match the body: left is ``up x forward`` (+X for a rig facing -Y).

    Bone names can name sides by screen position instead: Forge's short-biped rig calls its -X limbs ``*_l``
    while it faces -Y, a documented historical convention that the product's retargeter handles by rest-space
    side. Semantics are what the articulation and learning code read, so when the joints a name calls left sit
    on the body's right, every sided semantic swaps (``thigh_l`` <-> ``thigh_r``); joint ids stay as they are,
    because Blender and the product drive bones by name. Returns the joints and whether they were swapped.
    (Reviewer, 5 December: the D5 warrior came through here with its sides mirrored.)
    """
    defs = defs if defs is not None else _template_defs()
    left = _unit(np.cross(np.array([0.0, 0.0, 1.0]), _unit(np.asarray(forward, dtype=np.float64))))
    lateral = {j.semantic: float(np.asarray(heads[n]) @ left) for n, j in enumerate(joints) if j.semantic}
    votes = [lateral[s] - lateral[s[:-2] + "_r"] for s in lateral if s.endswith("_l") and s[:-2] + "_r" in lateral]
    votes = [v for v in votes if abs(v) > 1e-6]
    if not votes or sum(v < 0 for v in votes) <= len(votes) / 2:
        return joints, False

    def swap(semantic: str | None) -> str | None:
        if semantic and semantic.endswith(("_l", "_r")):
            return semantic[:-2] + ("_r" if semantic.endswith("_l") else "_l")
        return semantic

    out = []
    for joint in joints:
        semantic = swap(joint.semantic)
        if semantic == joint.semantic:
            out.append(joint)
            continue
        d = defs.get(semantic)
        out.append(joint.model_copy(update={"semantic": semantic, "side": d.side if d else {"l": "r", "r": "l"}.get(joint.side, joint.side),
                                            "description": (d.description if d else joint.description)[:200]}))
    return out, True


def clip_from_poses(names: list[str], parents: list[int], rest: np.ndarray, poses: np.ndarray, *, fps: float,
                    name: str, source: str, licence: str = "unknown") -> MotionClip:
    """Pose-bone world matrices (T, B, 4, 4) to a clip on a world-aligned bind skeleton."""
    rest_rotation = rest[:, :3, :3]
    relative = np.einsum("tbij,bkj->tbik", poses[..., :3, :3], rest_rotation)      # P(t) R_rest^T
    deltas = np.empty_like(relative)
    for b, parent in enumerate(parents):
        if parent < 0:
            deltas[:, b] = relative[:, b]
        else:
            deltas[:, b] = np.transpose(relative[:, parent], (0, 2, 1)) @ relative[:, b]
    root = next(b for b, p in enumerate(parents) if p < 0)
    root_translation = poses[:, root, :3, 3] - rest[root, :3, 3]
    return MotionClip(fps=fps, joint_ids=list(names), rotations=matrix_to_quat(deltas), root_translation=root_translation,
                      name=name, source=source, licence=licence)
