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


def load_export(path: Path | str, *, family: str = "humanoid", forward: tuple[float, float, float] = (0.0, -1.0, 0.0),
                semantic_overrides: dict[str, str] | None = None) -> dict:
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) if path.with_suffix(".json").exists() else {}
    names = [str(n) for n in data["bone_names"]]
    parents = [int(p) for p in data["bone_parents"]]
    heads = np.asarray(data["bone_heads"], dtype=np.float64)
    tails = np.asarray(data["bone_tails"], dtype=np.float64)
    rest = np.asarray(data["bone_rest"], dtype=np.float64)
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
    weights = np.asarray(data["weights"], dtype=np.float64)
    totals = weights.sum(axis=1, keepdims=True)
    weights = np.where(totals > 0, weights / np.where(totals > 0, totals, 1), 0.0)
    clips: dict[str, MotionClip] = {}
    fps = float(data["fps"]) if "fps" in data.files else 24.0
    for action in sidecar.get("actions", []):
        poses = np.asarray(data[action["key"]], dtype=np.float64)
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
