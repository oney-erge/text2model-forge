"""Step 1, convert: read source takes, canonicalise them and write ``converted/<source>/<take>.npz``.

Moved from D1.1's ``pipeline_convert.py`` (5 December 2026) without behaviour changes; call
``curation.configure(run_dir, sources_dir)`` first. Plan: ``docs/data-curation-plan.md`` 7A.1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import (
    MotionClip,
    clip_world,
    joint_positions,
    matrix_to_quat,
    quat_to_matrix,
    rest_world,
    standing_height,
)
from text2model_forge.articulation.skeletons import normalize_bone_name
from text2model_forge.learn.mocap_formats import MocapMotion, read_asf, read_amc, read_bvh
from text2model_forge.learn.provenance import parse_accad_bvh_takes
from text2model_forge.learn import motion_features
from text2model_forge.learn.sources import SOURCES

from .paths import RunPaths

# Set by configure(): the run directory written to, and the run whose sources/ holds the downloads.
RUN_ROOT: Path = None  # type: ignore[assignment]
SOURCE_ROOT: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT, SOURCE_ROOT
    RUN_ROOT = paths.run_root
    SOURCE_ROOT = paths.source_root


CANONICAL_COORD = "right-handed z-up, facing -Y, character left +X (canonical)"
UP_TO_Z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
MIRROR_X = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
REQUIRED_HIPS = {"thigh_l", "thigh_r"}
REQUIRED_KNEES = {"calf_l", "calf_r"}
REQUIRED_HEAD = {"head", "neck"}
LEG_PREFIXES = ("thigh_", "calf_", "foot_", "toe_")
INPLACE_RE = re.compile(r"in[-\s]?place|on[-\s]?spot", re.IGNORECASE)
MARCH_RE = re.compile(r"\bmarch\w*", re.IGNORECASE)
WALK_RE = re.compile(r"\bwalk\w*", re.IGNORECASE)
STAND_RE = re.compile(r"\bstand\w*|\bidle\b|\bwait\w*|\brest\s+pose\b", re.IGNORECASE)
LABEL_DISQUALIFIERS = {
    "walk_forward": (
        r"\brun\w*",
        r"\bjog\w*",
        r"\bdance\w*",
        r"\bbox\w*",
        r"\bturn\s+around\b",
        r"\bback\w*",
        r"\bside\w*",
        r"\bstair\w*",
        r"\bterrain\b",
        r"\bcarry\w*",
        r"\bpick\w*",
        r"\bsit\w*",
        r"\bcrawl\w*",
        r"\blimp\w*",
        r"\bdrunk\b",
        r"\bmummy\b",
        r"\bzombie\b",
    ),
    "walk_in_place": (
        r"\bturn\b",
        r"\bdance\w*",
        r"\bbox\w*",
        r"\bwash\w*",
        r"\bpaint\w*",
        r"\bterrain\b",
        r"\bwander\w*",
    ),
    "idle": (
        r"\bwalk\w*",
        r"\brun\w*",
        r"\bdance\w*",
        r"\bbox\w*",
        r"\bsit\w*",
        r"\bcrouch\w*",
        r"\bbow\w*",
        r"\bpick\w*",
        r"\bskip\w*",
    ),
}


@dataclass
class ConversionResult:
    take_id: str
    output: Path
    written: bool
    reason: str = ""
    flags: dict[str, Any] | None = None
    measurements: dict[str, float] | None = None


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("._-") or "take"


def _side_from_semantic(semantic: str | None) -> str | None:
    if semantic is None:
        return None
    if semantic.endswith("_l"):
        return "l"
    if semantic.endswith("_r"):
        return "r"
    return "c"


def _group_from_semantic(semantic: str | None) -> str:
    if semantic is None:
        return "root"
    base = semantic.rsplit("_", 1)[0] if semantic.endswith(("_l", "_r")) else semantic
    if base in {"thigh", "calf", "foot", "toe"}:
        return "leg"
    if base in {"clavicle", "upper_arm", "lower_arm", "hand"}:
        return "arm"
    if base in {"neck", "head", "jaw", "eye"}:
        return "head"
    if base in {"pelvis", "spine", "chest"}:
        return "spine"
    return base


def _joint_semantic(joint: Joint) -> str | None:
    if joint.parent_id is None:
        return "pelvis"
    semantic = normalize_bone_name(joint.joint_id)
    side = joint.side or _side_from_semantic(semantic)
    lowered = joint.joint_id.lower()
    if semantic == "pelvis" and side in {"l", "r"} and "hip" in lowered:
        return f"thigh_{side}"
    if semantic:
        return semantic
    if side in {"l", "r"}:
        if "thigh" in lowered or "upleg" in lowered or "femur" in lowered or re.search(r"hip", lowered):
            return f"thigh_{side}"
        if "shin" in lowered or "calf" in lowered or "tibia" in lowered or "fibula" in lowered or "leg" in lowered:
            return f"calf_{side}"
        if "foot" in lowered or "ankle" in lowered:
            return f"foot_{side}"
        if "toe" in lowered or "ball" in lowered:
            return f"toe_{side}"
        if "humerus" in lowered or "arm" in lowered:
            return f"upper_arm_{side}"
        if "radius" in lowered or "ulna" in lowered or "forearm" in lowered or "wrist" in lowered:
            return f"lower_arm_{side}"
        if "hand" in lowered and "finger" not in lowered:
            return f"hand_{side}"
        if "clavicle" in lowered or "shoulder" in lowered:
            return f"clavicle_{side}"
    return None


def _apply_semantics(spec: ArticulationSpec, names: dict[str, str] | None = None) -> ArticulationSpec:
    """Forge semantics for a source rig. ``names`` (a source's documented skeleton, ``NAME_TABLES``) wins over the
    generic name rules; without it the behaviour is D1.1's."""
    joints = []
    existing = {joint.semantic for joint in spec.joints if joint.semantic is not None}
    if names:
        existing |= {semantic for joint_id, semantic in names.items() if semantic}
    for joint in spec.joints:
        semantic = joint.semantic
        if semantic is None and names and joint.joint_id in names:
            semantic = names[joint.joint_id] or None   # a table entry of None leaves the joint unnamed
        elif semantic is None:
            candidate = _joint_semantic(joint)
            if candidate is not None and candidate not in existing:
                semantic = candidate
                existing.add(semantic)
        side = joint.side or _side_from_semantic(semantic)
        updates: dict[str, Any] = {}
        if semantic is not None:
            updates.update({"semantic": semantic, "group": joint.group or _group_from_semantic(semantic), "side": side})
        joints.append(joint.model_copy(update=updates) if updates else joint)
    return spec.model_copy(update={"joints": joints})


def _rotate_spec(spec: ArticulationSpec, rotation: np.ndarray) -> ArticulationSpec:
    joints = []
    for joint in spec.joints:
        local = quat_to_matrix(np.asarray(joint.rotation_xyzw, dtype=np.float64))
        rotated = rotation @ local @ rotation.T
        translation = rotation @ np.asarray(joint.translation, dtype=np.float64)
        updates = {
            "translation": tuple(float(v) for v in translation),
            "rotation_xyzw": tuple(float(v) for v in matrix_to_quat(rotated)),
        }
        if joint.axis is not None:
            updates["axis"] = tuple(float(v) for v in rotation @ np.asarray(joint.axis, dtype=np.float64))
        joints.append(joint.model_copy(update=updates))
    return spec.model_copy(update={"joints": joints, "coordinate_system": CANONICAL_COORD})


def _rotate_clip(clip: MotionClip, rotation: np.ndarray) -> MotionClip:
    local = quat_to_matrix(np.asarray(clip.rotations, dtype=np.float64))
    rotated = rotation @ local @ rotation.T
    return MotionClip(
        fps=clip.fps,
        joint_ids=list(clip.joint_ids),
        rotations=matrix_to_quat(rotated),
        root_translation=np.asarray(clip.root_translation, dtype=np.float64) @ rotation.T,
        translations=None if clip.translations is None else np.asarray(clip.translations, dtype=np.float64) @ rotation.T,
        contacts=None if clip.contacts is None else np.asarray(clip.contacts, dtype=bool),
        contact_ids=list(clip.contact_ids),
        name=clip.name,
        source=clip.source,
        licence=clip.licence,
    )


def _shift_root_z(clip: MotionClip, delta_z: float) -> MotionClip:
    root = np.asarray(clip.root_translation, dtype=np.float64).copy()
    root[:, 2] -= delta_z
    return MotionClip(
        fps=clip.fps,
        joint_ids=list(clip.joint_ids),
        rotations=np.asarray(clip.rotations, dtype=np.float64).copy(),
        root_translation=root,
        translations=None if clip.translations is None else np.asarray(clip.translations, dtype=np.float64).copy(),
        contacts=None if clip.contacts is None else np.asarray(clip.contacts, dtype=bool),
        contact_ids=list(clip.contact_ids),
        name=clip.name,
        source=clip.source,
        licence=clip.licence,
    )


def _joint_index(spec: ArticulationSpec, semantic: str) -> int | None:
    for index, joint in enumerate(spec.joints):
        if joint.semantic == semantic:
            return index
    return None


def _joint_indices(spec: ArticulationSpec, semantics: set[str]) -> list[int]:
    return [index for index, joint in enumerate(spec.joints) if joint.semantic in semantics]


def _frame_forward(spec: ArticulationSpec, positions: np.ndarray, frame: int) -> np.ndarray | None:
    left = _joint_index(spec, "thigh_l")
    right = _joint_index(spec, "thigh_r")
    if left is None or right is None:
        return None
    row = positions if positions.ndim == 2 else positions[frame]
    between = row[right] - row[left]
    forward = np.cross(np.array([0.0, 0.0, 1.0]), between)
    forward = np.array([forward[0], forward[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    return forward / norm if norm > 1e-9 else None


def _yaw_to_forward(forward_xy: np.ndarray) -> np.ndarray:
    angle = float(np.arctan2(forward_xy[1], forward_xy[0]))
    theta = -np.pi / 2 - angle
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _lr_mean_x(spec: ArticulationSpec, positions: np.ndarray) -> tuple[float | None, float | None]:
    left_idx = [
        i
        for i, j in enumerate(spec.joints)
        if j.semantic and j.semantic.startswith(LEG_PREFIXES) and j.semantic.endswith("_l")
    ]
    right_idx = [
        i
        for i, j in enumerate(spec.joints)
        if j.semantic and j.semantic.startswith(LEG_PREFIXES) and j.semantic.endswith("_r")
    ]
    if not left_idx or not right_idx:
        return None, None
    if positions.ndim == 2:
        return float(np.mean([positions[i, 0] for i in left_idx])), float(np.mean([positions[i, 0] for i in right_idx]))
    return float(positions[:, left_idx, 0].mean()), float(positions[:, right_idx, 0].mean())


def _required_missing(spec: ArticulationSpec) -> list[str]:
    semantics = {joint.semantic for joint in spec.joints if joint.semantic is not None}
    missing: list[str] = []
    for semantic in sorted(REQUIRED_HIPS | REQUIRED_KNEES):
        if semantic not in semantics:
            missing.append(semantic)
    for side in ("l", "r"):
        if not any(semantic in semantics for semantic in (f"foot_{side}", f"toe_{side}")):
            missing.append(f"foot_or_toe_{side}")
    if not (semantics & REQUIRED_HEAD):
        missing.append("head_or_neck")
    return missing


def _roundtrip_error(spec: ArticulationSpec, clip: MotionClip) -> float:
    rest = joint_positions(rest_world(spec))
    extent = float(max(np.ptp(rest, axis=0).max(), 1e-6))
    original = joint_positions(clip_world(spec, clip))
    roundtrip_clip = motion_features.features_to_clip(spec, motion_features.clip_features(spec, clip), fps=clip.fps)
    reconstructed = joint_positions(clip_world(spec, roundtrip_clip))
    return float(np.max(np.abs(original - reconstructed))) / extent


def _disqualified(text: str, label: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in LABEL_DISQUALIFIERS[label])


def _source_label(description: str) -> str:
    text = str(description or "")
    if INPLACE_RE.search(text):
        if _disqualified(text, "walk_in_place"):
            return "other"
        if MARCH_RE.search(text):
            return "march_in_place"
        if WALK_RE.search(text):
            return "walk_in_place"
        if STAND_RE.search(text):
            return "idle"
        return "other"
    if MARCH_RE.search(text) and re.search(r"march\s+forward", text, re.IGNORECASE):
        if _disqualified(text, "walk_forward"):
            return "other"
        return "walk_forward"
    if WALK_RE.search(text):
        if _disqualified(text, "walk_forward"):
            return "other"
        return "walk_forward"
    if STAND_RE.search(text):
        if _disqualified(text, "idle"):
            return "other"
        return "idle"
    return "other"


def _convertible_label(description: str) -> str | None:
    label = _source_label(description)
    return label if label in {"walk_forward", "walk_in_place", "march_in_place", "idle"} else None


def _root_joint_index(spec: ArticulationSpec) -> int:
    for index, joint in enumerate(spec.joints):
        if joint.parent_id is None:
            return index
    return 0


def _translate_spec_root(spec: ArticulationSpec, delta: tuple[float, float, float]) -> ArticulationSpec:
    index = _root_joint_index(spec)
    joints = list(spec.joints)
    joint = joints[index]
    current = np.asarray(joint.translation, dtype=np.float64) + np.asarray(delta, dtype=np.float64)
    joints[index] = joint.model_copy(update={"translation": tuple(float(v) for v in current)})
    return spec.model_copy(update={"joints": joints})


def _shift_clip_root(clip: MotionClip, delta: tuple[float, float, float]) -> MotionClip:
    root = np.asarray(clip.root_translation, dtype=np.float64).copy()
    root += np.asarray(delta, dtype=np.float64)
    return MotionClip(
        fps=clip.fps,
        joint_ids=list(clip.joint_ids),
        rotations=np.asarray(clip.rotations, dtype=np.float64).copy(),
        root_translation=root,
        translations=None if clip.translations is None else np.asarray(clip.translations, dtype=np.float64).copy(),
        contacts=None if clip.contacts is None else np.asarray(clip.contacts, dtype=bool),
        contact_ids=list(clip.contact_ids),
        name=clip.name,
        source=clip.source,
        licence=clip.licence,
    )


def _mirror_spec(spec: ArticulationSpec) -> ArticulationSpec:
    joints = []
    for joint in spec.joints:
        translation = MIRROR_X @ np.asarray(joint.translation, dtype=np.float64)
        local = quat_to_matrix(np.asarray(joint.rotation_xyzw, dtype=np.float64))
        updates = {
            "translation": tuple(float(v) for v in translation),
            "rotation_xyzw": tuple(float(v) for v in matrix_to_quat(MIRROR_X @ local @ MIRROR_X.T)),
        }
        if joint.axis is not None:
            updates["axis"] = tuple(float(v) for v in MIRROR_X @ np.asarray(joint.axis, dtype=np.float64))
        joints.append(joint.model_copy(update=updates))
    return spec.model_copy(update={"joints": joints})


def _mirror_clip(clip: MotionClip) -> MotionClip:
    local = quat_to_matrix(np.asarray(clip.rotations, dtype=np.float64))
    root = np.asarray(clip.root_translation, dtype=np.float64).copy()
    root = root @ MIRROR_X.T
    return MotionClip(
        fps=clip.fps,
        joint_ids=list(clip.joint_ids),
        rotations=np.asarray([matrix_to_quat(MIRROR_X @ matrix @ MIRROR_X.T) for matrix in local], dtype=np.float64),
        root_translation=root,
        translations=None if clip.translations is None else (np.asarray(clip.translations, dtype=np.float64).copy() @ MIRROR_X.T),
        contacts=None if clip.contacts is None else np.asarray(clip.contacts, dtype=bool),
        contact_ids=list(clip.contact_ids),
        name=clip.name,
        source=clip.source,
        licence=clip.licence,
    )


def _set_rest_origin(spec: ArticulationSpec, clip: MotionClip) -> tuple[ArticulationSpec, MotionClip, dict[str, float]]:
    rest = joint_positions(rest_world(spec))
    root_position = rest[_root_joint_index(spec)]
    low_z = float(np.min(rest[:, 2]))
    delta = (-float(root_position[0]), -float(root_position[1]), -low_z)
    if max(abs(v) for v in delta) <= 1e-9:
        return spec, clip, {"rest_root_x": 0.0, "rest_root_y": 0.0, "rest_lowest_z": 0.0}
    adjusted_spec = _translate_spec_root(spec, delta)
    adjusted_clip = _shift_clip_root(clip, tuple(-value for value in delta))
    adjusted_rest = joint_positions(rest_world(adjusted_spec))
    adjusted_root = adjusted_rest[_root_joint_index(adjusted_spec)]
    return adjusted_spec, adjusted_clip, {
        "rest_root_x": float(adjusted_root[0]),
        "rest_root_y": float(adjusted_root[1]),
        "rest_lowest_z": float(np.min(adjusted_rest[:, 2])),
    }


def _provenance_json(source_id: str, **extra: Any) -> str:
    source = SOURCES[source_id]
    payload = {
        "source_id": source.name,
        "location": source.location,
        "licence": source.licence,
        "use": source.use,
        "bucket": source.use,
        "terms_url": source.terms_url,
        "attribution": source.attribution,
        "notes": source.notes,
        "evaluation_only": source.evaluation_only,
        **extra,
    }
    return json.dumps(payload, sort_keys=True)


def _save_converted(
    output: Path,
    spec: ArticulationSpec,
    clip: MotionClip,
    *,
    source_id: str,
    take_id: str,
    performer_id: str,
    rig_id: str,
    caption_original: str,
    fps_source: float,
    units_to_m: float,
    rest_height: float,
    ground_z_source: float,
    transform: np.ndarray,
    provenance: str,
    flags: dict[str, Any],
    measurements: dict[str, Any],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        spec_json=np.array(spec.model_dump_json()),
        joint_ids=np.array([joint.joint_id for joint in spec.joints]),
        rotations=np.asarray(clip.rotations, dtype=np.float32),
        root_translation=np.asarray(clip.root_translation, dtype=np.float32),
        fps=np.array(30.0, dtype=np.float32),
        fps_source=np.array(float(fps_source), dtype=np.float32),
        units_to_m=np.array(float(units_to_m), dtype=np.float32),
        rest_height=np.array(float(rest_height), dtype=np.float32),
        ground_z=np.array(0.0, dtype=np.float32),
        ground_z_source=np.array(float(ground_z_source), dtype=np.float32),
        transform=np.asarray(transform, dtype=np.float32),
        source_id=np.array(source_id),
        take_id=np.array(take_id),
        performer_id=np.array(performer_id),
        rig_id=np.array(rig_id),
        caption_original=np.array(caption_original),
        provenance=np.array(provenance),
        flags=np.array(json.dumps(flags, sort_keys=True)),
        measurements=np.array(json.dumps(measurements, sort_keys=True)),
    )


def canonicalize(motion: MocapMotion, *, source_id: str, take_id: str, performer_id: str, rig_id: str, source_label: str = "",
                 names: dict[str, str] | None = None, up: str = "y") -> dict[str, Any]:
    """``up`` is the source's up axis: "y" (BVH, ASF/AMC) or "z" (keypoint fits, Blender exports)."""
    up_to_z = UP_TO_Z if up == "y" else np.eye(3, dtype=np.float64)
    spec = _apply_semantics(_rotate_spec(motion.spec, up_to_z), names)
    clip = _rotate_clip(motion.clip, up_to_z)
    missing = _required_missing(spec)
    if missing:
        return {
            "take_id": take_id,
            "reason": "missing_effectors",
            "missing_effectors": missing,
        }

    raw_positions = joint_positions(clip_world(spec, clip))
    rest = joint_positions(rest_world(spec))
    forward = _frame_forward(spec, rest, 0)
    if forward is None:
        return {"take_id": take_id, "reason": "missing_effectors", "missing_effectors": ["thigh_l", "thigh_r"]}
    yaw = _yaw_to_forward(np.asarray([forward[0], forward[1]], dtype=np.float64))
    spec = _rotate_spec(spec, yaw)
    clip = _rotate_clip(clip, yaw)

    positions = joint_positions(clip_world(spec, clip))
    foot_indices = [
        index
        for index, joint in enumerate(spec.joints)
        if joint.semantic and (joint.semantic.startswith("foot_") or joint.semantic.startswith("toe_"))
    ]
    foot_z = positions[:, foot_indices, 2].reshape(-1) if foot_indices else positions[:, :, 2].reshape(-1)
    ground_z_source = float(np.percentile(foot_z, 5)) if foot_z.size else 0.0
    clip = _shift_root_z(clip, ground_z_source)
    ground_positions = joint_positions(clip_world(spec, clip))
    ground_after = float(np.percentile(ground_positions[:, foot_indices, 2].reshape(-1), 5)) if foot_indices else 0.0
    mirrored = False
    rest = joint_positions(rest_world(spec))
    rest_left_x, rest_right_x = _lr_mean_x(spec, rest)
    if rest_left_x is None or rest_right_x is None or rest_left_x <= rest_right_x:
        spec = _mirror_spec(spec)
        clip = _mirror_clip(clip)
        mirrored = True
        ground_positions = joint_positions(clip_world(spec, clip))
        ground_after = float(np.percentile(ground_positions[:, foot_indices, 2].reshape(-1), 5)) if foot_indices else 0.0
    spec, clip, rest_origin = _set_rest_origin(spec, clip)
    ground_positions = joint_positions(clip_world(spec, clip))
    ground_after = float(np.percentile(ground_positions[:, foot_indices, 2].reshape(-1), 5)) if foot_indices else 0.0
    rest = joint_positions(rest_world(spec))
    rest_height = float(standing_height(spec))  # pose-independent h (ACCAD rests bent over, CMU legs spread)
    forward = _frame_forward(spec, rest, 0)
    left_mean_x, right_mean_x = _lr_mean_x(spec, ground_positions)
    rest_left_x, rest_right_x = _lr_mean_x(spec, rest)
    lr_mismatch = rest_left_x is None or rest_right_x is None or rest_left_x <= rest_right_x
    if lr_mismatch:
        return {
            "take_id": take_id,
            "reason": "mirrored_convention",
            "left_mean_x": float(left_mean_x) if left_mean_x is not None else None,
            "right_mean_x": float(right_mean_x) if right_mean_x is not None else None,
            "rest_left_x": float(rest_left_x) if rest_left_x is not None else None,
            "rest_right_x": float(rest_right_x) if rest_right_x is not None else None,
        }
    if forward is None or float(forward[1]) > -0.70:
        return {
            "take_id": take_id,
            "reason": "rest_convention_failed",
            "rest_forward_x": float(forward[0]) if forward is not None else None,
            "rest_forward_y": float(forward[1]) if forward is not None else None,
        }
    if abs(rest_origin["rest_root_x"]) > 1e-6 or abs(rest_origin["rest_root_y"]) > 1e-6 or abs(rest_origin["rest_lowest_z"]) > 1e-6:
        return {"take_id": take_id, "reason": "rest_convention_failed", "rest_origin": rest_origin}
    rotation = (MIRROR_X if mirrored else np.eye(3, dtype=np.float64)) @ yaw @ up_to_z

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.array([0.0, 0.0, -ground_z_source], dtype=np.float64)
    clip = clip.resampled(30.0)
    try:
        roundtrip = _roundtrip_error(spec, clip)
    except Exception as exc:
        return {"take_id": take_id, "reason": "roundtrip_failed", "error": str(exc)}

    flags = {
        "lr_mismatch": bool(lr_mismatch),
        "mirrored": mirrored,
        "source_label": source_label,
        "mapping_confidence": 0.95 if not lr_mismatch else 0.7,
        "mapping_suggestions": [],
        "roundtrip_max_rig_extent": roundtrip,
    }
    measurements = {
        "rest_height": rest_height,
        "ground_z_source": ground_z_source,
        "ground_z_after": ground_after,
        "left_mean_x": float(left_mean_x) if left_mean_x is not None else None,
        "right_mean_x": float(right_mean_x) if right_mean_x is not None else None,
        "rest_left_x": float(rest_left_x),
        "rest_right_x": float(rest_right_x),
        "forward_x": float(forward[0]),
        "forward_y": float(forward[1]),
        **rest_origin,
    }
    return {
        "take_id": take_id,
        "output": RUN_ROOT / "converted" / source_id / f"{_safe_id(take_id)}.npz",
        "written": False,
        "flags": flags,
        "measurements": measurements,
        "spec": spec,
        "clip": clip,
        "transform": transform,
    }


def convert_cmu(zips: list[tuple[str, Path]], trials: list[dict[str, str]], *, limit: int | None, max_per_subject: int, overwrite: bool,
                all_trials: bool = False) -> list[ConversionResult]:
    """D1.1: walk and idle candidates, ``max_per_subject`` per label. ``all_trials`` (D2.1): every trial, no cap."""
    selected: list[dict[str, Any]] = []
    by_subject: dict[str, list[dict[str, str]]] = defaultdict(list)
    for trial in trials:
        source_label = _convertible_label(trial["description"])
        if source_label is None and all_trials:
            source_label = ""
        if source_label is None:
            continue
        by_subject[trial["subject"]].append({**trial, "source_label": source_label})
    for subject, records in sorted(by_subject.items()):
        counts: dict[str, int] = defaultdict(int)
        for record in sorted(records, key=lambda row: row["trial"]):
            if all_trials or counts[record["source_label"]] < max_per_subject:
                selected.append(record)
                counts[record["source_label"]] += 1
    if limit is not None:
        selected = selected[:limit]

    results = []
    with tempfile.TemporaryDirectory(prefix="t2mf-cmu-") as tmp_name:
        tmp = Path(tmp_name)
        for record in selected:
            subject = record["subject"]
            trial = record["trial"]
            take_id = f"cmu-{subject}-{trial}"
            output = RUN_ROOT / "converted" / "cmu-mocap" / f"{_safe_id(take_id)}.npz"
            if output.exists() and not overwrite:
                results.append(ConversionResult(take_id=take_id, output=output, written=False, reason="exists"))
                continue
            asf_name = f"all_asfamc/subjects/{subject}/{subject}.asf"
            amc_name = f"all_asfamc/subjects/{subject}/{subject}_{trial}.amc"
            try:
                with zipfile.ZipFile(zips[0][1]) as archive:
                    asf_bytes = archive.read(asf_name)
                    amc_bytes = archive.read(amc_name)
                asf_path = tmp / f"{subject}.asf"
                amc_path = tmp / f"{subject}_{trial}.amc"
                asf_path.write_bytes(asf_bytes)
                amc_path.write_bytes(amc_bytes)
                rig = read_asf(asf_path, source_sha256=hashlib.sha256(asf_bytes).hexdigest())
                motion = read_amc(
                    amc_path,
                    rig,
                    float(record["frame_rate"]),
                    source_sha256=hashlib.sha256(amc_bytes).hexdigest(),
                    source=f"cmu-mocap/{take_id}",
                    clip_name=take_id,
                )
                converted = canonicalize(
                    motion,
                    source_id="cmu-mocap",
                    take_id=take_id,
                    performer_id=subject,
                    rig_id=f"cmu-{subject}",
                    source_label=record["source_label"],
                )
                if isinstance(converted, dict) and "spec" not in converted:
                    results.append(ConversionResult(take_id=take_id, output=output, written=False, reason=str(converted.get("reason", "failed")), flags={"detail": converted}))
                    continue
                provenance = _provenance_json(
                    "cmu-mocap",
                    archive_url=zips[0][0],
                    archive_path=str(zips[0][1]),
                    asf_member=asf_name,
                    amc_member=amc_name,
                    trial_description=record["description"],
                    source_label=record["source_label"],
                    frame_rate_source="sources/cmu-mocap/trials.csv",
                )
                _save_converted(
                    output,
                    converted["spec"],
                    converted["clip"],
                    source_id="cmu-mocap",
                    take_id=take_id,
                    performer_id=subject,
                    rig_id=f"cmu-{subject}",
                    caption_original=record["description"],
                    fps_source=float(record["frame_rate"]),
                    units_to_m=float(rig.scale),
                    rest_height=float(converted["measurements"]["rest_height"]),
                    ground_z_source=float(converted["measurements"]["ground_z_source"]),
                    transform=converted["transform"],
                    provenance=provenance,
                    flags=converted["flags"],
                    measurements=converted["measurements"],
                )
                results.append(ConversionResult(take_id=take_id, output=output, written=True, flags=converted["flags"], measurements=converted["measurements"]))
            except Exception as exc:
                results.append(ConversionResult(take_id=take_id, output=output, written=False, reason=type(exc).__name__, flags={"error": str(exc)}))
    return results


def _accad_member(archive: zipfile.ZipFile, filename: str) -> str:
    for member in archive.namelist():
        if Path(member).name == filename:
            return member
    raise FileNotFoundError(filename)


def convert_accad(source_dir: Path, *, limit: int | None, overwrite: bool, all_takes: bool = False) -> list[ConversionResult]:
    """D1.1: walk and idle candidates. ``all_takes`` (D2.1): every take in the downloaded zips."""
    selected = []
    for record in parse_accad_bvh_takes(source_dir):
        source_label = _convertible_label(record.action_description)
        if source_label is None and all_takes:
            source_label = ""
        if source_label is None:
            continue
        selected.append((record, source_label))
    if limit is not None:
        selected = selected[:limit]

    results = []
    with tempfile.TemporaryDirectory(prefix="t2mf-accad-") as tmp_name:
        tmp = Path(tmp_name)
        for record, source_label in selected:
            take_id = record.take_id
            output = RUN_ROOT / "converted" / "accad-open-motion" / f"{_safe_id(take_id)}.npz"
            if output.exists() and not overwrite:
                results.append(ConversionResult(take_id=take_id, output=output, written=False, reason="exists"))
                continue
            archive_path = source_dir / record.source_zip
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    member = _accad_member(archive, record.filename)
                    bvh_bytes = archive.read(member)
                bvh_path = tmp / f"{_safe_id(take_id)}.bvh"
                bvh_path.write_bytes(bvh_bytes)
                motion = read_bvh(
                    bvh_path,
                    source_sha256=hashlib.sha256(bvh_bytes).hexdigest(),
                    source="accad-open-motion",
                    clip_name=take_id,
                    scale=0.01,
                )
                converted = canonicalize(
                    motion,
                    source_id="accad-open-motion",
                    take_id=take_id,
                    performer_id=record.performer_id,
                    rig_id=f"accad-{record.performer_id or 'unknown'}",
                    source_label=source_label,
                )
                if isinstance(converted, dict) and "spec" not in converted:
                    results.append(ConversionResult(take_id=take_id, output=output, written=False, reason=str(converted.get("reason", "failed")), flags={"detail": converted}))
                    continue
                provenance = _provenance_json(
                    "accad-open-motion",
                    archive_path=str(archive_path),
                    bvh_member=member,
                    action_description=record.action_description,
                    source_label=source_label,
                )
                _save_converted(
                    output,
                    converted["spec"],
                    converted["clip"],
                    source_id="accad-open-motion",
                    take_id=take_id,
                    performer_id=record.performer_id,
                    rig_id=f"accad-{record.performer_id or 'unknown'}",
                    caption_original=record.action_description,
                    fps_source=float(motion.clip.fps),
                    units_to_m=0.01,
                    rest_height=float(converted["measurements"]["rest_height"]),
                    ground_z_source=float(converted["measurements"]["ground_z_source"]),
                    transform=converted["transform"],
                    provenance=provenance,
                    flags=converted["flags"],
                    measurements=converted["measurements"],
                )
                results.append(ConversionResult(take_id=take_id, output=output, written=True, flags=converted["flags"], measurements=converted["measurements"]))
            except Exception as exc:
                results.append(ConversionResult(take_id=take_id, output=output, written=False, reason=type(exc).__name__, flags={"error": str(exc)}))
    return results


D21_SOURCES = ("100style", "hdm05", "aistpp", "sam", "edinburgh-locomotion", "adult2child", "motion-matching-env",
               "robomocap")


def main(argv: list[str] | None = None) -> None:
    RunPaths.require(RUN_ROOT)
    parser = argparse.ArgumentParser(description="Convert source takes to canonical converted NPZ (D1.1: CMU and ACCAD; "
                                                 "D2.1: the sources of plan 8.0a).")
    parser.add_argument("--source", choices=("cmu", "accad", "all", *D21_SOURCES, "assets", "uniml3d-reground"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-cmu-per-subject", type=int, default=4)
    parser.add_argument("--all-trials", action="store_true",
                        help="CMU and ACCAD: every take, not only D1.1's walk and idle candidates (D2.1, 8.0a step 1)")
    parser.add_argument("--root", help="D2.1 sources and assets: the source's folder (default: sources/<source>)")
    parser.add_argument("--source-id", help="assets: the registered source id of the pack (e.g. quaternius-animated)")
    parser.add_argument("--blender", help="assets: the Blender executable")
    parser.add_argument("--family-hint", default="quadruped", help="assets: the pack's family, checked against anatomy")
    parser.add_argument("--shard", help="D2.1 sources: convert slice K of N (2/4), to run a long source in parallel; "
                                        "then --merge-shards writes the one report")
    parser.add_argument("--merge-shards", action="store_true", help="D2.1 sources: write conversion_<source>.json from the slices' reports")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cmu_dir = SOURCE_ROOT / "sources" / "cmu-mocap"
    cmu_archive = cmu_dir / "allasfamc.zip"
    trial_csv = cmu_dir / "trials.csv"
    accad_dir = SOURCE_ROOT / "sources" / "accad-open-motion"

    if args.source in D21_SOURCES or args.source in ("assets", "uniml3d-reground"):
        from . import convert_d21

        if args.source == "uniml3d-reground":
            if not args.root:
                raise SystemExit("uniml3d-reground needs --root: the folder of v2's converted UniML3D takes")
            results = convert_d21.reground_takes(Path(args.root), overwrite=args.overwrite)
            name = "uniml3d-reground"
        elif args.source == "assets":
            if not (args.root and args.source_id and args.blender):
                raise SystemExit("assets needs --root, --source-id and --blender")
            results = convert_d21.convert_assets(Path(args.root), args.source_id, blender=Path(args.blender),
                                                 family_hint=args.family_hint, overwrite=args.overwrite)
            name = args.source_id
        else:
            root = Path(args.root) if args.root else SOURCE_ROOT / "sources" / args.source
            if args.merge_shards:
                merged = convert_d21.merge_shard_reports(RUN_ROOT / "review", args.source)
                if merged is None:
                    raise SystemExit(f"no conversion_{args.source}.shardKofN.json reports in review/")
                print(f"{args.source}: {merged['takes']} takes, {merged['written']} written, not written {merged['not_written']}, "
                      f"{len(merged['height_out_of_range'])} outside the height check; review/conversion_{args.source}.json")
                return
            shard = convert_d21.parse_shard(args.shard)
            results = convert_d21.convert_source(args.source, root, limit=args.limit, overwrite=args.overwrite, shard=shard)
            name = args.source if shard is None else f"{args.source}.shard{shard[0]}of{shard[1]}"
        summary = convert_d21.write_report(results, RUN_ROOT / "review" / f"conversion_{name}.json")
        print(f"{name}: {summary['takes']} takes, {summary['written']} written, not written {summary['not_written']}, "
              f"{len(summary['height_out_of_range'])} outside the height check; review/conversion_{name}.json")
        return

    if args.source in {"cmu", "all"}:
        with trial_csv.open(encoding="utf-8", newline="") as stream:
            trials = list(csv.DictReader(stream))
        cmu_results = convert_cmu([("http://mocap.cs.cmu.edu/allasfamc.zip", cmu_archive)], trials, limit=args.limit,
                                  max_per_subject=args.max_cmu_per_subject, overwrite=args.overwrite,
                                  all_trials=args.all_trials)
        written = sum(1 for result in cmu_results if result.written)
        print(f"cmu: {len(cmu_results)} candidates, {written} written, {len(cmu_results)-written} skipped/failed")

    if args.source in {"accad", "all"}:
        accad_results = convert_accad(accad_dir, limit=args.limit, overwrite=args.overwrite, all_takes=args.all_trials)
        written = sum(1 for result in accad_results if result.written)
        print(f"accad: {len(accad_results)} candidates, {written} written, {len(accad_results)-written} skipped/failed")

if __name__ == "__main__":
    main()
