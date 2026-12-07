"""Step 3, window: measure, label, window, deduplicate, split and write the manifest.

Thresholds v1.1, label agreement (rule 1.10 v2) and the per-take gate verdicts are D1.1's (plan 7A).
Moved from D1.1's ``pipeline_window.py`` (5 December 2026) without behaviour changes; call
``curation.configure(run_dir)`` first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import (
    MotionClip,
    clip_world,
    joint_positions,
    rest_world,
)
from text2model_forge.learn import motion_features

from . import convert as pc
from .paths import RunPaths

# Set by configure().
RUN_ROOT: Path = None  # type: ignore[assignment]
CONVERTED_DIR: Path = None  # type: ignore[assignment]
WINDOWS_DIR: Path = None  # type: ignore[assignment]
GROUPS_PATH: Path = None  # type: ignore[assignment]
MANIFEST_PATH: Path = None  # type: ignore[assignment]
SPLITS_PATH: Path = None  # type: ignore[assignment]
REJECTIONS_PATH: Path = None  # type: ignore[assignment]
THRESHOLDS_PATH: Path = None  # type: ignore[assignment]
PARAPHRASES_PATH: Path = None  # type: ignore[assignment]
GATE_PATH: Path = None  # type: ignore[assignment]
GATE_POLICY_PATH: Path = None  # type: ignore[assignment]


def configure(paths: RunPaths) -> None:
    global RUN_ROOT, CONVERTED_DIR, WINDOWS_DIR, GROUPS_PATH, MANIFEST_PATH, SPLITS_PATH
    global REJECTIONS_PATH, THRESHOLDS_PATH, PARAPHRASES_PATH, GATE_PATH, GATE_POLICY_PATH
    RUN_ROOT = paths.run_root
    CONVERTED_DIR = paths.converted
    WINDOWS_DIR = paths.windows
    GROUPS_PATH = RUN_ROOT / "groups.json"
    MANIFEST_PATH = paths.manifest
    SPLITS_PATH = RUN_ROOT / "splits.json"
    REJECTIONS_PATH = RUN_ROOT / "rejections.jsonl"
    THRESHOLDS_PATH = RUN_ROOT / "thresholds.json"
    PARAPHRASES_PATH = RUN_ROOT / "paraphrases_v1.json"
    GATE_PATH = RUN_ROOT / "gate.json"
    GATE_POLICY_PATH = RUN_ROOT / "gate_policy.json"


GATE_VERSION = "d1.1-v2"
ACTIONS = ("walk_forward", "walk_in_place", "idle", "march_in_place")
SPLIT_ACTIONS = ("walk_forward", "walk_in_place", "idle")
SPLITS = ("train", "val", "test")
ACTION_PRIORITIES = {"walk_forward": 3, "march_in_place": 2, "walk_in_place": 2, "idle": 1}
CAPTIONS = {
    "walk_forward": "A person walks forward.",
    "walk_in_place": "A person walks in place.",
    "march_in_place": "A person marches in place.",
    "idle": "A person stands still.",
}
MIRROR = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class Candidate:
    row_id: str
    source_id: str
    take_id: str
    performer_id: str
    rig_id: str
    caption_original: str
    action: str
    source_label: str
    start_frame: int
    end_frame: int
    spec: ArticulationSpec
    clip: MotionClip
    features: np.ndarray
    pos_vector: np.ndarray
    array_sha256: str
    transform: np.ndarray
    measurement: dict[str, Any]
    flags: dict[str, Any]
    source_data: dict[str, Any]
    derived: str | None = None
    parent_row_id: str | None = None
    group_id: str = ""
    split: str = ""


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            self.parent[left_root] = right_root
        elif self.rank[left_root] > self.rank[right_root]:
            self.parent[right_root] = left_root
        else:
            self.parent[right_root] = left_root
            self.rank[left_root] += 1


def _thresholds() -> dict[str, Any]:
    return {
        "version": "v1.1r1",
        "window_frames": 60,
        "window_stride": 30,
        "windows_per_take_action": 4,
        "action_target_windows": 240,
        "root_smooth_seconds": 0.5,
        "walk_forward_min_forward_h": 0.25,
        "walk_forward_max_heading_deg": 30.0,
        "walk_forward_max_lateral_h": 0.15,
        "walk_forward_max_speed_h_per_s": 1.6,
        "walk_forward_min_mapping_confidence": 0.80,
        # v1.1r1 (reviewer, 6A.3, 5 December): a walk_forward window walks from its first half-second to its last.
        # The board found 32 of 240 windows that stand for up to a second before the first step or stop before
        # the end; "A person walks forward." does not describe them. Root travel in each edge must reach this
        # share of what the window's mean pace covers in that time.
        "walk_forward_edge_seconds": 0.5,
        "walk_forward_min_edge_motion_share": 0.25,
        "walk_in_place_max_horizontal_range_h": 0.075,
        "walk_in_place_max_heading_deg": 30.0,
        "walk_in_place_min_lift_h": 0.03,
        "walk_in_place_min_alternating_lift_events": 2,
        "walk_in_place_min_contact_fraction": 0.0,
        "walk_in_place_max_near_floor_foot_speed_p95_h_s": 7.0,
        "walk_in_place_max_penetration_fraction": 0.50,
        "walk_in_place_min_mapping_confidence": 0.80,
        "march_in_place_max_horizontal_range_h": 0.075,
        "march_in_place_max_heading_deg": 30.0,
        "march_in_place_min_lift_h": 0.03,
        "march_in_place_min_alternating_lift_events": 2,
        "march_in_place_min_contact_fraction": 0.0,
        "march_in_place_max_near_floor_foot_speed_p95_h_s": 7.0,
        "march_in_place_max_penetration_fraction": 0.50,
        "march_in_place_min_mapping_confidence": 0.80,
        "idle_max_horizontal_range_h": 0.06,
        "idle_max_heading_deg": 30.0,
        "idle_min_alternating_lift_events": 0,
        "idle_min_contact_fraction": 0.90,
        "idle_min_head_height_h": 0.93,
        "idle_max_near_floor_foot_speed_p95_h_s": 0.30,
        "idle_max_penetration_fraction": 0.50,
        "idle_min_mapping_confidence": 0.80,
        "lift_height_h": 0.02,
        "lift_hysteresis_h": 0.015,
        "contact_height_h": 0.02,
        "contact_speed_h_per_s": 0.15,
        "penetration_height_h": -0.01,
        "penetration_reject_fraction": 0.5,
        "near_floor_height_h": 0.03,
        "root_jump_height_h": 0.25,
        "angular_speed_max_rad_s": 30.0,
        "duplicate_cosine_similarity": 0.995,
        "duplicate_resample_frames": 20,
        "derived_parent_max_heading_change_rad": 0.20,
        "derived_parent_max_lateral_h": 0.12,
        "derived_parent_max_penetration_fraction": 0.05,
        "derived_parent_min_mapping_confidence": 0.75,
        "derived_train_only": False,
        "mirrored_train_max_fraction": 0.25,
        "mirrored_max_penetration_fraction": 0.08,
        "mirrored_min_mapping_confidence": 0.85,
        "split_seed_count": 50,
        "train_fraction": 0.8,
        "val_fraction": 0.1,
        "test_fraction": 0.1,
    }


def _npz_text(data: Any, key: str) -> str:
    raw = np.asarray(data[key])
    item = raw.item() if raw.shape == () else raw.reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def _npz_list(data: Any, key: str) -> list[str]:
    arr = np.asarray(data[key]).reshape(-1).tolist()
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr]


def _npz_float(data: Any, key: str, default: float = 0.0) -> float:
    if key not in data:
        return default
    raw = np.asarray(data[key])
    return float(raw.reshape(-1)[0])


def _safe_id(value: str) -> str:
    return pc._safe_id(value)


def _root_index(spec: ArticulationSpec) -> int:
    for index, joint in enumerate(spec.joints):
        if joint.parent_id is None:
            return index
    return 0


def _side_foot_indices(spec: ArticulationSpec, side: str) -> list[int]:
    wanted = {f"foot_{side}"}
    return [index for index, joint in enumerate(spec.joints) if joint.semantic in wanted]


def _moving_mean(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if window <= 1 or arr.size <= 1:
        return arr.copy()
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(arr, kernel, mode="same")


def _shortest_angle(left: float, right: float) -> float:
    delta = float(right) - float(left)
    return abs((delta + math.pi) % (2.0 * math.pi) - math.pi)


def _heading_from_vectors(vectors: np.ndarray) -> np.ndarray:
    angles = np.full(vectors.shape[0], np.nan, dtype=np.float64)
    for index in range(vectors.shape[0]):
        vector = vectors[index]
        if not np.all(np.isfinite(vector)) or float(np.linalg.norm(vector)) <= 1e-9:
            continue
        angles[index] = float(np.arctan2(vector[1], vector[0]))
    return angles


def _heading_change(angles: np.ndarray, start: int, end: int) -> float:
    window = angles[start:end]
    finite = window[np.isfinite(window)]
    if finite.size == 0:
        return math.nan
    base = float(finite[0])
    return max(_shortest_angle(base, float(value)) for value in finite)


def _foot_signals(spec: ArticulationSpec, positions: np.ndarray, fps: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    frames = positions.shape[0]
    heights: dict[str, np.ndarray] = {}
    speeds: dict[str, np.ndarray] = {}
    for side in ("l", "r"):
        indices = _side_foot_indices(spec, side)
        if not indices:
            heights[side] = np.full(frames, math.nan, dtype=np.float64)
            speeds[side] = np.full(frames, math.nan, dtype=np.float64)
            continue
        heights[side] = positions[:, indices, 2].min(axis=1)
        centroid = positions[:, indices, :2].mean(axis=1)
        speed = np.zeros(frames, dtype=np.float64)
        if frames > 1:
            diff = np.linalg.norm(np.diff(centroid, axis=0), axis=1) * fps
            speed[1:] = diff
            speed[0] = diff[0] if diff.size else 0.0
        speeds[side] = speed
    return heights, speeds


def _lift_events(height: np.ndarray, threshold: float, hysteresis: float) -> list[tuple[int, int, float]]:
    events: list[tuple[int, int, float]] = []
    active = False
    start = 0
    max_height = 0.0
    release = min(float(threshold), float(hysteresis))
    for index, value in enumerate(height):
        if not np.isfinite(value):
            continue
        if not active:
            if value > threshold:
                active = True
                start = index
                max_height = float(value)
        else:
            max_height = max(max_height, float(value))
            if value < release:
                events.append((start, index + 1, max_height))
                active = False
    if active:
        events.append((start, int(height.shape[0]), max_height))
    return events


def _events_in_window(events: list[tuple[int, int, float]], start: int, end: int) -> list[tuple[int, int, float]]:
    return [event for event in events if event[0] < end and event[1] > start]


def _angular_glitch(clip: MotionClip, fps: float, threshold: float) -> np.ndarray:
    rotations = np.asarray(clip.rotations, dtype=np.float64)
    frames = rotations.shape[0]
    glitch = np.zeros(frames, dtype=bool)
    if frames < 2 or rotations.size == 0:
        return glitch
    norms = np.linalg.norm(rotations, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-9, norms, 1.0)
    unit = rotations / safe
    dots = np.abs(np.sum(unit[1:] * unit[:-1], axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    angles = 2.0 * np.arccos(dots)
    max_angle = angles.max(axis=1)
    bad = np.where(max_angle * fps > threshold)[0]
    glitch[bad] = True
    later = bad + 1
    glitch[later[later < frames]] = True
    return glitch


def _load_take(path: Path) -> dict[str, Any] | None:
    with np.load(path, allow_pickle=False) as data:
        required = {"spec_json", "joint_ids", "rotations", "root_translation"}
        if not required.issubset(set(data.files)):
            return {"reason": "missing_fields", "detail": sorted(required - set(data.files))}
        source_id = _npz_text(data, "source_id")
        take_id = _npz_text(data, "take_id")
        if "mixamo" in f"{source_id}/{take_id}".lower():
            return {"reason": "mixamo_excluded", "source_id": source_id, "take_id": take_id}
        try:
            spec = ArticulationSpec.model_validate_json(_npz_text(data, "spec_json"))
            provenance_text = _npz_text(data, "provenance")
            provenance = json.loads(provenance_text)
        except Exception as exc:
            return {"reason": "invalid_contract", "error": str(exc)}
        if bool(provenance.get("evaluation_only")):
            return {"reason": "evaluation_only", "source_id": source_id, "take_id": take_id}
        clip = MotionClip(
            joint_ids=_npz_list(data, "joint_ids"),
            fps=_npz_float(data, "fps", 30.0),
            rotations=np.asarray(data["rotations"], dtype=np.float64),
            root_translation=np.asarray(data["root_translation"], dtype=np.float64),
        )
        flags = {}
        if "flags" in data:
            try:
                flags = json.loads(_npz_text(data, "flags"))
            except Exception:
                flags = {}
        return {
            "path": path,
            "source_id": source_id,
            "take_id": take_id,
            "performer_id": _npz_text(data, "performer_id") if "performer_id" in data else "",
            "rig_id": _npz_text(data, "rig_id") if "rig_id" in data else "",
            "caption_original": _npz_text(data, "caption_original") if "caption_original" in data else "",
            "spec": spec,
            "clip": clip,
            "fps": _npz_float(data, "fps", 30.0),
            "fps_source": _npz_float(data, "fps_source", 30.0),
            "units_to_m": _npz_float(data, "units_to_m", 1.0),
            "rest_height": _npz_float(data, "rest_height", 0.0),
            "ground_z": _npz_float(data, "ground_z", 0.0),
            "ground_z_source": _npz_float(data, "ground_z_source", 0.0),
            "transform": np.asarray(data["transform"], dtype=np.float64) if "transform" in data else np.eye(4, dtype=np.float64),
            "provenance_text": provenance_text,
            "provenance": provenance,
            "source_flags": flags,
        }


_BAD_TRANSITION_TOKENS = (
    "dbl",
    "crouch",
    "sit",
    "kneel",
    "crawl",
    "leap",
    "jump",
    "fall",
    "recover",
    "get up",
    "stand up",
    "get down",
    "run",
    "up",
    "down",
)


def _transition_text_parts(*parts: str) -> str:
    return " ".join(part.lower() for part in parts if part)


def _bad_transition_text(text: str) -> bool:
    return any(token in text for token in _BAD_TRANSITION_TOKENS)


def _take_transition_text(take: dict[str, Any]) -> str:
    provenance = take.get("provenance", {})
    take_id = str(take.get("take_id", ""))
    subject = take_id.split("-")[1] if take_id.startswith("cmu-") and take_id.count("-") >= 2 else ""
    return _transition_text_parts(
        take_id,
        take.get("caption_original", ""),
        provenance.get("source_label", ""),
        provenance.get("trial_description", ""),
        provenance.get("action_description", ""),
        STYLED_CMU_SUBJECTS.get(subject, ""),
    )


def _candidate_transition_text(candidate: Candidate) -> str:
    provenance = candidate.source_data.get("provenance", {})
    return _transition_text_parts(
        candidate.take_id,
        candidate.caption_original,
        provenance.get("source_label", ""),
        provenance.get("trial_description", ""),
        provenance.get("action_description", ""),
    )


_ACTION_TEXT_MATCHES = {
    "walk_forward": (
        r"\bwalk\w*\b",
        r"\bstroll\w*\b",
        r"\bmarch\w*\b.*\bforward\b",
        r"\bforward\b.*\bmarch\w*\b",
    ),
    "walk_in_place": (
        r"\bin[-\s]?place\b",
        r"\bon[-\s]?the[-\s]?spot\b",
        r"\bon[-\s]?spot\b",
        r"\bstep[-\s]?in[-\s]?place\b",
        r"\btreadmill\b",
        r"\bstationary walk\w*\b",
    ),
    "march_in_place": (
        r"\bmarch\w*\b.*(?:\bin[-\s]?place\b|\bon[-\s]?the[-\s]?spot\b|\bon[-\s]?spot\b|\bstationary\b|\btreadmill\b)",
        r"(?:\bin[-\s]?place\b|\bon[-\s]?the[-\s]?spot\b|\bon[-\s]?spot\b|\bstationary\b|\btreadmill\b).*\bmarch\w*\b",
    ),
    "idle": (
        r"\bstand\w*\b",
        r"\bidle\b",
        r"\bwait\w*\b",
        r"\brest\b",
        r"\bpose\b",
    ),
}

_ACTION_DISQUALIFIERS = {
    "walk_forward": (
        r"\brun\w*\b",
        r"\bjog\w*\b",
        r"\bdance\w*\b",
        r"\bbox\w*\b",
        r"turn around",
        r"\bback\b",
        r"backward",
        r"\bside\b",
        r"stair",
        r"terrain",
        r"carry",
        r"pick",
        r"\bsit\b",
        r"crawl",
        r"limp",
        r"drunk",
        r"mummy",
        r"zombie",
        r"\bjump\b",
        r"\bleap\b",
        r"\bfall\b",
    ),
    "walk_in_place": (
        r"\bmarch\w*\b",
        r"turn",
        r"\bdance\w*\b",
        r"\bbox\w*\b",
        r"wash",
        r"paint",
        r"terrain",
        r"wander",
        r"\brun\w*\b",
        r"\bjog\w*\b",
    ),
    "march_in_place": (
        r"\bforward\b",
        r"\bbackward\b",
        r"\bback\b",
        r"turn",
        r"\bdance\w*\b",
        r"\bbox\w*\b",
        r"\brun\w*\b",
        r"\bjog\w*\b",
    ),
    "idle": (
        r"\bwalk\w*\b",
        r"\brun\w*\b",
        r"\bdance\w*\b",
        r"\bbox\w*\b",
        r"\bsit\b",
        r"crouch",
        r"bow",
        r"pick",
        r"get up",
        r"stand up",
        r"jump",
        r"lie",
    ),
}


def _normalize_source_label(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text or text in {"unknown", "other", "none", "no_label"}:
        return "unknown"
    if text in {"walk_forward", "walk", "walking", "stroll", "strolling", "march_forward"}:
        return "walk_forward"
    if text in {"walk_in_place", "walking_in_place", "walk_on_spot", "walking_on_spot", "step_in_place"}:
        return "walk_in_place"
    if text in {"march_in_place", "march", "marching", "march_on_spot", "marching_on_spot", "marching_in_place"}:
        return "march_in_place"
    if text in {"idle", "stand", "standing", "wait", "waiting", "rest_pose", "rest", "pose"}:
        return "idle"
    return text


def _text_matches(action: str, text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in _ACTION_TEXT_MATCHES.get(action, ()))


def _text_disqualified(action: str, text: str, allow: tuple[str, ...] = ()) -> bool:
    return any(
        pattern not in allow and re.search(pattern, text, re.IGNORECASE)
        for pattern in _ACTION_DISQUALIFIERS.get(action, ())
    )


def _infer_source_label(take: dict[str, Any]) -> str:
    provenance = take["provenance"]
    norm = _normalize_source_label(provenance.get("source_label"))
    if norm in ACTIONS:
        return norm

    text = _transition_text_parts(
        take.get("take_id", ""),
        take.get("caption_original", ""),
        provenance.get("source_label", ""),
        provenance.get("trial_description", ""),
        provenance.get("action_description", ""),
    )
    if _text_matches("march_in_place", text):
        return "march_in_place"
    if _text_matches("walk_in_place", text):
        return "walk_in_place"
    if _text_matches("idle", text):
        return "idle"
    if _text_matches("walk_forward", text):
        return "walk_forward"
    if norm == "in_place":
        if re.search(r"\bmarch\w*\b", text, re.IGNORECASE):
            return "march_in_place"
        if re.search(r"\bwalk\w*\b", text, re.IGNORECASE):
            return "walk_in_place"
    return "unknown"


def _take_signals(spec: ArticulationSpec, clip: MotionClip, rest_height: float, thresholds: dict[str, Any]) -> dict[str, Any] | None:
    fps = float(clip.fps or 30.0)
    if not np.all(np.isfinite(np.asarray(clip.rotations, dtype=np.float64))):
        return None
    if not np.all(np.isfinite(np.asarray(clip.root_translation, dtype=np.float64))):
        return None
    positions = joint_positions(clip_world(spec, clip))
    if not np.all(np.isfinite(positions)):
        return None
    rest = joint_positions(rest_world(spec))
    rest_extent = float(max(np.ptp(rest, axis=0).max(), 1e-6))
    height = float(rest_height) if float(rest_height) > 1e-6 else rest_extent
    frames = positions.shape[0]
    root_index = _root_index(spec)
    root_position = positions[:, root_index]
    root_xy = root_position[:, :2]

    raw_speed = np.zeros(frames, dtype=np.float64)
    if frames > 1:
        raw_speed[1:] = np.linalg.norm(np.diff(root_xy, axis=0), axis=1) * fps
        raw_speed[0] = raw_speed[1] if frames > 1 else 0.0
    smooth_window = max(1, int(round(float(thresholds["root_smooth_seconds"]) * fps)))
    smoothed_speed = _moving_mean(raw_speed, smooth_window)

    forward_vectors = np.full((frames, 2), np.nan, dtype=np.float64)
    for index in range(frames):
        forward = pc._frame_forward(spec, positions, index)
        if forward is not None:
            forward_vectors[index] = np.asarray([forward[0], forward[1]], dtype=np.float64)
    heading = _heading_from_vectors(forward_vectors)

    foot_heights, foot_speeds = _foot_signals(spec, positions, fps)
    for side in ("l", "r"):
        finite_side_heights = foot_heights[side][np.isfinite(foot_heights[side])]
        if finite_side_heights.size:
            foot_heights[side] = foot_heights[side] - float(np.percentile(finite_side_heights, 5))

    left_events = _lift_events(
        foot_heights["l"],
        float(thresholds["lift_height_h"]) * height,
        float(thresholds["lift_hysteresis_h"]) * height,
    )
    right_events = _lift_events(
        foot_heights["r"],
        float(thresholds["lift_height_h"]) * height,
        float(thresholds["lift_hysteresis_h"]) * height,
    )
    contact_l = (foot_heights["l"] < float(thresholds["contact_height_h"]) * height) & (
        foot_speeds["l"] < float(thresholds["contact_speed_h_per_s"]) * height
    )
    contact_r = (foot_heights["r"] < float(thresholds["contact_height_h"]) * height) & (
        foot_speeds["r"] < float(thresholds["contact_speed_h_per_s"]) * height
    )

    min_foot = np.minimum(foot_heights["l"], foot_heights["r"])
    penetration_fraction = float(np.mean(min_foot < float(thresholds["penetration_height_h"]) * height)) if frames else 0.0
    near_mask = np.concatenate(
        (
            foot_heights["l"] < float(thresholds["near_floor_height_h"]) * height,
            foot_heights["r"] < float(thresholds["near_floor_height_h"]) * height,
        )
    )
    near_speeds = np.concatenate((foot_speeds["l"], foot_speeds["r"]))[near_mask]
    near_floor_speed_p95_h_s = float(np.percentile(near_speeds, 95) / height) if near_speeds.size else 0.0

    glitch = np.zeros(frames, dtype=bool)
    glitch |= _angular_glitch(clip, fps, float(thresholds["angular_speed_max_rad_s"]))
    if frames > 1:
        jumps = np.linalg.norm(np.diff(root_position, axis=0), axis=1) > float(thresholds["root_jump_height_h"]) * height
        glitch[1:] |= jumps
    if penetration_fraction > float(thresholds["penetration_reject_fraction"]):
        glitch |= True

    # Head above the lowest joint per frame, in body heights: idle must be an upright stand (rule 7A.2, v2).
    head_index = pc._joint_index(spec, "head")
    head_height_h = (
        (positions[:, head_index, 2] - positions[:, :, 2].min(axis=1)) / height
        if head_index is not None else np.ones(frames)
    )

    return {
        "positions": positions,
        "head_height_h": head_height_h,
        "root_index": root_index,
        "root_xy": root_xy,
        "smoothed_speed": smoothed_speed,
        "forward_vectors": forward_vectors,
        "heading": heading,
        "foot_heights": foot_heights,
        "foot_speeds": foot_speeds,
        "left_events": left_events,
        "right_events": right_events,
        "left_contact": contact_l,
        "right_contact": contact_r,
        "glitch": glitch,
        "penetration_fraction": penetration_fraction,
        "near_floor_speed_p95_h_s": near_floor_speed_p95_h_s,
        "rest_height": height,
        "rest_extent": rest_extent,
        "fps": fps,
        "frames": frames,
    }


def _measurement_reason_none(reason: str, values: dict[str, Any]) -> dict[str, Any]:
    values["action"] = None
    values["reason"] = reason
    return values


def _measure_window(signals: dict[str, Any], thresholds: dict[str, Any], start: int) -> dict[str, Any] | None:
    frames = int(thresholds["window_frames"])
    total = int(signals["frames"])
    if start < 0 or start + frames > total:
        return None
    end = start + frames
    height = float(signals["rest_height"])
    if signals["glitch"][start:end].any():
        return _measurement_reason_none("glitch", {})
    forward = signals["forward_vectors"][start]
    if not np.all(np.isfinite(forward)):
        return _measurement_reason_none("missing_forward", {})
    heading_delta = _heading_change(signals["heading"], start, end)
    if not math.isfinite(heading_delta):
        return _measurement_reason_none("missing_heading", {})

    root_slice = signals["root_xy"][start:end]
    displacement = root_slice[-1] - root_slice[0]
    horizontal_range = float(np.ptp(root_slice, axis=0).max())
    d_f = float(np.dot(displacement, forward))
    d_l = float(abs(np.dot(displacement, np.array([-forward[1], forward[0]], dtype=np.float64))))
    mean_speed = float(np.mean(signals["smoothed_speed"][start:end]))
    edge = max(1, int(round(float(thresholds.get("walk_forward_edge_seconds", 0.5)) * float(signals["fps"]))))
    expected = float(np.linalg.norm(displacement)) / max(frames - 1, 1) * edge
    edge_start = float(np.linalg.norm(root_slice[min(edge, frames - 1)] - root_slice[0])) / max(expected, 1e-9)
    edge_end = float(np.linalg.norm(root_slice[-1] - root_slice[max(frames - 1 - edge, 0)])) / max(expected, 1e-9)
    left_events = _events_in_window(signals["left_events"], start, end)
    right_events = _events_in_window(signals["right_events"], start, end)
    alternating = 2 * min(len(left_events), len(right_events))
    event_max_heights = [event[2] for event in left_events + right_events]
    lift_min = min(event_max_heights) if event_max_heights else 0.0
    contact_fraction = float(np.mean(signals["left_contact"][start:end] & signals["right_contact"][start:end]))
    max_foot_height = float(max(left_events and [event[2] for event in left_events] or [0.0]))
    right_max = float(max([event[2] for event in right_events] or [0.0]))

    measurement = {
        "start_frame": int(start),
        "end_frame": int(end),
        "d_f": d_f,
        "d_l": d_l,
        "heading_change_rad": float(heading_delta),
        "horizontal_range": horizontal_range,
        "mean_speed_h_per_s": float(mean_speed / height) if height else 0.0,
        "left_lift_events": int(len(left_events)),
        "right_lift_events": int(len(right_events)),
        "alternating_lift_events": int(alternating),
        "min_lift_height_h": float(lift_min / height) if height else 0.0,
        "max_lift_height_l_h": float(max_foot_height / height) if height else 0.0,
        "max_lift_height_r_h": float(right_max / height) if height else 0.0,
        "contact_fraction": contact_fraction,
        "head_height_median_h": float(np.median(signals["head_height_h"][start:end])),
        "edge_motion_share_start": edge_start,
        "edge_motion_share_end": edge_end,
        "penetration_fraction": float(signals["penetration_fraction"]),
        "near_floor_foot_speed_p95_h_s": float(signals["near_floor_speed_p95_h_s"]),
        "left_lift_height_min_m": float(left_events and min(event[2] for event in left_events) or 0.0),
        "right_lift_height_min_m": float(min(event[2] for event in right_events) if right_events else 0.0),
    }

    heading_deg = math.degrees(abs(heading_delta))
    if (
        d_f >= float(thresholds["walk_forward_min_forward_h"]) * height
        and heading_deg <= float(thresholds["walk_forward_max_heading_deg"])
        and d_l <= float(thresholds["walk_forward_max_lateral_h"]) * height
        and alternating >= 2
        and measurement["mean_speed_h_per_s"] <= float(thresholds["walk_forward_max_speed_h_per_s"])
        and min(edge_start, edge_end) >= float(thresholds.get("walk_forward_min_edge_motion_share", 0.0))
    ):
        measurement["action"] = "walk_forward"
        return measurement
    if (
        horizontal_range <= float(thresholds["walk_in_place_max_horizontal_range_h"]) * height
        and heading_deg <= float(thresholds["walk_in_place_max_heading_deg"])
        and alternating >= int(thresholds["walk_in_place_min_alternating_lift_events"])
        and lift_min >= float(thresholds["walk_in_place_min_lift_h"]) * height
    ):
        measurement["action"] = "walk_in_place"
        return measurement
    if (
        horizontal_range <= float(thresholds["idle_max_horizontal_range_h"]) * height
        and heading_deg <= float(thresholds["idle_max_heading_deg"])
        and alternating == int(thresholds["idle_min_alternating_lift_events"])
        and contact_fraction >= float(thresholds["idle_min_contact_fraction"])
    ):
        measurement["action"] = "idle"
        return measurement
    return _measurement_reason_none("no_label", measurement)


# Plan rule 1.10 (v2, 5 December): D1.1 is neutral game locomotion. A native window is rejected when its
# source text names an animal or character imitation, another activity, or a strong style. Those takes
# belong to D2, where style is part of the taxonomy.
_STYLE_OR_MIXED = (
    r"\b(?:cat|chicken|dinosaur|dog|monkey|bird|bear|duck|penguin|elephant|gorilla|horse|animal)s?\b",
    r"\b(?:mickey|frankenstein|robot|monster|ghost|zombie|mummy)\b",
    r"\b(?:punch|kick|chop|stretch|squat|shake|hop|skip|leap|jump|fall|flip|spin|cartwheel|handstand)\w*\b",
    r"\bhands?\b", r"\barms?\s+out\b", r"\bbalanc\w*\b", r"\bobstacle\w*\b", r"\bstep\w*\s+over\b",
    r"\bsearch\w*\b", r"\bsneak\w*\b", r"\bstealth\w*\b", r"\bstiff\b", r"\bbent\b", r"\btoes?\b",
    r"\btiptoe\w*\b", r"\bang(?:er|ry)\b", r"\bfrustrat\w*\b", r"\bmope\b", r"\bcareful\w*\b",
    r"\bwounded\b", r"\binjur\w*\b", r"\bexaggerat\w*\b",
    # v1.1r1 (reviewer, 6A.3): the styles of the D2.1 taxonomy that D1.1's rows carried ("sad walk forward",
    # "confident walk forward"), walking on the balls of the feet ("fwd ball walk"), and a session styled as a whole.
    r"\bsad\b", r"\bhapp\w*\b", r"\bjoy\w*\b", r"\btired\b", r"\bexhaust\w*\b", r"\bproud\w*\b",
    r"\bconfident\w*\b", r"\bswagger\w*\b", r"\bstrut\w*\b", r"\belderly\b", r"\bball\s+walk\w*\b",
    r"\bstyled\b", r"\bhair\b", r"\blink\w*\s+arms?\b",   # "fix hair and walk forward", "link arms, walk"
)
# CMU subjects whose whole session is styled; the trial text alone does not say so ("Start Walk Left" in 131).
# From the subject titles of CMU's index (sources/cmu-mocap/trial-index.html).
STYLED_CMU_SUBJECTS = {"131": "Michael Jackson styled motions"}


def _source_agreement(action: str, source_label: str, agreement_text: str = "", bad_transition: bool = False) -> bool:
    norm = _normalize_source_label(source_label)
    text = str(agreement_text or "")
    if bad_transition:
        return False
    if any(re.search(pattern, text, re.IGNORECASE) for pattern in _STYLE_OR_MIXED):
        return False
    if action == "idle" and norm == "walk_forward":
        # Plan 7A.3: only the standing lead-in of a walk trial ("stand to walk") may give idle windows.
        if not re.search(r"\bstand\w*\b", text, re.IGNORECASE):
            return False
        return not _text_disqualified("idle", text, allow=(r"\bwalk\w*\b",))
    if norm != action:
        return False
    if _text_disqualified(action, text):
        return False
    if action == "walk_forward" and re.search(r"\bmarch\w*\b", text, re.IGNORECASE):
        return bool(re.search(r"\bmarch\w*\b.*\bforward\b|\bforward\b.*\bmarch\w*\b", text, re.IGNORECASE))
    return True


def _passes_window_quality(action: str, measurement: dict[str, Any], source_flags: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    mapping_confidence = float(source_flags.get("mapping_confidence", 0.0))
    lr_mismatch = bool(source_flags.get("lr_mismatch", False))
    penetration_fraction = float(measurement.get("penetration_fraction", 0.0))
    near_floor_speed = float(measurement.get("near_floor_foot_speed_p95_h_s", 0.0))
    contact_fraction = float(measurement.get("contact_fraction", 0.0))
    if action == "walk_forward":
        return (
            mapping_confidence >= float(thresholds["walk_forward_min_mapping_confidence"])
            and not lr_mismatch
            and penetration_fraction <= float(thresholds["penetration_reject_fraction"])
        )
    if action in {"walk_in_place", "march_in_place"}:
        return (
            mapping_confidence >= float(thresholds[f"{action}_min_mapping_confidence"])
            and not lr_mismatch
            and contact_fraction >= float(thresholds[f"{action}_min_contact_fraction"])
            and near_floor_speed <= float(thresholds[f"{action}_max_near_floor_foot_speed_p95_h_s"])
            and penetration_fraction <= float(thresholds[f"{action}_max_penetration_fraction"])
        )
    if action == "idle":
        return (
            mapping_confidence >= float(thresholds["idle_min_mapping_confidence"])
            and not lr_mismatch
            and contact_fraction >= float(thresholds["idle_min_contact_fraction"])
            and float(measurement.get("head_height_median_h", 1.0)) >= float(thresholds.get("idle_min_head_height_h", 0.93))
            and near_floor_speed <= float(thresholds["idle_max_near_floor_foot_speed_p95_h_s"])
            and penetration_fraction <= float(thresholds["idle_max_penetration_fraction"])
        )
    return False


def _choose_starts(starts: list[int], maximum: int) -> list[int]:
    if not starts:
        return []
    if len(starts) <= maximum:
        return list(starts)
    indices = np.linspace(0, len(starts) - 1, num=maximum, dtype=int)
    return [starts[index] for index in sorted(set(int(value) for value in indices))]


def _duplicate_vector(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    positions = joint_positions(clip_world(spec, clip))
    rest = joint_positions(rest_world(spec))
    extent = float(max(np.ptp(rest, axis=0).max(), 1e-6))
    root_index = _root_index(spec)
    relative = positions - positions[:, root_index : root_index + 1, :]
    frame_indices = np.linspace(0, relative.shape[0] - 1, num=20, dtype=int)
    return np.asarray(relative[frame_indices].reshape(-1) / extent, dtype=np.float64)


def _array_hash(spec: ArticulationSpec, clip: MotionClip) -> str:
    digest = hashlib.sha256()
    digest.update(spec.model_dump_json().encode("utf-8"))
    digest.update(np.ascontiguousarray(clip.rotations, dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(clip.root_translation, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _clip_with_root(clip: MotionClip, root_translation: np.ndarray) -> MotionClip:
    return MotionClip(
        joint_ids=list(clip.joint_ids),
        fps=float(clip.fps),
        rotations=np.asarray(clip.rotations, dtype=np.float64),
        root_translation=np.asarray(root_translation, dtype=np.float64),
        translations=None if clip.translations is None else np.asarray(clip.translations, dtype=np.float64),
        contacts=None if clip.contacts is None else np.asarray(clip.contacts, dtype=bool),
        contact_ids=list(clip.contact_ids),
        name=clip.name,
        source=clip.source,
        licence=clip.licence,
    )


def _yaw_to_transform(yaw: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(yaw, dtype=np.float64)
    return matrix


def _canonical_window(take: dict[str, Any], signals: dict[str, Any], start: int, measurement: dict[str, Any]) -> Candidate:
    frames = int(measurement["end_frame"])
    window_clip = MotionClip(
        joint_ids=list(take["clip"].joint_ids),
        fps=float(take["clip"].fps),
        rotations=np.asarray(take["clip"].rotations[start:frames], dtype=np.float64),
        root_translation=np.asarray(take["clip"].root_translation[start:frames], dtype=np.float64),
    )
    forward = signals["forward_vectors"][start]
    yaw = pc._yaw_to_forward(np.asarray(forward, dtype=np.float64))
    spec = pc._rotate_spec(take["spec"], yaw)
    clip = pc._rotate_clip(window_clip, yaw)
    root = np.asarray(clip.root_translation, dtype=np.float64).copy()
    origin = root[0, :2].copy()
    root[:, 0] -= float(origin[0])
    root[:, 1] -= float(origin[1])
    clip = _clip_with_root(clip, root)
    features = np.asarray(motion_features.clip_features(spec, clip), dtype=np.float32)
    pos_vector = _duplicate_vector(spec, clip)
    action = str(measurement["action"])
    row_id = f"{_safe_id(take['source_id'])}__{_safe_id(take['take_id'])}__{_safe_id(action)}__{start:04d}"
    source_flags = dict(take["source_flags"])
    flags = {
        "lr_mismatch": bool(source_flags.get("lr_mismatch", False)),
        "mapping_confidence": float(source_flags.get("mapping_confidence", 0.95)),
        "mapping_suggestions": list(source_flags.get("mapping_suggestions", [])),
        "roundtrip_max_rig_extent": float(source_flags.get("roundtrip_max_rig_extent", 0.0)),
        "glitch": False,
        "penetration_fraction": float(measurement["penetration_fraction"]),
        "near_floor_foot_speed_p95_h_s": float(measurement["near_floor_foot_speed_p95_h_s"]),
        "source_label_agrees": True,
        "derived": None,
        "mirrored": False,
        "trimmed": False,
    }
    source_data = {
        "source_id": take["source_id"],
        "take_id": take["take_id"],
        "performer_id": take["performer_id"],
        "rig_id": take["rig_id"],
        "caption_original": take["caption_original"],
        "provenance_text": take["provenance_text"],
        "provenance": take["provenance"],
        "fps_source": float(take["fps_source"]),
        "units_to_m": float(take["units_to_m"]),
        "rest_height": float(take["rest_height"]),
        "ground_z_source": float(take["ground_z_source"]),
        "source_sha256": take["spec"].source_sha256,
        "array_sha256": _array_hash(spec, clip),
    }
    return Candidate(
        row_id=row_id,
        source_id=take["source_id"],
        take_id=take["take_id"],
        performer_id=take["performer_id"],
        rig_id=take["rig_id"],
        caption_original=take["caption_original"],
        action=action,
        source_label=str(take["source_label"]),
        start_frame=start,
        end_frame=frames,
        spec=spec,
        clip=clip,
        features=features,
        pos_vector=pos_vector,
        array_sha256=source_data["array_sha256"],
        transform=_yaw_to_transform(yaw) @ np.asarray(take["transform"], dtype=np.float64),
        measurement=dict(measurement),
        flags=flags,
        source_data=source_data,
    )


def _windows_from_take(take: dict[str, Any], signals: dict[str, Any], thresholds: dict[str, Any]) -> tuple[list[Candidate], list[dict[str, Any]]]:
    frames = int(signals["frames"])
    window_frames = int(thresholds["window_frames"])
    if frames < window_frames:
        return [], [{"source_id": take["source_id"], "take_id": take["take_id"], "reason": "too_short", "frames": frames}]
    agreement_text = _take_transition_text(take)
    source_label = _infer_source_label(take)
    bad_transition = _bad_transition_text(agreement_text)
    take["source_label"] = source_label
    starts_by_action: dict[str, list[int]] = defaultdict(list)
    mismatch_counts: Counter[str] = Counter()
    none_counts: Counter[str] = Counter()
    for start in range(0, frames - window_frames + 1, int(thresholds["window_stride"])):
        measurement = _measure_window(signals, thresholds, start)
        if not measurement or not measurement.get("action"):
            none_counts[str((measurement or {}).get("reason", "no_label"))] += 1
            continue
        action = str(measurement["action"])
        if action == "walk_in_place" and source_label == "march_in_place":
            action = "march_in_place"
            measurement["action"] = action
        if not _source_agreement(action, source_label, agreement_text, bad_transition):
            mismatch_counts[f"{source_label}:{action}"] += 1
            continue
        if not _passes_window_quality(action, measurement, take.get("source_flags", {}), thresholds):
            mismatch_counts[f"quality:{action}"] += 1
            continue
        starts_by_action[action].append(start)

    candidates: list[Candidate] = []
    for action, starts in starts_by_action.items():
        chosen = _choose_starts(starts, int(thresholds["windows_per_take_action"]))
        for start in chosen:
            measurement = _measure_window(signals, thresholds, start)
            if not measurement:
                continue
            measurement["source_label_agrees"] = True
            candidates.append(_canonical_window(take, signals, start, measurement))

    rejections: list[dict[str, Any]] = []
    if not candidates:
        rejections.append(
            {
                "source_id": take["source_id"],
                "take_id": take["take_id"],
                "reason": "no_windows",
                "source_label": source_label,
                "none_counts": dict(none_counts),
                "mismatch_counts": dict(mismatch_counts),
            }
        )
    elif mismatch_counts or none_counts:
        rejections.append(
            {
                "source_id": take["source_id"],
                "take_id": take["take_id"],
                "reason": "partial_windows",
                "source_label": source_label,
                "none_counts": dict(none_counts),
                "mismatch_counts": dict(mismatch_counts),
                "accepted_counts": {action: len(starts_by_action[action]) for action, starts in starts_by_action.items()},
            }
        )
    return candidates, rejections


def _exact_dedup(candidates: list[Candidate]) -> tuple[list[Candidate], int]:
    seen: dict[str, Candidate] = {}
    kept: list[Candidate] = []
    duplicates = 0
    for candidate in candidates:
        current = seen.get(candidate.array_sha256)
        if current is None:
            seen[candidate.array_sha256] = candidate
            kept.append(candidate)
            continue
        duplicates += 1
        if ACTION_PRIORITIES.get(candidate.action, 0) > ACTION_PRIORITIES.get(current.action, 0):
            kept[kept.index(current)] = candidate
            seen[candidate.array_sha256] = candidate
    return kept, duplicates


def _derived_parent_ok(parent: Candidate, thresholds: dict[str, Any]) -> bool:
    if parent.action != "walk_forward" or parent.derived or bool(parent.flags.get("mirrored", False)):
        return False
    if parent.source_label != "walk_forward" or _bad_transition_text(_candidate_transition_text(parent)):
        return False
    mapping_confidence = float(parent.flags.get("mapping_confidence", 0.95))
    if mapping_confidence < float(thresholds["derived_parent_min_mapping_confidence"]) or bool(parent.flags.get("lr_mismatch", False)):
        return False
    measurement = parent.measurement
    height = float(parent.source_data.get("rest_height", 0.0)) or 1.0
    lateral_h = float(measurement.get("d_l", 0.0)) / height
    return (
        float(measurement.get("penetration_fraction", 0.0)) <= float(thresholds["derived_parent_max_penetration_fraction"])
        and abs(float(measurement.get("heading_change_rad", math.nan))) <= float(thresholds["derived_parent_max_heading_change_rad"])
        and lateral_h <= float(thresholds["derived_parent_max_lateral_h"])
    )


def _make_derived(parent: Candidate, thresholds: dict[str, Any]) -> Candidate | None:
    root = np.asarray(parent.clip.root_translation, dtype=np.float64).copy()
    root[:, 0] = float(root[0, 0])
    root[:, 1] = float(root[0, 1])
    clip = _clip_with_root(parent.clip, root)
    signals = _take_signals(parent.spec, clip, parent.measurement.get("rest_height") or parent.source_data["rest_height"], thresholds)
    if signals is None:
        return None
    measurement = _measure_window(signals, thresholds, 0)
    if not measurement or measurement.get("action") != "walk_in_place":
        return None
    measurement["source_label_agrees"] = (
        parent.source_label == "walk_forward"
        and not _bad_transition_text(_candidate_transition_text(parent))
    )
    features = np.asarray(motion_features.clip_features(parent.spec, clip), dtype=np.float32)
    pos_vector = _duplicate_vector(parent.spec, clip)
    flags = dict(parent.flags)
    flags.update(
        {
            "derived": "root_horizontal_removed",
            "parent_row_id": parent.row_id,
            "source_label_agrees": bool(measurement["source_label_agrees"]),
        }
    )
    row_id = f"{parent.row_id}__derived"
    source_data = dict(parent.source_data)
    source_data["array_sha256"] = _array_hash(parent.spec, clip)
    return Candidate(
        row_id=row_id,
        source_id=parent.source_id,
        take_id=parent.take_id,
        performer_id=parent.performer_id,
        rig_id=parent.rig_id,
        caption_original=parent.caption_original,
        action="walk_in_place",
        source_label=parent.source_label,
        start_frame=0,
        end_frame=60,
        spec=parent.spec,
        clip=clip,
        features=features,
        pos_vector=pos_vector,
        array_sha256=source_data["array_sha256"],
        transform=np.asarray(parent.transform, dtype=np.float64).copy(),
        measurement=dict(measurement),
        flags=flags,
        source_data=source_data,
        derived="root_horizontal_removed",
        parent_row_id=parent.row_id,
    )


def _swap_semantics(spec: ArticulationSpec) -> ArticulationSpec:
    joints = []
    for joint in spec.joints:
        semantic = joint.semantic
        side = joint.side
        updates: dict[str, Any] = {}
        if semantic:
            if semantic.endswith("_l"):
                updates["semantic"] = f"{semantic[:-2]}_r"
                side = "r"
            elif semantic.endswith("_r"):
                updates["semantic"] = f"{semantic[:-2]}_l"
                side = "l"
        if joint.side == "l":
            side = "r"
        elif joint.side == "r":
            side = "l"
        if side != joint.side:
            updates["side"] = side
        joints.append(joint.model_copy(update=updates) if updates else joint)
    return spec.model_copy(update={"joints": joints})


def _mirror_candidate_ok(candidate: Candidate, thresholds: dict[str, Any]) -> bool:
    mapping_confidence = float(candidate.flags.get("mapping_confidence", 0.95))
    penetration_fraction = float(candidate.measurement.get("penetration_fraction", 0.0))
    return (
        mapping_confidence >= float(thresholds["mirrored_min_mapping_confidence"])
        and penetration_fraction <= float(thresholds["mirrored_max_penetration_fraction"])
        and not bool(candidate.flags.get("lr_mismatch", False))
    )


def _mirror_candidate(candidate: Candidate) -> Candidate:
    spec = _swap_semantics(pc._rotate_spec(candidate.spec, MIRROR))
    clip = pc._rotate_clip(candidate.clip, MIRROR)
    root = np.asarray(clip.root_translation, dtype=np.float64).copy()
    origin = root[0, :2].copy()
    root[:, 0] -= float(origin[0])
    root[:, 1] -= float(origin[1])
    clip = _clip_with_root(clip, root)
    features = np.asarray(motion_features.clip_features(spec, clip), dtype=np.float32)
    pos_vector = _duplicate_vector(spec, clip)
    flags = dict(candidate.flags)
    flags.update({"mirrored": True, "parent_row_id": candidate.row_id, "derived": flags.get("derived")})
    measurement = dict(candidate.measurement)
    measurement["mirrored"] = True
    source_data = dict(candidate.source_data)
    source_data["array_sha256"] = _array_hash(spec, clip)
    row_id = f"{candidate.row_id}__mirror"
    return Candidate(
        row_id=row_id,
        source_id=candidate.source_id,
        take_id=candidate.take_id,
        performer_id=candidate.performer_id,
        rig_id=candidate.rig_id,
        caption_original=candidate.caption_original,
        action=candidate.action,
        source_label=candidate.source_label,
        start_frame=candidate.start_frame,
        end_frame=candidate.end_frame,
        spec=spec,
        clip=clip,
        features=features,
        pos_vector=pos_vector,
        array_sha256=source_data["array_sha256"],
        transform=_yaw_to_transform(MIRROR) @ np.asarray(candidate.transform, dtype=np.float64),
        measurement=measurement,
        flags=flags,
        source_data=source_data,
        derived=candidate.derived,
        parent_row_id=candidate.row_id,
        group_id=candidate.group_id,
        split=candidate.split,
    )


def _group_candidates(candidates: list[Candidate], thresholds: dict[str, Any]) -> tuple[UnionFind, dict[str, str]]:
    uf = UnionFind(len(candidates))
    performer_first: dict[str, int] = {}
    rig_first: dict[str, int] = {}
    take_first: dict[str, int] = {}
    for index, candidate in enumerate(candidates):
        if candidate.performer_id:
            key = f"{candidate.source_id}:{candidate.performer_id}"
            if key in performer_first:
                uf.union(index, performer_first[key])
            else:
                performer_first[key] = index
        if candidate.rig_id:
            key = f"{candidate.source_id}:{candidate.rig_id}"
            if key in rig_first:
                uf.union(index, rig_first[key])
            else:
                rig_first[key] = index
        key = f"{candidate.source_id}:{candidate.take_id}"
        if key in take_first:
            uf.union(index, take_first[key])
        else:
            take_first[key] = index

    duplicate_groups: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for index, candidate in enumerate(candidates):
        duplicate_groups[(candidate.source_id, candidate.rig_id, len(candidate.pos_vector))].append(index)

    threshold = float(thresholds["duplicate_cosine_similarity"])
    block_size = 256
    for indices in duplicate_groups.values():
        if len(indices) < 2:
            continue
        vectors = np.asarray([candidates[index].pos_vector for index in indices], dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1)
        normalized = np.divide(
            vectors,
            norms[:, None],
            out=np.zeros_like(vectors),
            where=norms[:, None] > 1e-8,
        )
        for block_start in range(0, len(indices), block_size):
            block_end = min(block_start + block_size, len(indices))
            similarity = normalized[block_start:block_end] @ normalized.T
            for offset in range(block_end - block_start):
                left = block_start + offset
                matches = np.where(similarity[offset, left + 1 :] > threshold)[0]
                for relative in matches:
                    uf.union(indices[left], indices[left + 1 + int(relative)])

    group_ids: dict[int, str] = {}
    for index in range(len(candidates)):
        root = uf.find(index)
        group_ids[index] = f"group_{root:05d}"
    return uf, group_ids


def _assign_splits(candidates: list[Candidate], group_ids: dict[int, str], thresholds: dict[str, Any]) -> dict[int, str]:
    if not candidates:
        return {}, 0
    group_counts: dict[str, Counter[str]] = defaultdict(Counter)
    group_totals: Counter[str] = Counter()
    for index, candidate in enumerate(candidates):
        group_id = group_ids[index]
        group_counts[group_id][candidate.action] += 1
        group_totals[group_id] += 1
    group_actions = {gid: {action for action, count in counts.items() if count > 0} for gid, counts in group_counts.items()}

    def full_group(gid: str) -> bool:
        return group_actions.get(gid, set()).issuperset(SPLIT_ACTIONS)
    global_counts = Counter()
    for counts in group_counts.values():
        global_counts.update(counts)
    total_rows = len(candidates)
    fractions = {
        "train": float(thresholds["train_fraction"]),
        "val": float(thresholds["val_fraction"]),
        "test": float(thresholds["test_fraction"]),
    }
    seed_count = int(thresholds["split_seed_count"])
    target_total = {split: max(1.0, float(total_rows) * fractions[split]) for split in SPLITS}
    max_group = max(group_totals.values()) if group_totals else 1
    best_assignment: dict[str, str] = {}
    best_score = math.inf
    best_valid = False
    best_seed = 0

    def split_group_count(assignment: dict[str, str], split: str) -> int:
        return sum(1 for assigned_split in assignment.values() if assigned_split == split)

    def valid_assignment(assignment: dict[str, str]) -> bool:
        split_actions = {split: set() for split in SPLITS}
        full_total = 0
        test_all = False
        for group_id, split in assignment.items():
            native = group_actions[group_id]
            split_actions[split].update(native)
            if full_group(group_id):
                full_total += 1
                if split == "test":
                    test_all = True
        if len(group_counts) >= len(SPLITS) and any(split_group_count(assignment, split) == 0 for split in SPLITS):
            return False
        return (
            all(action in split_actions[split] for split in SPLITS for action in SPLIT_ACTIONS)
            and full_total >= 2
            and test_all
        )

    def action_score(split: str, current: dict[str, Counter[str]], counts: Counter[str]) -> float:
        score = 0.0
        for action in ACTIONS:
            target = float(global_counts[action]) * fractions[split]
            after = float(current[split][action] + counts.get(action, 0))
            score += abs(after - target) / max(target, 1.0)
            if target > 0 and after == 0:
                score += 3.0
        return score

    exact_group_ids = sorted(group_counts)
    if len(exact_group_ids) == len(SPLITS) and all(full_group(gid) for gid in exact_group_ids):
        exact_best_assignment: dict[str, str] = {}
        exact_best_score = math.inf

        def consider_exact_assignment(assignment: dict[str, str]) -> None:
            nonlocal exact_best_assignment, exact_best_score
            if not valid_assignment(assignment):
                return
            current_actions = {split: Counter() for split in SPLITS}
            current_totals = Counter()
            for gid, split in assignment.items():
                current_actions[split].update(group_counts[gid])
                current_totals[split] += group_totals[gid]
            score = 0.0
            for split in SPLITS:
                for action in ACTIONS:
                    target = float(global_counts[action]) * fractions[split]
                    score += abs(float(current_actions[split][action]) - target) / max(target, 1.0)
                score += abs(float(current_totals[split]) - target_total[split]) / target_total[split]
            if score < exact_best_score:
                exact_best_score = score
                exact_best_assignment = dict(assignment)

        def enumerate_exact(index: int, assignment: dict[str, str], used: set[str]) -> None:
            if index == len(exact_group_ids):
                consider_exact_assignment(assignment)
                return
            gid = exact_group_ids[index]
            for split in SPLITS:
                if split in used:
                    continue
                assignment[gid] = split
                enumerate_exact(index + 1, assignment, used | {split})
                del assignment[gid]

        enumerate_exact(0, {}, set())
        if exact_best_assignment:
            return {index: exact_best_assignment[group_ids[index]] for index in range(len(candidates))}, 0

    for seed in range(seed_count):
        rng = np.random.default_rng(seed)
        groups = sorted(group_counts, key=lambda gid: (-group_totals[gid], gid))
        rng.shuffle(groups)
        current = {split: Counter() for split in SPLITS}
        current_total: Counter[str] = Counter()
        assignment: dict[str, str] = {}
        for group_id in groups:
            counts = group_counts[group_id]
            best_split = SPLITS[0]
            best_group_score = math.inf
            for split in SPLITS:
                after_total = float(current_total[split] + group_totals[group_id])
                deficit = max(0.0, target_total[split] - after_total)
                overflow = max(0.0, after_total - target_total[split])
                score = -deficit + 100.0 * overflow + action_score(split, current, counts)
                new_actions = sum(
                    1
                    for action in ACTIONS
                    if global_counts[action] > 0 and current[split][action] == 0 and counts.get(action, 0) > 0
                )
                score -= 20.0 * new_actions
                if full_group(group_id):
                    score -= 100.0 if split == "test" else 5.0
                if current_total[split] > target_total[split] + max_group:
                    score += 1000.0
                if score < best_group_score:
                    best_group_score = score
                    best_split = split
            assignment[group_id] = best_split
            current[best_split].update(counts)
            current_total[best_split] += group_totals[group_id]

        for _ in range(len(SPLITS) * len(ACTIONS)):
            changed = False
            for split in SPLITS:
                if changed:
                    break
                for action in ACTIONS:
                    if current[split][action] > 0 or global_counts[action] == 0:
                        continue
                    best_group = None
                    best_repair_score = math.inf
                    for group_id, donor_split in assignment.items():
                        if donor_split == split or group_counts[group_id].get(action, 0) == 0:
                            continue
                        if current[donor_split][action] <= 1:
                            continue
                        receiver_after = float(current_total[split] + group_totals[group_id])
                        donor_after = float(current_total[donor_split] - group_totals[group_id])
                        overflow = max(0.0, receiver_after - target_total[split])
                        shortfall = max(0.0, target_total[donor_split] - donor_after) * 0.5
                        score = (overflow + shortfall) * 100.0 + abs(receiver_after - target_total[split])
                        if current[donor_split][action] <= 2:
                            score += 10.0
                        if score < best_repair_score:
                            best_repair_score = score
                            best_group = group_id
                    if best_group is not None:
                        donor_split = assignment[best_group]
                        counts = group_counts[best_group]
                        current[donor_split].subtract(counts)
                        current_total[donor_split] -= group_totals[best_group]
                        assignment[best_group] = split
                        current[split].update(counts)
                        current_total[split] += group_totals[best_group]
                        changed = True
                        break
            if not changed:
                break

        for _ in range(len(group_counts)):
            full_groups = [gid for gid in assignment if full_group(gid)]
            full_total = len(full_groups)
            test_full = any(assignment[gid] == "test" for gid in full_groups)
            if test_full and full_total >= 2:
                break
            target = "test" if not test_full else max(SPLITS, key=lambda split: target_total[split] - current_total[split])
            movable = [gid for gid in full_groups if assignment[gid] != target]
            if not movable:
                break
            best_group = None
            best_repair_score = math.inf
            for group_id in movable:
                donor_split = assignment[group_id]
                receiver_after = float(current_total[target] + group_totals[group_id])
                donor_after = float(current_total[donor_split] - group_totals[group_id])
                overflow = max(0.0, receiver_after - target_total[target])
                shortfall = max(0.0, target_total[donor_split] - donor_after) * 0.5
                score = (overflow + shortfall) * 100.0 + abs(receiver_after - target_total[target])
                for action in ACTIONS:
                    if group_counts[group_id].get(action, 0) > 0 and current[donor_split][action] <= 1:
                        score += 100.0
                    if group_counts[group_id].get(action, 0) > 0 and current[target][action] == 0:
                        score -= 5.0
                if target == "test":
                    score -= 50.0
                if score < best_repair_score:
                    best_repair_score = score
                    best_group = group_id
            if best_group is None:
                break
            donor_split = assignment[best_group]
            counts = group_counts[best_group]
            current[donor_split].subtract(counts)
            current_total[donor_split] -= group_totals[best_group]
            assignment[best_group] = target
            current[target].update(counts)
            current_total[target] += group_totals[best_group]

        score = 0.0
        full_total = sum(1 for gid in assignment if full_group(gid))
        test_full = any(full_group(gid) and split == "test" for gid, split in assignment.items())
        score += 50.0 * max(0, 2 - full_total)
        if not test_full:
            score += 200.0
        for split in SPLITS:
            for action in ACTIONS:
                target = float(global_counts[action]) * fractions[split]
                score += abs(float(current[split][action]) - target) / max(target, 1.0)
            score += abs(float(current_total[split]) - target_total[split]) / target_total[split]
        is_valid = valid_assignment(assignment)
        if is_valid or score < best_score:
            best_assignment = assignment
            best_score = score
            best_valid = is_valid
            best_seed = seed
            if is_valid:
                break

    return {index: best_assignment[group_ids[index]] for index in range(len(candidates))}, best_seed


def _apply_derived_cap(candidates: list[Candidate], thresholds: dict[str, Any]) -> tuple[list[Candidate], list[dict[str, Any]]]:
    return list(candidates), []


def _apply_action_cap(candidates: list[Candidate], thresholds: dict[str, Any]) -> tuple[list[Candidate], list[dict[str, Any]]]:
    target = int(thresholds.get("action_target_windows", 0))
    if target <= 0:
        return candidates, []

    by_action: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_action[candidate.action].append(candidate)

    kept: list[Candidate] = []
    skipped: list[dict[str, Any]] = []
    for action in sorted(by_action):
        rows = by_action[action]
        if len(rows) <= target:
            kept.extend(rows)
            continue

        split_counts = Counter(row.split for row in rows)
        caps = {split: int(target * count / len(rows)) for split, count in split_counts.items()}
        allocated = sum(caps.values())
        remainders = sorted(
            ((target * count - len(rows) * caps[split], split) for split, count in split_counts.items()),
            reverse=True,
        )
        for _, split in remainders:
            if allocated >= target:
                break
            caps[split] += 1
            allocated += 1

        minimum_per_split = {split: min(3, count) for split, count in split_counts.items()}
        for split in sorted(split_counts):
            if caps[split] < minimum_per_split[split]:
                need = minimum_per_split[split] - caps[split]
                donors = sorted(
                    (donor for donor, cap in caps.items() if cap > minimum_per_split[donor]),
                    key=lambda donor: caps[donor] - minimum_per_split[donor],
                    reverse=True,
                )
                for donor in donors:
                    if need <= 0:
                        break
                    room = caps[donor] - minimum_per_split[donor]
                    move = min(need, room)
                    caps[donor] -= move
                    caps[split] += move
                    need -= move

        for split, cap in caps.items():
            rows_by_group: dict[str, list[Candidate]] = defaultdict(list)
            for row in rows:
                if row.split == split:
                    rows_by_group[row.group_id].append(row)

            def quality_key(item: Candidate) -> tuple[float, float, str]:
                mapping = item.flags.get("mapping_confidence", item.measurement.get("mapping_confidence", 0.95))
                return (-float(mapping), float(item.measurement.get("penetration_fraction", 0.0)), item.row_id)

            for group_rows in rows_by_group.values():
                group_rows.sort(key=quality_key)

            selected: list[Candidate] = []
            group_ids = sorted(rows_by_group)
            index = 0
            while len(selected) < cap:
                progressed = False
                for group_id in group_ids:
                    if len(selected) >= cap:
                        break
                    group_rows = rows_by_group[group_id]
                    if index < len(group_rows):
                        selected.append(group_rows[index])
                        progressed = True
                if not progressed:
                    break
                index += 1

            selected_ids = {candidate.row_id for candidate in selected}
            for row in rows:
                if row.split != split:
                    continue
                if row.row_id in selected_ids:
                    kept.append(row)
                else:
                    skipped.append(
                        {
                            "source_id": row.source_id,
                            "take_id": row.take_id,
                            "row_id": row.row_id,
                            "action": action,
                            "split": split,
                            "group_id": row.group_id,
                            "reason": "action_target_cap",
                            "target": target,
                        }
                    )
    return kept, skipped


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_row(candidate: Candidate, *, window_path: Path, window_sha256: str) -> dict[str, Any]:
    provenance = candidate.source_data["provenance"]
    rights = {
        "source_id": candidate.source_id,
        "licence": provenance.get("licence"),
        "bucket": provenance.get("bucket") or provenance.get("use"),
        "terms_url": provenance.get("terms_url"),
        "attribution": provenance.get("attribution"),
        "item_id": candidate.take_id,
        "item_sha256": candidate.source_data.get("source_sha256"),
        "window_sha256": candidate.array_sha256,
        "evaluation_only": bool(provenance.get("evaluation_only", False)),
    }
    flags = dict(candidate.flags)
    flags.setdefault("derived", candidate.derived)
    flags.setdefault("parent_row_id", candidate.parent_row_id)
    return {
        "row_id": candidate.row_id,
        "window_id": candidate.row_id,
        "action": candidate.action,
        "family": "humanoid",              # rule 1.12: the skeleton's family; D1.1 is human mocap only (v1.1r1)
        "behaviour": candidate.action,
        "source_id": candidate.source_id,
        "take_id": candidate.take_id,
        "performer_id": candidate.performer_id,
        "rig_id": candidate.rig_id,
        "group_id": candidate.group_id,
        "split": candidate.split,
        "rights": rights,
        "text": {
            "caption_canonical": CAPTIONS[candidate.action],
            "paraphrase_set": "paraphrases_v1.json",
            "caption_original": candidate.caption_original,
            "caption_ai": None,
        },
        "conversion": {
            "fps_source": float(candidate.source_data.get("fps_source", 30.0)),
            "fps": 30.0,
            "rest_height": float(candidate.source_data.get("rest_height", 0.0)),
            "ground_z": 0.0,
            "ground_z_source": float(candidate.source_data.get("ground_z_source", 0.0)),
            "units_to_m": float(candidate.source_data.get("units_to_m", 1.0)),
            "transform_version": "window_yaw_v1",
            "transform": np.asarray(candidate.transform, dtype=np.float64).tolist(),
            "mapping_confidence": float(candidate.flags.get("mapping_confidence", 0.95)),
            "mapping_suggestions": list(candidate.flags.get("mapping_suggestions", [])),
            "roundtrip_max_rig_extent": float(candidate.flags.get("roundtrip_max_rig_extent", 0.0)),
        },
        "flags": flags,
        "lineage": {
            "derived": candidate.derived,
            "parent_row_id": candidate.parent_row_id,
            "trimmed": bool(candidate.flags.get("trimmed", False)),
            "mirrored": bool(candidate.flags.get("mirrored", False)),
        },
        "measurements": candidate.measurement,
        "source_label": candidate.source_label,
        "source_label_agrees": bool(candidate.flags.get("source_label_agrees", False)),
        "window": {
            "start_frame": candidate.start_frame,
            "end_frame": candidate.end_frame,
            "frames": candidate.end_frame - candidate.start_frame,
            "fps": 30.0,
        },
        "file": window_path.relative_to(RUN_ROOT).as_posix(),
        "file_sha256": window_sha256,
        "thresholds_version": _thresholds()["version"],
    }


def _write_window(candidate: Candidate, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        spec_json=np.array(candidate.spec.model_dump_json()),
        joint_ids=np.array([joint.joint_id for joint in candidate.spec.joints]),
        rotations=np.asarray(candidate.clip.rotations, dtype=np.float32),
        root_translation=np.asarray(candidate.clip.root_translation, dtype=np.float32),
        features=np.asarray(candidate.features, dtype=np.float32),
        start_frame=np.array(int(candidate.start_frame), dtype=np.int32),
        end_frame=np.array(int(candidate.end_frame), dtype=np.int32),
        fps=np.array(30.0, dtype=np.float32),
        fps_source=np.array(float(candidate.source_data.get("fps_source", 30.0)), dtype=np.float32),
        units_to_m=np.array(float(candidate.source_data.get("units_to_m", 1.0)), dtype=np.float32),
        rest_height=np.array(float(candidate.source_data.get("rest_height", 0.0)), dtype=np.float32),
        ground_z=np.array(0.0, dtype=np.float32),
        ground_z_source=np.array(float(candidate.source_data.get("ground_z_source", 0.0)), dtype=np.float32),
        transform=np.asarray(candidate.transform, dtype=np.float32),
        source_id=np.array(candidate.source_id),
        take_id=np.array(candidate.take_id),
        performer_id=np.array(candidate.performer_id),
        rig_id=np.array(candidate.rig_id),
        action=np.array(candidate.action),
        row_id=np.array(candidate.row_id),
        group_id=np.array(candidate.group_id),
        split=np.array(candidate.split),
        caption_original=np.array(candidate.caption_original),
        provenance=np.array(candidate.source_data["provenance_text"]),
        flags=np.array(json.dumps(candidate.flags, sort_keys=True)),
        measurements=np.array(json.dumps(candidate.measurement, sort_keys=True)),
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def _write_paraphrases(path: Path, overwrite: bool) -> None:
    payload = {
        "version": "v1.3-proposed",
        "approved": False,
        "actions": sorted(ACTIONS),
        "walk_forward": [
            "A person walks forward.",
            "Someone walks straight ahead.",
            "A figure walks ahead at a steady pace.",
        ],
        "walk_in_place": [
            "A person walks in place.",
            "Someone steps in place.",
            "A figure walks on the spot.",
        ],
        "march_in_place": [
            "A person marches in place.",
            "Someone marches on the spot.",
            "A figure marches without moving forward.",
        ],
        "idle": [
            "A person stands still.",
            "Someone waits standing upright.",
            "A figure remains idle.",
        ],
    }
    if path.exists() and not overwrite:
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        if existing.get("version") == payload["version"] and set(existing.keys()) & set(ACTIONS) == set(ACTIONS):
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _require_pre_window_gate() -> tuple[list[str], list[dict[str, Any]], dict[str, list[str]]]:
    """Plan 4.5 (v2). A source stops on a reader-level failure in its sample, or when reader-level
    failures exceed 5% or content failures 25% of the whole source. Otherwise each failing take is
    rejected on its own (``kinematic_gate``) and the source stays."""
    if not GATE_PATH.exists():
        raise SystemExit("pre-window gate missing; run checks.py --source all")
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    if gate.get("gate_version") != GATE_VERSION:
        raise SystemExit(f"pre-window gate version mismatch: {gate.get('gate_version')}")
    by_source = gate.get("by_source", {})
    if not isinstance(by_source, dict) or not by_source:
        raise SystemExit("pre-window gate has no evaluated sources")
    limits = gate.get("thresholds", {})
    max_reader = float(limits.get("max_reader_failure_fraction", 0.05))
    max_content = float(limits.get("max_content_failure_fraction", 0.25))
    allowed_sources: list[str] = []
    stopped_sources: list[dict[str, Any]] = []
    for source_id, counts in sorted(by_source.items()):
        evaluated = int(counts.get("evaluated", 0))
        reader = int(counts.get("reader_failed", 0))
        content = int(counts.get("content_failed", 0))
        sample_reader = int(counts.get("sample_reader_failed", 0))
        reason = None
        if evaluated == 0:
            reason = "pre_window_gate_not_evaluated"
        elif sample_reader > 0:
            reason = "reader_failure_in_sample"
        elif reader / evaluated > max_reader:
            reason = "reader_failure_rate"
        elif content / evaluated > max_content:
            reason = "content_failure_rate"
        if reason is None:
            allowed_sources.append(str(source_id))
        else:
            stopped_sources.append({"source_id": str(source_id), "reason": reason, **{k: int(v) for k, v in counts.items()}})
    if not allowed_sources:
        raise SystemExit(f"pre-window gate failed for all sources: {[entry['source_id'] for entry in stopped_sources]}")
    rejected_takes = {
        f"{row['source_id']}/{row['take_id']}": list(row.get("failures", []))
        for row in gate.get("results", [])
        if not row.get("ok")
    }
    policy = {
        "gate_version": GATE_VERSION,
        "allowed_sources": allowed_sources,
        "stopped_sources": stopped_sources,
        "rejected_takes": len(rejected_takes),
        "sample_per_source": gate.get("sample_per_source"),
        "seed": gate.get("seed"),
    }
    GATE_POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    GATE_POLICY_PATH.write_text(json.dumps(policy, indent=2, sort_keys=True), encoding="utf-8")
    return allowed_sources, stopped_sources, rejected_takes


def main(argv: list[str] | None = None) -> None:
    RunPaths.require(RUN_ROOT)
    if argv and "--profile" in argv:   # D2.1 (plan 8.0a): its own module; D1.1's profile below is unchanged
        from . import profile_d21

        profile_d21.main(argv)
        return
    parser = argparse.ArgumentParser(description="Measure, label, window, deduplicate, split, and write D1 locomotion windows.")
    parser.add_argument("--limit-takes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    allowed_sources, stopped_sources, gate_rejected_takes = _require_pre_window_gate()
    thresholds = _thresholds()
    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2, sort_keys=True), encoding="utf-8")
    _write_paraphrases(PARAPHRASES_PATH, args.overwrite)

    all_take_paths = sorted(CONVERTED_DIR.rglob("*.npz"))
    candidates: list[Candidate] = []
    rejections: list[dict[str, Any]] = []
    for path in all_take_paths:
        if path.parent.name not in allowed_sources:
            rejections.append(
                {
                    "source_id": path.parent.name,
                    "take_id": path.stem,
                    "reason": "source_gate_failed",
                }
            )
    take_paths = []
    for path in all_take_paths:
        if path.parent.name not in allowed_sources:
            continue
        gate_failures = gate_rejected_takes.get(f"{path.parent.name}/{path.stem}")
        if gate_failures is not None:
            rejections.append({"source_id": path.parent.name, "take_id": path.stem, "reason": "kinematic_gate",
                               "detail": {"failures": gate_failures}})
            continue
        take_paths.append(path)
    if args.limit_takes is not None:
        take_paths = take_paths[: args.limit_takes]
    take_count = 0
    for path in take_paths:
        take = _load_take(path)
        if not take or "spec" not in take:
            reason = str((take or {}).get("reason", "load_failed"))
            detail = {key: value for key, value in (take or {}).items() if key not in {"path", "spec", "clip", "provenance"}}
            rejections.append({"source_id": path.parent.name, "take_id": path.stem, "reason": reason, "detail": detail})
            continue
        take_count += 1
        signals = _take_signals(take["spec"], take["clip"], float(take["rest_height"]), thresholds)
        if signals is None:
            rejections.append({"source_id": take["source_id"], "take_id": take["take_id"], "reason": "invalid_motion"})
            continue
        take_candidates, take_rejections = _windows_from_take(take, signals, thresholds)
        candidates.extend(take_candidates)
        rejections.extend(take_rejections)

    native = len(candidates)
    candidates, exact_duplicates = _exact_dedup(candidates)
    derived = []
    for candidate in list(candidates):
        if candidate.action == "walk_forward":
            child = _make_derived(candidate, thresholds)
            if child is not None:
                derived.append(child)
    candidates, derived_exact = _exact_dedup(candidates + derived)

    _, group_ids = _group_candidates(candidates, thresholds)
    for index, candidate in enumerate(candidates):
        candidate.group_id = group_ids[index]
    splits, split_seed = _assign_splits(candidates, group_ids, thresholds)
    for index, candidate in enumerate(candidates):
        candidate.split = splits[index]

    skipped_policy: list[dict[str, Any]] = []
    if bool(thresholds.get("derived_train_only", False)):
        filtered: list[Candidate] = []
        for candidate in candidates:
            if candidate.derived and candidate.split != "train":
                skipped_policy.append(
                    {
                        "source_id": candidate.source_id,
                        "take_id": candidate.take_id,
                        "row_id": candidate.row_id,
                        "reason": "derived_train_only",
                        "split": candidate.split,
                    }
                )
            else:
                filtered.append(candidate)
        candidates = filtered

    kept, skipped_derived = _apply_derived_cap(candidates, thresholds)
    rejections.extend(skipped_derived)
    rejections.extend(skipped_policy)

    nonmirrored, skipped_action_cap = _apply_action_cap(kept, thresholds)
    rejections.extend(skipped_action_cap)

    train_counts = Counter(candidate.action for candidate in nonmirrored if candidate.split == "train")
    action_counts = Counter(candidate.action for candidate in nonmirrored)
    native_train_count = sum(1 for candidate in nonmirrored if candidate.split == "train")
    mirror_fraction = float(thresholds.get("mirrored_train_max_fraction", 0.25))
    if mirror_fraction <= 0.0:
        mirror_limit = 0
    elif mirror_fraction >= 1.0:
        mirror_limit = len(kept)
    else:
        mirror_limit = int(native_train_count * mirror_fraction / (1.0 - mirror_fraction))
    action_target = int(thresholds.get("action_target_windows", 0))

    mirror_source = [
        candidate
        for candidate in nonmirrored
        if candidate.split == "train" and _mirror_candidate_ok(candidate, thresholds)
    ]
    mirror_source.sort(
        key=lambda candidate: (
            action_counts[candidate.action] + train_counts[candidate.action],
            -float(candidate.flags.get("mapping_confidence", 0.95)),
            float(candidate.measurement.get("penetration_fraction", 0.0)),
            candidate.row_id,
        )
    )
    mirrored: list[Candidate] = []
    mirrors_by_action: Counter[str] = Counter()
    used_ids = {candidate.row_id for candidate in nonmirrored}
    for candidate in mirror_source:
        if len(mirrored) >= mirror_limit:
            break
        if action_target > 0 and action_counts[candidate.action] + mirrors_by_action[candidate.action] >= action_target:
            continue
        mirror = _mirror_candidate(candidate)
        base = mirror.row_id
        suffix = 1
        while mirror.row_id in used_ids:
            mirror.row_id = f"{base}_{suffix:02d}"
            suffix += 1
        used_ids.add(mirror.row_id)
        mirrored.append(mirror)
        mirrors_by_action[candidate.action] += 1
    final_rows = nonmirrored + mirrored

    if WINDOWS_DIR.exists():
        for old in WINDOWS_DIR.rglob("*.npz"):
            if args.overwrite:
                old.unlink()
    manifest_rows: list[dict[str, Any]] = []
    for candidate in final_rows:
        path = WINDOWS_DIR / f"{_safe_id(candidate.row_id)}.npz"
        _write_window(candidate, path)
        manifest_rows.append(_manifest_row(candidate, window_path=path, window_sha256=_file_sha256(path)))
    _write_jsonl(MANIFEST_PATH, manifest_rows, overwrite=True)
    _write_jsonl(REJECTIONS_PATH, rejections, overwrite=True)
    groups: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        members = groups.setdefault(
            row["group_id"],
            {
                "row_ids": [],
                "source_ids": set(),
                "take_ids": set(),
                "performer_ids": set(),
                "rig_ids": set(),
                "actions": set(),
                "reasons": ["performer_id", "rig_id", "source_id", "near_duplicate_component"],
            },
        )
        members["row_ids"].append(row["row_id"])
        members["source_ids"].add(row["source_id"])
        members["take_ids"].add(row["take_id"])
        members["performer_ids"].add(row["performer_id"])
        members["rig_ids"].add(row["rig_id"])
        members["actions"].add(row["action"])
    GROUPS_PATH.write_text(json.dumps(groups, indent=2, sort_keys=True, default=list), encoding="utf-8")
    groups_by_split: dict[str, list[str]] = {split: [] for split in SPLITS}
    for row in manifest_rows:
        groups_by_split[row["split"]].append(row["group_id"])
    groups_by_split = {split: sorted(set(value)) for split, value in groups_by_split.items()}
    SPLITS_PATH.write_text(
        json.dumps(
            {
                "version": thresholds["version"],
                "seed": split_seed,
                "seed_search_count": thresholds["split_seed_count"],
                "algorithm": "native-action-coverage-greedy-repair-v1",
                "train": sorted(groups_by_split["train"]),
                "val": sorted(groups_by_split["val"]),
                "test": sorted(groups_by_split["test"]),
                "excluded_hashes": [],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    action_counts = Counter(row.action for row in final_rows)
    split_counts = Counter(row.split for row in final_rows)
    group_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in final_rows:
        group_split_counts[row.split][row.action] += 1
    print(
        json.dumps(
            {
                "takes_loaded": take_count,
                "native_windows": native,
                "derived_candidates": len(derived),
                "final_windows": len(final_rows),
                "exact_duplicates_removed": exact_duplicates + derived_exact,
                "action_counts": dict(action_counts),
                "split_counts": dict(split_counts),
                "split_action_counts": {split: dict(counter) for split, counter in group_split_counts.items()},
                "group_count": len({row.group_id for row in final_rows}),
                "groups_by_split": {split: len({row.group_id for row in final_rows if row.split == split}) for split in SPLITS},
                "allowed_sources": allowed_sources,
                "stopped_sources": stopped_sources,
                "gate_skipped_source_takes": sum(1 for rejection in rejections if rejection.get("reason") == "source_gate_failed"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
