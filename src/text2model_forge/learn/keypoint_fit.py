"""Fit a Forge humanoid to 3D body keypoints (COCO-17), e.g. AIST++'s ``keypoints3d`` (CC BY 4.0 annotations).

AIST++'s SMPL fits need the SMPL model files, whose licence is non-commercial (survey: ⛔). Its 3D keypoints do not.
This module turns them into Forge motion without SMPL:

1. :func:`canonicalize`: metres, Z up, facing -Y with the left on +X at the first frame, feet on the ground;
2. :func:`performer_rig`: a Forge humanoid (L1) with the performer's median limb lengths, standing in an A-pose;
3. :func:`fit`: per frame, each bone's world rotation from two vectors (its own direction, and a second
   reference that fixes the twist: the hip or shoulder line, or the plane of the knee or elbow bend), turned
   into local rotations down the hierarchy. Hands and feet have no keypoints of their own and follow their parent.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np

from ..articulation.contracts import ArticulationSpec
from ..articulation.motion import MotionClip, joint_positions, matrix_to_quat, rest_world
from ..articulation.skeletons import fit_template, template

COCO17 = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
          "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
K = {name: n for n, name in enumerate(COCO17)}
ANKLE_HEIGHT_M = 0.08


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _mid(kp: np.ndarray, a: str, b: str) -> np.ndarray:
    return (kp[..., K[a], :] + kp[..., K[b], :]) / 2


def canonicalize(keypoints: np.ndarray, *, unit_m: float = 1.0) -> np.ndarray:
    """(T, 17, 3) in any axis order and unit -> metres, Z up, facing -Y at frame 0, ankles at ankle height."""
    kp = np.asarray(keypoints, dtype=np.float64) * unit_m
    up = _unit((_mid(kp, "l_shoulder", "r_shoulder") - _mid(kp, "l_ankle", "r_ankle")).mean(axis=0))
    axis = int(np.argmax(np.abs(up)))
    z = np.zeros(3)
    z[axis] = np.sign(up[axis])
    left = kp[0, K["l_hip"]] - kp[0, K["r_hip"]]
    left = _unit(left - z * (left @ z))
    forward = np.cross(left, z)                     # Forge: left +X, up +Z -> forward -Y
    basis = np.stack([left, -forward, z])           # rows: new X, new Y, new Z in old coordinates
    out = kp @ basis.T
    root = _mid(out[0], "l_hip", "r_hip")
    out[..., 0] -= root[0]
    out[..., 1] -= root[1]
    ankles = out[:, [K["l_ankle"], K["r_ankle"]], 2]
    out[..., 2] += ANKLE_HEIGHT_M - float(np.percentile(ankles, 5))
    return out


def performer_rig(kp: np.ndarray) -> ArticulationSpec:
    """A Forge humanoid (L1) with the performer's median segment lengths, in an A-pose, Z up, facing -Y."""
    def length(a: str, b: str) -> float:
        return float(np.median(np.linalg.norm(kp[:, K[a]] - kp[:, K[b]], axis=1)))

    thigh = (length("l_hip", "l_knee") + length("r_hip", "r_knee")) / 2
    shin = (length("l_knee", "l_ankle") + length("r_knee", "r_ankle")) / 2
    upper = (length("l_shoulder", "l_elbow") + length("r_shoulder", "r_elbow")) / 2
    fore = (length("l_elbow", "l_wrist") + length("r_elbow", "r_wrist")) / 2
    hip_w = length("l_hip", "r_hip")
    shoulder_w = length("l_shoulder", "r_shoulder")
    torso = float(np.median(np.linalg.norm(_mid(kp, "l_shoulder", "r_shoulder") - _mid(kp, "l_hip", "r_hip"), axis=1)))
    head = float(np.median(np.linalg.norm(_mid(kp, "l_ear", "r_ear") - _mid(kp, "l_shoulder", "r_shoulder"), axis=1)))
    hip_z = ANKLE_HEIGHT_M + shin + thigh
    pelvis_z = hip_z + 0.05
    neck_z = hip_z + torso
    a = np.radians(30.0)  # A-pose: arms 30 degrees from vertical
    landmarks = {"pelvis": (0, 0, pelvis_z), "spine_01": (0, 0, pelvis_z + 0.25 * (neck_z - pelvis_z)),
                 "spine_02": (0, 0, pelvis_z + 0.5 * (neck_z - pelvis_z)), "chest": (0, 0, pelvis_z + 0.75 * (neck_z - pelvis_z)),
                 "neck": (0, 0, neck_z), "head": (0, 0, neck_z + head)}
    for side, s in (("l", 1.0), ("r", -1.0)):
        shoulder = np.array([s * shoulder_w / 2, 0.0, neck_z - 0.02])
        elbow = shoulder + upper * np.array([s * np.sin(a), 0.0, -np.cos(a)])
        wrist = elbow + fore * np.array([s * np.sin(a), 0.0, -np.cos(a)])
        hip = np.array([s * hip_w / 2, 0.0, hip_z])
        landmarks |= {f"clavicle_{side}": (s * 0.25 * shoulder_w, 0.0, neck_z - 0.01), f"upper_arm_{side}": tuple(shoulder),
                      f"lower_arm_{side}": tuple(elbow), f"hand_{side}": tuple(wrist), f"thigh_{side}": tuple(hip),
                      f"calf_{side}": (hip[0], 0.0, hip_z - thigh), f"foot_{side}": (hip[0], 0.0, ANKLE_HEIGHT_M)}
    landmarks = {k: np.asarray(v, dtype=np.float64) for k, v in landmarks.items()}
    digest = hashlib.sha256(np.stack([landmarks[k] for k in sorted(landmarks)]).tobytes()).hexdigest()
    spec, _ = fit_template(template("humanoid", "L1"), landmarks, source_sha256=digest, family="humanoid", level="L1")
    return spec


def _frame(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """(..., 3, 3) orthonormal frames whose columns are primary, secondary (made orthogonal) and their cross product."""
    p = _unit(primary)
    s = _unit(secondary - p * np.sum(secondary * p, axis=-1, keepdims=True))
    return np.stack([p, s, np.cross(p, s)], axis=-1)


def _points(kp: np.ndarray) -> dict[str, np.ndarray]:
    """The rig-joint positions keypoints give: hips, knees, ankles, shoulders, elbows, wrists, neck, head."""
    return {"hips": _mid(kp, "l_hip", "r_hip"), "neck": _mid(kp, "l_shoulder", "r_shoulder"), "head": _mid(kp, "l_ear", "r_ear"),
            **{f"{part}_{side}": kp[..., K[f"{side}_{name}"], :] for side in ("l", "r")
               for part, name in (("thigh", "hip"), ("calf", "knee"), ("foot", "ankle"), ("upper_arm", "shoulder"),
                                  ("lower_arm", "elbow"), ("hand", "wrist"))}}


def _rest_points(spec: ArticulationSpec) -> dict[str, np.ndarray]:
    rest = joint_positions(rest_world(spec))
    at = {j.semantic: rest[i] for i, j in enumerate(spec.joints) if j.semantic}
    return {"hips": (at["thigh_l"] + at["thigh_r"]) / 2, "neck": (at["upper_arm_l"] + at["upper_arm_r"]) / 2,
            "head": at["head"] + (at["head"] - at["neck"]) * 0.0, **{k: v for k, v in at.items() if k.endswith(("_l", "_r"))}}


def _bone_frames(pts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """World frames per joint from points (works on (3,) rest points and (T, 3) tracks alike)."""
    lateral_hips = pts["thigh_r"] - pts["thigh_l"]
    lateral_shoulders = pts["upper_arm_r"] - pts["upper_arm_l"]
    up = pts["neck"] - pts["hips"]
    forward = np.cross(up, lateral_hips)
    frames = {"pelvis": _frame(up, lateral_hips), "chest": _frame(up, lateral_shoulders),
              "neck": _frame(pts["head"] - pts["neck"], lateral_shoulders)}
    frames["head"] = frames["neck"]
    for side in ("l", "r"):
        for upper, middle, lower, fallback in (("thigh", "calf", "foot", lateral_hips),
                                               ("upper_arm", "lower_arm", "hand", forward)):
            a = pts[f"{middle}_{side}"] - pts[f"{upper}_{side}"]
            b = pts[f"{lower}_{side}"] - pts[f"{middle}_{side}"]
            normal = np.cross(a, b)
            weak = np.linalg.norm(normal, axis=-1, keepdims=True) < 0.15 * np.linalg.norm(a, axis=-1, keepdims=True) * \
                np.linalg.norm(b, axis=-1, keepdims=True)
            normal = np.where(weak, fallback, normal)       # a straight limb: twist from the body instead
            frames[f"{upper}_{side}"] = _frame(a, normal)
            frames[f"{middle}_{side}"] = _frame(b, normal)
        frames[f"clavicle_{side}"] = _frame(pts[f"upper_arm_{side}"] - pts["neck"], up)
    return frames


def fit(keypoints: np.ndarray, spec: ArticulationSpec | None = None, *, fps: float = 60.0, name: str = "keypoints") -> tuple[ArticulationSpec, MotionClip]:
    """Forge motion from canonical keypoints (:func:`canonicalize`). Returns the rig and the clip."""
    kp = np.asarray(keypoints, dtype=np.float64)
    spec = spec or performer_rig(kp)
    rest_frames = _bone_frames(_rest_points(spec))
    live_frames = _bone_frames(_points(kp))
    world: dict[str, np.ndarray] = {}
    for key, live in live_frames.items():
        world[key] = live @ np.swapaxes(rest_frames[key], -1, -2)[None]   # R = F_live F_rest^T
    t = len(kp)
    eye = np.tile(np.eye(3), (t, 1, 1))
    slerp_spine = {"spine_01": 1 / 3, "spine_02": 2 / 3}
    by_semantic = {j.semantic: j for j in spec.joints}
    ids = [j.joint_id for j in spec.joints]
    rotations = np.zeros((t, len(ids), 4))
    rotations[..., 3] = 1.0
    world_of: dict[str, np.ndarray] = {}
    from ..articulation.motion import quat_slerp, quat_to_matrix

    pelvis_q, chest_q = matrix_to_quat(world["pelvis"]), matrix_to_quat(world["chest"])
    for joint in spec.joints:  # parents first
        semantic = joint.semantic
        if semantic in world:
            target = world[semantic]
        elif semantic in slerp_spine:
            target = quat_to_matrix(quat_slerp(pelvis_q, chest_q, slerp_spine[semantic]))
        else:  # hands, feet: follow the parent
            target = world_of.get(joint.parent_id, eye)
        world_of[joint.joint_id] = target
        parent = world_of.get(joint.parent_id, eye) if joint.parent_id else eye
        rotations[:, ids.index(joint.joint_id)] = matrix_to_quat(np.swapaxes(parent, -1, -2) @ target)
    rest_pts = _rest_points(spec)
    root = by_semantic["pelvis"].joint_id
    rest_root = joint_positions(rest_world(spec))[ids.index(root)]
    hips_track = _points(kp)["hips"]
    offset = rest_root - rest_pts["hips"]
    root_translation = hips_track + np.einsum("tij,j->ti", world["pelvis"], offset) - rest_root
    clip = MotionClip(fps=fps, joint_ids=ids, rotations=rotations, root_translation=root_translation, name=name,
                      source="keypoints", licence="see source")
    return spec, clip


def load_aistpp(path: Path | str) -> np.ndarray:
    """AIST++ ``keypoints3d/<sequence>.pkl`` -> (T, 17, 3) in centimetres (the optimised track when present)."""
    from .records import DataOnlyUnpickler

    data = DataOnlyUnpickler(io.BytesIO(Path(path).read_bytes())).load()
    track = data.get("keypoints3d_optim")
    if track is None:
        track = data["keypoints3d"]
    return np.asarray(track, dtype=np.float64)
