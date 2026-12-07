"""Motion clips on an articulation graph, with batched forward kinematics.

A clip stores, per frame, each joint's rotation *relative to its bind orientation* (a delta in
the joint's parent frame), optional local translation offsets (prismatic joints, baked cloth
bones) and a world-space root translation. Every motion source (donor library, learned model,
video fit, search) produces this one representation, so F3 measures them identically.
"""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass, field

import numpy as np

from .contracts import ArticulationSpec

# ---------------------------------------------------------------------------------------------
# Quaternion and rotation helpers (x, y, z, w order; all batched over leading axes)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(norm > 0, norm, 1.0)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i, (r, t) in enumerate(zip(m, trace)):
        if t > 0:
            s = math.sqrt(t + 1.0) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = quat_normalize(q)
    q = np.where(q[:, 3:4] < 0, -q, q)
    return q.reshape(shape + (4,))


def axis_angle_to_quat(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    angle = np.asarray(angle, dtype=np.float64)[..., None]
    return np.concatenate([axis * np.sin(angle / 2), np.cos(angle / 2)], axis=-1)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def quat_angle(q: np.ndarray) -> np.ndarray:
    """Rotation angle of each quaternion, in [0, pi]."""
    q = quat_normalize(q)
    return 2 * np.arctan2(np.linalg.norm(q[..., :3], axis=-1), np.abs(q[..., 3]))


def quat_slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    a, b = quat_normalize(a), quat_normalize(b)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot).clip(-1, 1)
    t = np.asarray(t, dtype=np.float64)
    if t.ndim < a.ndim:
        t = t.reshape(t.shape + (1,) * (a.ndim - t.ndim))
    theta = np.arccos(dot)
    sin = np.sin(theta)
    linear = sin < 1e-6
    wa = np.where(linear, 1 - t, np.sin((1 - t) * theta) / np.where(linear, 1, sin))
    wb = np.where(linear, t, np.sin(t * theta) / np.where(linear, 1, sin))
    return quat_normalize(wa * a + wb * b)


def swing_twist(q: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose rotations into swing angle (off the twist axis) and signed twist angle about it."""
    q = quat_normalize(q)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    projection = np.sum(q[..., :3] * axis, axis=-1)
    twist = np.concatenate([projection[..., None] * axis, q[..., 3:4]], axis=-1)
    norm = np.linalg.norm(twist, axis=-1, keepdims=True)
    twist = np.where(norm > 1e-12, twist / np.where(norm > 0, norm, 1), np.array([0, 0, 0, 1.0]))
    twist_angle = 2 * np.arctan2(np.sum(twist[..., :3] * axis, axis=-1), twist[..., 3])
    twist_angle = (twist_angle + np.pi) % (2 * np.pi) - np.pi
    inverse_twist = twist * np.array([-1, -1, -1, 1.0])
    swing = quat_multiply(q, inverse_twist)
    return quat_angle(swing), twist_angle


def rotation_6d(q: np.ndarray) -> np.ndarray:
    """Continuous 6D rotation representation (first two matrix columns)."""
    m = quat_to_matrix(q)
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def rotation_6d_to_quat(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    a, b = r[..., :3], r[..., 3:]
    x = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b - np.sum(x * b, axis=-1, keepdims=True) * x
    y = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    z = np.cross(x, y)
    return matrix_to_quat(np.stack([x, y, z], axis=-1))


# ---------------------------------------------------------------------------------------------
# Clips


@dataclass
class MotionClip:
    """Per-frame joint motion. Arrays are frames-first; joint order follows ``joint_ids``."""

    fps: float
    joint_ids: list[str]
    rotations: np.ndarray                      # (T, J, 4) local delta rotations, xyzw
    root_translation: np.ndarray               # (T, 3) world-space offset of the root
    translations: np.ndarray | None = None     # (T, J, 3) local translation offsets
    contacts: np.ndarray | None = None         # (T, E) boolean contact labels
    contact_ids: list[str] = field(default_factory=list)
    name: str = "clip"
    source: str = "unknown"
    licence: str = "unknown"

    def __post_init__(self) -> None:
        self.rotations = quat_normalize(np.asarray(self.rotations, dtype=np.float64))
        self.root_translation = np.asarray(self.root_translation, dtype=np.float64)
        frames, joints = self.rotations.shape[:2]
        if self.rotations.shape != (frames, joints, 4) or joints != len(self.joint_ids):
            raise ValueError("rotations must be frames x joints x 4 and match joint_ids")
        if len(set(self.joint_ids)) != len(self.joint_ids):
            raise ValueError("clip joint IDs must be unique")
        if self.root_translation.shape != (frames, 3):
            raise ValueError("root translation must be frames x 3")
        if self.translations is not None:
            self.translations = np.asarray(self.translations, dtype=np.float64)
            if self.translations.shape != (frames, joints, 3):
                raise ValueError("translations must be frames x joints x 3")
        if self.contacts is not None:
            self.contacts = np.asarray(self.contacts, dtype=bool)
            if self.contacts.shape != (frames, len(self.contact_ids)):
                raise ValueError("contacts must be frames x contact_ids")
        if not (self.fps > 0 and math.isfinite(self.fps)):
            raise ValueError("fps must be positive")
        arrays = [self.rotations, self.root_translation] + ([self.translations] if self.translations is not None else [])
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("clip values must be finite")

    @property
    def frames(self) -> int:
        return int(self.rotations.shape[0])

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.fps

    @classmethod
    def rest(cls, spec: ArticulationSpec, frames: int = 1, fps: float = 30.0) -> "MotionClip":
        ids = [joint.joint_id for joint in spec.joints]
        rotations = np.zeros((frames, len(ids), 4))
        rotations[..., 3] = 1
        return cls(fps=fps, joint_ids=ids, rotations=rotations, root_translation=np.zeros((frames, 3)), name="rest")

    def digest(self) -> str:
        buffer = io.BytesIO()
        self.save(buffer)
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    def save(self, target) -> None:
        arrays = {"rotations": self.rotations, "root_translation": self.root_translation,
                  "fps": np.array(self.fps), "joint_ids": np.array(self.joint_ids),
                  "name": np.array(self.name), "source": np.array(self.source), "licence": np.array(self.licence)}
        if self.translations is not None:
            arrays["translations"] = self.translations
        if self.contacts is not None:
            arrays["contacts"] = self.contacts
            arrays["contact_ids"] = np.array(self.contact_ids)
        np.savez_compressed(target, **arrays)

    @classmethod
    def load(cls, source) -> "MotionClip":
        with np.load(source, allow_pickle=False) as data:
            return cls(fps=float(data["fps"]), joint_ids=[str(x) for x in data["joint_ids"]],
                       rotations=data["rotations"], root_translation=data["root_translation"],
                       translations=data["translations"] if "translations" in data else None,
                       contacts=data["contacts"] if "contacts" in data else None,
                       contact_ids=[str(x) for x in data["contact_ids"]] if "contact_ids" in data else [],
                       name=str(data["name"]), source=str(data["source"]), licence=str(data["licence"]))

    def subset(self, start: int, stop: int) -> "MotionClip":
        return MotionClip(fps=self.fps, joint_ids=list(self.joint_ids), rotations=self.rotations[start:stop],
                          root_translation=self.root_translation[start:stop],
                          translations=None if self.translations is None else self.translations[start:stop],
                          contacts=None if self.contacts is None else self.contacts[start:stop],
                          contact_ids=list(self.contact_ids), name=self.name, source=self.source, licence=self.licence)

    def resampled(self, fps: float) -> "MotionClip":
        """Resample in time with slerp; root and translations are linearly interpolated."""
        duration = (self.frames - 1) / self.fps
        count = max(int(round(duration * fps)) + 1, 1)
        times = np.linspace(0, self.frames - 1, count)
        low = np.floor(times).astype(int).clip(0, self.frames - 1)
        high = np.minimum(low + 1, self.frames - 1)
        t = (times - low)[:, None]
        rotations = quat_slerp(self.rotations[low], self.rotations[high], t[:, :, None] * np.ones((1, len(self.joint_ids), 1)))
        root = self.root_translation[low] * (1 - t) + self.root_translation[high] * t
        translations = None
        if self.translations is not None:
            translations = self.translations[low] * (1 - t[:, :, None]) + self.translations[high] * t[:, :, None]
        contacts = None if self.contacts is None else self.contacts[np.rint(times).astype(int)]
        return MotionClip(fps=fps, joint_ids=list(self.joint_ids), rotations=rotations, root_translation=root,
                          translations=translations, contacts=contacts, contact_ids=list(self.contact_ids),
                          name=self.name, source=self.source, licence=self.licence)


# ---------------------------------------------------------------------------------------------
# Forward kinematics over a clip


def topological_order(spec: ArticulationSpec) -> list[int]:
    index = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
    order: list[int] = []
    placed: set[str] = set()
    pending = list(spec.joints)
    while pending:
        remaining = []
        for joint in pending:
            if joint.parent_id is None or joint.parent_id in placed:
                order.append(index[joint.joint_id])
                placed.add(joint.joint_id)
            else:
                remaining.append(joint)
        if len(remaining) == len(pending):
            raise ValueError("joint hierarchy is not a tree")
        pending = remaining
    return order


def bind_matrices(spec: ArticulationSpec) -> np.ndarray:
    """(J, 4, 4) local bind transforms in spec joint order."""
    result = np.tile(np.eye(4), (len(spec.joints), 1, 1))
    for i, joint in enumerate(spec.joints):
        result[i, :3, :3] = quat_to_matrix(np.asarray(joint.rotation_xyzw))
        result[i, :3, 3] = joint.translation
    return result


def rest_world(spec: ArticulationSpec) -> np.ndarray:
    """(J, 4, 4) world transforms of the bind pose."""
    return clip_world(spec, MotionClip.rest(spec))[0]


def standing_height(spec: ArticulationSpec) -> float:
    """Body height ``h`` for measurements in body heights, the same whatever pose the rest is in.

    For a humanoid with named legs and head, the height of the head joint when standing straight:
    ankle height, shin and thigh bone lengths, the pelvis's height above the hips, then the bone
    lengths up the spine to the head joint. The vertical extent of the rest is not used, because
    rests are not standing poses: ACCAD's BVH rest has the trunk pitched about 90 degrees forward
    (1.29 m for a performer whose head stands at 1.72 m), and CMU's has the legs spread in a V (about
    10% short). Other rigs fall back to the rest's vertical extent. Z is up.
    """
    rest = rest_world(spec)[:, :3, 3]
    fallback = float(np.ptp(rest[:, 2])) or 1.0
    index = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
    by_semantic = {joint.semantic: i for i, joint in enumerate(spec.joints) if joint.semantic}
    sides = [side for side in ("l", "r") if all(f"{part}_{side}" in by_semantic for part in ("thigh", "calf", "foot"))]
    head = by_semantic.get("head")
    if not sides or head is None:
        return fallback
    hips = [by_semantic[f"thigh_{side}"] for side in sides]
    lowest = float(rest[:, 2].min())
    legs = []
    for side in sides:
        hip, knee, ankle = (by_semantic[f"{part}_{side}"] for part in ("thigh", "calf", "foot"))
        legs.append(float(rest[ankle, 2] - lowest)
                    + float(np.linalg.norm(rest[knee] - rest[ankle]))
                    + float(np.linalg.norm(rest[hip] - rest[knee])))
    hip_height = float(np.mean(legs))
    parent_of = {joint.joint_id: joint.parent_id for joint in spec.joints}
    hip_ancestors: set[str] = set()
    for i in hips:
        walker = parent_of.get(spec.joints[i].joint_id)
        while walker is not None:
            hip_ancestors.add(walker)
            walker = parent_of.get(walker)
    trunk = 0.0
    current = spec.joints[head].joint_id
    while current is not None and current not in hip_ancestors:
        parent = parent_of.get(current)
        if parent is None:
            return fallback  # the head is not above the hips' parent: not a humanoid chain
        trunk += float(np.linalg.norm(rest[index[current]] - rest[index[parent]]))
        current = parent
    # The trunk starts at the hips' common ancestor (the pelvis), which sits a little above the hips;
    # the pelvis is upright in every rest we know, so its vertical offset is used as is.
    base = index[current] if current is not None else index[spec.joints[hips[0]].joint_id]
    pelvis_above_hips = max(float(rest[base, 2] - rest[hips, 2].mean()), 0.0)
    height = hip_height + pelvis_above_hips + trunk
    return height if height > 1e-6 else fallback


def clip_world(spec: ArticulationSpec, clip: MotionClip) -> np.ndarray:
    """(T, J, 4, 4) world transforms in spec joint order. Joints missing from the clip stay at bind."""
    frames = clip.frames
    joints = spec.joints
    position = {joint_id: i for i, joint_id in enumerate(clip.joint_ids)}
    unknown = set(clip.joint_ids) - {joint.joint_id for joint in joints}
    if unknown:
        raise ValueError(f"clip names joints the rig does not have: {sorted(unknown)[:5]}")
    bind = bind_matrices(spec)
    local = np.tile(np.eye(4), (frames, len(joints), 1, 1))
    for i, joint in enumerate(joints):
        delta = np.tile(np.eye(4), (frames, 1, 1))
        if joint.joint_id in position:
            j = position[joint.joint_id]
            if joint.kind != "fixed":
                delta[:, :3, :3] = quat_to_matrix(clip.rotations[:, j])
            if clip.translations is not None:
                delta[:, :3, 3] = clip.translations[:, j]
        local[:, i] = bind[i] @ delta
    index = {joint.joint_id: i for i, joint in enumerate(joints)}
    world = np.empty_like(local)
    for i in topological_order(spec):
        joint = joints[i]
        if joint.parent_id is None:
            root = np.tile(np.eye(4), (frames, 1, 1))
            root[:, :3, 3] = clip.root_translation
            world[:, i] = root @ local[:, i]
        else:
            world[:, i] = world[:, index[joint.parent_id]] @ local[:, i]
    return world


def joint_positions(world: np.ndarray) -> np.ndarray:
    """(T, J, 3) joint origins from world transforms."""
    return world[..., :3, 3]


def lbs(rest_vertices: np.ndarray, weights_index: np.ndarray, weights: np.ndarray, rest_world_t: np.ndarray,
        world: np.ndarray) -> np.ndarray:
    """Sparse linear-blend skinning for all frames.

    ``weights_index``/``weights`` are (N, K) joint indices and weights (rows sum to one). Returns
    (T, N, 3). Memory is T x N x 3 floats; callers chunk long clips on large meshes.
    """
    rest_vertices = np.asarray(rest_vertices, dtype=np.float64)
    skinning = world @ np.linalg.inv(rest_world_t)[None]            # (T, J, 4, 4)
    homogeneous = np.concatenate([rest_vertices, np.ones((len(rest_vertices), 1))], axis=1)
    result = np.zeros((world.shape[0], len(rest_vertices), 3))
    for k in range(weights_index.shape[1]):
        w = weights[:, k]
        active = w > 0
        if not active.any():
            continue
        m = skinning[:, weights_index[active, k]]                    # (T, n, 4, 4)
        moved = np.einsum("tnij,nj->tni", m[..., :3, :], homogeneous[active])
        result[:, active] += moved * w[active, None]
    return result


def dense_to_sparse(weights: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Top-k joint indices and renormalised weights from a dense (N, J) matrix."""
    weights = np.asarray(weights, dtype=np.float64)
    k = min(k, weights.shape[1])
    index = np.argsort(-weights, axis=1, kind="stable")[:, :k]
    values = np.take_along_axis(weights, index, axis=1)
    total = values.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("every vertex needs a positive weight")
    return index, values / total
