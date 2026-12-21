"""Temporal metric suite: the mathematical representation of "moves like a game asset" (plan §4 F3).

Every signal is computed on evaluated geometry for every frame and, where it applies, for each
part. Each signal applies only to behaviours where it means something (a sword is measured for
rigidity, a cape for stretch within a cloth band). Thresholds are hypotheses until calibrated on
good clips and their corruptions (``calibrate``); an uncalibrated signal reports measurements and
``unknown``, never a pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import Field

from ..schemas import StrictModel
from .capsules import Capsules, fit_capsules, penetration
from .contracts import ArticulationSpec, MotionProgram
from .dof import rotation_error, translation_error
from .motion import matrix_to_quat, quat_angle

RIGID_BEHAVIOURS = {"rigid_held", "rigid_mounted", "rigid_jointed"}

# Acceptable edge-length ratio band per behaviour; the share outside it is the stretch signal.
STRETCH_BANDS: dict[str, tuple[float, float]] = {
    "skin": (0.55, 1.7), "cloth": (0.88, 1.12), "rod": (0.95, 1.05), "spring_chain": (0.8, 1.25),
    "jiggle": (0.7, 1.4),
}


@dataclass
class AnimatedAsset:
    """Evaluated animation of one asset, ready to measure."""

    spec: ArticulationSpec
    rest_vertices: np.ndarray            # (N, 3)
    faces: np.ndarray                    # (F, 3)
    frames: np.ndarray                   # (T, N, 3)
    world: np.ndarray                    # (T, J, 4, 4)
    rest_world: np.ndarray               # (J, 4, 4)
    fps: float
    part_masks: dict[str, np.ndarray] = field(default_factory=dict)
    pin_masks: dict[str, np.ndarray] = field(default_factory=dict)
    bind_vertices: np.ndarray | None = None   # mesh evaluated at the bind pose, for rest identity
    contacts: np.ndarray | None = None        # (T, E) labelled contacts, optional
    contact_ids: list[str] = field(default_factory=list)
    ground: float | None = None
    pin_targets: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # part -> (vertex ids, (T,n,3))

    def __post_init__(self) -> None:
        self.rest_vertices = np.asarray(self.rest_vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        self.frames = np.asarray(self.frames, dtype=np.float64)
        if self.frames.ndim != 3 or self.frames.shape[1:] != self.rest_vertices.shape:
            raise ValueError("frames must be T x N x 3 matching the rest mesh")
        if self.world.shape != (self.frames.shape[0], len(self.spec.joints), 4, 4):
            raise ValueError("world transforms must be T x J x 4 x 4 in spec joint order")
        for name, mask in {**self.part_masks, **self.pin_masks}.items():
            if np.asarray(mask).shape != (len(self.rest_vertices),):
                raise ValueError(f"mask {name} does not match the vertex count")
        if self.ground is None:
            self.ground = float(self.rest_vertices[:, 2].min())

    @property
    def height(self) -> float:
        return float(np.ptp(self.rest_vertices, axis=0).max()) or 1.0

    def behaviour_of(self, part_id: str) -> str | None:
        for part in self.spec.parts:
            if part.part_id == part_id:
                if part.behaviour is not None:
                    return part.behaviour.behaviour
                return {"rigid": "rigid_mounted", "deformable": "skin", "fixed": "static"}[part.kind]
        return None

    def body_mask(self) -> np.ndarray:
        """Vertices not owned by a non-skin part."""
        mask = np.ones(len(self.rest_vertices), dtype=bool)
        for part_id, part_mask in self.part_masks.items():
            if self.behaviour_of(part_id) not in {"skin", None}:
                mask &= ~np.asarray(part_mask, dtype=bool)
        return mask


@dataclass
class Signal:
    name: str
    per_frame: np.ndarray
    unit: str
    part_id: str | None = None
    joint_id: str | None = None
    threshold: float | None = None
    calibrated: bool = False
    higher_is_worse: bool = True
    details: dict = field(default_factory=dict)

    @property
    def worst_frame(self) -> int:
        values = np.nan_to_num(self.per_frame, nan=-np.inf if self.higher_is_worse else np.inf)
        return int(np.argmax(values) if self.higher_is_worse else np.argmin(values))

    @property
    def worst_value(self) -> float:
        return float(self.per_frame[self.worst_frame]) if len(self.per_frame) else 0.0

    @property
    def verdict(self) -> str:
        if self.threshold is None or not len(self.per_frame):
            return "unknown"
        bad = self.worst_value > self.threshold if self.higher_is_worse else self.worst_value < self.threshold
        if bad:
            return "fail"
        return "pass" if self.calibrated else "unknown"

    @property
    def severity(self) -> float:
        """How far past its threshold the worst frame is (0 when within)."""
        if self.threshold is None or not len(self.per_frame):
            return 0.0
        scale = max(abs(self.threshold), 1e-9)
        excess = (self.worst_value - self.threshold) if self.higher_is_worse else (self.threshold - self.worst_value)
        return float(max(0.0, excess / scale))

    def key(self) -> str:
        target = self.part_id or self.joint_id
        return f"{self.name}:{target}" if target else self.name

    def summary(self) -> dict:
        return {"signal": self.name, "part_id": self.part_id, "joint_id": self.joint_id, "unit": self.unit,
                "worst_frame": self.worst_frame, "worst_value": round(self.worst_value, 6),
                "mean": round(float(np.nanmean(self.per_frame)), 6) if len(self.per_frame) else 0.0,
                "threshold": self.threshold, "calibrated": self.calibrated, "verdict": self.verdict,
                **({"details": self.details} if self.details else {})}


class ThresholdEntry(StrictModel):
    value: float = Field(allow_inf_nan=False)
    calibrated: bool = False
    source: str = "hypothesis"


class Thresholds(StrictModel):
    """Per-signal limits, optionally per behaviour (``signal`` or ``signal@behaviour``)."""

    entries: dict[str, ThresholdEntry] = Field(default_factory=dict)

    def get(self, signal: str, behaviour: str | None = None) -> ThresholdEntry | None:
        if behaviour and f"{signal}@{behaviour}" in self.entries:
            return self.entries[f"{signal}@{behaviour}"]
        return self.entries.get(signal)


DEFAULT_THRESHOLDS = Thresholds(entries={name: ThresholdEntry(value=value) for name, value in {
    "rigidity_residual": 0.004,           # RMS residual / part diagonal
    "socket_drift": 0.01,                 # grip drift / body height
    "socket_rotation_drift": 0.05,        # radians
    "stretch_share@skin": 0.02,
    "stretch_share@cloth": 0.05,
    "stretch_share@rod": 0.05,
    "stretch_share@spring_chain": 0.05,
    "stretch_p99@skin": 0.6,
    "stretch_p99@cloth": 0.15,
    "stretch_p99@rod": 0.06,
    "area_collapse": 0.01,
    "penetration_depth": 0.015,           # / body height
    "penetration_share": 0.03,
    "pin_drift": 0.01,                    # / body height
    "foot_skate": 0.12,                   # body heights per second while in contact
    "ground_penetration": 0.02,           # / body height
    "floating": 0.2,                      # share of airborne frames not ballistic and not flying
    "joint_limit_excess": 0.12,           # radians beyond the joint's limit
    "joint_translation_excess": 1e-6,     # metres beyond permitted local travel
    "pops": 8.0,                          # single-frame acceleration / its local median
    "jitter": 0.25,                       # share of joint-angle spectral energy above the cut-off
    "self_intersection": 0.03,            # capsule overlap growth / body height
    "rest_identity": 1e-4,                # / body height
}.items()})


@dataclass
class MetricReport:
    signals: list[Signal]
    predicates: list[dict] = field(default_factory=list)
    frames: int = 0
    fps: float = 30.0
    notes: list[str] = field(default_factory=list)

    def failing(self) -> list[Signal]:
        return [s for s in self.signals if s.verdict == "fail"]

    def by_key(self) -> dict[str, Signal]:
        return {s.key(): s for s in self.signals}

    def worst_frames(self, limit: int = 4) -> list[int]:
        ranked = sorted(self.signals, key=lambda s: -s.severity)
        frames: list[int] = []
        for signal in ranked:
            if signal.severity > 0 and signal.worst_frame not in frames:
                frames.append(signal.worst_frame)
            if len(frames) >= limit:
                break
        return frames

    def score(self) -> float:
        """Lower is better: summed severities, plus one per unmet required predicate."""
        severity = sum(min(s.severity, 50.0) for s in self.signals)
        unmet = sum(1 for p in self.predicates if p.get("satisfied") is False)
        unknown = sum(0.25 for p in self.predicates if p.get("satisfied") is None)
        return float(severity + 3.0 * unmet + unknown)

    def to_json(self) -> dict:
        return {"frames": self.frames, "fps": self.fps, "score": round(self.score(), 4),
                "failing": [s.key() for s in self.failing()], "worst_frames": self.worst_frames(),
                "signals": [s.summary() for s in self.signals], "predicates": self.predicates, "notes": self.notes}


# ---------------------------------------------------------------------------------------------
# Individual signals


def _kabsch_batch(rest: np.ndarray, posed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best rigid fit of rest (n,3) to each posed frame (T,n,3): rotations, translations, RMS."""
    mu0 = rest.mean(axis=0)
    mut = posed.mean(axis=1)
    a = rest - mu0
    b = posed - mut[:, None, :]
    h = np.einsum("ni,tnj->tij", a, b)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    correction = np.tile(np.eye(3), (len(h), 1, 1))
    correction[:, 2, 2] = d
    rotation = np.transpose(u @ correction @ vt, (0, 2, 1))      # maps rest-centred to posed-centred
    fitted = np.einsum("tij,nj->tni", rotation, a)
    rms = np.sqrt(np.mean(np.sum((fitted - b) ** 2, axis=2), axis=1))
    translation = mut - np.einsum("tij,j->ti", rotation, mu0)
    return rotation, translation, rms


def _sample(mask: np.ndarray, limit: int, seed: int = 0) -> np.ndarray:
    index = np.flatnonzero(mask)
    if len(index) > limit:
        index = np.sort(np.random.default_rng(seed).choice(index, limit, replace=False))
    return index


def rigidity_signals(asset: AnimatedAsset, thresholds: Thresholds) -> list[Signal]:
    signals = []
    joint_index = {j.joint_id: i for i, j in enumerate(asset.spec.joints)}
    for part in asset.spec.parts:
        behaviour = asset.behaviour_of(part.part_id)
        mask = asset.part_masks.get(part.part_id)
        if behaviour not in RIGID_BEHAVIOURS or mask is None or np.count_nonzero(mask) < 4:
            continue
        index = _sample(np.asarray(mask, bool), 2000)
        rest = asset.rest_vertices[index]
        posed = asset.frames[:, index]
        diagonal = float(np.linalg.norm(np.ptp(rest, axis=0))) or 1.0
        rotation, translation, rms = _kabsch_batch(rest, posed)
        entry = thresholds.get("rigidity_residual", behaviour)
        signals.append(Signal("rigidity_residual", rms / diagonal, "fraction of part diagonal", part_id=part.part_id,
                              threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated)))
        owner = asset.spec.part_owner(part)
        if owner is None or owner not in joint_index:
            continue
        # The prop should move exactly as its socket joint moves.
        j = joint_index[owner]
        socket = asset.world[:, j] @ np.linalg.inv(asset.rest_world[j])
        centroid = rest.mean(axis=0)
        expected = (socket[:, :3, :3] @ centroid) + socket[:, :3, 3]
        actual = posed.mean(axis=1)
        drift = np.linalg.norm(actual - expected, axis=1) / asset.height
        relative = np.einsum("tji,tjk->tik", socket[:, :3, :3], rotation)
        angle = quat_angle(matrix_to_quat(relative))
        entry = thresholds.get("socket_drift", behaviour)
        signals.append(Signal("socket_drift", drift, "fraction of body height", part_id=part.part_id,
                              threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                              details={"socket": owner}))
        entry = thresholds.get("socket_rotation_drift", behaviour)
        signals.append(Signal("socket_rotation_drift", angle, "radians", part_id=part.part_id,
                              threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                              details={"socket": owner}))
    return signals


def mesh_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0)


def stretch_signals(asset: AnimatedAsset, thresholds: Thresholds, edges: np.ndarray | None = None) -> list[Signal]:
    edges = mesh_edges(asset.faces) if edges is None else edges
    groups: list[tuple[str | None, str, np.ndarray]] = [(None, "skin", asset.body_mask())]
    for part in asset.spec.parts:
        behaviour = asset.behaviour_of(part.part_id)
        if behaviour in STRETCH_BANDS and behaviour != "skin" and part.part_id in asset.part_masks:
            groups.append((part.part_id, behaviour, np.asarray(asset.part_masks[part.part_id], bool)))
    signals = []
    for part_id, behaviour, mask in groups:
        selected = edges[mask[edges].all(axis=1)]
        if not len(selected):
            continue
        rest_length = np.linalg.norm(asset.rest_vertices[selected[:, 0]] - asset.rest_vertices[selected[:, 1]], axis=1)
        keep = rest_length > 0.1 * np.median(rest_length[rest_length > 0]) if np.any(rest_length > 0) else rest_length > 0
        selected, rest_length = selected[keep], rest_length[keep]
        if not len(selected):
            continue
        low, high = STRETCH_BANDS[behaviour]
        share = np.empty(asset.frames.shape[0])
        p99 = np.empty(asset.frames.shape[0])
        for t, frame in enumerate(asset.frames):
            ratio = np.linalg.norm(frame[selected[:, 0]] - frame[selected[:, 1]], axis=1) / rest_length
            outside = (ratio < low) | (ratio > high)
            share[t] = float(rest_length[outside].sum() / rest_length.sum())
            p99[t] = float(np.percentile(np.abs(ratio - 1.0), 99))
        for name, values in (("stretch_share", share), ("stretch_p99", p99)):
            entry = thresholds.get(name, behaviour)
            signals.append(Signal(name, values, "share of edge length" if name == "stretch_share" else "|ratio-1|",
                                  part_id=part_id or "body", threshold=entry.value if entry else None,
                                  calibrated=bool(entry and entry.calibrated), details={"behaviour": behaviour, "band": [low, high]}))
    return signals


def area_signal(asset: AnimatedAsset, thresholds: Thresholds) -> Signal:
    body = asset.body_mask()
    faces = asset.faces[body[asset.faces].all(axis=1)]

    def areas(v: np.ndarray) -> np.ndarray:
        return 0.5 * np.linalg.norm(np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]]), axis=1)

    rest = areas(asset.rest_vertices)
    keep = rest > 1e-3 * np.median(rest[rest > 0]) if np.any(rest > 0) else rest > 0
    values = np.array([float(np.mean((areas(frame)[keep] / rest[keep]) < 0.2)) if keep.any() else 0.0
                       for frame in asset.frames])
    entry = thresholds.get("area_collapse")
    return Signal("area_collapse", values, "share of body faces below 20% area", part_id="body",
                  threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated))


def penetration_signals(asset: AnimatedAsset, thresholds: Thresholds, capsules: Capsules) -> list[Signal]:
    signals = []
    index = {j.joint_id: i for i, j in enumerate(asset.spec.joints)}
    for part in asset.spec.parts:
        behaviour = asset.behaviour_of(part.part_id)
        mask = asset.part_masks.get(part.part_id)
        if behaviour not in {"cloth", "rod", "rigid_held", "rigid_mounted"} or mask is None:
            continue
        sample = _sample(np.asarray(mask, bool) & ~np.asarray(asset.pin_masks.get(part.part_id, np.zeros(len(mask), bool))), 1500)
        if not len(sample):
            continue
        exclude: set[int] = set()
        refs = []
        b = part.behaviour
        if b is not None:
            if behaviour in {"rigid_held", "rigid_mounted"}:
                refs = [b.socket_joint_id, *getattr(b, "contact_finger_ids", [])]
            elif behaviour == "cloth":
                refs = list(b.pin_joint_ids)
            elif behaviour == "rod":
                refs = [b.anchor_joint_id]
        for ref in refs:
            if ref in index:
                exclude.add(index[ref])
                parent = asset.spec.joint(ref).parent_id
                if parent:
                    exclude.add(index[parent])
                for child in asset.spec.children()[ref]:
                    exclude.add(index[child])
        margin = getattr(b, "collision_margin_m", 0.0) if b is not None else 0.0
        depth, count = penetration(asset.frames[:, sample], capsules, asset.world, exclude=exclude, margin=margin,
                                   rest_points=asset.rest_vertices[sample], rest_world=asset.rest_world)
        for name, values in (("penetration_depth", depth / asset.height), ("penetration_share", count / len(sample))):
            entry = thresholds.get(name, behaviour)
            signals.append(Signal(name, values, "fraction of body height" if name == "penetration_depth" else "share of part",
                                  part_id=part.part_id, threshold=entry.value if entry else None,
                                  calibrated=bool(entry and entry.calibrated)))
    return signals


def pin_signals(asset: AnimatedAsset, thresholds: Thresholds) -> list[Signal]:
    signals = []
    index = {j.joint_id: i for i, j in enumerate(asset.spec.joints)}
    for part in asset.spec.parts:
        if part.part_id in asset.pin_targets:
            ids, track = asset.pin_targets[part.part_id]
            drift = np.linalg.norm(asset.frames[:, ids] - track, axis=2).max(axis=1) / asset.height if len(ids) else \
                np.zeros(asset.frames.shape[0])
            entry = thresholds.get("pin_drift")
            signals.append(Signal("pin_drift", drift, "fraction of body height", part_id=part.part_id,
                                  threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                                  details={"pins": "skin-follow"}))
            continue
        pins = asset.pin_masks.get(part.part_id)
        b = part.behaviour
        if pins is None or b is None or not np.any(pins):
            continue
        joints = list(b.pin_joint_ids) if b.behaviour == "cloth" else [b.anchor_joint_id] if b.behaviour == "rod" else []
        joints = [index[j] for j in joints if j in index]
        if not joints:
            continue
        pinned = np.flatnonzero(pins)
        rest = asset.rest_vertices[pinned]
        anchors = asset.rest_world[joints, :3, 3]
        nearest = np.argmin(np.linalg.norm(rest[:, None] - anchors[None], axis=2), axis=1)
        skin = asset.world[:, joints] @ np.linalg.inv(asset.rest_world[joints])[None]        # (T, P, 4, 4)
        m = skin[:, nearest]                                                                   # (T, n, 4, 4)
        expected = np.einsum("tnij,nj->tni", m[..., :3, :3], rest) + m[..., :3, 3]
        drift = np.linalg.norm(asset.frames[:, pinned] - expected, axis=2).max(axis=1) / asset.height
        entry = thresholds.get("pin_drift")
        signals.append(Signal("pin_drift", drift, "fraction of body height", part_id=part.part_id,
                              threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated)))
    return signals


def contact_states(asset: AnimatedAsset, effector_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and effector: contact flags and world positions of the effector joints."""
    index = {j.joint_id: i for i, j in enumerate(asset.spec.joints)}
    ids = [e for e in effector_ids if e in index]
    positions = asset.world[:, [index[e] for e in ids]][..., :3, 3]
    if asset.contacts is not None and set(ids) <= set(asset.contact_ids):
        columns = [asset.contact_ids.index(e) for e in ids]
        return asset.contacts[:, columns], positions
    height = positions[..., 2]
    lowest = height.min(axis=0, keepdims=True)
    speed = np.zeros_like(height)
    if len(positions) > 1:
        velocity = np.diff(positions, axis=0) * asset.fps
        speed[1:] = np.linalg.norm(velocity, axis=2)
        speed[0] = speed[1]
    contact = (height - lowest < 0.025 * asset.height) & (speed < 1.0 * asset.height)
    return contact, positions


def contact_signals(asset: AnimatedAsset, thresholds: Thresholds, effector_ids: list[str]) -> list[Signal]:
    """Foot skate (height-weighted horizontal speed near the ground) and ground penetration.

    Skate follows the formulation common in motion generation (horizontal velocity weighted by
    2 - 2^(h/h_c) for an effector within h_c of its lowest height), so it needs no brittle
    contact labels and penalises sliding most when the foot is lowest.
    """
    if not effector_ids:
        return []
    index = {j.joint_id: i for i, j in enumerate(asset.spec.joints)}
    ids = [e for e in effector_ids if e in index]
    signals = []
    if ids and asset.frames.shape[0] > 1:
        positions = asset.world[:, [index[e] for e in ids]][..., :3, 3]
        height = positions[..., 2] - positions[..., 2].min(axis=0, keepdims=True)
        critical = 0.03 * asset.height
        weight = np.where(height < critical, 2.0 - np.power(2.0, height / critical), 0.0)
        horizontal = np.zeros(height.shape)
        horizontal[1:] = np.linalg.norm(np.diff(positions[..., :2], axis=0), axis=2) * asset.fps
        if asset.contacts is not None and set(ids) <= set(asset.contact_ids):
            labelled = asset.contacts[:, [asset.contact_ids.index(e) for e in ids]]
            weight = np.maximum(weight, labelled.astype(float))
        skate = (horizontal * weight).max(axis=1) / asset.height
        entry = thresholds.get("foot_skate")
        signals.append(Signal("foot_skate", skate, "body heights per second (height-weighted)",
                              threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                              details={"effectors": ids}))
    below = (asset.ground - asset.frames[..., 2].min(axis=1)).clip(min=0) / asset.height
    entry = thresholds.get("ground_penetration")
    signals.append(Signal("ground_penetration", below, "fraction of body height", threshold=entry.value if entry else None,
                          calibrated=bool(entry and entry.calibrated)))
    return signals


def centre_of_mass(asset: AnimatedAsset) -> np.ndarray:
    """(T, 3) centre of mass from template mass shares where known, else the vertex mean."""
    from .skeletons import FAMILIES, template

    masses: dict[str, float] = {}
    for family in FAMILIES:
        for d in template(family, "L3"):
            masses.setdefault(d.name, d.mass)
    weights = np.array([masses.get(j.semantic or j.joint_id, 0.0) for j in asset.spec.joints])
    if weights.sum() <= 0:
        return asset.frames.mean(axis=1)
    return np.einsum("tjk,j->tk", asset.world[..., :3, 3], weights / weights.sum())


def floating_signal(asset: AnimatedAsset, thresholds: Thresholds, effector_ids: list[str], flying: bool) -> Signal | None:
    if not effector_ids or asset.frames.shape[0] < 5:
        return None
    contact, _ = contact_states(asset, effector_ids)
    airborne = ~contact.any(axis=1)
    com = centre_of_mass(asset)
    acceleration = np.zeros(len(com))
    acceleration[1:-1] = (com[2:, 2] - 2 * com[1:-1, 2] + com[:-2, 2]) * asset.fps ** 2
    ballistic = np.abs(acceleration + 9.81) < 0.5 * 9.81
    ballistic[[0, -1]] = True
    bad = airborne & ~ballistic if not flying else np.zeros_like(airborne)
    share = np.full(len(com), float(bad.mean()))
    entry = thresholds.get("floating")
    return Signal("floating", share, "share of frames airborne without gravity or flight",
                  threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                  details={"airborne_frames": int(airborne.sum())})


def _local_deltas(asset: AnimatedAsset) -> tuple[np.ndarray, np.ndarray]:
    """Recover both channels in one pass. Root travel is separate from joint motion."""
    index = {j.joint_id: i for i, j in enumerate(asset.spec.joints)}
    frames = asset.world.shape[0]
    result = np.zeros((frames, len(asset.spec.joints), 4))
    offsets = np.zeros((frames, len(asset.spec.joints), 3))
    result[..., 3] = 1.0
    for i, joint in enumerate(asset.spec.joints):
        if joint.parent_id is None:
            relative = np.linalg.inv(asset.rest_world[i])[None, :3, :3] @ asset.world[:, i, :3, :3]
        else:
            p = index[joint.parent_id]
            local = np.linalg.inv(asset.world[:, p]) @ asset.world[:, i]
            bind = np.linalg.inv(asset.rest_world[p]) @ asset.rest_world[i]
            delta = np.linalg.inv(bind) @ local
            relative = delta[:, :3, :3]
            offsets[:, i] = delta[:, :3, 3]
        result[:, i] = matrix_to_quat(relative)
    return result, offsets


def local_rotations(asset: AnimatedAsset) -> np.ndarray:
    """(T, J, 4) rotation of each joint relative to its bind orientation, from world transforms."""
    return _local_deltas(asset)[0]


def joint_limit_signal(asset: AnimatedAsset, thresholds: Thresholds, rotations: np.ndarray) -> Signal:
    excess = np.zeros(rotations.shape[:2])
    for i, joint in enumerate(asset.spec.joints):
        excess[:, i] = rotation_error(joint, rotations[:, i])
    worst_joint = int(np.argmax(excess.max(axis=0))) if excess.size else 0
    entry = thresholds.get("joint_limit_excess")
    return Signal("joint_limit_excess", excess.max(axis=1), "radians", threshold=entry.value if entry else None,
                  calibrated=bool(entry and entry.calibrated),
                  details={"worst_joint": asset.spec.joints[worst_joint].joint_id,
                           "joints_over": [asset.spec.joints[i].joint_id for i in np.flatnonzero(excess.max(axis=0) > 0.05)][:12]})


def joint_translation_signal(asset: AnimatedAsset, thresholds: Thresholds,
                             offsets: np.ndarray | None = None) -> Signal | None:
    """Recover local offsets in the bind frame, excluding global travel.

    The world transforms cannot separate a root slider from actor travel.
    The source clip audit checks both channels independently.
    """
    if offsets is None:
        _, offsets = _local_deltas(asset)
    errors = {}
    for i, joint in enumerate(asset.spec.joints):
        if joint.parent_id is None:
            continue
        excess = translation_error(joint, offsets[:, i])
        if joint.kind == "prismatic" or excess.max() > 1.e-7:
            errors[joint.joint_id] = excess
    if not errors:
        return None
    entry = thresholds.get("joint_translation_excess")
    return Signal("joint_translation_excess", np.maximum.reduce(list(errors.values())), "metres",
                  threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                  details={"worst_joint": max(errors, key=lambda name: errors[name].max()),
                           "joints_over": [name for name, values in errors.items() if values.max() > 1.e-7]})


def smoothness_signals(asset: AnimatedAsset, thresholds: Thresholds, rotations: np.ndarray, *,
                       cutoff_hz: float = 8.0) -> list[Signal]:
    frames = asset.world.shape[0]
    signals = []
    positions = asset.world[..., :3, 3] / asset.height
    if frames >= 7:
        # A pop is a frame whose acceleration is far above its local neighbourhood (excluding the
        # adjacent frames, which a one-frame jump also disturbs). Smooth fast motion is not a pop.
        acc = np.zeros((frames, positions.shape[1]))
        acc[1:-1] = np.linalg.norm(positions[2:] - 2 * positions[1:-1] + positions[:-2], axis=2)
        floor = 0.05 * float(np.percentile(acc, 95)) + 1e-6
        ratio = np.zeros(frames)
        for t in range(1, frames - 1):
            window = [k for k in range(max(1, t - 4), min(frames - 1, t + 5)) if abs(k - t) > 1]
            if not window:
                continue
            baseline = np.median(acc[window], axis=0) + floor
            significant = acc[t] > 4 * floor
            ratio[t] = float((acc[t] / baseline * significant).max())
        entry = thresholds.get("pops")
        signals.append(Signal("pops", ratio, "acceleration / local median", threshold=entry.value if entry else None,
                              calibrated=bool(entry and entry.calibrated)))
        jerk = np.zeros(frames)
        jerk[2:-1] = np.linalg.norm(positions[3:] - 3 * positions[2:-1] + 3 * positions[1:-2] - positions[:-3], axis=2).mean(axis=1) * asset.fps ** 3
        signals.append(Signal("jerk", jerk, "heights per s^3 (mean over joints)", threshold=None))
    if frames >= 16 and asset.fps > 2 * cutoff_hz:
        angles = quat_angle(rotations)                                  # (T, J)
        angles = angles - angles.mean(axis=0)
        spectrum = np.abs(np.fft.rfft(angles, axis=0)) ** 2
        freqs = np.fft.rfftfreq(frames, d=1.0 / asset.fps)
        total = spectrum[1:].sum()
        share = float(spectrum[freqs > cutoff_hz].sum() / total) if total > 1e-12 else 0.0
        entry = thresholds.get("jitter")
        signals.append(Signal("jitter", np.full(frames, share), "share of spectral energy above cut-off",
                              threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated),
                              details={"cutoff_hz": cutoff_hz}))
    return signals


def self_intersection_signal(asset: AnimatedAsset, thresholds: Thresholds, capsules: Capsules) -> Signal | None:
    if len(capsules) < 3:
        return None
    spec = asset.spec
    parents = {i: spec.joints.index(spec.joint(j.parent_id)) if j.parent_id else -1 for i, j in enumerate(spec.joints)}
    pairs = []
    for a in range(len(capsules)):
        for b in range(a + 1, len(capsules)):
            ja = {capsules.joint_index[a], capsules.child_index[a]}
            jb = {capsules.joint_index[b], capsules.child_index[b]}
            near = ja | {parents.get(x, -1) for x in ja}
            if ja & jb or jb & near or ja & {parents.get(x, -1) for x in jb}:
                continue
            pairs.append((a, b))
    if not pairs:
        return None
    pa = np.array([p[0] for p in pairs])
    pb = np.array([p[1] for p in pairs])

    def overlap(world: np.ndarray) -> np.ndarray:
        a0, a1 = capsules.endpoints(world)
        # Sample each segment at 5 points; segment-to-segment distance by sampling.
        t = np.linspace(0, 1, 5)[:, None]
        sa = a0[..., pa, None, :] + t * (a1[..., pa, None, :] - a0[..., pa, None, :])
        sb = a0[..., pb, None, :] + t * (a1[..., pb, None, :] - a0[..., pb, None, :])
        d = np.linalg.norm(sa[..., :, None, :] - sb[..., None, :, :], axis=-1).min(axis=(-1, -2))
        return capsules.radius[pa] + capsules.radius[pb] - d

    rest = overlap(asset.rest_world[None])[0]
    moving = overlap(asset.world)
    growth = np.maximum(moving - np.maximum(rest, 0)[None], 0).max(axis=1) / asset.height
    entry = thresholds.get("self_intersection")
    return Signal("self_intersection", growth, "capsule overlap growth / body height (proxy)",
                  threshold=entry.value if entry else None, calibrated=bool(entry and entry.calibrated))


def rest_identity_signal(asset: AnimatedAsset, thresholds: Thresholds) -> Signal | None:
    if asset.bind_vertices is None:
        return None
    delta = float(np.linalg.norm(np.asarray(asset.bind_vertices) - asset.rest_vertices, axis=1).max()) / asset.height
    entry = thresholds.get("rest_identity")
    return Signal("rest_identity", np.array([delta]), "fraction of body height", threshold=entry.value if entry else None,
                  calibrated=bool(entry and entry.calibrated))


def motion_amount(rotations: np.ndarray, joint_index: list[int]) -> float:
    """RMS rotation excursion of a joint group about its mean pose, radians."""
    if not joint_index:
        return 0.0
    q = rotations[:, joint_index]
    mean = q.mean(axis=0, keepdims=True)
    mean /= np.linalg.norm(mean, axis=-1, keepdims=True).clip(min=1e-9)
    dot = np.abs(np.sum(q * mean, axis=-1)).clip(0, 1)
    return float(np.sqrt(np.mean((2 * np.arccos(dot)) ** 2)))


# ---------------------------------------------------------------------------------------------
# The suite


def measure(asset: AnimatedAsset, *, program: MotionProgram | None = None, thresholds: Thresholds | None = None,
            effector_ids: list[str] | None = None, capsules: Capsules | None = None, flying: bool | None = None) -> MetricReport:
    """Compute every applicable signal and the program's action predicates."""
    from . import predicates as predicate_module
    from .skeletons import effectors

    thresholds = thresholds or DEFAULT_THRESHOLDS
    notes: list[str] = []
    if capsules is None:
        capsules = fit_capsules(asset.spec, asset.rest_world, asset.rest_vertices[asset.body_mask()])
    if effector_ids is None:
        effector_ids = effectors(asset.spec, "foot") + effectors(asset.spec, "paw")
        if program is not None:
            for predicate in program.predicates:
                if predicate.kind == "gait":
                    effector_ids = list(predicate.effector_ids)
    if flying is None:
        flying = bool(program and any(p.kind == "flight" for p in program.predicates))
    rotations, offsets = _local_deltas(asset)
    signals: list[Signal] = []
    signals += rigidity_signals(asset, thresholds)
    signals += stretch_signals(asset, thresholds)
    signals.append(area_signal(asset, thresholds))
    signals += penetration_signals(asset, thresholds, capsules)
    signals += pin_signals(asset, thresholds)
    signals += contact_signals(asset, thresholds, effector_ids)
    floating = floating_signal(asset, thresholds, effector_ids, flying)
    if floating is not None:
        signals.append(floating)
    signals.append(joint_limit_signal(asset, thresholds, rotations))
    translation = joint_translation_signal(asset, thresholds, offsets)
    if translation is not None:
        signals.append(translation)
    signals += smoothness_signals(asset, thresholds, rotations)
    intersection = self_intersection_signal(asset, thresholds, capsules)
    if intersection is not None:
        signals.append(intersection)
    rest = rest_identity_signal(asset, thresholds)
    if rest is not None:
        signals.append(rest)
    results = []
    if program is not None:
        results = [predicate_module.evaluate(asset, predicate, rotations) for predicate in program.predicates]
    else:
        notes.append("no motion program: action predicates not evaluated")
    if not any(s.calibrated for s in signals):
        notes.append("thresholds are uncalibrated hypotheses: verdicts are fail or unknown, never pass")
    return MetricReport(signals=signals, predicates=results, frames=int(asset.frames.shape[0]), fps=asset.fps, notes=notes)


# ---------------------------------------------------------------------------------------------
# Calibration from good clips and their corruptions


def calibrate(good: list[MetricReport], bad: list[MetricReport], *, base: Thresholds | None = None) -> Thresholds:
    """Pick each signal's threshold to best separate good clips from corrupted ones.

    For every signal key seen in both sets, choose the cut on worst-frame values that maximises
    Youden's J (true-positive rate minus false-positive rate). Keys with too few samples keep the
    base hypothesis.
    """
    base = base or DEFAULT_THRESHOLDS
    entries = dict(base.entries)

    def collect(reports: list[MetricReport]) -> dict[str, list[float]]:
        values: dict[str, list[float]] = {}
        for report in reports:
            for signal in report.signals:
                behaviour = signal.details.get("behaviour") if signal.details else None
                key = f"{signal.name}@{behaviour}" if behaviour else signal.name
                values.setdefault(key, []).append(signal.worst_value)
        return values

    good_values, bad_values = collect(good), collect(bad)
    for key in set(good_values) & set(bad_values):
        g, b = np.asarray(good_values[key]), np.asarray(bad_values[key])
        if len(g) < 5 or len(b) < 5:
            continue
        candidates = np.unique(np.concatenate([g, b]))
        best, best_j = None, -1.0
        for cut in candidates:
            j = float(np.mean(b > cut) - np.mean(g > cut))
            if j > best_j:
                best, best_j = cut, j
        if best is not None and best_j > 0.2:
            entries[key] = ThresholdEntry(value=float(best), calibrated=True,
                                          source=f"youden J={best_j:.2f} on {len(g)} good / {len(b)} corrupted")
    return Thresholds(entries=entries)

