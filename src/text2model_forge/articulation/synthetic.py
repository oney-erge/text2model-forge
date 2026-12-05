"""A procedural toy warrior for tests, demos and controls (not a generated asset).

Body tubes on a humanoid L1 skeleton, a rigid sword in the right hand and a cloth cape pinned at
the shoulders, with synthetic walk and attack clips. It exercises every step of the pipeline
without a GPU: typing, binding, physics, F3 and the director.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .behaviour import ClothBehaviour, RigidHeldBehaviour, region_digest
from .contracts import (ArticulationSpec, GaitPredicate, LoopPredicate, MotionProgram, MovesPredicate,
                        Part, StrikePredicate)
from .motion import MotionClip, axis_angle_to_quat
from .skeletons import fit_template, template

LANDMARKS = {
    "pelvis": (0.0, 0.0, 1.0), "spine_01": (0.0, 0.0, 1.12), "spine_02": (0.0, 0.0, 1.24), "chest": (0.0, 0.0, 1.36),
    "neck": (0.0, 0.0, 1.52), "head": (0.0, 0.0, 1.62),
    "clavicle_l": (0.05, 0.0, 1.46), "upper_arm_l": (0.2, 0.0, 1.45), "lower_arm_l": (0.38, 0.0, 1.22), "hand_l": (0.5, 0.0, 1.0),
    "clavicle_r": (-0.05, 0.0, 1.46), "upper_arm_r": (-0.2, 0.0, 1.45), "lower_arm_r": (-0.38, 0.0, 1.22), "hand_r": (-0.5, 0.0, 1.0),
    "thigh_l": (0.1, 0.0, 0.95), "calf_l": (0.11, 0.0, 0.52), "foot_l": (0.12, 0.0, 0.1),
    "thigh_r": (-0.1, 0.0, 0.95), "calf_r": (-0.11, 0.0, 0.52), "foot_r": (-0.12, 0.0, 0.1),
}

RADII = {"pelvis": 0.13, "spine_01": 0.13, "spine_02": 0.14, "chest": 0.15, "neck": 0.05, "head": 0.1,
         "clavicle": 0.05, "upper_arm": 0.055, "lower_arm": 0.045, "hand": 0.04, "thigh": 0.08, "calf": 0.06, "foot": 0.05}


def _tube(a: np.ndarray, b: np.ndarray, radius: float, rings: int = 8, segments: int = 12) -> tuple[np.ndarray, np.ndarray]:
    axis = b - a
    length = np.linalg.norm(axis)
    direction = axis / length
    helper = np.array([1.0, 0, 0]) if abs(direction[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(direction, helper)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    vertices = []
    for i in range(rings + 1):
        centre = a + axis * i / rings
        for j in range(segments):
            angle = 2 * math.pi * j / segments
            vertices.append(centre + radius * (math.cos(angle) * u + math.sin(angle) * v))
    vertices.append(a)
    vertices.append(b)
    faces = []
    for i in range(rings):
        for j in range(segments):
            p, q = i * segments + j, i * segments + (j + 1) % segments
            faces += [[p, q, p + segments], [q, q + segments, p + segments]]
    bottom, top = len(vertices) - 2, len(vertices) - 1
    for j in range(segments):
        faces.append([bottom, (j + 1) % segments, j])
        faces.append([top, rings * segments + j, rings * segments + (j + 1) % segments])
    return np.asarray(vertices), np.asarray(faces)


def _box(centre: np.ndarray, size: np.ndarray, subdivisions: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """A subdivided box surface (so rigidity is measured on many vertices)."""
    vertices, faces = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            others = [i for i in range(3) if i != axis]
            base = len(vertices)
            for i in range(subdivisions + 1):
                for j in range(subdivisions + 1):
                    p = np.zeros(3)
                    p[axis] = sign * size[axis] / 2
                    p[others[0]] = (i / subdivisions - 0.5) * size[others[0]]
                    p[others[1]] = (j / subdivisions - 0.5) * size[others[1]]
                    vertices.append(centre + p)
            for i in range(subdivisions):
                for j in range(subdivisions):
                    a = base + i * (subdivisions + 1) + j
                    faces += [[a, a + 1, a + subdivisions + 1], [a + 1, a + subdivisions + 2, a + subdivisions + 1]]
    return np.asarray(vertices), np.asarray(faces)


def _sheet(top_left: np.ndarray, top_right: np.ndarray, down: np.ndarray, rows: int = 14, columns: int = 10,
           thickness: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A two-sided cloth slab; returns vertices, faces and the top-row (pin) mask."""
    vertices, pins = [], []
    normal = np.cross(top_right - top_left, down)
    normal /= np.linalg.norm(normal)
    for side in (0, 1):
        for r in range(rows + 1):
            for c in range(columns + 1):
                p = top_left + (top_right - top_left) * c / columns + down * r / rows + normal * thickness * side
                vertices.append(p)
                pins.append(r == 0)
    faces = []
    per_side = (rows + 1) * (columns + 1)
    for side in (0, 1):
        for r in range(rows):
            for c in range(columns):
                a = side * per_side + r * (columns + 1) + c
                quad = [[a, a + 1, a + columns + 1], [a + 1, a + columns + 2, a + columns + 1]]
                faces += quad if side == 0 else [f[::-1] for f in quad]
    # Stitch the two sides along the border so the slab is one closed component.
    def index(side, r, c):
        return side * per_side + r * (columns + 1) + c
    border = [(0, c) for c in range(columns + 1)] + [(r, columns) for r in range(1, rows + 1)] + \
             [(rows, c) for c in range(columns - 1, -1, -1)] + [(r, 0) for r in range(rows - 1, 0, -1)]
    for k in range(len(border)):
        (r0, c0), (r1, c1) = border[k], border[(k + 1) % len(border)]
        a, b, a2, b2 = index(0, r0, c0), index(0, r1, c1), index(1, r0, c0), index(1, r1, c1)
        faces += [[a, a2, b], [b, a2, b2]]
    return np.asarray(vertices), np.asarray(faces), np.asarray(pins)


def toy_warrior() -> dict:
    """Spec, mesh, part masks, pin masks and two clips for the procedural warrior."""
    defs = template("humanoid", "L1")
    landmarks = {k: np.asarray(v) for k, v in LANDMARKS.items()}
    blocks_v, blocks_f, labels = [], [], []
    offset = 0

    def add(vertices, faces, label):
        nonlocal offset
        blocks_v.append(vertices)
        blocks_f.append(faces + offset)
        labels.extend([label] * len(vertices))
        offset += len(vertices)

    children: dict[str, list[str]] = {}
    for d in defs:
        if d.parent:
            children.setdefault(d.parent, []).append(d.name)
    for d in defs:
        kids = children.get(d.name, [])
        start = landmarks[d.name]
        base = d.name.rsplit("_", 1)[0] if d.side in {"l", "r"} else d.name
        radius = RADII.get(base, 0.05)
        if d.name in {"clavicle_l", "clavicle_r"} or d.name == "pelvis":
            continue
        if kids:
            for kid in kids:
                if kid.startswith("clavicle") or kid.startswith("thigh"):
                    continue
                v, f = _tube(start, landmarks[kid], radius)
                add(v, f, "body")
        else:
            tip = start + (np.array([0, -0.15, -0.08]) if d.name.startswith("foot") else
                           np.array([0, 0, 0.18]) if d.name == "head" else (start - landmarks[d.parent]) * 0.4)
            v, f = _tube(start, tip, radius)
            add(v, f, "body")
    hip_v, hip_f = _tube(landmarks["thigh_r"] + [0, 0, 0.05], landmarks["thigh_l"] + [0, 0, 0.05], 0.13)
    add(hip_v, hip_f, "body")
    shoulder_v, shoulder_f = _tube(landmarks["upper_arm_r"], landmarks["upper_arm_l"], 0.06)
    add(shoulder_v, shoulder_f, "body")
    for side in ("l", "r"):
        v, f = _tube(landmarks["pelvis"] + [0, 0, -0.02], landmarks[f"thigh_{side}"], 0.1)
        add(v, f, "body")
    # Sword: blade from the right hand forward and down.
    hand = landmarks["hand_r"]
    blade_v, blade_f = _box(hand + np.array([0.0, -0.45, 0.0]), np.array([0.025, 0.85, 0.06]), subdivisions=6)
    add(blade_v, blade_f, "sword")
    # Cape: from just behind the shoulders down to the knees.
    cape_v, cape_f, cape_pins = _sheet(np.array([0.18, 0.17, 1.45]), np.array([-0.18, 0.17, 1.45]), np.array([0, 0.05, -0.85]))
    pin_offset = offset
    add(cape_v, cape_f, "cape")
    vertices = np.concatenate(blocks_v)
    faces = np.concatenate(blocks_f)
    labels_a = np.asarray(labels)
    source = hashlib.sha256(vertices.tobytes()).hexdigest()
    spec, _ = fit_template(defs, landmarks, source_sha256=source, family="humanoid", level="L1")
    sword_mask = labels_a == "sword"
    cape_mask = labels_a == "cape"
    pin_mask = np.zeros(len(vertices), dtype=bool)
    pin_mask[pin_offset:pin_offset + len(cape_v)] = cape_pins
    sword = Part(part_id="sword", kind="rigid", confidence=0.9, region_sha256=region_digest(sword_mask), material="steel",
                 label="sword", behaviour=RigidHeldBehaviour(socket_joint_id="hand_r", grip_point=tuple(hand.tolist()),
                                                             grip_axis=(0.0, -1.0, 0.0), mass_kg=1.4))
    cape = Part(part_id="cape", kind="deformable", confidence=0.9, region_sha256=region_digest(cape_mask), material="wool",
                label="cape", behaviour=ClothBehaviour(pin_joint_ids=["clavicle_l", "clavicle_r", "chest"],
                                                       pin_region_sha256=region_digest(pin_mask)))
    spec = spec.model_copy(update={"parts": [sword, cape]})
    spec = ArticulationSpec.model_validate(spec.model_dump())
    return {"spec": spec, "vertices": vertices, "faces": faces, "part_masks": {"sword": sword_mask, "cape": cape_mask},
            "pin_masks": {"cape": pin_mask}, "clips": {"walk": walk_clip(spec), "attack": attack_clip(spec)},
            "programs": {"walk": walk_program(spec), "attack": attack_program(spec)}}


def _clip(spec: ArticulationSpec, frames: int, fps: float, curves: dict[str, tuple[np.ndarray, np.ndarray]],
          root: np.ndarray, name: str) -> MotionClip:
    ids = [j.joint_id for j in spec.joints]
    rotations = np.zeros((frames, len(ids), 4))
    rotations[..., 3] = 1
    for joint_id, (axis, angle) in curves.items():
        rotations[:, ids.index(joint_id)] = axis_angle_to_quat(np.tile(axis, (frames, 1)), angle)
    return MotionClip(fps=fps, joint_ids=ids, rotations=rotations, root_translation=root, name=name, source="synthetic",
                      licence="CC0-1.0")


def walk_clip(spec: ArticulationSpec, *, frames: int = 32, fps: float = 30.0, amplitude: float = 1.0,
              skate: float = 0.0) -> MotionClip:
    """A looping walk whose root advances with the stance foot (no skate), plus optional extra drift.

    ``skate`` adds root travel the feet do not account for, as a deliberate defect for tests.
    """
    from .motion import clip_world

    t = np.arange(frames) / frames * 2 * math.pi
    lateral = np.array([1.0, 0, 0])
    swing = 0.4 * amplitude
    curves = {
        "thigh_l": (lateral, -swing * np.sin(t)), "thigh_r": (lateral, swing * np.sin(t)),
        "calf_l": (lateral, 0.7 * amplitude * np.clip(np.sin(t + 1.4), 0, None) ** 2),
        "calf_r": (lateral, 0.7 * amplitude * np.clip(-np.sin(t + 1.4), 0, None) ** 2),
        "upper_arm_l": (lateral, 0.3 * amplitude * np.sin(t)), "upper_arm_r": (lateral, -0.3 * amplitude * np.sin(t)),
    }
    still = _clip(spec, frames, fps, curves, np.zeros((frames, 3)), "walk")
    world = clip_world(spec, still)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    feet = world[:, [index["foot_l"], index["foot_r"]]][..., :3, 3]
    stance = np.argmin(feet[..., 2], axis=1)
    root = np.zeros((frames, 3))
    for k in range(1, frames):
        foot = stance[k]
        root[k, 1] = root[k - 1, 1] - (feet[k, foot, 1] - feet[k - 1, foot, 1])
    root[:, 2] = -(feet[np.arange(frames), stance, 2] - feet[..., 2].min())
    root[:, 1] -= np.linspace(0, skate, frames)
    return _clip(spec, frames, fps, curves, root, "walk")


def attack_clip(spec: ArticulationSpec, *, frames: int = 36, fps: float = 30.0, amplitude: float = 1.0) -> MotionClip:
    t = np.linspace(0, 1, frames)
    lateral = np.array([1.0, 0, 0])
    # Wind-up (raise the arm back), strike (fast swing down), recovery.
    raise_ = np.interp(t, [0, 0.35, 0.5, 0.65, 1.0], [0, -1.9, -2.0, 0.6, 0]) * amplitude
    elbow = np.interp(t, [0, 0.35, 0.55, 1.0], [0, 0.9, 0.1, 0]) * amplitude
    lean = np.interp(t, [0, 0.35, 0.6, 1.0], [0, -0.15, 0.25, 0]) * amplitude
    curves = {"upper_arm_r": (lateral, raise_), "lower_arm_r": (np.asarray(spec.joint("lower_arm_r").axis), elbow),
              "spine_02": (lateral, lean)}
    return _clip(spec, frames, fps, curves, np.zeros((frames, 3)), "attack")


def walk_program(spec: ArticulationSpec) -> MotionProgram:
    return MotionProgram(rig_sha256=spec.source_sha256, action="walk", duration_seconds=32 / 30, loop=True,
                         predicates=[GaitPredicate(effector_ids=["foot_l", "foot_r"]), LoopPredicate(tolerance_rad=0.3),
                                     MovesPredicate(joint_ids=["thigh_l", "thigh_r"], min_rms_rad=0.15)])


def attack_program(spec: ArticulationSpec) -> MotionProgram:
    return MotionProgram(rig_sha256=spec.source_sha256, action="attack", duration_seconds=36 / 30,
                         predicates=[StrikePredicate(effector_id="hand_r")])
