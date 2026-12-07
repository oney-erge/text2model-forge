"""The synthesizer: a motion program in, a clip on a rig out (``docs/data-curation-plan.md`` 11A).

Code guarantees what language models get wrong: smooth curves, feet planted in stance, joint limits, and
the lag of tails and ears. Build order per clip: root path, poses, gait (legs by IK, wings, body waves),
layers, targets (IK), secondary motion, joint-limit clamps. Edit mode instead starts from a resolved base
clip and applies typed edits. Every clamp and substitution is reported, so the loop can reject a program
that leans on them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ...articulation.contracts import ArticulationSpec
from ...articulation.ik import two_bone_ik
from ...articulation.motion import (MotionClip, axis_angle_to_quat, clip_world, joint_positions, quat_multiply,
                                    quat_normalize, quat_slerp, rest_world)
from .poses import POSES
from .program import Layer, SynthProgram
from .rigs import Leg, body_scale, legs, match_joints

FORWARD = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])

# Phase offsets per gait (fraction of a cycle), keyed by leg role.
QUADRUPED_PHASES = {
    "walk": {"back_l": 0.0, "front_l": 0.25, "back_r": 0.5, "front_r": 0.75},
    "trot": {"front_l": 0.0, "back_r": 0.0, "front_r": 0.5, "back_l": 0.5},
    "pace": {"front_l": 0.0, "back_l": 0.0, "front_r": 0.5, "back_r": 0.5},
    "canter": {"back_l": 0.0, "back_r": 0.3, "front_l": 0.3, "front_r": 0.6},
    "gallop": {"back_l": 0.0, "back_r": 0.1, "front_l": 0.5, "front_r": 0.6},
    "bound": {"front_l": 0.0, "front_r": 0.0, "back_l": 0.5, "back_r": 0.5},
}
BIPED_PHASES = {"walk": {"l": 0.0, "r": 0.5}, "run": {"l": 0.0, "r": 0.5}, "hop": {"l": 0.0, "r": 0.0}}


@dataclass
class Report:
    frames: int = 0
    clamps: dict[str, int] = field(default_factory=dict)       # joint -> clamped frames
    max_clamp_deg: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"frames": self.frames, "clamped_joints": len(self.clamps), "clamped_frames": sum(self.clamps.values()),
                "max_clamp_deg": round(self.max_clamp_deg, 1), "clamps": dict(sorted(self.clamps.items())),
                "notes": self.notes}


# --------------------------------------------------------------------------- conventions

def _children(spec: ArticulationSpec) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {j.joint_id: [] for j in spec.joints}
    for joint in spec.joints:
        if joint.parent_id:
            out[joint.parent_id].append(joint.joint_id)
    return out


def bone_directions(spec: ArticulationSpec) -> dict[str, np.ndarray]:
    """Rest direction of each joint's bone: to its first child, or its parent's direction for a leaf."""
    rest = joint_positions(rest_world(spec))
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    children = _children(spec)
    out: dict[str, np.ndarray] = {}
    for joint in spec.joints:  # parents come first
        kids = children[joint.joint_id]
        if kids:
            vector = rest[[index[k] for k in kids]].mean(axis=0) - rest[index[joint.joint_id]]
        elif joint.parent_id:
            vector = out.get(joint.parent_id, UP)
        else:
            vector = UP
        norm = float(np.linalg.norm(vector))
        out[joint.joint_id] = vector / norm if norm > 1e-9 else UP
    if spec.joints[0].parent_id is None:
        out[spec.joints[0].joint_id] = UP  # the root pitches like an upright trunk
    return out


def joint_axis(direction: np.ndarray, axis: str) -> np.ndarray:
    """The rotation axis for ``pitch``, ``yaw`` or ``roll`` on a bone pointing along ``direction`` (see poses)."""
    if axis == "yaw":
        return UP
    if axis == "roll":
        return -FORWARD
    reference = np.array([0.0, 0.0, -1.0]) if abs(float(direction @ FORWARD)) >= 0.7 else FORWARD
    vector = np.cross(direction, reference)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _ease_keys(times: np.ndarray, keys: list[tuple[float, float]]) -> np.ndarray:
    """Values at ``times`` from (t, value) keys, eased between keys and held outside."""
    keys = sorted(keys)
    ts = np.array([k[0] for k in keys])
    vs = np.array([k[1] for k in keys], dtype=float)
    out = np.empty_like(times, dtype=float)
    for n, t in enumerate(times):
        if t <= ts[0]:
            out[n] = vs[0]
        elif t >= ts[-1]:
            out[n] = vs[-1]
        else:
            k = int(np.searchsorted(ts, t, side="right")) - 1
            span = ts[k + 1] - ts[k]
            u = _smoothstep(np.array((t - ts[k]) / span if span > 0 else 1.0))
            out[n] = vs[k] + (vs[k + 1] - vs[k]) * float(u)
    return out


# --------------------------------------------------------------------------- building blocks

class Builder:
    def __init__(self, spec: ArticulationSpec, frames: int, fps: float):
        self.spec, self.frames, self.fps = spec, frames, fps
        self.ids = [j.joint_id for j in spec.joints]
        self.index = {j: i for i, j in enumerate(self.ids)}
        self.rotations = np.tile(IDENTITY, (frames, len(self.ids), 1))
        self.root = np.zeros((frames, 3))
        self.times = np.arange(frames) / fps
        self.directions = bone_directions(spec)
        self.h = body_scale(spec)
        self.root_id = next(j.joint_id for j in spec.joints if j.parent_id is None)

    def clip(self, name: str = "synthetic") -> MotionClip:
        return MotionClip(fps=self.fps, joint_ids=list(self.ids), rotations=quat_normalize(self.rotations.copy()),
                          root_translation=self.root.copy(), name=name, source="d6-synthetic", licence="first-party")

    def load(self, clip: MotionClip) -> None:
        self.rotations = clip.rotations.copy()
        self.root = clip.root_translation.copy()

    def rotate(self, joint_id: str, axis: str, degrees: np.ndarray) -> None:
        """Pre-multiply a rotation about the joint's ``axis`` (in its parent frame) for every frame."""
        vector = joint_axis(self.directions[joint_id], axis)
        q = axis_angle_to_quat(np.tile(vector, (self.frames, 1)), np.radians(np.broadcast_to(degrees, (self.frames,))))
        k = self.index[joint_id]
        self.rotations[:, k] = quat_multiply(q, self.rotations[:, k])


def _root_path(program: SynthProgram, times: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Root ground positions (T, 2) and headings (T,) in radians; heading 0 faces -Y."""
    root = program.root
    duration = max(program.duration_s, 1e-6)
    speed = root.speed_h_s * h
    if root.path == "still" or speed == 0.0:
        heading = np.radians(root.turn_deg) * np.clip(times / duration, 0, None) if root.path != "line" else 0 * times
        return np.zeros((len(times), 2)), heading
    rate = 0.0 if root.path == "line" else np.radians(root.turn_deg) / duration
    heading = rate * times
    # Heading 0 moves along -Y; a positive (left) turn rotates the direction toward +X.
    direction = np.stack([np.sin(heading), -np.cos(heading)], axis=1)
    dt = np.diff(times, prepend=times[0])
    position = np.cumsum(direction * speed * dt[:, None], axis=0)
    return position - position[0], heading


def _heading_quat(heading: np.ndarray) -> np.ndarray:
    return axis_angle_to_quat(np.tile(UP, (len(heading), 1)), heading)


def _apply_poses(builder: Builder, program: SynthProgram, report: Report) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blend the pose keys into joint rotations; returns root pitch, roll (deg) and drop (h) per frame."""
    library = POSES.get(builder.spec.family, {})
    keys = sorted(program.poses, key=lambda k: k.t)
    zeros = np.zeros(builder.frames)
    if not keys:
        return zeros, zeros.copy(), zeros.copy()
    tables = []
    for key in keys:
        pose = library[key.pose]
        angles: dict[tuple[str, str], float] = {}
        for glob, axis, degrees in pose.get("joints", []):
            for joint_id in match_joints(builder.spec, glob):
                angles[(joint_id, axis)] = angles.get((joint_id, axis), 0.0) + degrees * key.weight
        tables.append((key.t, angles, pose.get("root_pitch", 0.0) * key.weight, pose.get("root_roll", 0.0) * key.weight,
                       pose.get("root_drop_h", 0.0) * key.weight))
    channels = {channel for _, angles, *_ in tables for channel in angles}
    for joint_id, axis in sorted(channels):
        track = [(t, angles.get((joint_id, axis), 0.0)) for t, angles, *_ in tables]
        builder.rotate(joint_id, axis, _ease_keys(builder.times, track))
    pitch = _ease_keys(builder.times, [(t, p) for t, _, p, _, _ in tables])
    roll = _ease_keys(builder.times, [(t, r) for t, _, _, r, _ in tables])
    drop = _ease_keys(builder.times, [(t, d) for t, _, _, _, d in tables])
    return pitch, roll, drop


def _leg_role(leg: Leg, family: str, spec: ArticulationSpec) -> str:
    if family in ("quadruped", "dragon"):
        return f"{'front' if 'front' in leg.group else 'back'}_{leg.side}"
    if family == "arthropod":
        return leg.group
    return leg.side


def _phases(pattern: str, family: str, roles: list[str]) -> dict[str, float]:
    if family in ("quadruped", "dragon"):
        return dict(QUADRUPED_PHASES[pattern])
    if family == "arthropod":
        pairs = sorted({role for role in roles}, key=lambda r: int(r.split("_")[1]) if r.split("_")[1].isdigit() else 0)
        out = {}
        for n, role in enumerate(pairs):
            out[role] = (n % 2) * 0.5 if pattern == "tripod" else n / max(len(pairs), 1)
        return out
    return dict(BIPED_PHASES.get(pattern, BIPED_PHASES["walk"]))


def _gait_legs(builder: Builder, program: SynthProgram, position: np.ndarray, heading: np.ndarray,
               report: Report) -> np.ndarray:
    """Foot targets for every leg by phase, solved by two-bone IK; returns the root bob (h units)."""
    gait = program.gait
    spec = builder.spec
    leg_list = legs(spec)
    if not leg_list:
        report.notes.append("gait ignored: rig has no legs")
        return np.zeros(builder.frames)
    cycle = gait.cycle_s
    if program.loop:
        cycles = max(1, round(program.duration_s / cycle))
        snapped = program.duration_s / cycles
        if abs(snapped - cycle) > 1e-6:
            report.notes.append(f"cycle_s {cycle:g} -> {snapped:.3f} so the loop closes")
        cycle = snapped
    duty = gait.duty
    lift = gait.lift_h * builder.h
    rest = joint_positions(rest_world(spec))
    root_rest = rest[builder.index[builder.root_id]]
    clip = builder.clip()
    roles = [_leg_role(leg, spec.family, spec) for leg in leg_list]
    phases = _phases(gait.pattern, spec.family, roles)
    side_phase = {"l": 0.0, "r": 0.5}

    def root_at(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dense_t = builder.times
        x = np.interp(t, dense_t, position[:, 0], left=None, right=None)
        y = np.interp(t, dense_t, position[:, 1])
        hd = np.interp(t, dense_t, heading)
        # extrapolate linearly beyond the clip with the end velocities
        if len(dense_t) > 1:
            vx0, vy0 = (position[1] - position[0]) * builder.fps
            vx1, vy1 = (position[-1] - position[-2]) * builder.fps
            before, after = t < dense_t[0], t > dense_t[-1]
            x = np.where(before, position[0, 0] + vx0 * (t - dense_t[0]), np.where(after, position[-1, 0] + vx1 * (t - dense_t[-1]), x))
            y = np.where(before, position[0, 1] + vy0 * (t - dense_t[0]), np.where(after, position[-1, 1] + vy1 * (t - dense_t[-1]), y))
        return np.stack([x, y], axis=-1), hd

    for leg, role in zip(leg_list, roles):
        offset = phases.get(role, side_phase.get(leg.side, 0.0))
        foot_rest = rest[builder.index[leg.effector]] - root_rest  # body frame, root at origin
        t_cycle = builder.times / cycle + offset
        n = np.floor(t_cycle)
        u = t_cycle - n

        def footfall(k: np.ndarray) -> np.ndarray:
            t_mid = (k + duty / 2 - offset) * cycle
            ground, hd = root_at(t_mid)
            c, s = np.cos(hd), np.sin(hd)
            rx = c * foot_rest[0] - s * foot_rest[1]
            ry = s * foot_rest[0] + c * foot_rest[1]
            return np.stack([ground[..., 0] + rx + root_rest[0], ground[..., 1] + ry + root_rest[1],
                             np.full_like(rx, rest[builder.index[leg.effector], 2])], axis=-1)

        stance = u < duty
        this_fall, next_fall = footfall(n), footfall(n + 1)
        s = np.where(stance, 0.0, (u - duty) / (1 - duty))
        blend = _smoothstep(s)[:, None]
        target = np.where(stance[:, None], this_fall, this_fall + (next_fall - this_fall) * blend)
        target[:, 2] += np.where(stance, 0.0, lift * np.sin(np.pi * s) ** 2)  # eases in and out
        clip = two_bone_ik(clip, spec, leg.effector, target, np.ones(builder.frames))
    builder.load(clip)
    # Bob twice per cycle (each stance takes the weight), lowest at mid-stance.
    return program.root.bob_h * (1 - np.cos(4 * np.pi * builder.times / cycle)) / 2


def _gait_wings(builder: Builder, program: SynthProgram, report: Report) -> None:
    gait = program.gait
    amp = gait.amplitude_deg if gait.pattern == "flap" else 4.0
    cycle = gait.cycle_s
    if program.loop:
        cycle = program.duration_s / max(1, round(program.duration_s / cycle))
    if not any(k.pose == "wings_spread" for k in program.poses):
        for joint_id in match_joints(builder.spec, "wing_upper_l"):
            builder.rotate(joint_id, "yaw", np.full(builder.frames, -60.0))
        for joint_id in match_joints(builder.spec, "wing_upper_r"):
            builder.rotate(joint_id, "yaw", np.full(builder.frames, 60.0))
        report.notes.append("wings spread for flight (no wings_spread pose keyed)")
    phase = 2 * np.pi * builder.times / cycle
    for glob, scale, lag in (("wing_upper", 1.0, 0.0), ("wing_fore", 0.5, 0.15), ("wing_hand", 0.3, 0.25)):
        for side, sign in (("l", 1.0), ("r", -1.0)):
            for joint_id in match_joints(builder.spec, f"{glob}_{side}"):
                builder.rotate(joint_id, "roll", sign * amp * scale * np.sin(phase - 2 * np.pi * lag))


def _gait_body_wave(builder: Builder, program: SynthProgram) -> None:
    """Slither: a lateral wave from head to tail along the neck and spine chains."""
    gait = program.gait
    chain = sorted(match_joints(builder.spec, "neck_*"), reverse=True) + sorted(match_joints(builder.spec, "spine_*"))
    cycle = gait.cycle_s
    if program.loop:
        cycle = program.duration_s / max(1, round(program.duration_s / cycle))
    for n, joint_id in enumerate(chain):
        builder.rotate(joint_id, "yaw", gait.amplitude_deg / 2 * np.sin(2 * np.pi * (builder.times / cycle - n / 6)))


def _layer_angles(layer: Layer, times: np.ndarray, n: int) -> np.ndarray:
    if layer.curve == "keys":
        return _ease_keys(times, layer.keys)
    phase = layer.phase + layer.lag_per_joint * n
    if layer.curve == "sine":
        return layer.amp_deg * np.sin(2 * np.pi * (times / layer.period_s - phase))
    rng = np.random.default_rng(layer.seed + n)
    shifts = rng.uniform(0, 2 * np.pi, 3)
    mix = sum(np.sin(2 * np.pi * times / (layer.period_s * f) + p) for f, p in zip((1.0, 0.61, 0.37), shifts))
    return layer.amp_deg * mix / 3


def apply_layer(builder: Builder, layer: Layer) -> None:
    for n, joint_id in enumerate(match_joints(builder.spec, layer.joints)):
        builder.rotate(joint_id, layer.axis, _layer_angles(layer, builder.times, n))


def _max_local_jump(clip: MotionClip, joint_ids: tuple[str, ...]) -> float:
    """Largest frame-to-frame change of the joints' local rotations, in degrees."""
    worst = 0.0
    for joint_id in joint_ids:
        q = clip.rotations[:, clip.joint_ids.index(joint_id)]
        dots = np.abs((q[1:] * q[:-1]).sum(axis=-1))
        worst = max(worst, float(np.degrees(2 * np.arccos(np.clip(dots, 0, 1))).max(initial=0.0)))
    return worst


def _plant_feet(builder: Builder, program: SynthProgram, report: Report, height_h: np.ndarray,
                tilt_deg: np.ndarray, drop_h: np.ndarray) -> None:
    """Keep feet that belong on the ground on the ground, for clips without a gait (crouch, rear up, strike).

    Planting fades smoothly (no snaps) as the body leaves the ground (root height 0 -> 0.05 h), tilts
    (45 -> 75 degrees: falling or lying, the legs then go with the body; rearing up stays planted), drops low
    (0.2 -> 0.35 h: lying down, the legs fold as posed) or the posed foot rises (0.05 -> 0.15 h
    above its rest height, so a kick or a raised paw stays free). A contact holds the point where it began.
    """
    leg_list = legs(builder.spec)
    if not leg_list or program.plant_feet == "none":
        return
    clip = builder.clip()
    world = joint_positions(clip_world(builder.spec, clip))
    rest = joint_positions(rest_world(builder.spec))
    # Planting only holds a body that stays where it is: a root that travels without a gait is a glide, and
    # pinned feet would only stretch the legs (the judge must see the glide).
    speed = np.r_[0.0, np.linalg.norm(np.diff(builder.root[:, :2], axis=0), axis=1)] * builder.fps / builder.h
    body = ((1 - _smoothstep(height_h / 0.05)) * (1 - _smoothstep((np.abs(tilt_deg) - 45.0) / 30.0))
            * (1 - _smoothstep((drop_h - 0.2) / 0.15)) * (1 - _smoothstep((speed - 0.1) / 0.2)))
    planted_any = False
    for leg in leg_list:
        k = builder.index[leg.effector]
        ground_z = rest[k, 2]
        rise = (world[:, k, 2] - ground_z) / builder.h
        weights = body * (1 - _smoothstep((rise - 0.05) / 0.10))
        if weights.max() < 0.05:
            continue
        targets = world[:, k].copy()
        anchor = None
        for f in range(builder.frames):
            if weights[f] > 0.05:
                if anchor is None:
                    anchor = np.array([world[f, k, 0], world[f, k, 1], ground_z])
                targets[f] = anchor
            else:
                anchor = None
        # A hinged foot (a hock, a bird's intertarsal joint) and an animal's front paw hold their posed world angle,
        # so the hock or wrist flexes as the leg folds and the paw stays flat; this needs the corrected hinge ranges
        # (11A item 10). A human ankle keeps its posed local angle, as before.
        joint = builder.spec.joint(leg.effector)
        hold = joint.kind == "revolute" or (joint.semantic or "").startswith(("front_foot", "back_foot"))
        solved = two_bone_ik(clip, builder.spec, leg.effector, targets, weights, keep_effector_orientation=hold)
        # Two-bone IK can flip a knee in one frame when a target sits at the edge of the leg's reach; a planted
        # foot is not worth a glitch, so such a leg keeps its posed motion (rest_on_ground still keeps it up).
        if _max_local_jump(solved, (leg.upper, leg.middle)) > 25.0:
            report.notes.append(f"{leg.effector} not planted: the leg solution would flip")
            continue
        clip = solved
        planted_any = True
    if planted_any:
        builder.load(clip)
        report.notes.append("feet planted where they meet the ground (plant_feet auto)")


def _apply_targets(builder: Builder, program: SynthProgram, position: np.ndarray, heading: np.ndarray,
                   report: Report) -> None:
    clip = builder.clip()
    world = joint_positions(clip_world(builder.spec, clip))
    root_track = world[:, builder.index[builder.root_id]]
    for target in program.targets:
        joint = builder.spec.joint(target.effector)
        parent = builder.spec.joint(joint.parent_id) if joint.parent_id else None
        if parent is None or parent.parent_id is None:
            report.notes.append(f"target on {target.effector} skipped: needs two ancestors")
            continue
        offset = np.asarray(target.position_h) * builder.h
        c, s = np.cos(heading), np.sin(heading)
        # body space: x left, y back, z up; rotate by heading about Z.
        goal = root_track + np.stack([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1],
                                      np.full_like(c, offset[2])], axis=1)
        start, end = target.t - target.ease_s, target.t + target.hold_s
        weight = np.where(builder.times < target.t,
                          _smoothstep((builder.times - start) / max(target.ease_s, 1e-6)),
                          np.where(builder.times <= end, 1.0,
                                   1 - _smoothstep((builder.times - end) / max(target.ease_s, 1e-6))))
        clip = two_bone_ik(clip, builder.spec, target.effector, goal, weight)
    builder.load(clip)


def _apply_secondary(builder: Builder, program: SynthProgram) -> None:
    """Matched joints keep part of their parent's earlier orientation, so they trail turns and bobs."""
    joints = [j for glob in program.physics.secondary for j in match_joints(builder.spec, glob)]
    if not joints:
        return
    delay = max(1, round((1.0 - program.physics.stiffness) * 0.2 * builder.fps))
    for joint_id in sorted(set(joints), key=builder.index.get):
        parent = builder.spec.joint(joint_id).parent_id
        if parent is None:
            continue
        world = clip_world(builder.spec, builder.clip())[:, builder.index[parent], :3, :3]
        lagged = world[np.maximum(np.arange(builder.frames) - delay, 0)]
        from ...articulation.motion import matrix_to_quat

        relative = matrix_to_quat(np.einsum("tji,tjk->tik", world, lagged))  # current^-1 * lagged, in parent frame
        partial = quat_slerp(np.tile(IDENTITY, (builder.frames, 1)), relative, 0.6)
        k = builder.index[joint_id]
        builder.rotations[:, k] = quat_multiply(partial, builder.rotations[:, k])


def rest_on_ground(builder: Builder, report: Report, *, airborne: np.ndarray | None = None) -> None:
    """Lift the root so no joint goes below the ground (z = 0), smoothly over time.

    A lying, rolling or crouching body then rests on the floor instead of sinking into it. Frames the program
    puts in the air are left alone (nothing to lift).
    """
    world = joint_positions(clip_world(builder.spec, builder.clip()))
    deficit = np.maximum(0.0, -world[..., 2].min(axis=1))
    if deficit.max() <= 1e-4:
        return
    width = max(1, round(0.15 * builder.fps))
    padded = np.pad(deficit, width, mode="edge")
    lifted = np.array([padded[i:i + 2 * width + 1].max() for i in range(builder.frames)])  # cover the neighbours
    kernel = np.hanning(2 * width + 3)[1:-1]
    smooth = np.convolve(np.pad(lifted, width, mode="edge"), kernel / kernel.sum(), mode="valid")
    builder.root[:, 2] += np.maximum(smooth, deficit)
    report.notes.append(f"body lifted up to {deficit.max() / builder.h:.2f} h so nothing goes below the ground")


def clamp_limits(builder: Builder, report: Report) -> None:
    """Hold every joint inside its limits: revolute joints to their hinge range, ball joints to their swing cone.

    The root is exempt: its rotation is the whole body's orientation (heading, lying down), not an anatomy limit.
    """
    for joint in builder.spec.joints:
        if joint.parent_id is None:
            continue
        k = builder.index[joint.joint_id]
        q = quat_normalize(builder.rotations[:, k])
        angle = 2 * np.arccos(np.clip(np.abs(q[:, 3]), 0, 1))
        sign = np.sign(q[:, 3])[:, None]
        q = q * np.where(sign == 0, 1, sign)
        axis = q[:, :3] / np.maximum(np.linalg.norm(q[:, :3], axis=1, keepdims=True), 1e-12)
        if joint.kind == "revolute" and joint.axis is not None:
            hinge = np.asarray(joint.axis) / np.linalg.norm(joint.axis)
            signed = angle * np.sign(axis @ hinge) * np.abs(axis @ hinge)
            lower, upper = joint.lower or 0.0, joint.upper or 0.0
            clamped = np.clip(signed, lower, upper)
            excess = np.abs(signed - clamped) + angle * (1 - np.abs(axis @ hinge))
            bad = excess > np.radians(3.0)  # clamps of a few degrees are rounding, not a bad program
            builder.rotations[:, k] = axis_angle_to_quat(np.tile(hinge, (builder.frames, 1)), clamped)
        elif joint.kind == "ball" and joint.swing_limit:
            limit = float(joint.swing_limit)
            over = angle > limit
            excess = np.maximum(angle - limit, 0.0)
            builder.rotations[over, k] = axis_angle_to_quat(axis[over], np.full(int(over.sum()), limit))
            bad = excess > np.radians(3.0)
        elif joint.kind == "fixed":
            bad = angle > np.radians(1.0)
            excess = angle
            builder.rotations[:, k] = IDENTITY
        else:
            continue
        if bad.any():
            report.clamps[joint.joint_id] = int(bad.sum())
            report.max_clamp_deg = max(report.max_clamp_deg, float(np.degrees(excess[bad].max())))


# --------------------------------------------------------------------------- edits

BaseResolver = Callable[[str], tuple[ArticulationSpec, MotionClip]]


def _on_rig(spec_from: ArticulationSpec, clip: MotionClip, spec: ArticulationSpec, report: Report) -> MotionClip:
    if spec_from.source_sha256 == spec.source_sha256 and [j.joint_id for j in spec_from.joints] == [j.joint_id for j in spec.joints]:
        return clip
    from ...articulation.retarget import retarget

    moved, info = retarget(clip, spec_from, spec)
    report.notes.append(f"retargeted base onto the rig ({info.get('matched', '?')} joints matched)")
    return moved


def resample(clip: MotionClip, frames: int) -> MotionClip:
    src = np.linspace(0, clip.frames - 1, frames)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, clip.frames - 1)
    w = (src - lo)[:, None]
    rotations = np.stack([quat_slerp(clip.rotations[lo, j], clip.rotations[hi, j], w[:, 0]) for j in range(len(clip.joint_ids))], axis=1)
    root = clip.root_translation[lo] * (1 - w) + clip.root_translation[hi] * w
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=root,
                      name=clip.name, source=clip.source, licence=clip.licence)


def mirror(clip: MotionClip, spec: ArticulationSpec) -> MotionClip:
    """Swap left and right joints and reflect across the X = 0 plane (world-aligned rest frames)."""
    ids = list(clip.joint_ids)
    partner = {}
    for joint_id in ids:
        for a, b in (("_l", "_r"), ("_r", "_l")):
            if joint_id.endswith(a) and joint_id[: -len(a)] + b in ids:
                partner[joint_id] = joint_id[: -len(a)] + b
    order = [ids.index(partner.get(j, j)) for j in ids]
    rotations = clip.rotations[:, order].copy()
    rotations[..., 1] *= -1
    rotations[..., 2] *= -1
    root = clip.root_translation.copy()
    root[:, 0] *= -1
    return MotionClip(fps=clip.fps, joint_ids=ids, rotations=rotations, root_translation=root, name=clip.name,
                      source=clip.source, licence=clip.licence)


def _apply_edits(builder: Builder, program: SynthProgram, resolve: BaseResolver, report: Report) -> None:
    spec = builder.spec
    base_spec, base = resolve(program.base)
    clip = _on_rig(base_spec, base, spec, report)
    for edit in program.edits:
        if edit.op == "retime":
            clip = resample(clip, max(2, round(clip.frames * edit.factor)))
        elif edit.op == "speed":
            root = clip.root_translation.copy()
            root[:, :2] = root[0, :2] + (root[:, :2] - root[0, :2]) * edit.factor
            clip = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=root,
                              name=clip.name, source=clip.source, licence=clip.licence)
        elif edit.op == "mirror":
            clip = mirror(clip, spec)
        elif edit.op == "layer":
            temp = Builder(spec, clip.frames, clip.fps)
            temp.load(clip)
            apply_layer(temp, edit.layer)
            clip = temp.clip()
        elif edit.op == "splice":
            other_spec, other = resolve(edit.clip)
            other = resample(_on_rig(other_spec, other, spec, report), clip.frames)
            rotations = clip.rotations.copy()
            for joint_id in match_joints(spec, edit.joints):
                k = clip.joint_ids.index(joint_id)
                rotations[:, k] = other.rotations[:, other.joint_ids.index(joint_id)]
            clip = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=rotations,
                              root_translation=clip.root_translation, name=clip.name, source=clip.source, licence=clip.licence)
        elif edit.op == "chain":
            other_spec, other = resolve(edit.clip)
            other = _on_rig(other_spec, other, spec, report)
            fade = min(max(1, round(edit.transition_s * clip.fps)), clip.frames - 1, other.frames - 1)
            w = _smoothstep(np.linspace(0, 1, fade))[:, None]
            head, tail = clip.rotations[-fade:], other.rotations[:fade]
            blend = np.stack([quat_slerp(head[:, j], tail[:, j], w[:, 0]) for j in range(head.shape[1])], axis=1)
            shift = clip.root_translation[-fade] - other.root_translation[0]
            other_root = other.root_translation + shift
            rotations = np.concatenate([clip.rotations[:-fade], blend, other.rotations[fade:]])
            root = np.concatenate([clip.root_translation[:-fade],
                                   clip.root_translation[-fade:] * (1 - w) + other_root[:fade] * w, other_root[fade:]])
            clip = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=rotations, root_translation=root,
                              name=clip.name, source=clip.source, licence=clip.licence)
    builder.frames = clip.frames
    builder.times = np.arange(clip.frames) / clip.fps
    builder.load(clip)
    report.notes.append(f"edit mode: {len(program.edits)} edits on {program.base}; duration {clip.frames / clip.fps:.2f} s")


# --------------------------------------------------------------------------- entry point

def synthesize(program: SynthProgram, spec: ArticulationSpec, *, resolve: BaseResolver | None = None) -> tuple[MotionClip, Report]:
    """The clip a program describes on ``spec``, and what the synthesizer had to change."""
    frames = max(2, round(program.duration_s * program.fps))
    builder = Builder(spec, frames, float(program.fps))
    report = Report()
    if program.base is not None:
        if resolve is None:
            raise ValueError("edit mode needs a base-clip resolver")
        _apply_edits(builder, program, resolve, report)
        clamp_limits(builder, report)
        report.frames = builder.frames
        return builder.clip(program.brief[:60]), report
    position, heading = _root_path(program, builder.times, builder.h)
    pitch, roll, drop = _apply_poses(builder, program, report)
    root_k = builder.index[builder.root_id]
    tilt = quat_multiply(axis_angle_to_quat(np.tile(joint_axis(UP, "pitch"), (frames, 1)), np.radians(pitch)),
                         axis_angle_to_quat(np.tile(joint_axis(UP, "roll"), (frames, 1)), np.radians(roll)))
    builder.rotations[:, root_k] = quat_multiply(_heading_quat(heading), quat_multiply(tilt, builder.rotations[:, root_k]))
    height = np.full(frames, program.root.height_h)
    if program.root.height_keys:
        height = _ease_keys(builder.times, program.root.height_keys)
    builder.root[:, :2] = position
    builder.root[:, 2] = (height - drop) * builder.h
    gait = program.gait
    if gait and gait.pattern not in ("none",):
        if gait.pattern in ("flap", "glide"):
            _gait_wings(builder, program, report)
        elif gait.pattern == "slither":
            _gait_body_wave(builder, program)
        else:
            bob = _gait_legs(builder, program, position, heading, report)
            builder.root[:, 2] -= bob * builder.h
    for layer in program.layers:
        apply_layer(builder, layer)
    if not (gait and gait.pattern not in ("none", "flap", "glide", "slither")):
        _plant_feet(builder, program, report, height, np.hypot(pitch, roll), drop)
    if program.targets:
        _apply_targets(builder, program, position, heading, report)
    _apply_secondary(builder, program)
    clamp_limits(builder, report)
    rest_on_ground(builder, report)
    report.frames = frames
    return builder.clip(program.brief[:60]), report
