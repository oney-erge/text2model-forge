"""Soft motion preferences fitted to capture, projected before hard IK and contacts.

The same gait clock drives the authored and captured signals. Transfer only
their shape and keep the authored range, anchor poses, stance and tool roles.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
from numbers import Real
from pathlib import Path
import tomllib

import numpy as np

from ..articulation.dof import project_rotation
from ..articulation.motion import axis_angle_to_quat, quat_multiply, quat_to_matrix, swing_twist
from .locomotion import carried_side, schedule

WALK = ("arm", "elbow", "pelvis_yaw", "chest_yaw", "hip_roll", "sway", "height", "torso")
JUMP = ("arm", "elbow", "torso")


def basis(action, u):
    """Periodic walk or clamped jump with zero end offsets and end velocities."""
    if action == "walk":
        a = 2*np.pi*u[:, None]*np.arange(1, 4)
        return np.column_stack((np.cos(a), np.sin(a)))
    if action != "jump":
        raise ValueError("unsupported capture basis")
    n = np.arange(2, 10)
    a = np.pi*u[:, None]
    return np.cos(n*a)-np.cos((n%2)*a)


@lru_cache(maxsize=1)
def _model():
    raw = Path(__file__).with_suffix(".toml").read_bytes()
    spec = tomllib.loads(raw.decode("utf-8"))
    if (spec["version"] != 1 or spec["split"] != "train" or spec["license"] != "CC BY 4.0"
            or spec["window_count"] < 1 or len(bytes.fromhex(spec["window_hashes_sha256"])) != 32):
        raise ValueError("unsupported motion prior")
    evidence = {k: v for k, v in spec.items() if k not in ("walk", "jump")}
    evidence["sha256"] = hashlib.sha256(raw).hexdigest()
    models = {}
    for action, expected in (("walk", WALK), ("jump", JUMP)):
        fit = spec[action]
        scores = fit["leave_one_performer_out"]
        keys = scores["channels"]
        if tuple(keys) != expected or fit["performers"] > fit["samples"]:
            raise ValueError("invalid motion prior channels or sample count")
        coeff = np.array([fit[k] for k in keys]).T
        errors = np.array([scores["analytic_rmse"], scores["fit_rmse"]])
        if (coeff.shape != (basis(action, np.zeros(1)).shape[1], len(keys))
                or errors.shape != (2, len(keys)) or fit["performers"] < 3
                or not np.isfinite(coeff).all() or not np.isfinite(errors).all()
                or (errors < 0).any()):
            raise ValueError("invalid motion prior coefficients or evaluation")
        # Keep the authored curve on channels where the learned shape did
        # not improve on held-out performers from the training partition.
        enabled = errors[1] < errors[0]
        models[action] = {k: v for k, v, use in zip(keys, coeff.T, enabled) if use}
        evidence[action] = {"performers": fit["performers"], "examples": fit["samples"],
                            "enabled": list(models[action]), "analytic": sorted(set(keys)-set(models[action]))}
    return models, evidence


def _signals(action, phase):
    coeff = _model()[0][action]
    X = basis(action, phase)
    return {key: (X @ v).clip(-1., 1.) for key, v in coeff.items()}


def _jump_clock(t, a, b):
    """C1 phase warp anchored to takeoff and landing, leaving compression free."""
    n = len(t)
    first, last = np.searchsorted(t, [a, b])
    if not 1 < first < last < n-1:
        raise ValueError("jump preference needs sampled takeoff and landing inside the phase")
    x, y = np.r_[t[0], a, b, t[-1]], np.r_[0., 1/3, 2/3, 1.]
    secant = np.diff(y)/np.diff(x)
    slope = np.r_[secant[0], 2/(1/secant[:-1]+1/secant[1:]), secant[-1]]
    lo = np.searchsorted(x[1:-1], t)
    dx = x[lo+1]-x[lo]
    h = (t-x[lo])/dx
    return (y[lo] + (y[lo+1]-y[lo])*h*h*(3-2*h)
            + h*(1-h)*dx*((1-h)*slope[lo]-h*slope[lo+1]))


def _angles(q):
    """Factor the same Z-X-Y order as the coordination solver."""
    m = quat_to_matrix(q)
    return np.stack((np.arcsin(m[:, 2, 1].clip(-1., 1.)),
                     np.arctan2(-m[:, 2, 0], m[:, 2, 2]),
                     np.arctan2(-m[:, 0, 1], m[:, 1, 1])), axis=-1)


def _rotation(xyz):
    x, y, z = [axis_angle_to_quat(axis, angle) for axis, angle in zip(np.eye(3), xyz.T)]
    return quat_multiply(z, quat_multiply(x, y))


def _bounded_shift(proposal, reference):
    """Scale the excursion around support instead of clamping individual frames.

    An odd number of transfers can leave one extremum inside the gait ramp.
    Clipping the opposite-sign load at that limit creates a velocity jump.
    """
    rest = reference[0]
    lower, upper = reference.min(), reference.max()
    scale = 1.
    if proposal.min() < lower:
        scale = min(scale, (lower-rest)/(proposal.min()-rest))
    if proposal.max() > upper:
        scale = min(scale, (upper-rest)/(proposal.max()-rest))
    if scale < 1.:
        proposal = rest + scale*(proposal-rest)
    return proposal.clip(lower, upper)


def apply_prior(program, rig, clip, strength, *, jumps=(), overrides=None):
    """Apply a signed, amplitude-limited preference to a coordinated humanoid."""
    if (not isinstance(strength, Real) or isinstance(strength, bool)
            or not np.isfinite(strength) or not 0. <= strength <= 1.):
        raise ValueError("capture preference must lie between zero and one")
    overrides = overrides or {}
    eligible = {p.id for p in program.phases if p.gait or p.action == "jump"}
    if set(overrides)-eligible or any(not isinstance(v, Real) or isinstance(v, bool)
                                     or not 0. <= v <= 1. for v in overrides.values()):
        raise ValueError("invalid phase-specific capture preference")
    if (not strength and not overrides) or (eligible and not any(overrides.get(k, strength) for k in eligible)):
        return clip, {"strength": 0., "phases": {}}
    slots = {key: i for i, key in enumerate(clip.joint_ids)}
    sides = [s for s in ("l", "r") if not (program.motion and s == carried_side(program))]
    needed = {"pelvis", "chest", "upper_arm_l", "upper_arm_r", "lower_arm_l", "lower_arm_r"}
    if not needed <= slots.keys() or rig.family != "humanoid":
        raise ValueError("capture preference needs a coordinated humanoid with both arms and trunk")
    q, root = clip.rotations.copy(), clip.root_translation.copy()
    times = np.arange(clip.frames)/clip.fps
    info = dict(_model()[1], strength=float(strength), phases={})
    default = strength
    if overrides:
        info["overrides"] = dict(overrides)
    spine = [name for name in ("spine_01", "spine_02", "chest") if name in slots]

    for phase, mask, first, (k, _, wave, sway, envelope) in schedule(program, times):
        strength = overrides.get(phase.id, default)
        if not strength:
            continue
        if mask.sum() < phase.gait.steps*3:
            raise ValueError("insufficient samples for captured gait")
        # Phase zero is maximal left-foot lead. The right arm follows the
        # mirrored half-cycle while the prop arm belongs to the grip solver.
        phase_time = .5*(k+(first > 0))
        curves = _signals("walk", phase_time)
        nod = np.sin(2*np.pi*k)*envelope
        components = np.column_stack((np.ones_like(k), envelope, wave, sway, nod))
        def prefer(values, learned, column, polarity=1):
            if learned is None:
                return
            amplitude = np.linalg.lstsq(components, values, rcond=None)[0][column]
            values += strength*amplitude*(polarity*learned*envelope-components[:, column])

        pelvis = _angles(q[mask, slots["pelvis"]])
        prefer(pelvis[:, 1], curves.get("hip_roll"), 3, -1)
        prefer(pelvis[:, 2], curves.get("pelvis_yaw"), 2, -1)
        q[mask, slots["pelvis"]] = _rotation(pelvis)
        for name in spine:
            angles = _angles(q[mask, slots[name]])
            prefer(angles[:, 0], curves.get("torso"), 4)
            prefer(angles[:, 2], curves.get("chest_yaw"), 2)
            q[mask, slots[name]] = _rotation(angles)
        for side in sides:
            signal = curves if side == "l" else _signals("walk", phase_time+.5)
            sign = 1 if side == "l" else -1
            upper, lower = slots["upper_arm_"+side], slots["lower_arm_"+side]
            angles = _angles(q[mask, upper])
            prefer(angles[:, 0], signal.get("arm"), 2, sign)
            q[mask, upper] = _rotation(angles)
            axis = rig.joint("lower_arm_"+side).axis
            _, bend = swing_twist(q[mask, lower], np.asarray(axis))
            prefer(bend, signal.get("elbow"), 2, -sign)
            q[mask, lower] = axis_angle_to_quat(axis, bend)

        # Apply only to the walking load components in the navigation frame.
        shift = root[mask, 0]
        prefer(shift, curves.get("sway"), 3)
        root[mask, 0] = _bounded_shift(shift, clip.root_translation[mask, 0])
        if "height" in curves:
            z = root[mask, 2]
            depth = np.linalg.lstsq(np.c_[np.ones(len(z)), -wave**2], z, rcond=None)[0][1]
            learned = .5*(curves["height"]-1)*envelope**2
            root[mask, 2] = _bounded_shift(z+strength*depth*(learned+wave**2), z)
        info["phases"][phase.id] = {"source": "stride", "samples": len(k)}

    phases, duration = program.motion_phases()
    allowed = {phase.name for phase in phases if phase.intent.action == "jump"}
    records = {}
    for record in jumps:
        if (not isinstance(record, dict) or record.get("phase") not in allowed
                or record["phase"] in records
                or not all(isinstance(record.get(k), Real) and np.isfinite(record[k])
                           for k in ("takeoff_s", "landing_s"))):
            raise ValueError("expected a unique jump with takeoff and landing times")
        records[record["phase"]] = record
    if records and records.keys() != allowed:
        raise ValueError("missing jump takeoff or landing times")
    for phase in phases:
        if phase.intent.action != "jump":
            continue
        strength = overrides.get(phase.name, default)
        if not strength:
            continue
        start, stop = phase.start_fraction*duration, phase.end_fraction*duration
        mask = (times >= start-1.e-7) & (times <= stop+1.e-7)
        t = times[mask]
        if len(t) < 7:
            raise ValueError("insufficient samples for captured jump")
        r = records.get(phase.name)
        u = (_jump_clock(t, r["takeoff_s"], r["landing_s"]) if r is not None
             else (t-t[0])/(t[-1]-t[0]))
        curves = _signals("jump", u)
        alignment = {}

        def rephase(values, key):
            if key in curves:
                neutral = np.linspace(values[0], values[-1], len(values))
                amplitude = abs(values-neutral).max()
                # A preference is subordinate to the signed gesture. Require
                # agreement over both halves of the excursion independently.
                # A high correlation during loading alone can erase the drive.
                direction = values-neutral
                drive = np.maximum(direction, 0.)
                counter = np.minimum(direction, 0.)
                learned = curves[key]
                if drive @ learned > 0. and counter @ learned > 0.:
                    values += strength*(neutral+amplitude*learned-values)
                    alignment[key] = key
                else:
                    alignment[key] = "authored"

        for name in ["pelvis", *spine, *["upper_arm_"+s for s in sides]]:
            angles = _angles(q[mask, slots[name]])
            rephase(angles[:, 0], "arm" if name.startswith("upper_arm") else "torso")
            q[mask, slots[name]] = _rotation(angles)
        for side in sides:
            lower = slots["lower_arm_"+side]
            axis = rig.joint("lower_arm_"+side).axis
            _, bend = swing_twist(q[mask, lower], np.asarray(axis))
            rephase(bend, "elbow")
            q[mask, lower] = axis_angle_to_quat(axis, bend)
        info["phases"][phase.name] = {"source": "jump", "samples": int(len(t)), "contact_clock": r is not None,
                                     "timing": alignment}
    if not info["phases"]:
        raise ValueError("capture preference requires a gait or jump")
    # Bound the soft proposal before weapon IK and support projection. No
    # projection is applied to unrelated phases, legs, or occupied arms.
    touched = sorted({"pelvis", *spine, *(part+s for s in sides for part in ("upper_arm_", "lower_arm_"))})
    for name in touched:
        slot = slots[name]
        q[:, slot] = project_rotation(rig.joint(name), q[:, slot])
    interior = np.zeros(clip.frames, bool)
    for phase in phases:
        if phase.name in info["phases"]:
            interior |= ((times > phase.start_fraction*duration+1.e-7)
                         & (times < phase.end_fraction*duration-1.e-7))
    q[~interior], root[~interior] = clip.rotations[~interior], clip.root_translation[~interior]
    info["max_shift_mm"] = float(np.linalg.norm(root-clip.root_translation, axis=1).max()*1000)
    info["peak_joint_change_deg"] = float(np.degrees(2*np.arccos(abs((q*clip.rotations).sum(-1)).clip(0.,1.))).max())
    result = replace(clip, rotations=q, root_translation=root)
    # MotionClip re-normalizes all quaternions on construction. Keep every
    # untouched sample bit-identical for dependent scores and cached curves.
    unchanged = np.all(q == clip.rotations, axis=-1)
    result.rotations[unchanged] = clip.rotations[unchanged]
    return result, info
