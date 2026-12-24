"""Compile a single Forge program to a bounded rig, a clip and measured evidence."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from ..articulation.contracts import ArticulationSpec, Joint
from ..articulation.dof import audit_dof
from ..articulation.motion import MotionClip, axis_angle_to_quat, clip_world
from .program import Program, key
from .link_clearance import check_clearance, point_distance


def _skeleton(program, observations):
    model = program.anatomy
    by_id = {p.id: p for p in model.points}
    needs = any(isinstance(p.rest, str) for p in model.points)
    if needs != (observations is not None):
        raise ValueError("supply observations exactly when the skeleton references @markers")
    positions, fitted = {}, {}
    frames = None
    if needs:
        from .joint_observations import fit_hinge, load_observations

        frames = load_observations(observations)
        if not frames:
            raise ValueError("missing neutral pose")
        if model.neutral_sha256 and key([observations.get("side"), frames[0]]) != model.neutral_sha256:
            raise ValueError("neutral landmarks or side changed, regenerate the skeleton first")
    for p in model.points:
        if isinstance(p.rest, str):
            v = frames[0].get(p.rest[1:])
            if v is None:
                raise ValueError(f"{p.id}: missing or uncertain reference marker {p.rest}")
            positions[p.id] = np.asarray(v, dtype=float)
        else:
            positions[p.id] = np.asarray(p.rest)*.001
    grouped = model.grouped()
    for cal in model.fits:
        name = cal.point
        fit = fit_hinge(frames, anchors=cal.anchors, pivot=by_id[name].rest[1:],
                        tip=by_id[cal.tip].rest[1:], axis_hint=grouped[name][0].direction(positions))
        positions[name] = np.array(fit["pivot"])
        fitted[name] = fit
    joints, axes = [], {}
    for p in model.points:
        delta = positions[p.id] - positions.get(p.parent, np.zeros(3))
        parent = p.parent
        entries = grouped[p.id] or [None]
        for kind in ("hinge", "slide"):
            directions = [c.direction(positions) for c in grouped[p.id] if c.kind == kind]
            if directions and np.linalg.matrix_rank(directions, tol=1.e-5) < len(directions):
                raise ValueError(f"dependent {kind} axes at {p.id}")
        for i, c in enumerate(entries):
            name = p.id if i == len(entries)-1 else f"{p.id}__{i+1}"
            kind, attrs = "fixed", {}
            if c is not None:
                scale = np.pi/180 if c.kind == "hinge" else .001
                axis = fitted[p.id]["axis"] if p.id in fitted else c.direction(positions)
                kind = "revolute" if c.kind == "hinge" else "prismatic"
                attrs = dict(axis=tuple(axis), lower=scale*c.low, upper=scale*c.high)
                axes[name] = c
            origin = "fit" if p.id in fitted else "landmark" if isinstance(p.rest, str) else "authored"
            joints.append(Joint(joint_id=name, parent_id=parent, kind=kind,
                                translation=tuple(delta), rotation_xyzw=(0., 0., 0., 1.),
                                semantic=p.id, group=p.id.split(".")[0], confidence=1. if origin == "authored" else 0.,
                                evidence_ids=[origin], **attrs))
            delta = np.zeros(3)
            parent = name
    digest = key(dict(skeleton=model.model_dump(mode="json", exclude={"targets","follow","clearances"}), frames=frames))
    spec = ArticulationSpec(source_sha256=digest, family=program.asset, coordinate_system="Z up, metres",
                            joints=joints)
    return spec, axes, fitted


def _clip(spec, axes, values, fps):
    n = len(next(iter(values.values())))
    clip = MotionClip.rest(spec, frames=n, fps=fps)
    clip.name, clip.source = spec.family, "Forge joint coordinates"
    clip.translations = np.zeros((n, len(clip.joint_ids), 3))
    for i, joint in enumerate(spec.joints):
        c = axes.get(joint.joint_id)
        if c is None:
            continue
        q = values[c.driver]*c.gain
        if c.kind == "slide":
            clip.translations[:, i] = .001*q[:, None]*joint.axis
        else:
            clip.rotations[:, i] = axis_angle_to_quat(np.asarray(joint.axis), np.radians(q))
    return clip


def _reach(spec, axes, limits, start, pinned, goals):
    """Bounded damped least squares in control space, shared by all tips.

    Each driver's Jacobian column is the sum over ancestor axes, in mm
    per unit command. Explicitly authored controls are held fixed.
    """
    ids = {joint.joint_id: i for i, joint in enumerate(spec.joints)}
    tips = [ids[g.tip] for g in goals]
    targets = np.array([g.position for g in goals])
    tolerance = np.array([g.tolerance_mm for g in goals])
    path = []
    for row, i in enumerate(tips):
        while True:
            joint = spec.joints[i]
            c = axes.get(joint.joint_id)
            if c and c.driver not in pinned:
                path.append((row, i, c))
            if not joint.parent_id:
                break
            i = ids[joint.parent_id]
    free = list(dict.fromkeys(c.driver for _, _, c in path))
    indices = {k: i for i, k in enumerate(free)}
    bounds = np.asarray([limits[k] for k in free]).reshape(-1, 2)
    initial = np.array([start[k] for k in free])

    def targets_for(points):
        contact = targets.copy()
        projection = np.tile(np.eye(3), (len(tips), 1, 1))
        for i, g in enumerate(goals):
            if g.radius_mm is None:
                continue
            radial = points[i]-targets[i]
            distance = np.linalg.norm(radial)
            if distance < 1.e-8:
                raise ValueError(f"{g.tip}: contact normal undefined at sphere center")
            normal = radial / distance
            contact[i] += normal*g.radius_mm
            # Only the normal component constrains a frictionless point.
            projection[i] = np.outer(normal, normal)
        return contact, projection

    def measure(x):
        state = {**start, **dict(zip(free, x))}
        clip = _clip(spec, axes, {k: np.array([v]) for k, v in state.items()}, 1.)
        world = clip_world(spec, clip)[0]
        actual = 1000.*world[tips, :3, 3]
        error = (targets_for(actual)[0]-actual) / tolerance[:, None]
        return world, actual, error

    def solve(x):
        world, actual, error = measure(x)
        for step in range(48):
            if np.max(np.linalg.norm(error, axis=1)) < .05 or not free:
                break
            jac = np.zeros((len(goals), 3, len(free)))
            for row, i, c in path:
                axis = world[i, :3, :3] @ spec.joints[i].axis
                if c.kind == "hinge":
                    lever = actual[row]-1000.*world[i, :3, 3]
                    derivative = np.cross(axis, lever)*np.radians(c.gain)
                else:
                    derivative = axis*c.gain
                jac[row, :, indices[c.driver]] += derivative/tolerance[row]
            jac = (targets_for(actual)[1] @ jac).reshape(-1, len(free))
            h = jac @ jac.T
            damping = max(float(np.trace(h))*1.e-5, 1.e-8)
            dx = jac.T @ np.linalg.solve(h + damping*np.eye(len(h)), error.ravel())
            dx /= max(1., np.linalg.norm(dx)/.35)
            for divisor in (1, 2, 4, 8, 16, 32):
                trial = np.clip(x+dx/divisor, *bounds.T)
                t_world, t_actual, t_error = measure(trial)
                if np.sum(t_error*t_error) < np.sum(error*error)-1.e-12:
                    world, actual, error, x = t_world, t_actual, t_error, trial
                    break
            else:
                break
        return x, actual, np.linalg.norm(error, axis=1)

    x, actual, ratios = solve(initial)
    if max(ratios) > 1 and free:
        # Fully extended chains can start in a singular configuration.
        for fraction in (.25, .75):
            q, a, r = solve(bounds[:, 0]+fraction*np.ptp(bounds, axis=1))
            if max(r) < max(ratios):
                x, actual, ratios = q, a, r
    result = []
    for g, hit, error, target in zip(goals, actual, ratios*tolerance, targets_for(actual)[0]):
        if error > g.tolerance_mm:
            raise ValueError(f"{g.phase}: unreachable {g.tip}, missed by {error:.4g} mm "
                             f"(limit {g.tolerance_mm:g} mm), pinned {sorted(pinned)}")
        entry = dict(tip=g.tip, target_mm=target.tolist(), measured_mm=hit.tolist(),
                     error_mm=float(error), tolerance_mm=g.tolerance_mm)
        if g.radius_mm is not None:
            entry["sphere"] = dict(center_mm=g.position, radius_mm=g.radius_mm)
        result.append(entry)
    return {**start, **dict(zip(free, x))}, result



def solve(program: Program, observations=None, fps=60):
    """Return the standard Forge skeleton and motion clip, including the final pose."""
    model = program.anatomy
    if model is None:
        raise ValueError("declare a skeleton before solving joint coordinates")
    if type(fps) is not int or not 12 <= fps <= 240:
        raise ValueError("fps must be an integer in [12, 240]")
    phases, duration = program.motion_phases()
    n = round(duration*fps)
    if n < 1 or n > 3600 or (n+1)*(len(model.points)+len(model.coordinates)) > 240000:
        raise ValueError("reduce the pose duration or sampling rate for this articulation")
    spec, axes, fitted = _skeleton(program, observations)
    limits = model.intervals()
    state = {control: 0. for control in limits}
    curves = {k: np.zeros(n+1) for k in limits}
    results = []
    start = 0
    for phase, intent in zip(phases, program.phases):
        stop = round(phase.end_fraction*n)
        if stop-start < 2:
            raise ValueError(f"sample {phase.name} at a higher frame rate")
        goals = [t for t in model.targets if t.phase == phase.name]
        target = {**state, **intent.commands}
        measured = []
        if goals:
            target, measured = _reach(spec, axes, limits, target, intent.commands, goals)
        u = np.linspace(0., 1., stop-start+1)
        smooth = u**3*(10+u*(6*u-15))
        paths = {}
        timing = {}
        for m in model.follow:
            if m.phase != phase.name:
                continue
            from .joint_observations import measured_curve

            sources = [c for c in axes.values() if c.driver == m.driver and c.point in fitted]
            progress, evidence = measured_curve([fitted[c.point]["angles_deg"] for c in sources],
                                                [c.gain for c in sources])
            t = np.asarray(observations.get("times_s", np.arange(len(progress))), dtype=float)
            if t.shape != (len(progress),) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                raise ValueError("follow needs one increasing timestamp per frame")
            t = (t-t[0])/(t[-1]-t[0])
            paths[m.driver] = np.interp(u,t,progress) if m.direction == "forward" else 1.-np.interp(1.-u,t,progress)
            timing[m.driver] = evidence
        for control, value in target.items():
            values = state[control]+paths.get(control,smooth)*(value-state[control])
            lo, hi = limits[control]
            if values.min() < lo-1.e-8 or values.max() > hi+1.e-8:
                raise ValueError(f"{control}: motion between endpoints crosses a shared limit")
            curves[control][start:stop+1] = values
        results.append(dict(phase=phase.name, start=start, end=stop, commands=target, targets=measured, timing=timing))
        start, state = stop, target
    clip = _clip(spec, axes, curves, n/duration)
    audit = audit_dof(spec, clip)
    if not audit["passed"]:
        raise ValueError("invalid articulation: "+" / ".join(audit["issues"]))
    world = clip_world(spec, clip)
    index = {j.joint_id: i for i, j in enumerate(spec.joints)}
    xyz = {name: 1000.*world[:, i, :3, 3] for name, i in index.items()}
    clearances = check_clearance(model, xyz)
    for result in results:
        for goal in result["targets"]:
            position = 1000.*world[result["end"], index[goal["tip"]], :3, 3]
            if np.linalg.norm(position-goal["target_mm"]) > goal["tolerance_mm"]:
                raise ValueError("sampled endpoint differs from solved target")
            if "sphere" in goal:
                sphere = goal["sphere"]
                trace = 1000.*world[result["start"]:result["end"]+1, index[goal["tip"]], :3, 3]
                gap = np.linalg.norm(trace-sphere["center_mm"], axis=1)-sphere["radius_mm"]
                goal["min_approach_gap_mm"] = float(gap.min())
                take = slice(result["start"], result["end"]+1)
                name = goal["tip"]
                while parent := spec.joints[index[name]].parent_id:
                    distance = point_distance(np.array(sphere["center_mm"]), xyz[name][take], xyz[parent][take])
                    gap = np.minimum(gap, distance-sphere["radius_mm"])
                    name = parent
                goal["min_chain_gap_mm"] = float(gap.min())
                if gap.min() < -goal["tolerance_mm"]:
                    raise ValueError(f"{goal['tip']}: approach crosses contact sphere")
    rows = []
    for name, c in axes.items():
        q = curves[c.driver]*c.gain
        if c.kind == "hinge" and np.max(abs(np.diff(q))) >= 180.:
            raise ValueError("increase sample rate to resolve a transmitted half turn")
        rows.append(dict(joint=name, point=c.point, kind=c.kind, unit=c.unit, driver=c.driver,
                         gain=c.gain, axis=spec.joints[index[name]].axis, limits=[c.low, c.high],
                         range=[float(q.min()), float(q.max())],
                         axis_source="measured" if c.point in fitted else "geometric" if c.references() else "authored"))
    report = dict(status="unreviewed", asset=program.asset, brief=program.brief, revision=program.revision,
                  observations_sha256=key(observations) if observations is not None else None,
                  seconds=duration, frames=clip.frames, fps=clip.fps, axes=rows,
                  dof_count=audit["declared_dof"], independent_count=len(limits),
                  channel_count=len(axes), control_count=len(limits), controls=limits,
                  active_controls=[k for k, v in curves.items() if np.ptp(v) > 1.e-7],
                  max_limit_violation=max([0., *(max(r["limits"][0]-r["range"][0],
                                                      r["range"][1]-r["limits"][1]) for r in rows)]),
                  phases=results, calibration=fitted, clearances=clearances, audit=audit, visual_approval=False,
                  preview="joint motion and link geometry only")
    return spec, clip, report


def build(program, output, observations=None, fps=60, *, glb_only=False, skin=None):
    from .anatomy_preview import preview_glb

    binding = None
    if skin is not None:
        from .anatomy_skin import SkinBinding

        if observations is not None:
            raise ValueError("choose one source of rest markers")
        binding = SkinBinding(program, skin)
        observations = binding.observations
    rig, clip, report = solve(program, observations, fps)
    data = binding.bake(program, rig, clip, report) if binding else preview_glb(rig, clip)
    report.update(asset_sha256=hashlib.sha256(data).hexdigest())
    if glb_only:
        with output.open("xb") as stream:
            stream.write(data)
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/"asset.glb").write_bytes(data)
        clip.save(output/"motion.npz")
        (output/"rig.json").write_text(rig.model_dump_json(indent=2), encoding="utf-8")
        (output/"program.json").write_text(program.model_dump_json(indent=2), encoding="utf-8")
        report["rig_sha256"] = hashlib.sha256((output/"rig.json").read_bytes()).hexdigest()
        report["clip_sha256"] = hashlib.sha256((output/"motion.npz").read_bytes()).hexdigest()
        (output/"anatomy.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
