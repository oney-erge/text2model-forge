"""Read back a rigid weapon trajectory and score it against the authored path."""

from hashlib import sha256
import json

import numpy as np

from ..articulation.motion import ArticulationSpec, MotionClip, clip_world, quat_to_matrix
from .motion_score import PERFORMANCE, path_loss, profile, resolve_beats, sample_program
from .program import Program


def describe(program):
    from .weapon_mechanics import describe_load

    phases, duration = program.motion_phases()
    beats = resolve_beats(program)
    rows = []
    for p in phases:
        for b in beats[p.name]:
            t = p.start_fraction + b.t*(p.end_fraction-p.start_fraction)
            line = " ".join(map(str, ("beat", b.phase, b.name, b.t, "grip", *b.grip,
                                      "aim", *b.aim, "turn", b.turn, "sink", b.sink, "lean", b.lean)))
            rows.append(dict(**b.model_dump(mode="json"), time_s=t*duration, line=line))
    part = next(p for p in program.parts if p.id == program.motion.part)
    extra = {"mechanics": describe_load(part.shape)}
    if program.tracks:
        extra["tracks"] = [t.line() for t in program.tracks]
        targets = sample_program(program, [row["time_s"] for row in rows])
        for i, row in enumerate(rows):
            row["composed_target"] = {k: v[i].tolist() for k, v in targets.items()}
    return {**extra, "profile": profile(program), "part": program.motion.part, "revision": program.revision,
            "seconds": duration, "beats": rows, "axes": ["out", "forward", "up"]}


def _sweep(program, wrist, root, times, offset, shaft, length):
    """Transverse velocity in wrist space, independent of root translation."""
    basis = wrist[:, :3, :3]
    tip = wrist[:, :3, 3] + basis @ (offset + shaft*length) - root
    velocity = np.gradient(tip, times, axis=0)
    plane = np.einsum("tji,tj->ti", basis, velocity) @ (np.eye(3) - np.outer(shaft, shaft))
    phases, duration = program.motion_phases()
    beats = resolve_beats(program)
    for p in phases:
        if p.intent.action == "swing":
            centre = next(b.t for b in beats[p.name] if b.name == PERFORMANCE["contact"]["event"])
            t = (times/duration - p.start_fraction)/(p.end_fraction-p.start_fraction)
            event = np.array([np.interp(centre, t, column) for column in plane.T])
            yield p.name, event, plane[abs(t-centre) <= PERFORMANCE["contact"]["half_width"]]


def cutting_edge(program, wrist, root, times, offset, shaft, length):
    """One fixed roll for the whole performance. Fit the edge to the transverse cut velocity."""
    basis = wrist[:, :3, :3]
    samples = [v for _, _, v in _sweep(program, wrist, root, times, offset, shaft, length)]
    if not samples or np.linalg.norm(np.concatenate(samples)) < 1e-6:
        # No cut. Align to a vertical cut plane in the carry pose.
        up = basis[0].T @ [0., 0., 1.]
        edge = up - shaft*(shaft @ up)
        if np.linalg.norm(edge) < .01:
            edge = np.cross(shaft, basis[0].T @ [1., 0., 0.])
        return edge/np.linalg.norm(edge)
    return np.linalg.svd(np.concatenate(samples), full_matrices=False)[2][0]


def impact_frame(program, rig, world, times, part, node, length):
    """Fit a single rigid roll about the grip for a new sequence of cuts.

    Examine the named impact on each arc. Opposite edge directions are
    equivalent on a double-edged tool. Radial heads have no preferred roll.
    """
    from .weapon_mechanics import EDGED

    rotation = quat_to_matrix(np.asarray(node.get("rotation", [0., 0., 0., 1.])))
    edge, shaft = rotation[:, 0], rotation[:, 1]
    if part.shape not in EDGED:
        return rotation, {}
    ids = [j.joint_id for j in rig.joints]
    wrist = world[:, ids.index(part.socket)]
    root = world[:, next(i for i,j in enumerate(rig.joints) if not j.parent_id), :3, 3]
    offset = np.asarray(node.get("translation", [0., 0., 0.]))
    arcs = list(_sweep(program, wrist, root, times, offset, shaft, length))
    if not arcs:
        return rotation, {}
    projected = np.stack([v for _, v, _ in arcs])
    speeds = np.linalg.norm(projected, axis=1)
    if np.any(speeds < 1.e-6):
        raise ValueError("edge-on strike requires transverse motion at contact")
    directions = projected/speeds[:, None]
    fitted = np.linalg.svd(directions, full_matrices=False)[2][0]
    if fitted @ edge < 0.:
        fitted = -fitted
    # Do not let numerical drift change the shaft or the measured aperture.
    fitted -= (fitted @ shaft)*shaft
    fitted /= np.linalg.norm(fitted)

    def errors(axis):
        return np.degrees(np.arccos(abs(directions @ axis).clip(0., 1.)))

    report = {name: dict(edge_error_deg=float(angle), transverse_speed_m_s=float(speed))
              for (name, _, _), angle, speed in zip(arcs, errors(edge), speeds)}
    return np.column_stack((fitted, shaft, np.cross(fitted, shaft))), report


def measure(program, rig, world, times, offset, shaft, length, *, dense=False):
    plan = describe(program)
    if len(times) < 2 or abs(times[-1]-plan["seconds"]) > .01 or abs(times[0]) > 1e-5 or np.any(np.diff(times) <= 0):
        raise ValueError("weapon and program clocks differ")
    part = next(p for p in program.parts if p.id == plan["part"])
    ids = [j.joint_id for j in rig.joints]
    from .body_frame import BodyFrame

    frame = BodyFrame.measure(rig, world, part.socket)
    arm = frame.arm
    wrist = world[:, ids.index(part.socket)]
    g = wrist[:, :3, 3] + wrist[:, :3, :3] @ offset
    d = wrist[:, :3, :3] @ shaft
    grip, aim = frame.recover(g, d)
    tip = g + length*d
    goal = sample_program(program, times)
    delta = grip-goal["grip"]
    distance = np.linalg.norm(delta, axis=1)
    degrees = np.degrees(np.arccos((aim*goal["aim"]).sum(axis=1).clip(-1, 1)))
    relative = tip-world[:, next(i for i, j in enumerate(rig.joints) if not j.parent_id), :3, 3]
    speed = np.linalg.norm(np.gradient(relative, times, axis=0), axis=1)
    cost = path_loss(distance, degrees)
    if not np.isfinite(cost).all() or not np.isfinite(speed).all():
        raise ValueError("invalid weapon transforms")
    reasons = []
    if distance.max() > .18 or np.sqrt(np.mean(distance**2)) > .08:
        reasons.append("grip off scored path")
    if degrees.max() > 12 or np.sqrt(np.mean(degrees**2)) > 6:
        reasons.append("blade off scored path")
    def row(i):
        return dict(sample_s=float(times[i]), grip=grip[i].tolist(), aim=aim[i].tolist(),
                    tip_xyz_m=tip[i].tolist(), tip_speed_relative_to_root_m_s=float(speed[i]),
                    grip_delta_arms=delta[i].tolist(), grip_error_m=float(arm*distance[i]),
                    aim_error_deg=float(degrees[i]), loss=float(cost[i]))

    for b in plan["beats"]:
        b["observed"] = row(int(np.argmin(abs(times-b["time_s"]))))
    plan.update(status="blocked" if reasons else "path measured", reasons=reasons,
                keyframes=len(times), arm_m=float(arm), grip_to_tip_m=float(length),
                mean_loss=float(np.mean(cost)), worst=row(int(np.argmax(cost))),
                rms_grip_error_m=float(arm*np.sqrt(np.mean(distance**2))),
                peak_grip_error_m=float(arm*distance.max()),
                rms_aim_error_deg=float(np.sqrt(np.mean(degrees**2))),
                peak_aim_error_deg=float(degrees.max()), visual_approval=False)
    if dense:
        plan["samples"] = [row(i) for i in range(len(times))]
    return plan


def read_path(program, source, *, dense=False):
    """Use the delivered joint tracks, rigid socket transform and actual donor extent."""
    from .hand_fit import _animation, _component_boxes
    from .props import rigid_node
    from .timing import _unpack_glb
    from .weapon_mechanics import measure_load

    profile(program)
    part = next(p for p in program.parts if p.id == program.motion.part)
    rig, _, world, times, doc = _animation(program, source)
    if program.tracks:
        from .bindings import verify_weapon_motion
        verify_weapon_motion(program, doc)
    _, node = rigid_node(doc, part.id, part.socket)
    _, blob = _unpack_glb(source)
    boxes = _component_boxes(doc, blob, node)
    shaft = quat_to_matrix(node.get("rotation", [0, 0, 0, 1]))[:, 1]
    length = boxes[:, 1, 1].max()*node.get("scale", [1])[0]
    report = measure(program, rig, world, times, np.asarray(node.get("translation", [0, 0, 0])),
                     shaft, length, dense=dense)
    report["mechanics"]["observed"] = measure_load(doc, blob, node).report()
    _, contacts = impact_frame(program, rig, world, times, part, node, length)
    report["mechanics"]["contacts"] = contacts
    return dict(report, source_sha256=sha256(source).hexdigest(), evidence="exported GLB")


def rehearse(program, folder):
    """Cheap arm-only iteration with a frozen source performance and a measured grip."""
    from .weapon_path import solve_path

    profile(program)
    previous = Program.model_validate_json((folder/"program.json").read_bytes())
    from .controls import CHANNELS

    def fixed(p):
        return {t.address: t for t in p.tracks if CHANNELS[t.channel]["solver"] != "pose"}

    if fixed(previous) != fixed(program):
        raise ValueError("support, head or cloth controls changed, rebuild before rehearsal")
    if (previous.motion is None or previous.phases != program.phases or previous.parts != program.parts
            or previous.reference_sha256 != program.reference_sha256
            or previous.asset != program.asset or previous.motion.part != program.motion.part
            or profile(previous) != profile(program)):
        raise ValueError("rehearsal accepts beat and upper-body edits only, rebuild the changed performance")
    rig = ArticulationSpec.model_validate_json((folder/"rig.json").read_bytes())
    clip = MotionClip.load(folder/"score-base.npz")
    frame = json.loads((folder/"grip-hand.json").read_bytes())["grip_frame"]
    part = next(p for p in program.parts if p.id == program.motion.part)
    posed, _ = solve_path(rig, clip, program, part, frame)
    trace = json.loads((folder/"weapon-path.json").read_bytes())
    if trace["revision"] != previous.revision:
        raise ValueError("rehearsal and weapon path belong to different builds")
    # Sample the exact delivery clock. A rapid cut can move several degrees
    # between a 60 Hz source key and the nearest 120 Hz exported pose.
    factor, remainder = divmod(trace["keyframes"] - 1, clip.frames - 1)
    if remainder or factor not in (1, 2, 4):
        raise ValueError("incompatible rehearsal clock")
    if factor > 1:
        posed = posed.resampled(clip.fps*factor)
    times = np.asarray([s["sample_s"] for s in trace["samples"]])
    if len(times) != posed.frames:
        raise ValueError("incomplete rehearsal clock")
    result = measure(program, rig, clip_world(rig, posed), times,
                     np.asarray(frame["offset_m"]), np.asarray(frame["shaft"]), trace["grip_to_tip_m"])
    return dict(result, evidence="arm rehearsal only, excludes support, clearance, strain and export")
