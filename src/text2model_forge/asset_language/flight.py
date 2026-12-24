"""Build a winged quadruped, or animate a matching stored rest mesh without rebuilding it."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .flight_rig import parents, rest
from .kit_mesh import Scene
from .material import linear_rgb
from .program import Program, key
from .timing import _unpack_glb


def _parts(program):
    parts = {p.id: p for p in program.parts}
    contract = {
        "body": ("skin", None, None, "drake"),
        "wings": ("skin", "body", "shoulders", "membrane"),
    }
    if set(parts) != set(contract):
        raise ValueError("flight requires body and wings")
    for name, p in parts.items():
        if (
            (p.kind, p.parent, p.socket, p.shape) != contract[name]
            or p.box
            or p.protect
        ):
            raise ValueError(f"unsupported flight part {name}")
        linear_rgb(p.paint)
    if any(p.target != "body" for p in program.phases):
        raise ValueError("flight actions target the body")
    return parts


def _palette(parts):
    return {
        "scales": (parts["body"].paint, 0.12, 0.39),
        "belly": ("#B29970", 0.16, 0.47),
        "plate": ("#254247", 0.25, 0.36),
        "ridge": ("#B27345", 0.29, 0.39),
        "horn": ("#C3AC82", 0.04, 0.44),
        "claw": ("#232220", 0.13, 0.27),
        "teeth": ("#D9C298", 0.0, 0.43),
        "mouth": ("#64282A", 0.0, 0.27),
        "eye": ("#FF9430", 0.18, 0.14),
        "pupil": ("#0B0B0B", 0.0, 0.12),
        "glint": ("#FFFFC9", 0.0, 0.05),
        "membrane": (parts["wings"].paint, 0.04, 0.51),
        "vein": ("#793D30", 0.12, 0.48),
    }


def _surface_id(program):
    return key([p.model_dump() for p in program.parts])


def _build_body(scene):
    from . import drake_form, flight_wing
    from .flight_surface import Surface

    joints, tree = rest(), parents()
    for name, pos in joints.items():
        parent = tree[name]
        offset = np.subtract(pos, joints[parent]) if parent else pos
        scene.node(
            name, "wings" if name.startswith("wing") else "body", parent, at=offset
        )
    bind = np.tile(np.eye(4), (len(joints), 1, 1))
    bind[:, :3, 3] = -np.array(list(joints.values()))
    scene.doc["skins"] = [
        {
            "joints": list(scene.ids.values()),
            "skeleton": scene.ids["body"],
            "inverseBindMatrices": scene.store(bind.transpose(0, 2, 1), "MAT4"),
        }
    ]
    surface = Surface()
    drake_form.build(surface.add)
    surface.part = "wings"
    flight_wing.build(surface.add)
    counts = surface.write(scene)
    scene.doc["asset"]["extras"].update(
        kit="flight-v1", surface_id=_surface_id(scene.program), triangles=counts
    )


def _reuse(scene, source):
    if hashlib.sha256(source).hexdigest() != scene.program.reference_sha256:
        raise ValueError("rest GLB hash does not match the program reference")
    doc, blob = _unpack_glb(source)
    extras = doc["asset"].get("extras", {})
    names = list(rest())
    if (
        extras.get("kit") != "flight-v1"
        or extras.get("surface_id") != _surface_id(scene.program)
        or doc.get("animations")
        or any("uri" in a for a in doc.get("images", []))
        or [n.get("name") for n in doc.get("nodes", [])] != names + ["surface"]
    ):
        raise ValueError("need an unanimated flight-v1 GLB with matching parts")
    scene.doc = doc
    scene.binary = bytearray(blob)
    scene.ids = {name: i for i, name in enumerate(names)}
    extras["revision"] = scene.program.revision
    extras["rest_sha256"] = scene.program.reference_sha256


def _rotations(matrices):
    """Convert rotation matrices to continuous xyzw quaternions, including folded wings near pi."""
    x, y, z = matrices.transpose(1, 2, 0)
    # The symmetric outer product of the unit quaternion has one stable, nonzero column.
    columns = np.array(
        [
            [1 + x[0] - y[1] - z[2], x[1] + y[0], x[2] + z[0], z[1] - y[2]],
            [x[1] + y[0], 1 - x[0] + y[1] - z[2], y[2] + z[1], x[2] - z[0]],
            [x[2] + z[0], y[2] + z[1], 1 - x[0] - y[1] + z[2], y[0] - x[1]],
            [z[1] - y[2], x[2] - z[0], y[0] - x[1], 1 + x[0] + y[1] + z[2]],
        ]
    ).transpose(2, 0, 1)
    largest = np.argmax(np.diagonal(columns, axis1=1, axis2=2), axis=1)
    q = columns[np.arange(len(matrices)), largest]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    signs = np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1.0, 1.0)
    q[1:] *= np.cumprod(signs)[:, None]
    return q


def _animate(scene, motion_phases, path):
    from .flight_motion import pose

    phases = [(p.intent.action, p.intent.seconds, p.intent.rate) for p in motion_phases]
    frequency = 180 if len(phases) == 1 and phases[0][0] == "walk" else 60
    duration = 0.0
    intervals, times = [], [0.0]
    for beat, (action, seconds, rate) in zip(motion_phases, phases):
        end = duration + seconds / rate
        intervals.append(
            {"phase": beat.name, "action": action, "target": beat.intent.target,
             "start": duration, "end": end}
        )
        times.extend(
            np.linspace(duration, end, math.ceil((end - duration) * frequency - 1e-8) + 1)[1:]
        )
        duration = end
    route = None
    if any(p.gait for p in scene.program.phases):
        from .navigation import quadruped

        frames, route = quadruped(scene.program, np.array(times))
    else:
        frames = [pose(t, phases, trajectory=path) for t in times]
    world = {name: np.stack([frame[name] for frame in frames]) for name in rest()}
    tracks = {}
    for name, parent in parents().items():
        matrix = world[name]
        if parent:
            base = world[parent]
            inverse = base[:, :3, :3].transpose(0, 2, 1)
            r = inverse @ matrix[:, :3, :3]
            translation = (inverse @ (matrix[:, :3, 3:] - base[:, :3, 3:]))[:, :, 0]
            expected = np.subtract(rest()[name], rest()[parent])
            if np.abs(translation - expected).max() > 1e-5:
                raise ValueError(f"link length or pivot changed on {name}")
        else:
            r = matrix[:, :3, :3]
            tracks[name, "translation"] = matrix[:, :3, 3]
        tracks[name, "rotation"] = _rotations(r)
    scene.animate(times, tracks)
    intent = [phase.model_dump(mode="json") for phase in motion_phases]
    scene.doc["animations"][0]["extras"] = {"intervals": intervals, "motion_phases": intent,
                                            "program_revision": scene.program.revision}
    if route:
        scene.doc["animations"][0]["extras"]["gaits"] = {p.id:p.gait.model_dump() for p in scene.program.phases}
    report = {
        "intervals": intervals,
        "motion_phases": intent,
        "sample_rate": frequency,
        "samples": len(times),
        "duration_seconds": duration,
        "forward_m": float(np.ptp(world["body"][:, 2, 3])),
        "root_rise_m": float(world["body"][:, 1, 3].max() - world["body"][0, 1, 3]),
    }
    if path is not None:
        # Travel is signed displacement for a turn. A complete circle can
        # cover a long distance yet return to its starting forward coordinate.
        root = world["body"][:, [0, 2], 3]
        curves = [t.model_dump(mode="json") for t in scene.program.tracks]
        scene.doc["animations"][0]["extras"]["tracks"] = curves
        report.update(
            tracks=curves, forward_m=float(root[-1, 1] - root[0, 1]),
            lateral_m=float(root[-1, 0] - root[0, 0]),
            horizontal_path_m=float(np.linalg.norm(np.diff(root, axis=0), axis=1).sum()),
            final_heading_deg=float(np.degrees(path.values[-1, 2])),
        )
    if route:
        report["route"] = route
    return report


def preview(program: Program, source: bytes | None = None):
    from .flight_motion import trajectory, validate

    parts = _parts(program)
    motion_phases = program.motion_phases()[0] if program.phases else []
    phases = [(beat.intent.action, beat.intent.seconds, beat.intent.rate) for beat in motion_phases]
    if phases and not any(p.gait for p in program.phases):
        validate(phases)
    path = None if any(p.gait for p in program.phases) else trajectory(program)
    scene = Scene(program, _palette(parts))
    if source is None:
        if program.reference_sha256:
            raise ValueError("use --flight-base for a referenced rest GLB")
        _build_body(scene)
    else:
        if not phases:
            raise ValueError("provide phases for a stored body")
        _reuse(scene, source)
    report = {
        "revision": program.revision,
        "status": "unreviewed preview",
        "surface_bytes": len(scene.binary),
        "surface_sha256": hashlib.sha256(scene.binary).hexdigest(),
        "joint_count": len(scene.ids),
        "triangles": scene.doc["asset"]["extras"]["triangles"],
    }
    if phases:
        report.update(_animate(scene, motion_phases, path))
    data = scene.pack()
    return data, {**report, "sha256": hashlib.sha256(data).hexdigest()}
