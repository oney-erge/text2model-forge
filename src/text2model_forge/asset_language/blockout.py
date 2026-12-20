"""Executable subset for rigid objects. Build an animated GLB from explicit pivot geometry."""

from __future__ import annotations

import hashlib
import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, StrictFloat
from trimesh.creation import box

from ..schemas import StrictModel
from .controls import PERFORMANCE, control
from .material import linear_rgb
from .program import Box, Id, Phase, Piece, Program, Text
from .timing import _pack_glb, _unpack_glb

Dimension = Annotated[StrictFloat, Field(ge=0.005, le=100, allow_inf_nan=False)]
Color = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]


class Beat(StrictModel):
    action: Literal["open", "wait", "close"]
    seconds: StrictFloat = Field(ge=0.25, le=300, allow_inf_nan=False)
    words: Text


class BoxDesign(StrictModel):
    """The model describes shape and movement. Code places the hinge and computes its travel."""

    asset: Id
    kind: Literal["box", "hinged_box", "unsupported"]
    width_m: Dimension
    height_m: Dimension
    depth_m: Dimension
    thickness_m: Dimension
    base_color: Color
    lid_color: Color
    actions: list[Beat] = Field(max_length=16)

    def program(self, request: str) -> Program:
        if self.kind == "unsupported":
            raise ValueError("choose a static box or a box with a hinged lid")
        w, h, d, t = self.width_m, self.height_m, self.depth_m, self.thickness_m
        pieces = [
            Piece(
                id="base",
                kind="static",
                shape="box",
                paint=self.base_color,
                box=Box(pivot=(0, 0, 0), centre=(0, h / 2, 0), size=(w, h, d)),
            )
        ]
        # An explicit opening or closing action requires a hinge even if the shape was called a box.
        if self.kind == "hinged_box" or any(b.action in {"open", "close"} for b in self.actions):
            if t >= h:
                raise ValueError("lid thickness must be smaller than base height")
            pieces[0].shape = "open box"
            pieces.append(
                Piece(
                    id="lid",
                    kind="rigid_jointed",
                    parent="base",
                    socket="hinge",
                    shape="lid",
                    paint=self.lid_color,
                    box=Box(pivot=(0, h, -d / 2), centre=(0, t / 2, d / 2), size=(w, t, d)),
                )
            )
        phases = [
            Phase(id=f"step_{i}", action=b.action, target="lid", seconds=b.seconds, words=b.words)
            for i, b in enumerate(self.actions, 1)
        ]
        return Program(version=1, asset=self.asset, brief=request, parts=pieces, phases=phases)


def _geometry(piece):
    from trimesh.util import concatenate

    w, h, d = piece.box.size
    if piece.shape != "open box":
        return box(extents=(w, h, d))
    t = min(w, h, d) * 0.08
    boards = [box(extents=(w, t, d)).apply_translation([0, (t - h) / 2, 0])]
    for side in (-1, 1):
        boards.append(box(extents=(w, h - t, t)).apply_translation([0, t / 2, side * (d - t) / 2]))
        boards.append(box(extents=(t, h - t, d - 2 * t)).apply_translation([side * (w - t) / 2, t / 2, 0]))
    return concatenate(boards)


def validate_hinges(program: Program):
    """Each joint starts closed. Other actions and waits preserve its last angle."""
    curves = {t.phase: t for t in program.tracks if t.channel == "hinge.angle"}
    state = {}
    for phase in program.phases:
        if phase.action == "wait":
            continue
        if phase.action not in ("open", "close"):
            raise ValueError("unsupported blockout action")
        start = state.get(phase.target, 0.)
        opening = phase.action == "open"
        curve = curves.get(phase.id)
        if curve is None:
            if bool(start) == opening:
                raise ValueError("hinge already at requested limit")
            end = float(PERFORMANCE["hinge"][phase.action])
        else:
            values = [v for _, v in curve.keys]
            if abs(values[0] - start) > 1e-8:
                raise ValueError(f"hinge {phase.target} must start {phase.id} at {start:g} degrees")
            direction = 1 if opening else -1
            end = values[-1]
            if (end - start) * direction <= 0 or any(
                (b - a) * direction < 0 for a, b in zip(values, values[1:])
            ):
                raise ValueError(f"hinge must {phase.action} monotonically during {phase.id}")
        state[phase.target] = end
    return curves


def preview(program: Program) -> tuple[bytes, dict]:
    """Each mesh is in its pivot frame. Positive Z points toward the viewer, positive Y up."""
    program.require_unscored("blockout")
    if any(p.kind not in ("static", "rigid_jointed", "rigid_mounted") or p.box is None for p in program.parts):
        raise ValueError("blockout supports explicit box geometry on rigid objects only")
    curves = validate_hinges(program)
    nodes = []
    meshes = []
    materials = []
    accessors = []
    views = []
    buf = bytearray()

    def store(values, kind, tag=None):
        data = np.array(values, dtype="<u4" if tag == 34963 else "<f4")
        view = {"buffer": 0, "byteOffset": len(buf), "byteLength": data.nbytes}
        if tag:
            view["target"] = tag
        views.append(view)
        buf.extend(data.tobytes())
        a = {
            "bufferView": len(views) - 1,
            "componentType": 5125 if tag == 34963 else 5126,
            "count": len(data),
            "type": kind,
        }
        if tag != 34963 and kind in ("SCALAR", "VEC3"):
            a.update(min=np.atleast_1d(data.min(0)).tolist(), max=np.atleast_1d(data.max(0)).tolist())
        accessors.append(a)
        return len(accessors) - 1

    ids = {p.id: i for i, p in enumerate(program.parts)}
    root = next(p.id for p in program.parts if not p.parent)
    for i, p in enumerate(program.parts):
        b = p.box
        geom = _geometry(p)
        positions = geom.triangles.reshape(-1, 3) + np.array(b.centre)
        normals = np.repeat(geom.face_normals, 3, axis=0)
        attrs = {"POSITION": store(positions, "VEC3", 34962), "NORMAL": store(normals, "VEC3", 34962)}
        primitive = {
            "attributes": attrs,
            "material": i,
            "indices": store(np.arange(len(positions)), "SCALAR", 34963),
            "extras": {"part_id": p.id},
        }
        materials.append(
            {
                "name": p.id,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*linear_rgb(p.paint), 1],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.75,
                },
            }
        )
        meshes.append({"name": p.id, "primitives": [primitive]})
        node = {"name": p.id, "mesh": i, "translation": list(b.pivot)}
        children = [ids[c.id] for c in program.parts if c.parent == p.id]
        if children:
            node["children"] = children
        nodes.append(node)
    doc = {
        "asset": {"version": "2.0", "extras": {"status": "unreviewed blockout"}},
        "scene": 0,
        "scenes": [{"nodes": [ids[root]]}],
        "nodes": nodes,
        "materials": materials,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
    }
    intervals = []
    if program.phases:
        times = [0.0]
        tracks = {p.target: [0] for p in program.phases if p.action in ("open", "close")}
        if not tracks:
            raise ValueError("this preview needs a hinge action")
        for phase in program.phases:
            start, duration = times[-1], phase.seconds / phase.rate
            curve = curves.get(phase.id)
            if curve:
                # Subdivide every cubic separately so even off-grid waypoints survive GLB slerp.
                knots = [t for t, _ in curve.keys]
                u = np.concatenate([np.linspace(a, b, 65)[1:] for a, b in zip(knots, knots[1:])])
                angles = control(program, phase.id, phase.target, "hinge.angle", u)
                times.extend((start + u * duration).tolist())
            else:
                angles = [PERFORMANCE["hinge"].get(phase.action, 0)]
                times.append(start + duration)
            intervals.append({"phase": phase.id, "start_s": start, "end_s": times[-1]})
            for target, keys in tracks.items():
                if target == phase.target and phase.action != "wait":
                    keys.extend(math.radians(-a) if a else 0 for a in angles)
                else:
                    keys.extend([keys[-1]] * len(angles))
        if curves and np.any(np.diff(np.asarray(times, dtype="<f4")) <= 0):
            raise ValueError("hinge times cannot be resolved by the GLB clock")
        samplers = []
        channels = []
        clock = store(times, "SCALAR")
        for target, keys in tracks.items():
            rotations = [[math.sin(a / 2), 0, 0, math.cos(a / 2)] for a in keys]
            channels.append({"sampler": len(samplers), "target": {"node": ids[target], "path": "rotation"}})
            samplers.append({"input": clock, "output": store(rotations, "VEC4"), "interpolation": "LINEAR"})
        doc["animations"] = [{"name": program.asset, "samplers": samplers, "channels": channels,
                              "extras": {"program_revision": program.revision,
                                         "motion_phases": [phase.model_dump(mode="json") for phase in program.motion_phases()[0]]}}]
        if curves:
            doc["animations"][0]["extras"]["tracks"] = [t.model_dump(mode="json") for t in program.tracks]
    doc["buffers"] = [{"byteLength": len(buf)}]
    result = _pack_glb(doc, buf)
    decoded, binary = _unpack_glb(result)
    if decoded != doc or binary != buf:
        raise ValueError("blockout verification failed")
    return result, {
        "revision": program.revision,
        "source_sha256": hashlib.sha256(result).hexdigest(),
        "materials": {p.id: {"mesh": i, "primitive": 0} for i, p in enumerate(program.parts)},
        "intervals": intervals,
        "clip": program.asset if intervals else None,
        "status": "unreviewed blockout",
    }
