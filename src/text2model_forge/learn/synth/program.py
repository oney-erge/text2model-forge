"""The motion program (schema v1, ``docs/data-curation-plan.md`` 11A): the numbers a language model writes.

Distances are in body sizes ``h`` (``rigs.body_scale``), angles in degrees, times in seconds. A program
either builds a clip from scratch (``root``, ``gait``, ``poses``, ``layers``, ``targets``, ``physics``) or
edits an accepted real clip (``base`` + ``edits``). :func:`validate` checks a program against a rig and
returns readable problems the generator can fix; it never repairs a program silently.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...articulation.contracts import ArticulationSpec
from .poses import POSES
from .rigs import legs, match_joints

SCHEMA_VERSION = 1
GAITS: dict[str, tuple[str, ...]] = {
    "humanoid": ("walk", "run", "hop", "none"),
    "bird": ("walk", "hop", "run", "flap", "glide", "none"),
    "quadruped": ("walk", "trot", "pace", "canter", "gallop", "bound", "none"),
    "dragon": ("walk", "trot", "gallop", "flap", "glide", "none"),
    "serpent": ("slither", "none"),
    "arthropod": ("tripod", "wave", "none"),
}
AXES = ("pitch", "yaw", "roll")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Root(_Model):
    path: Literal["still", "line", "arc", "circle"] = "still"
    speed_h_s: float = Field(0.0, ge=0.0, le=12.0, description="ground speed in body sizes per second")
    turn_deg: float = Field(0.0, ge=-720, le=720, description="total heading change over the clip (arc, circle)")
    bob_h: float = Field(0.0, ge=0.0, le=0.2, description="vertical bob amplitude, twice per gait cycle")
    height_h: float = Field(0.0, ge=-1.0, le=5.0, description="extra root height (flight, jumps); keys below override")
    height_keys: list[tuple[float, float]] = Field(default_factory=list, description="[[t, height_h], ...] eased")


class Gait(_Model):
    pattern: str = "none"
    cycle_s: float = Field(1.0, gt=0.1, le=4.0)
    duty: float = Field(0.6, gt=0.05, lt=0.95, description="fraction of the cycle each foot is on the ground")
    stride_h: float | None = Field(None, gt=0.0, le=4.0, description="defaults to speed x cycle")
    lift_h: float = Field(0.05, ge=0.0, le=0.6, description="foot (or wing) lift at mid-swing")
    amplitude_deg: float = Field(40.0, ge=0.0, le=120.0, description="wing flap or body wave amplitude")


class Layer(_Model):
    joints: str | list[str]
    curve: Literal["sine", "keys", "noise"] = "sine"
    axis: Literal["pitch", "yaw", "roll"] = "pitch"
    amp_deg: float = Field(0.0, ge=-180, le=180)
    period_s: float = Field(1.0, gt=0.05, le=10.0)
    phase: float = Field(0.0, ge=-1.0, le=1.0, description="fraction of a period")
    lag_per_joint: float = Field(0.0, ge=-1.0, le=1.0, description="extra phase per joint down a matched chain")
    keys: list[tuple[float, float]] = Field(default_factory=list, description="[[t, deg], ...] eased in time")
    seed: int = 0


class PoseKey(_Model):
    t: float = Field(ge=0.0)
    pose: str
    weight: float = Field(1.0, ge=0.0, le=1.0)


class Target(_Model):
    effector: str
    t: float = Field(ge=0.0)
    position_h: tuple[float, float, float] = Field(description="body space: x left, y back, z up, from the root, in h")
    hold_s: float = Field(0.1, ge=0.0, le=5.0)
    ease_s: float = Field(0.15, ge=0.0, le=2.0)


class Physics(_Model):
    secondary: list[str] = Field(default_factory=list, description="joint globs that lag and swing (tails, ears)")
    stiffness: float = Field(0.35, gt=0.0, le=1.0)


class Retime(_Model):
    op: Literal["retime"]
    factor: float = Field(gt=0.2, le=5.0, description=">1 slower")


class Speed(_Model):
    op: Literal["speed"]
    factor: float = Field(ge=0.0, le=4.0, description="root travel only")


class Mirror(_Model):
    op: Literal["mirror"]


class AddLayer(_Model):
    op: Literal["layer"]
    layer: Layer


class Splice(_Model):
    op: Literal["splice"]
    clip: str = Field(description="id of the clip whose joints replace ours")
    joints: str | list[str] = Field(description="globs taken from that clip, e.g. upper body")


class Chain(_Model):
    op: Literal["chain"]
    clip: str
    transition_s: float = Field(0.3, gt=0.0, le=2.0)


Edit = Annotated[Union[Retime, Speed, Mirror, AddLayer, Splice, Chain], Field(discriminator="op")]


class SynthProgram(_Model):
    version: Literal[1] = 1
    brief: str
    rig: str = Field(description="'template:<family>' or 'template:<family>:<seed>' or a dataset rig id")
    fps: Literal[30] = 30
    duration_s: float = Field(2.0, gt=0.2, le=10.0)
    loop: bool = False
    root: Root = Field(default_factory=Root)
    gait: Gait | None = None
    poses: list[PoseKey] = Field(default_factory=list)
    layers: list[Layer] = Field(default_factory=list)
    targets: list[Target] = Field(default_factory=list)
    physics: Physics = Field(default_factory=Physics)
    plant_feet: Literal["auto", "none"] = Field("auto", description="auto: feet near the ground stay planted (no gait)")
    base: str | None = Field(None, description="edit mode: id of an accepted clip")
    edits: list[Edit] = Field(default_factory=list)


def parse(data: str | dict) -> tuple[SynthProgram | None, list[str]]:
    """A program from JSON text or a dict, or None and the schema problems in plain words."""
    try:
        raw = json.loads(data) if isinstance(data, str) else data
        return SynthProgram.model_validate(raw), []
    except json.JSONDecodeError as error:
        return None, [f"not valid JSON: {error.msg} at line {error.lineno}"]
    except ValidationError as error:
        return None, [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()][:12]


def validate(program: SynthProgram, spec: ArticulationSpec) -> list[str]:
    """Problems of a parsed program against a rig (joints, effectors, patterns, poses, times)."""
    problems: list[str] = []
    family = spec.family
    duration = program.duration_s
    if program.gait and program.gait.pattern not in GAITS.get(family, ("none",)):
        problems.append(f"gait.pattern {program.gait.pattern!r} is not one of {GAITS.get(family)} for a {family}")
    if program.gait and program.gait.pattern not in ("none", "flap", "glide", "slither", "wave") and not legs(spec):
        problems.append(f"gait {program.gait.pattern!r} needs legs; this {family} has none")
    known_poses = POSES.get(family, {})
    for key in program.poses:
        if key.pose not in known_poses:
            problems.append(f"pose {key.pose!r} is not in the {family} pose library: {sorted(known_poses)}")
        if key.t > duration:
            problems.append(f"pose {key.pose!r} at t={key.t} is after the end ({duration} s)")
    for n, layer in enumerate(program.layers):
        if not match_joints(spec, layer.joints):
            # The pilot's most common program problem (5 Dec): one comma-joined string instead of a list.
            hint = (f": write a list, {json.dumps([part.strip() for part in layer.joints.split(',')])}, not one "
                    "comma-joined string" if isinstance(layer.joints, str) and "," in layer.joints else "")
            problems.append(f"layers[{n}].joints {layer.joints!r} match no joint of this rig{hint}")
        if layer.curve == "keys" and len(layer.keys) < 2:
            problems.append(f"layers[{n}] uses curve 'keys' but has fewer than two keys")
        if any(t < 0 or t > duration for t, _ in layer.keys):
            problems.append(f"layers[{n}] has a key outside 0..{duration} s")
    ids = {j.joint_id for j in spec.joints}
    for n, target in enumerate(program.targets):
        if target.effector not in ids:
            problems.append(f"targets[{n}].effector {target.effector!r} is not a joint of this rig")
        if target.t > duration:
            problems.append(f"targets[{n}] at t={target.t} is after the end ({duration} s)")
    for glob in program.physics.secondary:
        if not match_joints(spec, glob):
            problems.append(f"physics.secondary {glob!r} matches no joint")
    if program.base is None and program.edits:
        problems.append("edits need a base clip")
    if program.root.path in ("line", "arc", "circle") and program.root.speed_h_s == 0.0:
        problems.append(f"root.path {program.root.path!r} with speed 0: use 'still' or give a speed")
    return problems


def schema_text() -> str:
    """The JSON schema of a program, compact, for the generator's prompt."""
    return json.dumps(SynthProgram.model_json_schema(), separators=(",", ":"))
