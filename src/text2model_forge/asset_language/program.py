"""A versioned description of physical parts and an ordered performance.

The author describes intent. Only a coordinator can associate it with files, rig joints
and measured times. Recipe hashes describe proposed work, never completed builds.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import Field, StrictFloat, TypeAdapter, model_validator

from ..articulation.behaviour import BEHAVIOUR_PART_KIND, Behaviour, behaviour_owner
from ..articulation.contracts import AuthoredAction, MotionPhase, MotionProgram, Part, PhaseIntent
from ..schemas import StrictModel

Id = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,47}$")]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Text = Annotated[str, Field(min_length=1, max_length=400, pattern=r"\S")]
Rate = Annotated[StrictFloat, Field(ge=0.5, le=1.5, allow_inf_nan=False)]
Seconds = Annotated[StrictFloat, Field(ge=0.01, le=300, allow_inf_nan=False)]
Scalar = Annotated[StrictFloat, Field(ge=-1000, le=1000, allow_inf_nan=False)]
Vector = tuple[Scalar, Scalar, Scalar]
Kind = Literal["skin", "static", "rigid_held", "rigid_mounted", "rigid_jointed", "cloth", "rod"]
Action = AuthoredAction
BEHAVIOUR = TypeAdapter(Behaviour)


def key(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class Box(StrictModel):
    """An explicit blockout in metres, with pivot relative to the parent pivot."""

    pivot: Vector
    centre: Vector
    size: Vector

    @model_validator(mode="after")
    def positive(self) -> Self:
        if min(self.size) < 0.0001:
            raise ValueError("nonpositive or too small box")
        return self


class Piece(StrictModel):
    id: Id
    kind: Kind
    parent: Id | None = None
    socket: Id | None = None
    shape: Text
    paint: Text
    protect: list[Id] = Field(default_factory=list, max_length=16)
    box: Box | None = None

    @model_validator(mode="after")
    def valid(self) -> Self:
        if (self.parent is None) != (self.socket is None):
            raise ValueError("a mounted part needs a parent and socket")
        if not self.parent and self.kind not in {"static", "skin"}:
            raise ValueError("root must be skin or static")
        if len(set(self.protect)) != len(self.protect):
            raise ValueError("duplicate protected region")
        return self

    def part(self) -> Part:
        attrs = {
            "rigid_held": {"socket_joint_id": self.socket, "grip_point": (0, 0, 0), "grip_axis": (0, 1, 0)},
            "rigid_mounted": {"socket_joint_id": self.socket},
            "rigid_jointed": {"joint_id": self.socket},
            "cloth": {"pin_joint_ids": [self.socket]},
            "rod": {"anchor_joint_id": self.socket},
        }.get(self.kind, {})
        behaviour = BEHAVIOUR.validate_python({"behaviour": self.kind, **attrs})
        return Part(
            part_id=self.id,
            kind=BEHAVIOUR_PART_KIND[self.kind],
            behaviour=behaviour,
            confidence=0,
            owner_joint_id=behaviour_owner(behaviour),
            user_words=self.shape,
        )


class Phase(StrictModel):
    id: Id
    action: Action
    target: Id
    seconds: Seconds
    rate: Rate = 1.0
    words: Text


class Program(StrictModel):
    version: Literal[1]
    asset: Id
    brief: Text
    reference_sha256: Hash | None = None
    parts: list[Piece] = Field(min_length=1, max_length=64)
    phases: list[Phase] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def validate_program(self) -> Self:
        parts = {p.id: p for p in self.parts}
        if len(parts) != len(self.parts) or sum(p.parent is None for p in self.parts) != 1:
            raise ValueError("unique part IDs and exactly one root required")
        for p in self.parts:
            seen = set()
            while p.parent is not None:
                if p.parent not in parts or p.parent in seen:
                    raise ValueError("unknown parent or attachment cycle")
                seen.add(p.parent)
                p = parts[p.parent]
        if len({p.id for p in self.phases}) != len(self.phases):
            raise ValueError("duplicate phase")
        for s in self.phases:
            if s.target not in parts:
                raise ValueError("unknown action target")
            allowed = {
                "open": {"rigid_jointed"},
                "close": {"rigid_jointed"},
                "raise": {"rigid_held", "rigid_mounted"},
                "swing": {"rigid_held"},
                "wait": set(BEHAVIOUR_PART_KIND),
            }
            if parts[s.target].kind not in allowed.get(s.action, {"skin"}):
                raise ValueError(f"{s.action} incompatible with {s.target}")
        return self

    @property
    def revision(self) -> str:
        return key(self.model_dump(mode="json"))

    def motion_phases(self) -> tuple[list[MotionPhase], float]:
        if not self.phases:
            raise ValueError("no performance requested")
        ends = [0.0]
        for p in self.phases:
            ends.append(ends[-1] + p.seconds / p.rate)
        phases = [
            MotionPhase(
                name=p.id,
                start_fraction=ends[i] / ends[-1],
                end_fraction=ends[i + 1] / ends[-1],
                intent=PhaseIntent(
                    action=p.action, target=p.target, words=p.words,
                    seconds=p.seconds, rate=p.rate, checks=CHECKS[p.action],
                ),
            )
            for i, p in enumerate(self.phases)
        ]
        return phases, ends[-1]

    def performance(self, rig_sha256: str) -> MotionProgram:
        phases, duration = self.motion_phases()
        return MotionProgram(
            rig_sha256=rig_sha256,
            action=phases[0].intent.action if len(phases) == 1 else "sequence",
            duration_seconds=duration,
            phases=phases,
            program_revision=self.revision,
        )


class DraftPiece(Piece):
    """Make null explicit. A schema-constrained decoder may omit optional fields entirely."""

    parent: Id | None = Field(...)
    socket: Id | None = Field(...)
    box: Box | None = Field(...)


class Draft(Program):
    parts: list[DraftPiece] = Field(min_length=1, max_length=64)
    phases: list[Phase] = Field(max_length=16)
    reference_sha256: None = None


class SetPart(StrictModel):
    op: Literal["paint", "shape", "socket"]
    part: Id
    value: Text


class Put(StrictModel):
    op: Literal["put"]
    part: Piece


class Remove(StrictModel):
    op: Literal["remove"]
    part: Id


class Retime(StrictModel):
    op: Literal["rate"]
    phase: Id
    value: Rate


class Sequence(StrictModel):
    op: Literal["sequence"]
    phases: list[Phase] = Field(max_length=16)


Operation = Annotated[SetPart | Put | Remove | Retime | Sequence, Field(discriminator="op")]


class Patch(StrictModel):
    base: Hash
    edits: list[Operation] = Field(min_length=1, max_length=32)


class Proposal(StrictModel):
    """A model may abstain. The caller owns the revision, evidence and destinations."""

    edits: list[Operation] = Field(max_length=32)
    unresolved: str = Field(max_length=300)

    @model_validator(mode="after")
    def explicit(self) -> Self:
        if bool(self.edits) == bool(self.unresolved.strip()):
            raise ValueError("provide edits or one unresolved reason")
        return self


def apply(program: Program, patch: Patch) -> Program:
    if patch.base != program.revision:
        raise ValueError("stale revision")
    parts = {p.id: p.model_dump() for p in program.parts}
    phases = [s.model_dump() for s in program.phases]
    for edit in patch.edits:
        if isinstance(edit, Put):
            parts[edit.part.id] = edit.part.model_dump()
        elif isinstance(edit, Sequence):
            phases = [s.model_dump() for s in edit.phases]
        elif isinstance(edit, Retime):
            phase = next((s for s in phases if s["id"] == edit.phase), None)
            if phase is None:
                raise ValueError("unknown phase")
            phase["rate"] = edit.value
        else:
            if edit.part not in parts:
                raise ValueError("unknown part")
            if isinstance(edit, Remove):
                del parts[edit.part]
            else:
                parts[edit.part][edit.op] = edit.value
    result = Program.model_validate({**program.model_dump(), "parts": list(parts.values()), "phases": phases})
    if recipes(result) == recipes(program):
        raise ValueError("no effective edit")
    return result


CHECKS = {
    "takeoff": ["launch stance", "feet leave ground", "ascending root"],
    "fly": ["wing strokes", "forward travel", "ground clearance"],
    "land": ["descending root", "touchdown", "weight transfer"],
    "walk": ["forward travel", "alternating support", "stance slip"],
    "run": ["speed", "alternating support", "flight"],
    "jump": ["takeoff", "both feet clear", "root rise", "landing", "settle"],
    "stop": ["horizontal speed settles"],
    "wait": ["hold pose"],
    "raise": ["target rises above shoulder", "grip maintained"],
    "swing": ["windup", "tip speed peak", "follow through", "grip maintained"],
    "open": ["hinge opens", "pivot fixed", "base still"],
    "close": ["hinge closes", "pivot fixed", "base still"],
}


def recipes(program: Program) -> dict[str, str]:
    jobs = {}

    def emit(name, *args):
        jobs[name] = key([program.version, program.asset, name, *args])
        return jobs[name]

    pieces = {p.id: p for p in program.parts}
    ref = emit("concept", program.brief, program.reference_sha256)
    root = next(p for p in program.parts if not p.parent)
    for p in program.parts:
        shape = emit("shape/" + p.id, ref, p.shape, p.box.model_dump() if p.box else None)
        emit("paint/" + p.id, shape, p.paint, p.protect)
    rig = emit("rig/" + root.id, jobs["shape/" + root.id], root.kind)

    def bind(p):
        name = "bind/" + p.id
        if name in jobs:
            return jobs[name]
        parent = bind(pieces[p.parent]) if p.parent else rig
        return emit(name, parent, p.kind, p.socket, jobs["shape/" + p.id])

    mounts = {p.id: bind(p) for p in program.parts}
    actions = []
    for phase in program.phases:
        action = emit("motion/" + phase.id, rig, mounts[phase.target], phase.action, phase.words)
        actions.append(emit("timing/" + phase.id, action, phase.seconds, phase.rate))
    if actions:
        sequence = emit("sequence", actions)
        contact = emit("contacts", sequence, mounts)
        for p in program.parts:
            if p.kind in {"cloth", "rod"}:
                emit("simulate/" + p.id, contact, mounts[p.id])
    emit("export", dict(jobs))
    emit("inspect", jobs["export"])
    return jobs


def compile_program(program: Program, parent: Program | None = None) -> dict:
    before = recipes(parent) if parent else {}
    after = recipes(program)
    return {
        "revision": program.revision,
        "parent": parent.revision if parent else None,
        "program": program.model_dump(mode="json"),
        "motion_phases": [phase.model_dump(mode="json") for phase in program.motion_phases()[0]] if program.phases else [],
        "recipes": after,
        "build": [k for k in after if before.get(k) != after[k]],
        "reuse": [k for k in after if before.get(k) == after[k]],
        "retire": sorted(before.keys() - after.keys()),
        "parts": [p.part().model_dump(mode="json", exclude_none=True) for p in program.parts],
        "inspect": [
            {"phase": s.id, "words": s.words, "target": s.target, "rate": s.rate, "checks": CHECKS[s.action]}
            for s in program.phases
        ],
        "protected": {p.id: p.protect for p in program.parts if p.protect},
        "status": "intent_only",
    }
