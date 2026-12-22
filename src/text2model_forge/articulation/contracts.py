"""Versioned, explicit joint and motion contracts for articulated assets."""
from __future__ import annotations

import math
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from ..schemas import StrictModel
from .behaviour import BEHAVIOUR_PART_KIND, Behaviour, behaviour_joint_refs, behaviour_owner


class Joint(StrictModel):
    joint_id: str = Field(min_length=1)
    parent_id: str | None = None
    kind: Literal["fixed", "revolute", "prismatic", "ball"]
    # Translation and unit quaternion in the parent's frame, metres and x/y/z/w.
    translation: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    axis: tuple[float, float, float] | None = None
    lower: float | None = None
    upper: float | None = None
    # Ball joints: swing cone half-angle and twist range about ``axis`` (the twist axis), radians.
    swing_limit: float | None = Field(default=None, gt=0, le=math.pi, allow_inf_nan=False)
    twist_lower: float | None = Field(default=None, ge=-math.pi, le=math.pi, allow_inf_nan=False)
    twist_upper: float | None = Field(default=None, ge=-math.pi, le=math.pi, allow_inf_nan=False)
    # Semantic name from the skeleton vocabulary (skeletons.py), body group and side.
    semantic: str | None = Field(default=None, max_length=80)
    group: str | None = Field(default=None, max_length=80)
    side: Literal["l", "r", "c"] | None = None
    description: str | None = Field(default=None, max_length=200)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_joint(self) -> "Joint":
        values = (*self.translation, *self.rotation_xyzw, *(self.axis or ()))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("joint transforms must be finite")
        if not math.isclose(sum(value * value for value in self.rotation_xyzw), 1.0, abs_tol=1e-5):
            raise ValueError("rotation must be a unit quaternion")
        if self.kind in {"revolute", "prismatic"}:
            if self.axis is None or not math.isclose(sum(value * value for value in self.axis), 1.0, abs_tol=1e-5):
                raise ValueError("a hinge or slider needs a unit axis")
            if self.lower is None or self.upper is None:
                raise ValueError("a hinge or slider needs limits")
        if self.kind == "ball" and self.axis is not None:
            if not math.isclose(sum(value * value for value in self.axis), 1.0, abs_tol=1e-5):
                raise ValueError("a ball joint's twist axis must be a unit vector")
        if self.lower is not None and self.upper is not None:
            if not math.isfinite(self.lower) or not math.isfinite(self.upper) or self.lower > self.upper:
                raise ValueError("joint limits must be finite and ordered")
        if (self.twist_lower is None) != (self.twist_upper is None):
            raise ValueError("twist limits need both bounds")
        if self.twist_lower is not None and self.twist_lower > self.twist_upper:
            raise ValueError("twist limits must be ordered")
        if self.kind != "ball" and (self.swing_limit is not None or self.twist_lower is not None):
            raise ValueError("swing and twist limits apply only to ball joints")
        return self


class Part(StrictModel):
    part_id: str = Field(min_length=1)
    kind: Literal["deformable", "rigid", "fixed"]
    owner_joint_id: str | None = None
    region_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    # Part Behaviour Sheet (plan §4 F1). Optional so older specs still validate.
    behaviour: Behaviour | None = None
    material: str | None = Field(default=None, max_length=40)
    label: str | None = Field(default=None, max_length=120)
    user_words: str | None = Field(default=None, max_length=400)
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent_behaviour(self) -> "Part":
        if self.behaviour is None:
            return self
        expected = BEHAVIOUR_PART_KIND[self.behaviour.behaviour]
        if self.kind != expected:
            raise ValueError(f"behaviour {self.behaviour.behaviour} implies kind {expected}, not {self.kind}")
        owner = behaviour_owner(self.behaviour)
        if owner is not None and self.owner_joint_id not in {None, owner}:
            raise ValueError("a rigid part's owner must be its behaviour's socket or joint")
        return self


class ArticulationSpec(StrictModel):
    schema_version: Literal[1] = 1
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: str = Field(min_length=1)
    coordinate_system: str = Field(min_length=1)
    joints: list[Joint] = Field(min_length=1)
    parts: list[Part] = Field(default_factory=list)
    detail_level: Literal["L1", "L2", "L3"] | None = None

    @model_validator(mode="after")
    def validate_hierarchy(self) -> "ArticulationSpec":
        parents = {joint.joint_id: joint.parent_id for joint in self.joints}
        if len(parents) != len(self.joints):
            raise ValueError("joint IDs must be unique")
        if sum(parent is None for parent in parents.values()) != 1:
            raise ValueError("the joint hierarchy must have one root")
        if len({part.part_id for part in self.parts}) != len(self.parts):
            raise ValueError("part IDs must be unique")
        for part in self.parts:
            owner = part.owner_joint_id
            if part.kind == "rigid" and owner is None and (part.behaviour is None or behaviour_owner(part.behaviour) is None):
                raise ValueError("rigid parts require an owner joint")
            if owner is not None and owner not in parents:
                raise ValueError("part owner must name an existing joint")
            if part.behaviour is not None:
                unknown = [j for j in behaviour_joint_refs(part.behaviour) if j not in parents]
                if unknown:
                    raise ValueError(f"part {part.part_id} behaviour names unknown joints: {unknown}")
        for joint_id in parents:
            seen: set[str] = set()
            current: str | None = joint_id
            while current is not None:
                if current not in parents or current in seen:
                    raise ValueError("joint hierarchy has an unknown parent or a cycle")
                seen.add(current)
                current = parents[current]
        return self

    def joint(self, joint_id: str) -> Joint:
        for joint in self.joints:
            if joint.joint_id == joint_id:
                return joint
        raise KeyError(joint_id)

    def children(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {joint.joint_id: [] for joint in self.joints}
        for joint in self.joints:
            if joint.parent_id is not None:
                result[joint.parent_id].append(joint.joint_id)
        return result

    def part_owner(self, part: Part) -> str | None:
        if part.owner_joint_id is not None:
            return part.owner_joint_id
        return None if part.behaviour is None else behaviour_owner(part.behaviour)


class ContactInterval(StrictModel):
    effector_id: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    start_seconds: float = Field(ge=0, allow_inf_nan=False)
    end_seconds: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_interval(self) -> "ContactInterval":
        if self.end_seconds < self.start_seconds:
            raise ValueError("contact end must not precede start")
        return self


# ---------------------------------------------------------------------------------------------
# Action predicates: written by the motion compiler from the request, computed by code (F3).


class GaitPredicate(StrictModel):
    kind: Literal["gait"] = "gait"
    effector_ids: list[str] = Field(min_length=2, max_length=8)
    stride_min_leg: float = Field(default=0.3, ge=0, le=5, allow_inf_nan=False)
    stride_max_leg: float = Field(default=2.5, ge=0, le=10, allow_inf_nan=False)
    in_place: bool = False


class FlightPredicate(StrictModel):
    kind: Literal["flight"] = "flight"
    left_joint_ids: list[str] = Field(min_length=1, max_length=16)
    right_joint_ids: list[str] = Field(min_length=1, max_length=16)
    min_frequency_hz: float = Field(default=0.5, gt=0, le=30, allow_inf_nan=False)
    max_frequency_hz: float = Field(default=8.0, gt=0, le=60, allow_inf_nan=False)
    min_amplitude_rad: float = Field(default=0.35, ge=0, le=math.pi, allow_inf_nan=False)
    lift: Literal["rise", "hold", "any"] = "any"


class StrikePredicate(StrictModel):
    kind: Literal["strike"] = "strike"
    effector_id: str = Field(min_length=1)
    min_peak_speed_heights_per_s: float = Field(default=1.5, gt=0, le=50, allow_inf_nan=False)
    require_anticipation: bool = True
    require_recovery: bool = True


class ReachPredicate(StrictModel):
    kind: Literal["reach"] = "reach"
    effector_id: str = Field(min_length=1)
    above_joint_id: str | None = None
    forward_heights: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)


class FingerPredicate(StrictModel):
    kind: Literal["fingers"] = "fingers"
    moving_joint_ids: list[str] = Field(min_length=1, max_length=32)
    still_joint_ids: list[str] = Field(default_factory=list, max_length=32)
    action: Literal["open", "close"]
    min_change_rad: float = Field(default=0.4, gt=0, le=math.pi, allow_inf_nan=False)


class JawPredicate(StrictModel):
    kind: Literal["jaw"] = "jaw"
    joint_id: str = Field(min_length=1)
    min_open_rad: float = Field(default=0.25, gt=0, le=math.pi, allow_inf_nan=False)


class FallPredicate(StrictModel):
    kind: Literal["fall"] = "fall"
    root_id: str = Field(min_length=1)
    min_drop_fraction: float = Field(default=0.4, gt=0, le=1, allow_inf_nan=False)


class MovesPredicate(StrictModel):
    kind: Literal["moves"] = "moves"
    joint_ids: list[str] = Field(min_length=1, max_length=128)
    min_rms_rad: float = Field(default=0.1, ge=0, le=math.pi, allow_inf_nan=False)
    max_rms_rad: float = Field(default=math.pi, ge=0, le=2 * math.pi, allow_inf_nan=False)


class StillPredicate(StrictModel):
    kind: Literal["still"] = "still"
    joint_ids: list[str] = Field(min_length=1, max_length=128)
    max_rms_rad: float = Field(default=0.05, ge=0, le=math.pi, allow_inf_nan=False)


class LoopPredicate(StrictModel):
    kind: Literal["loop"] = "loop"
    tolerance_rad: float = Field(default=0.15, gt=0, le=math.pi, allow_inf_nan=False)


ActionPredicate = Annotated[
    Union[GaitPredicate, FlightPredicate, StrikePredicate, ReachPredicate, FingerPredicate, JawPredicate,
          FallPredicate, MovesPredicate, StillPredicate, LoopPredicate],
    Field(discriminator="kind"),
]


AuthoredAction = Literal["walk", "run", "stop", "jump", "raise", "swing", "open", "close", "wait", "takeoff", "fly", "land", "pose",
                         "idle", "march", "shoot", "block", "hit", "stagger", "fall"]


class PhaseIntent(StrictModel):
    """Original typed instruction. Contact requirements are intent until resolved by a solver."""

    action: AuthoredAction
    target: str = Field(min_length=1, max_length=48)
    words: str = Field(min_length=1, max_length=400)
    seconds: float = Field(gt=0, le=300, allow_inf_nan=False)
    rate: float = Field(ge=0.5, le=1.5, allow_inf_nan=False)
    checks: list[str] = Field(min_length=1)


class MotionPhase(StrictModel):
    name: str = Field(min_length=1, max_length=48)
    start_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    end_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    intent: PhaseIntent | None = None

    @model_validator(mode="after")
    def ordered(self) -> "MotionPhase":
        if self.end_fraction < self.start_fraction:
            raise ValueError("phase must end after it starts")
        return self


class MotionProgram(StrictModel):
    schema_version: Literal[1] = 1
    rig_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: str = Field(min_length=1)
    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    contacts: list[ContactInterval] = Field(default_factory=list)
    phases: list[MotionPhase] = Field(default_factory=list, max_length=16)
    predicates: list[ActionPredicate] = Field(default_factory=list, max_length=32)
    style: list[str] = Field(default_factory=list, max_length=8)
    loop: bool = False
    in_place: bool = False
    program_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_contacts(self) -> "MotionProgram":
        if any(contact.end_seconds > self.duration_seconds for contact in self.contacts):
            raise ValueError("contact extends beyond the motion")
        if self.program_revision is not None:
            if not self.phases or len({p.name for p in self.phases}) != len(self.phases):
                raise ValueError("authored motion requires unique phases")
            previous = 0.0
            for phase in self.phases:
                if phase.intent is None or not math.isclose(phase.start_fraction, previous, abs_tol=1e-9):
                    raise ValueError("authored phases require contiguous intent")
                duration = (phase.end_fraction - phase.start_fraction) * self.duration_seconds
                if not math.isclose(duration, phase.intent.seconds / phase.intent.rate, abs_tol=1e-8):
                    raise ValueError("phase clock differs from authored intent")
                previous = phase.end_fraction
            if not math.isclose(previous, 1.0, abs_tol=1e-9):
                raise ValueError("authored phases do not cover the motion")
        return self
