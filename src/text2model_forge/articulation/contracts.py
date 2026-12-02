"""Versioned, explicit joint and motion contracts for articulated assets."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from ..schemas import StrictModel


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
        if self.lower is not None and self.upper is not None:
            if not math.isfinite(self.lower) or not math.isfinite(self.upper) or self.lower > self.upper:
                raise ValueError("joint limits must be finite and ordered")
        return self


class Part(StrictModel):
    part_id: str = Field(min_length=1)
    kind: Literal["deformable", "rigid", "fixed"]
    owner_joint_id: str | None = None
    region_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)


class ArticulationSpec(StrictModel):
    schema_version: Literal[1] = 1
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: str = Field(min_length=1)
    coordinate_system: str = Field(min_length=1)
    joints: list[Joint] = Field(min_length=1)
    parts: list[Part] = Field(default_factory=list)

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
            if part.kind == "rigid" and part.owner_joint_id is None:
                raise ValueError("rigid parts require an owner joint")
            if part.owner_joint_id is not None and part.owner_joint_id not in parents:
                raise ValueError("part owner must name an existing joint")
        for joint_id in parents:
            seen: set[str] = set()
            current: str | None = joint_id
            while current is not None:
                if current not in parents or current in seen:
                    raise ValueError("joint hierarchy has an unknown parent or a cycle")
                seen.add(current)
                current = parents[current]
        return self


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


class MotionProgram(StrictModel):
    schema_version: Literal[1] = 1
    rig_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: str = Field(min_length=1)
    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    contacts: list[ContactInterval] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_contacts(self) -> "MotionProgram":
        if any(contact.end_seconds > self.duration_seconds for contact in self.contacts):
            raise ValueError("contact extends beyond the motion")
        return self
