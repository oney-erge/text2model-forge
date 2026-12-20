"""Resolve one authoring operation on a verified GLB. Bindings belong to the coordinator."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StrictFloat, StrictInt, TypeAdapter, model_validator

from ..schemas import StrictModel
from .material import paint
from .program import (
    Hash,
    Id,
    Patch,
    Program,
    Retime,
    SetPart,
    Text,
    apply,
    compile_program,
)
from .timing import optimize, retime


class Source(StrictModel):
    revision: Hash
    source_sha256: Hash


class Interval(Source):
    kind: Literal["interval"]
    phase: Id
    clip: Text
    start_s: StrictFloat = Field(ge=0, allow_inf_nan=False)
    end_s: StrictFloat = Field(gt=0, allow_inf_nan=False)
    joint: Text | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.start_s >= self.end_s:
            raise ValueError("empty interval")
        return self


class Selection(Source):
    kind: Literal["material"]
    part: Id
    mesh: StrictInt = Field(ge=0)
    primitive: StrictInt = Field(ge=0)


class Region(Source):
    kind: Literal["texture"]
    part: Id
    mesh: StrictInt = Field(ge=0)
    primitive: StrictInt = Field(ge=0)
    image_sha256: Hash
    triangles: list[StrictInt] | None = None
    protected: dict[Id, list[StrictInt]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def isolated(self):
        if self.triangles is None and self.protected:
            raise ValueError("protected detail needs an explicit region")
        selected = set(self.triangles or [])
        if self.triangles is not None and (not selected or min(selected) < 0 or len(selected) != len(self.triangles)):
            raise ValueError("invalid selected triangles")
        if any(not faces or min(faces) < 0 or selected.intersection(faces) for faces in self.protected.values()):
            raise ValueError("selected region overlaps protected triangles")
        return self


Binding = Annotated[Interval | Selection | Region, Field(discriminator="kind")]
BINDING = TypeAdapter(Binding)


def execute(
    program: Program, binding: Binding, data: bytes, *, patch: Patch | None = None, target_m_s: float | None = None
) -> tuple[bytes, dict]:
    if binding.revision != program.revision:
        raise ValueError("stale binding")
    if (patch is None) == (target_m_s is None):
        raise ValueError("provide either a patch or a speed goal")
    if patch is not None:
        if len(patch.edits) != 1:
            raise ValueError("one executable edit per bound preview")
        child = apply(program, patch)
        edit = patch.edits[0]
    else:
        edit = None
    if isinstance(binding, (Selection, Region)):
        if not isinstance(edit, SetPart) or edit.op != "paint" or edit.part != binding.part:
            raise ValueError("expected paint on the bound part")
        piece = next(p for p in program.parts if p.id == binding.part)
        if isinstance(binding, Region):
            from .texture_regions import paint_region

            if set(piece.protect) - set(binding.protected):
                raise ValueError("region needs all declared protected surfaces")
            result, receipt = paint_region(data, source_sha256=binding.source_sha256, mesh=binding.mesh,
                                           primitive=binding.primitive, image_sha256=binding.image_sha256,
                                           triangles=binding.triangles, color=edit.value)
        else:
            if piece.protect:
                raise ValueError("protected detail requires a region mask")
            result, receipt = paint(
                data, source_sha256=binding.source_sha256, mesh=binding.mesh, primitive=binding.primitive, color=edit.value
            )
            if receipt["part_id"] != binding.part:
                raise ValueError("the GLB does not identify this part")
    else:
        s = next((s for s in program.phases if s.id == binding.phase), None)
        if s is None:
            raise ValueError("unknown bound phase")
        kwargs = {
            "source_sha256": binding.source_sha256,
            "clip": binding.clip,
            "start_s": binding.start_s,
            "end_s": binding.end_s,
        }
        if target_m_s is not None:
            if s.action not in ("walk", "run") or not binding.joint:
                raise ValueError("forward speed requires a bound walk or run and a joint")
            result, receipt = optimize(data, **kwargs, target_m_s=target_m_s, joint=binding.joint)
            if receipt["rolled_back"]:
                return data, {"revision": program.revision, "receipt": receipt, "status": "unchanged"}
            patch = Patch(
                base=program.revision, edits=[Retime(op="rate", phase=s.id, value=s.rate * receipt["selected_rate"])]
            )
            child = apply(program, patch)
        else:
            if not isinstance(edit, Retime) or edit.phase != s.id:
                raise ValueError("expected rate on the bound phase")
            result, receipt = retime(data, **kwargs, rate=edit.value / s.rate)
    update = {"revision": child.revision, "source_sha256": receipt["result_sha256"]}
    if isinstance(binding, Interval):
        update["end_s"] = binding.start_s + (binding.end_s - binding.start_s) / receipt["selected_rate"]
    elif isinstance(binding, Region):
        update["image_sha256"] = receipt["image_sha256"]
    return result, {
        **compile_program(child, program),
        "status": "unreviewed_preview",
        "receipt": receipt,
        "binding": binding.model_copy(update=update).model_dump(mode="json"),
    }
