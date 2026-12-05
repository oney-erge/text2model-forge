"""The director loop: the 9B (or a deterministic preset) as optimizer across methods (plan §4 K).

Each attempt: build the animated asset from the current state, measure it (F3), let a proposer
pick **one typed operation** with cited evidence, validate and apply it in code, re-measure, and
keep the best result. Two ineffective edits on the same cause escalate that cause instead of
retrying. No operation can relax a threshold or a hard check: the thresholds are not part of the
state the proposer can edit.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Annotated, Callable, Literal, Union

import numpy as np
from pydantic import Field, TypeAdapter

from ..schemas import StrictModel
from .behaviour import BEHAVIOUR_PART_KIND, Behaviour, RigidMountedBehaviour
from .compose import Binding, animate, typed_binding
from .contracts import ArticulationSpec, MotionProgram, Part
from .ik import curl_fingers, plant_contacts
from .metrics import MetricReport, Thresholds, measure
from .motion import MotionClip, axis_angle_to_quat, quat_angle, quat_normalize, rest_world, swing_twist
from .skeletons import effectors, group_joints

# ---------------------------------------------------------------------------------------------
# Operations


class SetBehaviour(StrictModel):
    op: Literal["set_behaviour"] = "set_behaviour"
    part_id: str
    behaviour: Behaviour


class SetProperty(StrictModel):
    op: Literal["set_property"] = "set_property"
    part_id: str
    property: str = Field(min_length=1, max_length=40)
    value: float = Field(allow_inf_nan=False)


class MoveJoint(StrictModel):
    op: Literal["move_joint"] = "move_joint"
    joint_id: str
    delta: tuple[float, float, float]
    evidence_ids: list[str] = Field(min_length=1, max_length=8)


class AddChain(StrictModel):
    op: Literal["add_chain"] = "add_chain"
    part_id: str
    bone_count: int = Field(ge=2, le=32)


class SetContact(StrictModel):
    op: Literal["set_contact"] = "set_contact"
    effector_ids: list[str] = Field(min_length=1, max_length=8)
    mode: Literal["plant"] = "plant"


class ScaleAmplitude(StrictModel):
    op: Literal["scale_amplitude"] = "scale_amplitude"
    group: str = Field(min_length=1, max_length=40)
    factor: float = Field(ge=0.5, le=1.5, allow_inf_nan=False)


class ShiftPhase(StrictModel):
    op: Literal["shift_phase"] = "shift_phase"
    group: str = Field(min_length=1, max_length=40)
    seconds: float = Field(ge=-0.5, le=0.5, allow_inf_nan=False)


class SmoothMotion(StrictModel):
    op: Literal["smooth_motion"] = "smooth_motion"
    group: str = Field(min_length=1, max_length=40)
    window: int = Field(ge=3, le=9)


class CurlFingers(StrictModel):
    op: Literal["curl_fingers"] = "curl_fingers"
    joint_ids: list[str] = Field(min_length=1, max_length=32)
    angle: float = Field(ge=-1.8, le=1.8, allow_inf_nan=False)


class SetRootOffset(StrictModel):
    op: Literal["set_root_offset"] = "set_root_offset"
    dz_fraction: float = Field(ge=-0.1, le=0.1, allow_inf_nan=False, description="vertical root offset / body height")


class ProjectHinges(StrictModel):
    op: Literal["project_hinges"] = "project_hinges"
    group: str = Field(min_length=1, max_length=40)


class SwitchMotionSource(StrictModel):
    op: Literal["switch_motion_source"] = "switch_motion_source"
    source: str = Field(min_length=1, max_length=40)


class SwitchAnatomySource(StrictModel):
    op: Literal["switch_anatomy_source"] = "switch_anatomy_source"
    source: Literal["E", "F", "T0", "T1"]


class RegeneratePart(StrictModel):
    op: Literal["regenerate_part"] = "regenerate_part"
    part_id: str
    reason: str = Field(min_length=1, max_length=300)


class Resegment(StrictModel):
    op: Literal["resegment"] = "resegment"
    part_id: str
    reason: str = Field(min_length=1, max_length=300)


Operation = Annotated[
    Union[SetBehaviour, SetProperty, MoveJoint, AddChain, SetContact, ScaleAmplitude, ShiftPhase, SmoothMotion,
          CurlFingers, SetRootOffset, ProjectHinges, SwitchMotionSource, SwitchAnatomySource, RegeneratePart, Resegment],
    Field(discriminator="op"),
]
OPERATION_ADAPTER = TypeAdapter(Operation)
UPSTREAM_OPERATIONS = {"switch_anatomy_source", "regenerate_part", "resegment"}


class ExpectedChange(StrictModel):
    signal_key: str
    direction: Literal["decrease", "increase", "satisfy"]


class DirectorProposal(StrictModel):
    diagnosis: str = Field(min_length=1, max_length=600)
    cause: str = Field(min_length=1, max_length=120, description="signal key or predicate kind being fixed")
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    operation: Operation
    expected: list[ExpectedChange] = Field(default_factory=list, max_length=6)


# ---------------------------------------------------------------------------------------------
# State


@dataclass
class DirectorState:
    spec: ArticulationSpec
    base_clip: MotionClip
    motion_source: str = "library"
    amplitude: dict[str, float] = field(default_factory=dict)
    phase: dict[str, float] = field(default_factory=dict)
    smoothing: dict[str, int] = field(default_factory=dict)
    planted: tuple[str, ...] = ()
    finger_curls: tuple[tuple[tuple[str, ...], float], ...] = ()
    chains: dict[str, int] = field(default_factory=dict)
    upstream: list[dict] = field(default_factory=list)
    root_offset: float = 0.0
    hinge_groups: tuple[str, ...] = ()

    def copy(self, **changes) -> "DirectorState":
        values = dict(spec=self.spec, base_clip=self.base_clip, motion_source=self.motion_source,
                      amplitude=dict(self.amplitude), phase=dict(self.phase), smoothing=dict(self.smoothing),
                      planted=self.planted, finger_curls=self.finger_curls, chains=dict(self.chains),
                      upstream=list(self.upstream), root_offset=self.root_offset, hinge_groups=self.hinge_groups)
        values.update(changes)
        return DirectorState(**values)

    def summary(self) -> dict:
        return {"motion_source": self.motion_source, "amplitude": self.amplitude, "phase": self.phase,
                "smoothing": self.smoothing, "planted": list(self.planted),
                "finger_curls": [[list(j), a] for j, a in self.finger_curls], "chains": self.chains,
                "root_offset": self.root_offset, "hinge_groups": list(self.hinge_groups),
                "parts": [{"part_id": p.part_id, "behaviour": p.behaviour.behaviour if p.behaviour else p.kind}
                          for p in self.spec.parts]}


def _group_ids(spec: ArticulationSpec, clip: MotionClip, group: str) -> list[int]:
    ids = group_joints(spec, group) or ([group] if group in clip.joint_ids else [])
    position = {j: k for k, j in enumerate(clip.joint_ids)}
    return [position[j] for j in ids if j in position]


def scale_rotations(q: np.ndarray, factor: float) -> np.ndarray:
    """Scale each rotation's angle by ``factor`` about its own axis."""
    angle = quat_angle(q)
    axis = q[..., :3] * np.sign(q[..., 3:4] + 1e-12)
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.where(norm > 1e-9, axis / np.maximum(norm, 1e-12), np.array([1.0, 0, 0]))
    return axis_angle_to_quat(axis, angle * factor)


def realise_clip(state: DirectorState) -> MotionClip:
    """Apply the state's motion edits to its base clip."""
    clip = state.base_clip
    rotations = clip.rotations.copy()
    spec = state.spec
    for group, factor in state.amplitude.items():
        columns = _group_ids(spec, clip, group)
        if columns:
            rotations[:, columns] = scale_rotations(rotations[:, columns], factor)
    for group, seconds in state.phase.items():
        columns = _group_ids(spec, clip, group)
        shift = int(round(seconds * clip.fps))
        if columns and shift:
            rotations[:, columns] = np.roll(rotations[:, columns], shift, axis=0)
    for group, window in state.smoothing.items():
        columns = _group_ids(spec, clip, group)
        if columns:
            kernel = np.ones(window) / window
            padded = np.pad(rotations[:, columns], ((window // 2, window // 2), (0, 0), (0, 0)), mode="edge")
            smoothed = np.stack([np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, padded[..., k])
                                 for k in range(4)], axis=-1)
            rotations[:, columns] = quat_normalize(smoothed)
    for group in state.hinge_groups:
        for column in _group_ids(spec, clip, group):
            joint = spec.joint(clip.joint_ids[column])
            if joint.kind == "revolute" and joint.axis is not None:
                axis = np.asarray(joint.axis)
                _, twist = swing_twist(rotations[:, column], axis)
                rotations[:, column] = axis_angle_to_quat(np.tile(axis, (clip.frames, 1)),
                                                          np.clip(twist, joint.lower, joint.upper))
    root = clip.root_translation.copy()
    if state.root_offset:
        height = float(np.ptp(rest_world(spec)[:, :3, 3], axis=0).max()) or 1.0
        root[:, 2] += state.root_offset * height
    edited = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations,
                        root_translation=root, translations=clip.translations,
                        contacts=clip.contacts, contact_ids=list(clip.contact_ids), name=clip.name,
                        source=clip.source, licence=clip.licence)
    for joints, angle in state.finger_curls:
        edited = curl_fingers(edited, spec, list(joints), angle)
    if state.planted:
        edited = plant_contacts(edited, spec, list(state.planted))
    return edited


def _rebuild_part(part: Part, behaviour) -> Part:
    owner = None
    if behaviour.behaviour in {"rigid_held", "rigid_mounted"}:
        owner = behaviour.socket_joint_id
    elif behaviour.behaviour == "rigid_jointed":
        owner = behaviour.joint_id
    return Part(part_id=part.part_id, kind=BEHAVIOUR_PART_KIND[behaviour.behaviour], owner_joint_id=owner,
                region_sha256=part.region_sha256, confidence=part.confidence, behaviour=behaviour, material=part.material,
                label=part.label, user_words=part.user_words, evidence_ids=part.evidence_ids)


def apply_operation(state: DirectorState, operation, *, height: float, motion_sources: dict[str, Callable] | None = None) -> DirectorState:
    """Validate an operation against the state and return the new state (never mutates)."""
    spec = state.spec
    joint_ids = {j.joint_id for j in spec.joints}
    parts = {p.part_id: p for p in spec.parts}
    op = operation.op
    if op in UPSTREAM_OPERATIONS:
        return state.copy(upstream=[*state.upstream, operation.model_dump(mode="json")])
    if op in {"set_behaviour", "set_property", "add_chain"} and operation.part_id not in parts:
        raise ValueError(f"unknown part {operation.part_id}")
    if op == "set_behaviour":
        new_part = _rebuild_part(parts[operation.part_id], operation.behaviour)
        new_spec = ArticulationSpec.model_validate({**spec.model_dump(), "parts": [
            new_part.model_dump() if p.part_id == operation.part_id else p.model_dump() for p in spec.parts]})
        return state.copy(spec=new_spec)
    if op == "set_property":
        part = parts[operation.part_id]
        if part.behaviour is None:
            raise ValueError("the part has no behaviour to change")
        fields = type(part.behaviour).model_fields
        if operation.property not in fields or operation.property == "behaviour":
            raise ValueError(f"{part.behaviour.behaviour} has no property {operation.property}")
        current = getattr(part.behaviour, operation.property)
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            raise ValueError("only numeric properties can be set")
        behaviour = type(part.behaviour).model_validate({**part.behaviour.model_dump(), operation.property: operation.value})
        return apply_operation(state, SetBehaviour(part_id=part.part_id, behaviour=behaviour), height=height)
    if op == "move_joint":
        if operation.joint_id not in joint_ids:
            raise ValueError(f"unknown joint {operation.joint_id}")
        if np.linalg.norm(operation.delta) > 0.1 * height:
            raise ValueError("a joint may move at most 10% of the body height per edit")
        delta = np.asarray(operation.delta)
        joints = []
        for joint in spec.joints:
            data = joint.model_dump()
            if joint.joint_id == operation.joint_id:
                data["translation"] = tuple(np.asarray(joint.translation) + delta)
                data["evidence_ids"] = [*joint.evidence_ids, *operation.evidence_ids]
            elif joint.parent_id == operation.joint_id:
                data["translation"] = tuple(np.asarray(joint.translation) - delta)
            joints.append(data)
        return state.copy(spec=ArticulationSpec.model_validate({**spec.model_dump(), "joints": joints}))
    if op == "add_chain":
        return state.copy(chains={**state.chains, operation.part_id: operation.bone_count})
    if op == "set_contact":
        unknown = [e for e in operation.effector_ids if e not in joint_ids]
        if unknown:
            raise ValueError(f"unknown effectors {unknown}")
        return state.copy(planted=tuple(sorted(set(state.planted) | set(operation.effector_ids))))
    if op in {"scale_amplitude", "shift_phase", "smooth_motion"}:
        if not _group_ids(spec, state.base_clip, operation.group):
            raise ValueError(f"group {operation.group} has no animated joints")
        if op == "scale_amplitude":
            factor = state.amplitude.get(operation.group, 1.0) * operation.factor
            if not 0.25 <= factor <= 2.0:
                raise ValueError("cumulative amplitude must stay between 0.25 and 2")
            return state.copy(amplitude={**state.amplitude, operation.group: factor})
        if op == "shift_phase":
            return state.copy(phase={**state.phase, operation.group: state.phase.get(operation.group, 0.0) + operation.seconds})
        return state.copy(smoothing={**state.smoothing, operation.group: operation.window})
    if op == "set_root_offset":
        total = state.root_offset + operation.dz_fraction
        if abs(total) > 0.15:
            raise ValueError("cumulative root offset must stay within 15% of the height")
        return state.copy(root_offset=total)
    if op == "project_hinges":
        if not _group_ids(spec, state.base_clip, operation.group):
            raise ValueError(f"group {operation.group} has no animated joints")
        if operation.group in state.hinge_groups:
            raise ValueError("hinges of this group are already projected")
        return state.copy(hinge_groups=(*state.hinge_groups, operation.group))
    if op == "curl_fingers":
        unknown = [j for j in operation.joint_ids if j not in joint_ids]
        if unknown:
            raise ValueError(f"unknown finger joints {unknown}")
        return state.copy(finger_curls=(*state.finger_curls, (tuple(operation.joint_ids), operation.angle)))
    if op == "switch_motion_source":
        sources = motion_sources or {}
        if operation.source not in sources:
            raise ValueError(f"motion source {operation.source} is not available: {sorted(sources)}")
        clip = sources[operation.source](state.spec)
        return state.copy(base_clip=clip, motion_source=operation.source, amplitude={}, phase={}, smoothing={})
    raise ValueError(f"unsupported operation {op}")


# ---------------------------------------------------------------------------------------------
# Building and measuring


@dataclass
class Asset:
    """The fixed geometry a director run edits around."""

    vertices: np.ndarray
    faces: np.ndarray
    part_masks: dict[str, np.ndarray]
    pin_masks: dict[str, np.ndarray] = field(default_factory=dict)
    initial_weights: np.ndarray | None = None

    @property
    def height(self) -> float:
        return float(np.ptp(self.vertices, axis=0).max()) or 1.0


def build_and_measure(asset: Asset, state: DirectorState, program: MotionProgram | None, thresholds: Thresholds | None,
                      cache: dict) -> tuple[MetricReport, object]:
    key = state.spec.model_dump_json()
    binding: Binding | None = cache.get(key)
    if binding is None:
        binding = typed_binding(state.spec, asset.vertices, asset.faces, asset.part_masks, asset.initial_weights)
        cache[key] = binding
    clip = realise_clip(state)
    animated = animate(state.spec, asset.vertices, asset.faces, binding, clip, part_masks=asset.part_masks,
                       pin_masks=asset.pin_masks)
    return measure(animated, program=program, thresholds=thresholds), animated


# ---------------------------------------------------------------------------------------------
# Proposers


def _nearest_joint(spec: ArticulationSpec, point: np.ndarray) -> str:
    world = rest_world(spec)
    return spec.joints[int(np.argmin(np.linalg.norm(world[:, :3, 3] - point, axis=1)))].joint_id


def _group_of(spec: ArticulationSpec, joint_id: str) -> str:
    joint = spec.joint(joint_id)
    return joint.group or joint_id


def preset_proposer(asset: Asset):
    """Deterministic rule table: failing signal or unmet predicate -> one bounded operation."""

    def propose(state: DirectorState, report: MetricReport, history: list[dict]) -> DirectorProposal | None:
        tried = {(h["cause"], json.dumps(h["operation"], sort_keys=True)) for h in history}
        spec = state.spec
        parts = {p.part_id: p for p in spec.parts}
        candidates: list[DirectorProposal] = []
        for signal in sorted(report.failing(), key=lambda s: -s.severity):
            key = signal.key()
            evidence = [key, f"frame:{signal.worst_frame}"]
            part = parts.get(signal.part_id or "")
            behaviour = part.behaviour.behaviour if part and part.behaviour else None
            operation = None
            if signal.name in {"rigidity_residual", "socket_drift", "socket_rotation_drift"} and part is not None:
                centre = asset.vertices[asset.part_masks[part.part_id]].mean(axis=0)
                operation = SetBehaviour(part_id=part.part_id, behaviour=RigidMountedBehaviour(
                    socket_joint_id=_nearest_joint(spec, centre)))
            elif signal.name in {"stretch_share", "stretch_p99"} and behaviour == "cloth":
                operation = SetProperty(part_id=part.part_id, property="stretch", value=max(part.behaviour.stretch * 0.5, 0.0))
            elif signal.name in {"stretch_share", "stretch_p99", "area_collapse"}:
                group = _busiest_group(state, report)
                if group:
                    operation = ScaleAmplitude(group=group, factor=0.85)
            elif signal.name == "penetration_depth" and behaviour == "cloth":
                operation = SetProperty(part_id=part.part_id, property="collision_margin_m",
                                        value=min(part.behaviour.collision_margin_m + 0.01, 0.2))
            elif signal.name == "penetration_depth" and part is not None and part.behaviour is not None \
                    and part.behaviour.behaviour in {"rigid_held", "rigid_mounted"}:
                operation = ScaleAmplitude(group=_group_of(spec, part.behaviour.socket_joint_id), factor=0.85)
            elif signal.name == "pin_drift" and behaviour == "cloth":
                operation = SetProperty(part_id=part.part_id, property="stretch", value=max(part.behaviour.stretch * 0.5, 0.0))
            elif signal.name == "foot_skate":
                feet = signal.details.get("effectors") or effectors(spec, "foot")
                if feet and not set(feet) <= set(state.planted):
                    operation = SetContact(effector_ids=list(feet))
            elif signal.name in {"pops", "jitter"}:
                group = _busiest_group(state, report)
                if group:
                    operation = SmoothMotion(group=group, window=5)
            elif signal.name == "joint_limit_excess":
                worst = signal.details.get("worst_joint")
                if worst:
                    group = _group_of(spec, worst)
                    hinged = any(spec.joint(j).kind == "revolute" for j in signal.details.get("joints_over", [])
                                 if j in {x.joint_id for x in spec.joints})
                    if hinged and group not in state.hinge_groups:
                        operation = ProjectHinges(group=group)
                    else:
                        operation = ScaleAmplitude(group=group, factor=0.85)
            elif signal.name == "ground_penetration":
                operation = SetRootOffset(dz_fraction=float(min(signal.worst_value * 1.05, 0.1)))
            if operation is not None:
                candidates.append(DirectorProposal(diagnosis=f"{key} at frame {signal.worst_frame} is "
                                                   f"{signal.worst_value:.4g} over {signal.threshold}", cause=key,
                                                   evidence_ids=evidence, operation=operation))
        for predicate in report.predicates:
            if predicate.get("satisfied") is not False:
                continue
            kind = predicate["kind"]
            spec_p = predicate["predicate"]
            operation = None
            if kind == "moves":
                group = _group_of(spec, spec_p["joint_ids"][0])
                operation = ScaleAmplitude(group=group, factor=1.3 if "barely" in predicate["reason"] else 0.75)
            elif kind == "strike":
                operation = ScaleAmplitude(group=_group_of(spec, spec_p["effector_id"]), factor=1.25)
            elif kind == "gait":
                legs = {_group_of(spec, e) for e in spec_p["effector_ids"]}
                operation = ScaleAmplitude(group=sorted(legs)[0].rsplit("_", 1)[0], factor=1.2)
            elif kind == "flight":
                operation = ScaleAmplitude(group=_group_of(spec, spec_p["left_joint_ids"][0]).rsplit("_", 1)[0], factor=1.3)
            elif kind == "fingers":
                not_moved = predicate["measurements"].get("not_moved") or spec_p["moving_joint_ids"]
                operation = CurlFingers(joint_ids=list(not_moved), angle=-1.0 if spec_p["action"] == "open" else 1.0)
            if operation is not None:
                candidates.append(DirectorProposal(diagnosis=f"predicate {kind} unmet: {predicate['reason']}",
                                                   cause=f"predicate:{kind}", evidence_ids=[f"predicate:{kind}"],
                                                   operation=operation))
        for candidate in candidates:
            key = (candidate.cause, json.dumps(candidate.operation.model_dump(mode="json"), sort_keys=True))
            if key not in tried:
                return candidate
        return None

    return propose


def _busiest_group(state: DirectorState, report: MetricReport) -> str | None:
    clip = state.base_clip
    amounts: Counter = Counter()
    for k, joint_id in enumerate(clip.joint_ids):
        try:
            group = state.spec.joint(joint_id).group
        except KeyError:
            continue
        if group:
            amounts[group] += float(np.mean(quat_angle(clip.rotations[:, k])))
    return amounts.most_common(1)[0][0] if amounts else None


# ---------------------------------------------------------------------------------------------
# The loop


@dataclass
class DirectorResult:
    best_state: DirectorState
    best_report: MetricReport
    best_animation: object
    history: list[dict]
    escalations: list[dict]
    initial_score: float

    def to_json(self) -> dict:
        return {"initial_score": round(self.initial_score, 4), "best_score": round(self.best_report.score(), 4),
                "attempts": len(self.history), "history": self.history, "escalations": self.escalations,
                "final_state": self.best_state.summary(), "final_report": self.best_report.to_json()}


PRESERVED = ("rigidity_residual", "socket_drift", "pin_drift", "rest_identity")


def _regressed(before: MetricReport, after: MetricReport) -> list[str]:
    """Preservation signals that newly fail."""
    old = before.by_key()
    return [s.key() for s in after.signals if s.name in PRESERVED and s.verdict == "fail"
            and (s.key() not in old or old[s.key()].verdict != "fail")]


def run_director(asset: Asset, state: DirectorState, *, program: MotionProgram | None = None,
                 thresholds: Thresholds | None = None, proposer: Callable | None = None, budget: int = 8,
                 motion_sources: dict[str, Callable] | None = None, max_ineffective: int = 2,
                 log: Callable[[str], None] | None = None) -> DirectorResult:
    cache: dict = {}
    proposer = proposer or preset_proposer(asset)
    report, animation = build_and_measure(asset, state, program, thresholds, cache)
    best_state, best_report, best_animation = state, report, animation
    initial = report.score()
    history: list[dict] = []
    escalations: list[dict] = []
    ineffective: Counter = Counter()
    blocked: set[str] = set()
    for attempt in range(budget):
        if not best_report.failing() and all(p.get("satisfied") is not False for p in best_report.predicates):
            break
        try:
            proposal = proposer(best_state, best_report, history)
        except Exception as exc:  # a proposer failure ends the loop with evidence, it is not a pass
            escalations.append({"cause": "proposer", "reason": f"{type(exc).__name__}: {exc}"})
            break
        if proposal is None:
            break
        record = {"attempt": attempt, "cause": proposal.cause, "diagnosis": proposal.diagnosis,
                  "operation": proposal.operation.model_dump(mode="json"), "evidence_ids": proposal.evidence_ids}
        known = {s.key() for s in best_report.signals} | {f"predicate:{p['kind']}" for p in best_report.predicates}
        cited = [e for e in proposal.evidence_ids if not e.startswith("frame:")]
        if not cited or any(e not in known for e in cited):
            record.update(outcome="rejected", reason="evidence does not cite measured signals")
            history.append(record)
            ineffective[proposal.cause] += 1
            continue
        if proposal.cause in blocked:
            record.update(outcome="rejected", reason="cause already escalated")
            history.append(record)
            break
        try:
            new_state = apply_operation(best_state, proposal.operation, height=asset.height, motion_sources=motion_sources)
        except (ValueError, KeyError) as exc:
            record.update(outcome="rejected", reason=str(exc)[:300])
            history.append(record)
            ineffective[proposal.cause] += 1
        else:
            if proposal.operation.op in UPSTREAM_OPERATIONS:
                record.update(outcome="routed_upstream")
                history.append(record)
                escalations.append({"cause": proposal.cause, "reason": "routed upstream", "operation": record["operation"]})
                blocked.add(proposal.cause)
                best_state = new_state
                continue
            new_report, new_animation = build_and_measure(asset, new_state, program, thresholds, cache)
            regressions = _regressed(best_report, new_report)
            improved = new_report.score() < best_report.score() - 1e-6 and not regressions
            record.update(outcome="kept" if improved else "reverted", score_before=round(best_report.score(), 4),
                          score_after=round(new_report.score(), 4), regressions=regressions)
            history.append(record)
            if improved:
                best_state, best_report, best_animation = new_state, new_report, new_animation
                ineffective[proposal.cause] = 0
            else:
                ineffective[proposal.cause] += 1
        if log:
            log(f"attempt {attempt}: {record['operation']['op']} for {proposal.cause} -> {record['outcome']}")
        if ineffective[proposal.cause] >= max_ineffective:
            blocked.add(proposal.cause)
            escalations.append({"cause": proposal.cause, "reason": f"{max_ineffective} ineffective edits",
                                "last_operation": record["operation"]})
    return DirectorResult(best_state=best_state, best_report=best_report, best_animation=best_animation,
                          history=history, escalations=escalations, initial_score=initial)
