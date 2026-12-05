"""The 9B in narrow roles, each with a strict schema and a deterministic fallback (plan §4 F4).

* Motion compiler — request words -> action class and parameters; **code** writes the
  predicates on the rig's real joint IDs (``compile_program``).
* Typer — part crop + user words + geometry numbers -> behaviour and material preset.
* Labeller — numbered skeleton branches -> vocabulary names.
* Judge — worst frames + rest frame -> semantic verdict only (is it the action? which region?).
* Director — metric card + history -> one typed operation (``director.DirectorProposal``).

The model never overrules a number: its outputs are validated, re-measured, and kept only if
measurements improve.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal

from pydantic import Field

from ..schemas import StrictModel
from .behaviour import MATERIALS
from .contracts import (ArticulationSpec, FallPredicate, FingerPredicate, FlightPredicate, GaitPredicate, JawPredicate,
                        LoopPredicate, MotionProgram, MovesPredicate, ReachPredicate, StillPredicate, StrikePredicate)
from .skeletons import FINGERS, effectors, group_joints

ActionClass = Literal["walk", "run", "fly", "take_off", "attack", "bite", "cast", "idle", "death", "fingers", "wave",
                      "jump", "custom"]

_ACTION_WORDS: list[tuple[str, re.Pattern]] = [
    ("take_off", re.compile(r"\btake[s]?[ -]?off|lift[s]? off|launch", re.I)),
    ("fly", re.compile(r"\bfl(y|ies|ying|ight)|flap|soar|glide|hover", re.I)),
    ("run", re.compile(r"\b(run|runs|running|sprint|gallop|dash|charge)", re.I)),
    ("walk", re.compile(r"\b(walk|walks|walking|march|stroll|step|steps|waddle|crawl|scuttle|slither|trot)", re.I)),
    ("bite", re.compile(r"\b(bite|bites|biting|snap|chomp)", re.I)),
    ("cast", re.compile(r"\b(cast|casts|casting|spell|conjure|channel)", re.I)),
    ("fingers", re.compile(r"\b(finger|fingers|thumb|fist|grip|claw)", re.I)),
    ("attack", re.compile(r"\b(attack|attacks|strike|strikes|slash|swing|swings|hit|stab|chop|smash|punch|lunge|whip|lash)", re.I)),
    ("death", re.compile(r"\b(die|dies|death|dying|fall|falls|collapse)", re.I)),
    ("wave", re.compile(r"\b(wave|waves|waving)", re.I)),
    ("jump", re.compile(r"\b(jump|jumps|leap|hop)", re.I)),
    ("idle", re.compile(r"\b(idle|breath|stand|standing|wait|rest)", re.I)),
]
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "all": 5}
DURATIONS = {"walk": 1.0, "run": 0.7, "fly": 1.2, "take_off": 2.4, "attack": 1.2, "bite": 0.9, "cast": 1.6, "idle": 2.0,
             "death": 2.0, "fingers": 1.0, "wave": 1.5, "jump": 1.2, "custom": 1.5}


class CompiledMotion(StrictModel):
    """What the 9B returns for a request. Code turns it into predicates on real joints."""

    action: ActionClass
    side: Literal["left", "right", "either"] = "either"
    held_part_id: str | None = Field(default=None, max_length=80)
    finger_action: Literal["open", "close", "none"] = "none"
    finger_count: int = Field(default=0, ge=0, le=5)
    finger_names: list[Literal["thumb", "index", "middle", "ring", "pinky"]] = Field(default_factory=list, max_length=5)
    duration_seconds: float | None = Field(default=None, gt=0, le=20)
    loop: bool | None = None
    in_place: bool = False
    style: list[str] = Field(default_factory=list, max_length=6)


def classify_rules(request: str, spec: ArticulationSpec) -> CompiledMotion:
    """Deterministic classification of a request (fallback and cross-check for the 9B)."""
    action = "custom"
    for name, pattern in _ACTION_WORDS:
        if pattern.search(request):
            action = name
            break
    side = "left" if re.search(r"\bleft\b", request, re.I) else "right" if re.search(r"\bright\b", request, re.I) else "either"
    finger_action = "none"
    count = 0
    names: list[str] = []
    if action == "fingers" or re.search(r"\bfingers?\b", request, re.I):
        action = "fingers"
        finger_action = "close" if re.search(r"\b(close|curl|fist|clench|grip)", request, re.I) else "open"
        match = re.search(r"\b(one|two|three|four|five|all|[1-5])\b", request, re.I)
        if match:
            word = match.group(1).lower()
            count = int(word) if word.isdigit() else _NUMBERS[word]
        names = [f for f in FINGERS if re.search(rf"\b{f}", request, re.I)]
    held = None
    match = re.search(r"holding (the |a |an |its |his |her )?(\w+)", request, re.I)
    if match:
        word = match.group(2).lower()
        held = next((p.part_id for p in spec.parts if word in (p.label or p.part_id).lower() or word in p.part_id.lower()), None)
    return CompiledMotion(action=action, side=side, held_part_id=held, finger_action=finger_action, finger_count=count,
                          finger_names=names, in_place=bool(re.search(r"in place|on the spot", request, re.I)))


def _hand_for(spec: ArticulationSpec, compiled: CompiledMotion) -> str | None:
    if compiled.held_part_id:
        for part in spec.parts:
            b = part.behaviour
            if part.part_id == compiled.held_part_id and b is not None and b.behaviour == "rigid_held":
                return b.socket_joint_id
    hands = effectors(spec, "hand")
    for part in spec.parts:  # a hand that holds any prop is the natural striking hand
        b = part.behaviour
        if b is not None and b.behaviour == "rigid_held" and compiled.side == "either":
            return b.socket_joint_id
    want = {"left": "l", "right": "r"}.get(compiled.side)
    for hand in hands:
        if want is None or spec.joint(hand).side == want:
            return hand
    return hands[0] if hands else None


def _finger_chains(spec: ArticulationSpec, hand: str | None, names: list[str], count: int) -> tuple[list[str], list[str]]:
    side = spec.joint(hand).side if hand else None
    available = [f for f in FINGERS if any(j.semantic == f"{f}_01_{side}" for j in spec.joints)]
    chosen = names or [f for f in ("index", "middle", "ring", "pinky", "thumb") if f in available][: count or len(available)]
    moving = [j.joint_id for j in spec.joints for f in chosen if j.semantic and j.semantic.startswith(f"{f}_") and j.side == side]
    still = [j.joint_id for j in spec.joints for f in available if f not in chosen and j.semantic
             and j.semantic.startswith(f"{f}_") and j.side == side]
    return moving, still


def compile_program(compiled: CompiledMotion, spec: ArticulationSpec) -> tuple[MotionProgram, list[str]]:
    """Predicates on real joint IDs for a classified request. Returns the program and notes."""
    notes: list[str] = []
    action = compiled.action
    duration = compiled.duration_seconds or DURATIONS[action]
    loop = compiled.loop if compiled.loop is not None else action in {"walk", "run", "fly", "idle"}
    predicates: list = []
    feet = effectors(spec, "foot") + effectors(spec, "paw")
    root = next(j.joint_id for j in spec.joints if j.parent_id is None)
    if action in {"walk", "run"}:
        if len(feet) >= 2:
            predicates.append(GaitPredicate(effector_ids=feet[:8], in_place=compiled.in_place,
                                            stride_min_leg=0.5 if action == "run" else 0.3))
        else:
            notes.append("no foot effectors: gait cannot be checked; using limb motion only")
        legs = group_joints(spec, "leg") or group_joints(spec, "back_leg") or group_joints(spec, "spine")
        if legs:
            predicates.append(MovesPredicate(joint_ids=legs[:64], min_rms_rad=0.12))
    elif action in {"fly", "take_off"}:
        left = [j.joint_id for j in spec.joints if j.group == "wing_l"]
        right = [j.joint_id for j in spec.joints if j.group == "wing_r"]
        if left and right:
            predicates.append(FlightPredicate(left_joint_ids=left[:16], right_joint_ids=right[:16],
                                              lift="rise" if action == "take_off" else "any"))
        else:
            notes.append("rig has no wings: flight cannot be checked")
    elif action in {"attack", "bite"}:
        hand = _hand_for(spec, compiled) if action == "attack" else None
        jaw = next((j.joint_id for j in spec.joints if j.semantic == "jaw"), None)
        head = next((j.joint_id for j in spec.joints if j.semantic == "head"), None)
        if action == "bite" or hand is None:
            if jaw:
                predicates.append(JawPredicate(joint_id=jaw))
            if head:
                predicates.append(StrikePredicate(effector_id=head, min_peak_speed_heights_per_s=0.8))
        else:
            predicates.append(StrikePredicate(effector_id=hand))
    elif action == "cast":
        hand = _hand_for(spec, compiled)
        shoulder = next((j.joint_id for j in spec.joints if hand and j.semantic == f"upper_arm_{spec.joint(hand).side}"), None)
        if hand:
            predicates.append(ReachPredicate(effector_id=hand, above_joint_id=shoulder))
    elif action == "idle":
        spine = group_joints(spec, "spine")
        if spine:
            predicates.append(MovesPredicate(joint_ids=spine, min_rms_rad=0.005, max_rms_rad=0.25))
        if feet:
            predicates.append(StillPredicate(joint_ids=feet, max_rms_rad=0.08))
    elif action == "death":
        predicates.append(FallPredicate(root_id=root))
    elif action == "fingers":
        hand = _hand_for(spec, compiled)
        moving, still = _finger_chains(spec, hand, list(compiled.finger_names), compiled.finger_count)
        if moving:
            predicates.append(FingerPredicate(moving_joint_ids=moving[:32], still_joint_ids=still[:32],
                                              action="close" if compiled.finger_action == "close" else "open"))
        else:
            notes.append("the hand has no finger joints at this detail level: request L2 or repair the hand")
    elif action == "wave":
        hand = _hand_for(spec, compiled)
        if hand:
            group = spec.joint(hand).group or hand
            predicates.append(MovesPredicate(joint_ids=group_joints(spec, group.rsplit("_", 1)[0]) or [hand], min_rms_rad=0.3))
    if loop:
        predicates.append(LoopPredicate())
    program = MotionProgram(rig_sha256=spec.source_sha256, action=action, duration_seconds=duration, loop=loop,
                            in_place=compiled.in_place, predicates=predicates, style=list(compiled.style))
    return program, notes


# ---------------------------------------------------------------------------------------------
# Schemas for the other roles


class TypedPartProposal(StrictModel):
    behaviour: Literal["skin", "rigid_held", "rigid_mounted", "rigid_jointed", "cloth", "rod", "spring_chain", "jiggle", "static"]
    material: str = Field(max_length=40)
    socket_or_pin: list[str] = Field(default_factory=list, max_length=8, description="vocabulary joint names")
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=300)


class BranchLabel(StrictModel):
    branch: int = Field(ge=0, le=999)
    name: str = Field(min_length=1, max_length=60)


class JointLabels(StrictModel):
    family: Literal["humanoid", "quadruped", "dragon", "bird", "serpent", "arthropod", "mechanical", "other"]
    labels: list[BranchLabel] = Field(max_length=200)


class Defect(StrictModel):
    region: str = Field(max_length=80)
    kind: Literal["bends", "tears", "penetrates", "slides", "floats", "frozen", "wrong_action", "pops", "other"]
    frame: int = Field(ge=0)


class JudgeVerdict(StrictModel):
    action_recognised: Literal["yes", "no", "unsure"]
    defects: list[Defect] = Field(default_factory=list, max_length=12)
    summary: str = Field(max_length=400)


def _text(content: str) -> dict:
    return {"type": "text", "text": content}


def llm_compile(client, model: str, request: str, spec: ArticulationSpec) -> CompiledMotion:
    """Motion-compiler role. The rule classifier's answer is given as a hint the model may correct."""
    hint = classify_rules(request, spec)
    parts = [{"part_id": p.part_id, "label": p.label, "behaviour": p.behaviour.behaviour if p.behaviour else p.kind}
             for p in spec.parts]
    prompt = (
        "Classify an animation request for a rigged 3D asset. Choose the action class, side, held part and finger "
        "details. Use only part IDs from the list. Do not invent joints.\n"
        f"request: {request!r}\nfamily: {spec.family}\nparts: {json.dumps(parts)}\n"
        f"rule-based guess (correct it if wrong): {hint.model_dump_json()}")
    return client.request(model=model, messages=[{"role": "user", "content": [_text(prompt)]}],
                          response_model=CompiledMotion, max_attempts=2, temperature=0, max_tokens=400)


def llm_type_part(client, model: str, *, part_id: str, user_words: str, measurements: dict, family: str,
                  joint_names: list[str], images: list[dict] | None = None) -> TypedPartProposal:
    """Typer role: one part at a time, with its crop, the user's words for it and measured numbers."""
    prompt = (
        "Decide how one part of an animated game asset moves. Behaviours: skin (bends with the body), "
        "rigid_held (prop in a hand: weapon, tool), rigid_mounted (armour or shield fixed to a body joint), "
        "rigid_jointed (own hinge: lid, visor), cloth (cape, robe, banner), rod (whip, rope, chain), spring_chain "
        "(hair, tassel, ear), jiggle (pouch, belly), static. The measurements are authoritative.\n"
        f"part: {part_id}\nuser words: {user_words!r}\nfamily: {family}\nmeasurements: {json.dumps(measurements)}\n"
        f"materials: {sorted(MATERIALS)}\njoint names: {joint_names[:120]}")
    content: list[dict[str, Any]] = [_text(prompt), *(images or [])]
    return client.request(model=model, messages=[{"role": "user", "content": content}],
                          response_model=TypedPartProposal, max_attempts=2, temperature=0, max_tokens=300)


def llm_label_branches(client, model: str, *, branches: list[dict], vocabulary: list[str],
                       images: list[dict] | None = None) -> JointLabels:
    """Labeller role: name numbered skeleton branches (Set-of-Mark style overlay in the images)."""
    prompt = ("Name each numbered branch of a discovered skeleton with one vocabulary name. Measurements: length "
              "and direction in body coordinates (+z up, front -y, left +x). Answer 'other' family if unsure.\n"
              f"branches: {json.dumps(branches)}\nvocabulary: {vocabulary[:300]}")
    content: list[dict[str, Any]] = [_text(prompt), *(images or [])]
    return client.request(model=model, messages=[{"role": "user", "content": content}],
                          response_model=JointLabels, max_attempts=2, temperature=0, max_tokens=1200)


def llm_judge(client, model: str, *, request: str, metric_card: dict, images: list[dict]) -> JudgeVerdict:
    """Judge role: semantic questions only; numbers are already decided by code."""
    prompt = ("You see rendered frames of an animated asset: the rest pose first, then the worst measured frames. "
              "Say whether the requested action is recognisable and list visible defects by region and frame. "
              "Do not restate the numbers.\n"
              f"request: {request!r}\nmeasured problems: {json.dumps(metric_card)[:3000]}")
    return client.request(model=model, messages=[{"role": "user", "content": [_text(prompt), *images]}],
                          response_model=JudgeVerdict, max_attempts=2, temperature=0, max_tokens=500)


def metric_card(report, limit: int = 8) -> dict:
    """Compact, model-facing summary of an F3 report."""
    failing = sorted(report.failing(), key=lambda s: -s.severity)[:limit]
    return {"failing": [{"id": s.key(), "worst_frame": s.worst_frame, "value": round(s.worst_value, 5),
                         "threshold": s.threshold, "details": s.details} for s in failing],
            "predicates": [{"id": f"predicate:{p['kind']}", "satisfied": p["satisfied"], "reason": p["reason"],
                            "measurements": p["measurements"]} for p in report.predicates]}


def llm_director(client, model: str, *, images_for: Callable[[Any, Any], list[dict]] | None = None,
                 motion_sources: list[str] | None = None):
    """Director role as a proposer for ``director.run_director``."""
    from .director import DirectorProposal

    def propose(state, report, history):
        spec = state.spec
        parts = []
        for p in spec.parts:
            if p.behaviour is None:
                continue
            numeric = {k: v for k, v in p.behaviour.model_dump().items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            parts.append({"part_id": p.part_id, "behaviour": p.behaviour.behaviour, "properties": numeric})
        groups = sorted({j.group for j in spec.joints if j.group})
        prompt = (
            "You direct repairs of an animated asset. Pick ONE operation that addresses the most severe cited "
            "problem. Cite evidence IDs exactly as given. Never repeat an operation from the history. Bounds: "
            "scale_amplitude factor 0.5-1.5, shift_phase -0.5..0.5 s, smooth window 3-9, move_joint at most 10% "
            "of height and only with evidence. Upstream operations (regenerate_part, resegment, "
            "switch_anatomy_source) are for geometry that cannot be fixed by motion or properties.\n"
            f"metric card: {json.dumps(metric_card(report))}\nparts: {json.dumps(parts)}\ngroups: {groups}\n"
            f"motion sources: {motion_sources or []}\nstate: {json.dumps(state.summary())}\n"
            f"history: {json.dumps(history[-6:])}")
        content: list[dict[str, Any]] = [_text(prompt)]
        if images_for is not None:
            content += images_for(state, report)
        return client.request(model=model, messages=[{"role": "user", "content": content}],
                              response_model=DirectorProposal, max_attempts=2, temperature=0, max_tokens=700)

    return propose
