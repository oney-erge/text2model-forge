"""Transfer a humanoid weapon score before solving it on another measured rig."""

from __future__ import annotations

import re

import numpy as np

from .controls import CHANNELS, check_backend, evaluate
from .motion_score import profile, resolve_beats, sample_program
from .program import Program, SHAPE_PROFILE, key


_HANDED = re.compile(r"\b(left|right)(?=[\s-]*(?:hand(?:ed)?|arm|fist|wrist)\b)", re.IGNORECASE)


def _swing_words(words: str, side: str) -> str:
    """Only localize explicit hand references. Leave directional cues like 'cut left' alone."""
    def replace(match):
        original = match.group()
        if original.isupper():
            return side.upper()
        return side.title() if original.istitle() else side

    # A two-handed instruction has no unique holding-hand reference.
    if len({m.group().lower() for m in _HANDED.finditer(words)}) > 1:
        raise ValueError("ambiguous swing prose mentions both hands, use a single holding hand")
    return _HANDED.sub(replace, words)


def bound_program(program: Program) -> Program:
    """Resolve hand-specific swing words on a separate copy for the compiler or agent."""
    hands = {p.id: p.socket for p in program.parts if p.kind == "rigid_held"}
    data = program.model_dump()
    for phase in data["phases"]:
        if phase["action"] == "swing":
            socket = hands.get(phase["target"])
            if socket in {"hand_l", "hand_r"}:
                phase["words"] = _swing_words(phase["words"], "left" if socket == "hand_l" else "right")
    return Program.model_validate(data)


def roles(program: Program) -> dict[str, str]:
    """Resolve the single-actor reference build contract without guessing from labels."""
    check_backend(program, "reference")
    body = next(part for part in program.parts if part.parent is None)
    if body.kind != "skin":
        raise ValueError("retarget requires a skin root")
    result = {"body": body.id}
    for part in program.parts:
        if part.id == body.id:
            continue
        role = {"rigid_held": "weapon", "cloth": "cloth"}.get(part.kind)
        if role is None or part.parent != body.id:
            raise ValueError(f"unsupported attachment for retargeting: {part.id}")
        if role in result:
            raise ValueError(f"ambiguous {role} role")
        if role == "weapon" and (part.socket not in {"hand_l", "hand_r"} or part.shape not in SHAPE_PROFILE):
            raise ValueError("expected a supported weapon on hand_l or hand_r")
        result[role] = part.id
    if "weapon" not in result:
        raise ValueError("missing held weapon")
    return result


def fingerprint(program: Program) -> str:
    """Hash the actor-relative movement, independent of appearance, IDs and handedness.

    Include every exact authoring key and the resolved library beats. Probe the
    composed directions and poses at knots and between knots so a change to
    interpolation or the order of aim rotations can also change this digest.
    """
    role = {part: name for name, part in roles(program).items()}
    if program.motion is None:
        raise ValueError("the source needs an authored motion declaration")
    resolved = resolve_beats(program)
    # Reference spelling for a holding hand keeps the digest invariant when
    # binding prose to a mirrored actor. Other style and direction words matter.
    phases = [dict(p.model_dump(mode="json"), target=role[p.target],
                   words=_swing_words(p.words, "right") if p.action == "swing" else p.words)
              for p in program.phases]
    knots = {phase: {b.t for b in beats} for phase, beats in resolved.items()}
    tracks = []
    for track in sorted(program.tracks, key=lambda t: (t.phase, role[t.part], t.channel)):
        knots[track.phase].update(t for t, _ in track.keys)
        x = np.array([t for t, _ in track.keys])
        tracks.append(dict(
            track.model_dump(mode="json"), part=role[track.part],
            solver=CHANNELS[track.channel]["solver"],
            midpoints=evaluate(track, (x[:-1] + x[1:]) / 2).round(12).tolist(),
        ))
    schedule, duration = program.motion_phases()
    times = []
    for phase in schedule:
        x = np.array(sorted(knots[phase.name]))
        u = np.sort(np.r_[x, (x[:-1] + x[1:]) / 2])
        times.extend(duration * (phase.start_fraction + u*(phase.end_fraction - phase.start_fraction)))
    samples = sample_program(program, times)
    return key({
        "version": 1, "profile": profile(program), "phases": phases, "tracks": tracks,
        "beats": [b.model_dump(mode="json") for beats in resolved.values() for b in beats],
        "poses": {name: values.round(12).tolist() for name, values in samples.items()},
    })


def retarget(score: Program, target: Program) -> Program:
    """Keep the target's geometry, mounts, materials and reference. Replace its performance."""
    from .weapon_mechanics import LOAD_CLASS

    expected = fingerprint(score)
    source_roles, target_roles = roles(score), roles(target)
    source = next(part for part in score.parts if part.id == source_roles["weapon"])
    weapon = next(part for part in target.parts if part.id == target_roles["weapon"])
    target_profile = profile(target) if target.motion else SHAPE_PROFILE[weapon.shape]
    if profile(score) != target_profile:
        raise ValueError("retarget requires the same effective weapon profile on both supported weapons")
    if LOAD_CLASS.get(source.shape, source.shape) != LOAD_CLASS.get(weapon.shape, weapon.shape):
        raise ValueError("exact retarget requires the same load class, recompile the performance for this tool")
    by_id = {part: name for name, part in source_roles.items()}

    def mapped(part):
        role = by_id[part]
        if role not in target_roles:
            raise ValueError(f"missing target {role} required by the score")
        return target_roles[role]

    data = target.model_dump()
    data.update(
        phases=[dict(p.model_dump(), target=mapped(p.target)) for p in score.phases],
        tracks=[dict(t.model_dump(), part=mapped(t.part)) for t in score.tracks],
        motion=dict(score.motion.model_dump(), part=mapped(score.motion.part)),
    )
    result = Program.model_validate(data)
    if fingerprint(result) != expected:
        raise ValueError("retargeting changed the expanded movement")
    return result
