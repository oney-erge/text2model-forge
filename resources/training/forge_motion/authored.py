"""Execute the typed Forge phase clock on a checked humanoid rig."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from text2model_forge.articulation.contracts import MotionProgram
from text2model_forge.articulation.motion import MotionClip, quat_slerp
from text2model_forge.asset_language.program import Program

from .animate import animate
from .deliver import finish_for_delivery
from .exam_rules import score

FPS = 60
BODY_ACTIONS = {"walk": "walk_forward", "run": "run", "jump": "jump", "wait": "idle"}


def resolve(program, rig, character):
    """Resolve verbs and equipment IDs from the program before asking a producer."""
    if rig.family != "humanoid":
        raise ValueError("this D7 worker supports humanoid rigs")
    root = next(p.id for p in program.parts if p.parent is None)
    equipment = {e.get("equipment_id"): e for e in character.get("equipment", [])}
    actions = []
    for phase in program.phases:
        if phase.action in BODY_ACTIONS and phase.target == root:
            actions.append((BODY_ACTIONS[phase.action], None))
            continue
        item = equipment.get(phase.target)
        if (
            phase.action == "swing"
            and item
            and item.get("category") == "weapon"
            and item.get("rigid")
        ):
            actions.append(("attack_strike", item))
        elif (
            phase.action == "raise"
            and item
            and item.get("category") == "shield"
            and item.get("rigid")
        ):
            actions.append(("block", item))
        else:
            raise ValueError(
                f"unsupported or unbound phase {phase.id} ({phase.action} on {phase.target})"
            )
    return actions


def _timed(clip, frames):
    if clip.frames < 2 or frames < 1:
        raise ValueError("phase must have two or more sampled poses")
    duration = frames / FPS
    candidate = replace(clip, fps=(clip.frames - 1) / duration).resampled(FPS)
    if candidate.frames != frames + 1:
        raise ValueError("failed to realize the exact sampled phase clock")
    return candidate


def _connect(spec, before, part):
    """Blend into the next phase inside its own clock, keeping the shared boundary pose."""
    from .direct import facing, turned

    incoming = turned(spec, part, facing(spec, before, -1) - facing(spec, part, 0))
    roots = incoming.root_translation.copy()
    roots[:, :2] += before.root_translation[-1, :2] - roots[0, :2]
    rotations = incoming.rotations.copy()
    count = min(round(0.2 * FPS) + 1, incoming.frames)
    u = np.linspace(0.0, 1.0, count)
    smooth = u * u * (3.0 - 2.0 * u)
    rotations[:count] = quat_slerp(
        np.broadcast_to(before.rotations[-1], rotations[:count].shape),
        rotations[:count],
        smooth[:, None, None],
    )
    roots[:count, 2] += (1.0 - smooth) * (before.root_translation[-1, 2] - roots[0, 2])
    return replace(incoming, rotations=rotations, root_translation=roots)


def compile_performance(
    spec, character, program, motion, *, rig_sha256, produce=animate, sample=None
):
    """Return a sequence only when the exact typed actions survive timing and joining."""
    from .direct import known_sentence, style_of
    from .studio_motion import swings_with

    program = Program.model_validate(program)
    motion = MotionProgram.model_validate(motion)
    if motion != program.performance(rig_sha256):
        raise ValueError("typed motion is stale or differs from the authored program")
    actions = resolve(program, spec, character)
    ids = [j.joint_id for j in spec.joints]
    parts, records = [], []
    cumulative = 0
    for phase, (action, item) in zip(motion.phases, actions):
        intent = phase.intent
        end = round(phase.end_fraction * motion.duration_seconds * FPS)
        frames = end - cumulative
        record = {
            "phase": phase.name,
            **intent.model_dump(mode="json"),
            "action_source": action,
            "start_s": cumulative / FPS,
            "end_s": end / FPS,
            "made": False,
        }
        records.append(record)
        if frames < 1:
            record["error"] = "phase shorter than the output clock"
            break
        if intent.action == "wait":
            part = MotionClip.rest(spec, frames + 1, FPS)
            if parts:
                part.rotations[:] = parts[-1].rotations[-1]
                part.root_translation[:] = parts[-1].root_translation[-1]
            origin = "held pose"
        else:
            accept = None
            options = {}
            if item is not None and action == "attack_strike":
                side = "l" if item.get("side") == "left" else "r"
                accept = swings_with(side)
                # Preserve existing right-handed recipe choices and custom
                # producer signatures. The stock one-hand library is right-sided.
                if produce is animate and side == "l":
                    options["strike_hand"] = side
            if action == "block" and item is not None:
                accept = swings_with("l" if item.get("side") == "left" else "r")
            prompt = known_sentence(spec.family, action, style_of(intent.words))
            model = (
                (
                    lambda s, p, seed, action=action, item=item: sample(
                        s, p, seed, action, item
                    )
                )
                if sample is not None
                else None
            )
            made = produce(
                spec,
                spec.family,
                action,
                prompt,
                sample=model,
                accept=accept,
                finish=finish_for_delivery,
                **options,
            )
            source = made.get("clip")
            record["producer"] = {k: v for k, v in made.items() if k != "clip"}
            if source is None or not made.get("checked"):
                record["error"] = "no checked source for the exact action"
                break
            if source.joint_ids != ids or source.translations is not None:
                record["error"] = (
                    "source has an incompatible joint order or per-joint translations"
                )
                break
            part = _timed(source, frames)
            origin = made["source"]
            if parts:
                part = _connect(spec, parts[-1], part)
            verdict = score(spec, spec.family, action, part)
            record["playback_rule"] = verdict["rule"]
            record["playback_pass"] = verdict["pass"]
            if verdict["pass"] is not True or (accept and accept(spec, part)):
                record["error"] = "timed or joined phase failed its action check"
                break
        parts.append(part)
        record.update(made=True, source=origin, samples=part.frames)
        cumulative = end
    if len(parts) != len(actions):
        return {
            "clip": None,
            "complete": False,
            "phases": records,
            "revision": program.revision,
        }
    clip = MotionClip(
        FPS,
        ids,
        np.concatenate(
            [p.rotations if i == 0 else p.rotations[1:] for i, p in enumerate(parts)]
        ),
        np.concatenate(
            [
                p.root_translation if i == 0 else p.root_translation[1:]
                for i, p in enumerate(parts)
            ]
        ),
        name=program.asset,
        source="authored phases",
    )
    from text2model_forge.learn.synth.judge import judge

    checks = judge(spec, clip, action=actions[0][0], in_place=False).checks
    physical = {
        key: bool(checks.get(key, False)) for key in ("no_glitch", "no_penetration")
    }
    passed = all(physical.values())
    return {
        "clip": clip if passed else None,
        "complete": passed,
        "checks": physical,
        "phases": records,
        "revision": program.revision,
        "seconds": (clip.frames - 1) / FPS,
        "clock_error_s": abs((clip.frames - 1) / FPS - motion.duration_seconds),
    }
