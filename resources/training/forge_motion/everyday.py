"""Forty everyday requests, end to end (plan D3): a warrior with sword and shield, a person, and five on an animal. Each is
read by the language model, made by the director (``direct``) and checked; the owner watches ten.

A request passes when the reading has the expected actions in the expected order (and counts, where the words give one),
every step was made, and the joined clip has no glitch, no jerk its parts lack and no foot through the floor. Whether it
looks natural is the owner's call on the ten he watches. The gate is 32 of 40.

    python -m forge_motion.everyday --out DIR [--warrior RIG] [--only 1,5] [--run RUN]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import direct as D

GATE = 32
WARRIOR_RIG = "C:/Users/oneye/t2mf-native/train/director-trial/e2e/checked/rigged_candidate.rig.deform.npz"   # the armed goblin
PERSON_RIG = "quaternius-ual-mannequin"
ANIMAL_RIG = "template-quadruped"
HOLDING = {"warrior": ("sword", "shield"), "person": (), "animal": ()}

STRIKE, FALL, UP = {"attack_strike"}, {"fall", "die"}, {"get_up", "stand_up"}


@dataclass(frozen=True)
class Request:
    who: str                                   # warrior, person or animal
    text: str
    expect: tuple[tuple[frozenset[str], int | None], ...]     # per step: the actions that read it right, and its count if said


def R(who: str, text: str, *steps) -> Request:
    """``steps``: an action, a set of actions, or (either, times)."""
    out = []
    for step in steps:
        actions, times = (step if isinstance(step, tuple) else (step, None))
        out.append((frozenset({actions} if isinstance(actions, str) else actions), times))
    return Request(who, text, tuple(out))


REQUESTS: list[Request] = [
    R("warrior", "Swing the sword twice, then raise the shield and block.", (STRIKE, 2), "block"),
    R("warrior", "Jump up, land, and slash with the sword.", "jump", STRIKE),
    R("warrior", "Sneak forward, then stab with the sword.", "walk_forward", {"attack_thrust", "attack_strike"}),
    R("warrior", "Block an attack, then strike back.", "block", STRIKE),
    R("warrior", "Get hit, fall down, then get back up.", "hit_react", FALL, UP),
    R("warrior", "Run forward, then stop and stand ready.", "run", "idle"),
    R("warrior", "Walk forward, turn around, and walk back.", "walk_forward", "turn", "walk_forward"),
    R("warrior", "Dodge to the side, then thrust the sword.", {"dodge", "strafe"}, "attack_thrust"),
    R("warrior", "Stand guard, then swing the sword three times.", "idle", (STRIKE, 3)),
    R("warrior", "Kick, then swing the sword.", "kick", STRIKE),
    R("warrior", "Raise the shield and walk backward.", "block", "walk_backward"),
    R("warrior", "Charge forward and slash.", "run", STRIKE),
    R("warrior", "Take a hit and die.", "hit_react", "die"),
    R("warrior", "Crouch down, then jump and strike.", "crouch", "jump", STRIKE),
    R("warrior", "Wave to a friend, then walk away.", "wave", "walk_forward"),
    R("warrior", "Strafe to the left, then block.", "strafe", "block"),
    R("warrior", "Swing the sword, step back, and raise the shield.", STRIKE, "walk_backward", "block"),
    R("person", "Walk forward, then wave.", "walk_forward", "wave"),
    R("person", "Run, jump, and keep running.", "run", "jump", "run"),
    R("person", "Sit down, then stand up.", "sit", UP),
    R("person", "Pick something up from the floor and throw it.", "pick_up", "throw"),
    R("person", "Punch twice, then kick.", ("punch", 2), "kick"),
    R("person", "Lie down on the ground.", "lie"),
    R("person", "Get up from the ground and walk away.", UP, "walk_forward"),
    R("person", "Dance for a while.", "dance"),
    R("person", "Tiptoe forward quietly.", "walk_forward"),
    R("person", "Climb up, then jump down.", "climb", "jump"),
    R("person", "Crawl forward, then stand up.", "crawl", UP),
    R("person", "Turn around and wave.", "turn", "wave"),
    R("person", "Throw a punch, get hit, and fall over.", "punch", "hit_react", FALL),
    R("person", "Walk backward slowly.", "walk_backward"),
    R("person", "Jump three times.", ("jump", 3)),
    R("person", "Swim forward.", "swim"),
    R("person", "Cast a spell, then step back.", "cast", "walk_backward"),
    R("person", "Walk proudly, then sit down.", "walk_forward", "sit"),
    R("animal", "Walk forward, then sit.", "walk_forward", "sit"),
    R("animal", "Trot, then break into a gallop.", "trot", "gallop"),
    R("animal", "Growl, then bite.", "roar", "bite"),
    R("animal", "Lie down and sleep.", "lie", "sleep"),
    R("animal", "Jump, then eat from the ground.", "jump", "eat"),
]


def read_right(request: Request, steps: list[D.Step]) -> bool:
    """The expected actions in the expected order, with the count where the words give one."""
    return len(steps) == len(request.expect) and all(
        step.action in actions and (times is None or step.times == times) for step, (actions, times) in zip(steps, request.expect))


def judged(request: Request, steps: list[D.Step] | None, result: dict[str, Any] | None) -> dict[str, Any]:
    reading = steps is not None and read_right(request, steps)
    made = bool(result and result.get("complete"))
    checks = (result or {}).get("checks") or {}
    clean = bool(checks) and all(checks.values())
    return {"read_right": reading, "made": made, "clean": clean, "passed": reading and made and clean}


def rig_for(path: str):
    from .make_motion import load_rig

    if path.endswith(".npz"):
        from text2model_forge.articulation.blend_import import load_export

        return load_export(Path(path), main_root_only=True)["spec"]
    return load_rig(path)


def run(out: Path, *, rigs: dict[str, Any], ask: Callable, sample=None, only: set[int] | None = None,
        pictures: bool = True) -> dict[str, Any]:
    from .animate import library_references

    out.mkdir(parents=True, exist_ok=True)
    references = {who: library_references(spec.family) for who, spec in rigs.items()}
    rows = []
    for number, request in enumerate(REQUESTS, 1):
        if only and number not in only:
            continue
        spec, began = rigs[request.who], time.monotonic()
        steps, result, error = None, None, None
        try:
            steps = D.read_request(request.text, spec.family, holding=HOLDING[request.who], ask=ask)
            result = D.direct(spec, steps, sample=sample, references=references[request.who], seed=number)
        except Exception as exc:                                  # recorded, never skipped: a crash is a failed request
            error = f"{type(exc).__name__}: {exc}"
        row = {"number": number, "who": request.who, "text": request.text,
               "expected": [[sorted(a), t] for a, t in request.expect],
               "read": [{"action": s.action, "times": s.times, "style": s.style} for s in steps or []],
               **judged(request, steps, result), "error": error, "seconds": round(time.monotonic() - began, 1)}
        if result is not None:
            clip = result.pop("clip")
            row.update(steps=result["steps"], checks=result["checks"], credits=result.get("credits", []))
            if clip is not None:
                name = f"{number:02d}-{request.who}"
                clip.save(out / f"{name}.npz")
                row["file"] = f"{name}.npz"
                row["motion_s"] = round(clip.frames / clip.fps, 1)
                if pictures:
                    from text2model_forge.learn.synth.render import contact_sheet, gif

                    contact_sheet(spec, clip, out / f"{name}.png", title=request.text)
                    gif(spec, clip, out / f"{name}.gif", title=request.text)
        rows.append(row)
        print(f"{number:2d} {'PASS' if row['passed'] else 'fail'} {request.text} -> "
              f"{[s['action'] + ('x%d' % s['times'] if s['times'] > 1 else '') for s in row['read']]} {error or ''}", flush=True)
    passed = sum(r["passed"] for r in rows)
    report = {"passed": passed, "of": len(rows), "gate": GATE if not only else None,
              "by_who": {who: f"{sum(r['passed'] for r in rows if r['who'] == who)}/{sum(r['who'] == who for r in rows)}"
                         for who in ("warrior", "person", "animal")},
              "read_right": sum(r["read_right"] for r in rows), "made": sum(r["made"] for r in rows),
              "clean": sum(r["clean"] for r in rows), "rows": rows}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=list), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.everyday", description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warrior", default=WARRIOR_RIG, help="the sword-and-shield character's rig (.npz, .blend, spec or exam id)")
    parser.add_argument("--person", default=PERSON_RIG)
    parser.add_argument("--animal", default=ANIMAL_RIG)
    parser.add_argument("--only", default="", help="comma-separated request numbers")
    parser.add_argument("--run", type=Path, help="a trained model's run folder: the director's third source")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-pictures", action="store_true")
    args = parser.parse_args()
    rigs = {"warrior": rig_for(args.warrior), "person": rig_for(args.person), "animal": rig_for(args.animal)}
    sample = None
    if args.run:
        from .make_motion import model_sampler

        inner = model_sampler(args.run, args.device)
        sample = lambda s, sentence, seed: inner(s, sentence, seed, "")  # noqa: E731
    only = {int(n) for n in args.only.split(",") if n.strip()} or None
    report = run(args.out, rigs=rigs, ask=lambda s, u, schema: D.ask_ollama(s, u, schema), sample=sample, only=only,
                 pictures=not args.no_pictures)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()
