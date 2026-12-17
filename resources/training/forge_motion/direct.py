"""From a request in everyday words to one animation with every step in order (plan D1, 16 December).

    python -m forge_motion.direct --rig warrior --request "Swing the sword twice, then raise the shield and block." --out OUT [--run RUN]

The motion model understands its own training sentences far better than free ones, and one action at a time. So the request
is first read by the local language model (``read_request``: which actions, in which order, how often, holding what). Each
step then gets a clip that passes its action's rule (``animate``: the library's, or the trained model's with ``--run``,
asked in a sentence it knows), trimmed to the action itself. The steps are turned to face where the last one ended, blended
together, and the whole is checked. A step no source can make is reported, never replaced in silence."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply
from text2model_forge.learn.curation import taxonomy as T
from text2model_forge.learn.synth import v3
from text2model_forge.learn.synth.judge import judge
from text2model_forge.learn.synth.rigs import body_scale

from .animate import animate, library_recipes, library_references
from .deliver import finish_for_delivery

# What each action looks like, in the reader's words.
MEANS = {
    "idle": "stands still, waits, looks around",
    "walk_forward": "moves ahead on foot without running: walks, strolls, sneaks, tiptoes, marches, takes steps",
    "walk_in_place": "makes walking steps but stays on the same spot", "walk_backward": "steps back or walks backward, away from what it faces",
    "run": "runs, sprints, charges", "jog": "jogs", "jump": "jumps, hops, leaps", "turn": "turns or spins around on the spot",
    "strafe": "steps sideways", "crouch": "crouches, ducks", "crawl": "crawls", "attack_strike": "swings, slashes or chops with a weapon",
    "attack_thrust": "stabs or thrusts with a weapon", "block": "blocks or parries, raises a shield", "punch": "punches", "kick": "kicks",
    "throw": "throws something", "dodge": "dodges, rolls out of the way", "shoot_bow": "shoots a bow", "shoot": "fires a gun",
    "cast": "casts a spell", "hit_react": "is hit and flinches or staggers", "fall": "loses balance and falls down", "die": "dies",
    "get_up": "gets up from the ground", "lie": "lies down", "sit": "sits down", "stand_up": "stands up from sitting",
    "wave": "waves hello or goodbye", "gesture": "talks with the hands, points, cheers, nods", "pick_up": "picks something up",
    "climb": "climbs", "swim": "swims", "dance": "dances", "trot": "trots: the pace between a walk and a gallop",
    "gallop": "gallops, runs at full speed on four legs", "bite": "bites, lunges with the mouth", "claw": "claws, swipes",
    "eat": "eats, grazes, drinks", "roar": "roars, howls, barks", "sleep": "sleeps", "fly_flap": "flies, beating its wings",
    "glide": "glides or soars with still wings", "dive": "dives down through the air", "take_off": "leaves the ground and starts to fly",
    "land": "comes down from flying and stands on the ground", "breathe_fire": "breathes fire", "tail_swing": "swings its tail",
    "slither": "slithers, a snake moving along", "strike": "a snake strikes",
}
STAND_IN = {"fall": "die", "jog": "run"}                # when no source has the action: the nearest one that shows it
LOOPS = {"idle", "walk_forward", "walk_in_place", "walk_backward", "run", "jog", "strafe", "crawl", "swim", "dance", "trot", "gallop",
         "fly_flap", "glide", "slither", "eat", "sleep"}
LOOP_S = {"idle": 1.2, "sleep": 3.0, "dance": 4.0}     # how long one pass of a repeating action lasts (others 2 s)
MODEL_TRIES = 8                                        # a known sentence passes on about 6 tries in 10


@dataclass
class Step:
    action: str
    times: int = 1
    holding: tuple[str, ...] = field(default_factory=tuple)


def actions_for(family: str) -> list[str]:
    return [name for name, action in T.ACTIONS.items() if family in action.tier and name in MEANS]


def ask_ollama(system: str, user: str, schema: dict, *, model: str = "qwen3.5:9b", url: str = "http://127.0.0.1:11434",
               cpu: bool = False) -> dict:
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_ctx": 4096, **({"num_gpu": 0} if cpu else {})}}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return json.loads(json.loads(reply.read())["message"]["content"])


def read_request(text: str, family: str, *, holding: tuple[str, ...] = (), ask: Callable[[str, str, dict], dict] = ask_ollama) -> list[Step]:
    """The request's actions, in order. ``holding``: what the character is known to carry, added to what the request names."""
    known = actions_for(family)
    items = ["sword", "shield", "axe", "spear", "staff", "bow", "dagger", "pistol", "rifle"]
    schema = {"type": "object", "required": ["holding", "steps"], "properties": {
        "holding": {"type": "array", "items": {"type": "string", "enum": items}},
        "steps": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "object", "required": ["action", "times"], "properties": {
            "action": {"type": "string", "enum": known}, "times": {"type": "integer", "minimum": 1, "maximum": 5}}}}}}
    system = ("You direct an animator. Turn the request into the actions to animate, in the order they happen. Choose only from this list:\n"
              + "\n".join(f"- {name}: {MEANS[name]}" for name in known)
              + "\nOne movement is one step; a request with several movements has several steps, and one movement described in several words is "
                "one step. Add nothing that was not asked for. "
                "'holding' lists the items the character has in hand. Answer with JSON.")
    answer = ask(system, f"Body: {family}. Request: {text}", schema)
    held = tuple(dict.fromkeys([*holding, *answer.get("holding", [])]))
    steps = [Step(s["action"], max(1, int(s.get("times", 1))), held) for s in answer["steps"] if s["action"] in known]
    if not steps:
        raise ValueError(f"no action found in {text!r}")
    return steps


def known_sentence(family: str, action: str) -> str:
    """The sentence the motion model learned for the action."""
    moves = T.ACTIONS[action].locomotion
    return T.caption(family, action, direction="" if action == "walk_backward" or not moves else "forward")


def recipes_holding(family: str, action: str, holding: tuple[str, ...]) -> list:
    """The library's recipes for the action, those made with exactly what the character holds first."""
    everything = [r for r in v3.RECIPES.get(family, {}).values() if r.action == action and not r.bodies and not r.persona_any_body]
    names = {"greataxe": "axe"}
    held = set(holding)

    def rank(recipe) -> tuple:
        has = {names.get(item[0], item[0]) for item in recipe.props}
        return (-len(has & held), len(has - held), recipe.style != "neutral")

    fitting = sorted((r for r in everything if held and {names.get(i[0], i[0]) for i in r.props} & held), key=rank)
    return fitting + [r for r in library_recipes(family, action) if r not in fitting]


def active_part(spec: ArticulationSpec, clip: MotionClip, *, margin_s: float = 0.15, quiet: float = 0.12) -> MotionClip:
    """The clip without the standing still before and after its action: frames where a joint moves against the hips (or the hips
    move) at more than ``quiet`` of the clip's fastest, and a little around them."""
    world = clip_world(spec, clip)[..., :3, 3] / body_scale(spec)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    speed = np.linalg.norm(np.diff(world - world[:, [root]], axis=0), axis=2).max(axis=1) + np.linalg.norm(np.diff(world[:, root], axis=0), axis=1)
    speed = np.convolve(speed, np.ones(5) / 5, mode="same")
    busy = np.flatnonzero(speed > quiet * max(float(speed.max()), 1e-9))
    if not len(busy):
        return clip
    margin = round(margin_s * clip.fps)
    return cut(clip, max(0, int(busy[0]) - margin), min(clip.frames, int(busy[-1]) + 2 + margin))


def cut(clip: MotionClip, start: int, stop: int) -> MotionClip:
    return MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[start:stop].copy(),
                      root_translation=clip.root_translation[start:stop].copy(), name=clip.name, source=clip.source, licence=clip.licence)


def facing(spec: ArticulationSpec, clip: MotionClip, frame: int) -> float:
    """Heading of the body (radians about z, 0 = -y) at a frame, from its hips' rotation."""
    from text2model_forge.articulation.motion import quat_to_matrix

    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    x, y, _ = quat_to_matrix(clip.rotations[frame, root]) @ np.array([0.0, -1.0, 0.0])
    return float(np.arctan2(x, -y))


def turned(spec: ArticulationSpec, clip: MotionClip, angle: float) -> MotionClip:
    """The whole clip turned about the vertical through where the body starts."""
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    out = cut(clip, 0, clip.frames)
    spin = axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (clip.frames, 1)), np.full(clip.frames, angle))
    out.rotations[:, root] = quat_multiply(spin, clip.rotations[:, root])
    c, s = np.cos(angle), np.sin(angle)
    start = clip.root_translation[0, :2]
    out.root_translation[:, :2] = (clip.root_translation[:, :2] - start) @ np.array([[c, s], [-s, c]]) + start
    return out


def join(spec: ArticulationSpec, parts: list[MotionClip], *, fade_s: float = 0.25) -> MotionClip:
    """One clip: each part faces the way the last one ended and starts where it stopped, the poses blended."""
    whole = parts[0]
    for part in parts[1:]:
        whole = v3.chain(whole, turned(spec, part, facing(spec, whole, -1) - facing(spec, part, 0)), fade_s)
    return whole


def direct(spec: ArticulationSpec, steps: list[Step], *, sample=None, references: dict | None = None, seed: int = 0,
           prefer: str = "library") -> dict[str, Any]:
    """The joined clip and what happened at each step. ``sample(spec, sentence, seed)`` is the trained model; ``prefer`` names
    the source asked first ("library" or "model")."""
    family = spec.family
    references = references if references is not None else library_references(family)
    rng = np.random.default_rng(seed)
    parts, record, on_rig = [], [], {}

    def from_library(action: str, holding: tuple[str, ...]):
        for recipe in recipes_holding(family, action, holding):
            for _ in range(3):
                try:
                    clip, params = v3.make_variant(recipe, references, spec, family, rng, on_rig, allow_mirror=False)
                    ok, _, _ = v3.accept(recipe, spec, clip, family, params)
                except Exception:  # noqa: BLE001  (a reference this rig cannot take: the next one)
                    break
                if ok:
                    return clip, {"source": "library", "recipe": recipe.key}
        return None, {}

    def from_model(action: str, _: tuple[str, ...]):
        if sample is None:
            return None, {}
        got = animate(spec, family, action, known_sentence(family, action), sample=sample, seeds=tuple(range(1, MODEL_TRIES + 1)),
                      character=False, finish=finish_for_delivery, use_library=False)
        return got["clip"], {"source": "model", "seed": got.get("seed"), "tries": len({t.get("seed") for t in got["tried"]})}

    sources = [from_library, from_model] if prefer == "library" else [from_model, from_library]
    for step in steps:
        clip, how = None, {}
        for action in (step.action, STAND_IN.get(step.action)):
            for source in sources if action else ():
                clip, how = source(action, step.holding)
                if clip is not None:
                    break
            if clip is not None:
                how["shows"] = action
                break
        if clip is None:
            record.append({"action": step.action, "times": step.times, "made": False})
            continue
        if step.action in LOOPS:
            part = cut(clip, 0, min(clip.frames, round(LOOP_S.get(step.action, 2.0) * step.times * clip.fps)))
            repeats = [part]
        else:
            part = active_part(spec, clip)
            repeats = [part] * step.times
        record.append({"action": step.action, "times": step.times, "made": True, "seconds": round(sum(p.frames for p in repeats) / clip.fps, 2), **how})
        parts += repeats
    if not parts:
        return {"clip": None, "steps": record, "complete": False, "checks": {}}
    clip = join(spec, parts)
    verdict = judge(spec, clip, action=steps[0].action, in_place=False)
    checks = {k: bool(verdict.checks.get(k, True)) for k in ("no_glitch", "smooth", "no_penetration")}
    return {"clip": clip, "steps": record, "complete": all(r["made"] for r in record), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.direct", description=__doc__.split("\n\n")[0])
    parser.add_argument("--rig", required=True, help="a frozen exam rig's id, a spec JSON or a Blender file")
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holding", default="", help="comma-separated items the character carries (sword,shield)")
    parser.add_argument("--run", type=Path, help="a trained model's run folder")
    parser.add_argument("--prefer", choices=("library", "model"), default="library")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reader-cpu", action="store_true", help="run the language model on the CPU")
    args = parser.parse_args()
    from .make_motion import load_rig, model_sampler

    from text2model_forge.learn.synth.render import contact_sheet, gif

    began = time.monotonic()
    spec = load_rig(args.rig)
    steps = read_request(args.request, spec.family, holding=tuple(i for i in args.holding.split(",") if i),
                         ask=lambda s, u, schema: ask_ollama(s, u, schema, cpu=args.reader_cpu))
    read_s = time.monotonic() - began
    sample = None
    if args.run:
        inner = model_sampler(args.run, args.device)
        sample = lambda s, sentence, seed: inner(s, sentence, seed, "")  # noqa: E731
    result = direct(spec, steps, sample=sample, prefer=args.prefer)
    args.out.mkdir(parents=True, exist_ok=True)
    clip = result.pop("clip")
    if clip is not None:
        clip.save(args.out / "motion.npz")
        contact_sheet(spec, clip, args.out / "motion.png", title=args.request)
        gif(spec, clip, args.out / "motion.gif", title=args.request)
        result["seconds_of_motion"] = round(clip.frames / clip.fps, 1)
    result.update(request=args.request, read=[s.__dict__ for s in steps], reading_s=round(read_s, 1), total_s=round(time.monotonic() - began, 1))
    (args.out / "motion.json").write_text(json.dumps(result, indent=1, default=list), encoding="utf-8")
    print(json.dumps(result, default=list))


if __name__ == "__main__":
    main()
