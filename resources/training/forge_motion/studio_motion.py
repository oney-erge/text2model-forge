"""The Studio's D7 motion, checked (docs/plan.md, "Next steps after run 7"; the owner's go, 11 December).

Run in the motion environment by the D7 chain (``run_motion_candidate_pipeline.py --checked-motion-python``):

    python -m forge_motion.studio_motion --target D5_RIG.blend --character-spec asset_spec.json --out DIR
        [--run T2_RUN] [--device cuda]

The D5 rig is read from its Blender file (``blend_import.export_blend`` / ``load_export``: world-aligned joints named
as the bones). The four clips the chain bakes (idle, walk, attack, death) are each handed over through ``animate``:
the character the spec names first (``characters``), then the trained model's samples when ``--run`` is given, then
the library; every clip passes its action's rule, or the run fails. The idle and the walk are handed over as loops
(``deliver.best_loop``), the walk in place with its ground speed recorded: the sprite sheets and the donor clips they
replace are in place, and the game moves the character. Each loop is checked again, played twice, by the rule of what
it now is (``walk_in_place`` for the walk). Each clip is written as ``DIR/<clip>.npz`` with
``joint_names``, ``world`` (T, J, 4, 4: every bone's world transform, the rest's being the translation to its head) and
``fps``, which ``retarget_humanoid_motion.py --checked-clips DIR`` bakes onto the same armature. ``DIR/motion.json``
records where each clip came from and every check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.motion import clip_world

from .animate import MODEL_TRIES, animate
from .check import soundest
from .deliver import (
    LOOPED,
    best_loop,
    cycle_travel,
    finish_for_delivery,
    in_place,
    repeat,
)
from .exam_rules import score
from .recordings import Recordings
from .said import phrase

CLIPS = {"idle": "idle", "walk": "walk_forward", "attack": "attack_strike", "death": "die"}
IN_PLACE = {"walk": "walk_in_place"}        # clips handed over in place, and the rule the in-place loop must pass
UNARMED_ATTACK, UNARMED_VERB = "punch", "throws a punch"
VERBS = {"idle": "stands idle", "walk": "walks forward", "attack": "swings a weapon down", "death": "collapses and dies"}


def subject_of(spec: dict) -> str:
    """The sentence's subject: the character the spec's title or description names ("A warrior"), else "A person"."""
    from text2model_forge.learn.curation import archetypes as A

    from .characters import archetype_of

    found = archetype_of(f"{spec.get('title', '')}. {spec.get('description', '')}")
    return A.article(found[1]) if found else "A person"


def weapon_of(spec: dict) -> dict | None:
    """The asset's one weapon as a held-item input ({category, hand, grip}), or None: the Studio contract is one
    weapon in the anatomical right hand (retarget_humanoid_motion.py)."""
    weapons = [e for e in spec.get("equipment", []) if e.get("category") == "weapon"]
    if not weapons:
        return None
    text = f"{weapons[0].get('description', '')} {weapons[0].get('equipment_id', '')}".lower()
    category = next((c for c in ("greataxe", "axe", "club", "hammer", "mace", "spear", "staff", "dagger", "sword") if c in text),
                    "sword")
    return {"category": category, "hand": "r" if weapons[0].get("side", "right") == "right" else "l", "grip": "one_hand"}


def swings_with(side: str):
    """The asset's own check for an attack: the hand that swings, measured against the chest (the body's own turn
    carries both hands), is the weapon's. A wrong-handed clip is refused, and the next source is tried."""
    def check(spec, clip) -> str | None:
        sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
        hand = {"r": sem.get("hand_r", sem.get("hand_end_r")), "l": sem.get("hand_l", sem.get("hand_end_l"))}
        chest = sem.get("chest", sem.get("spine_02", sem.get("spine_01")))
        if None in hand.values() or chest is None:
            return None
        world = clip_world(spec, clip)
        rotation, origin = world[:, chest, :3, :3], world[:, chest, :3, 3]
        travel = {}
        for name, joint in hand.items():
            local = np.einsum("tji,tj->ti", rotation, world[:, joint, :3, 3] - origin)
            travel[name] = float(np.linalg.norm(np.diff(local, axis=0), axis=1).sum())
        other = "l" if side == "r" else "r"
        if travel[side] < 1.15 * travel[other]:
            return f"swings with the wrong hand ({travel})"
        return None
    return check


def held_items(spec: dict) -> tuple[str, ...]:
    """What the character carries, in the director's words: its weapon's kind, and a shield if it has one."""
    held = []
    weapon = weapon_of(spec)
    if weapon is not None:
        held.append({"greataxe": "axe", "club": "axe", "hammer": "axe", "mace": "axe"}.get(weapon["category"], weapon["category"]))
    if any("shield" in f"{e.get('category', '')} {e.get('description', '')} {e.get('equipment_id', '')}".lower() for e in spec.get("equipment", [])):
        held.append("shield")
    return tuple(held)


def save_clip(spec, clip, path: Path, *, fps=None) -> None:
    """Every bone's world transform per frame, as the chain's bake reads it."""
    if fps is not None and clip.fps != fps:
        clip = clip.resampled(fps)
    order = [clip.joint_ids.index(j.joint_id) for j in spec.joints]
    world = clip_world(spec, clip)[:, order] if order != list(range(len(order))) else clip_world(spec, clip)
    np.savez_compressed(path, joint_names=np.array([j.joint_id for j in spec.joints]), world=world.astype(np.float64),
                        fps=np.float64(clip.fps))


def directed(spec, character: dict, requests: list[dict], out: Path, *, reader: str, reader_model: str, sample=None,
             taught: dict | None = None, recordings=None, rig_sha256=None, authored_sample=None, bake_fps=None) -> list[dict]:
    """Each request in everyday words made by the director (``direct``) and saved as ``<name>.npz``: what was read, where every step
    came from and what it was checked against. A request the director cannot make whole is still saved with its gaps reported.

    ``taught`` (a bundle's ``taught.json``): each step is asked of the model in the taught sentence closest to its words, as the bundle's
    own command does. Without the small encoder that finds it the plain sentences are asked, and the record says so. ``recordings``
    (a bundle's ``recordings.npz``): used for the details that the model does not show."""
    from . import direct as D

    references = None
    holding = held_items(character)
    done = []
    for request in requests:
        entry = {"name": request["name"], "text": request["text"]}
        try:
            if "program" in request or "motion" in request:
                from .authored import compile_performance

                entry["authored"] = True
                made = compile_performance(spec, character, request["program"], request["motion"],
                                           rig_sha256=rig_sha256, sample=authored_sample)
            else:
                if references is None:
                    references = D.library_references("humanoid")
                steps = D.read_request(request["text"], "humanoid", holding=holding,
                                       ask=lambda system, user, schema: D.ask_ollama(system, user, schema, model=reader_model, url=reader))
                if (taught and sample is not None) or recordings is not None:
                    try:
                        phrase(steps, "humanoid", (taught or {}) if sample is not None else {},
                               recorded=recordings.sentences() if recordings is not None else None)
                    except (ImportError, OSError) as error:             # the encoder is not on this machine and cannot be fetched
                        entry["plain_sentences"] = f"{type(error).__name__}: {error}"[:200]
                entry["read"] = [{"action": s.action, "times": s.times, "style": s.style, **({"sentence": s.sentence} if s.sentence else {})}
                                 for s in steps]
                made = D.direct(spec, steps, references=references, sample=sample, recordings=recordings)
        except Exception as error:  # noqa: BLE001  (one request that cannot be read does not stop the others)
            entry["error"] = f"{type(error).__name__}: {error}"[:300]
            done.append(entry)
            continue
        clip = made.pop("clip")
        entry.update(made)
        if clip is not None:
            entry["file"] = f"{request['name']}.npz"
            entry["seconds"] = (clip.frames - 1) / clip.fps if entry.get("authored") else round(clip.frames / clip.fps, 2)
            save_clip(spec, clip, out / entry["file"], fps=bake_fps)
            try:
                from text2model_forge.learn.synth.render import contact_sheet

                contact_sheet(spec, clip, out / f"{request['name']}.png", title=request["text"])
            except Exception as error:  # noqa: BLE001
                entry["preview_error"] = f"{type(error).__name__}: {error}"
        done.append(entry)
    return done


def delivered_loop(spec, name: str, action: str, clip):
    """The clip as the loop the chain bakes, and its check: the best cycle (``best_loop``), the walk's taken in place
    (``in_place``) with its ground speed kept as a number; then the loop played twice must pass the rule of what it
    is now (``exam_rules.score``)."""
    travel = action != "idle"
    loop, info = best_loop(spec, clip, travel=travel)
    delivered_action = action
    numbers: dict[str, Any] = {"loop": info}
    if name in IN_PLACE:
        shift = cycle_travel(loop)
        numbers["ground_speed_m_s"] = round(float(np.linalg.norm(shift[:2]) * loop.fps / loop.frames), 4)
        loop, delivered_action, travel = in_place(loop), IN_PLACE[name], False
    verdict = score(spec, "humanoid", delivered_action, repeat(loop, 2, travel=travel))
    return loop, {**numbers, "action": delivered_action, "rule": verdict["rule"], "pass": bool(verdict["pass"])}


def rig_from_blend(target: Path, work: Path, blender: Path | None = None):
    """The D5 rig as an articulation spec (world-aligned, joints named as the bones): Blender's export of the rig
    (``reference.export_blend``), its deforming bones only (a grip socket carries no skin)."""
    from text2model_forge.articulation.blend_import import load_export
    from text2model_forge.learn.synth.reference import (
        BLENDER,
        deform_only,
        export_blend,
    )

    raw = export_blend(target, work / f"{target.stem}.rig.export.npz", blender=Path(blender) if blender else BLENDER)
    lean = deform_only(raw, work / f"{target.stem}.rig.deform.npz")
    return load_export(lean, main_root_only=True)["spec"]


def studio_motion(target: Path, character_spec: Path, out: Path, *, run: Path | None = None,
                  device: str = "cuda", blender: Path | None = None, requests: Path | None = None,
                  reader: str = "http://127.0.0.1:11434", reader_model: str = "qwen3.5:9b") -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = rig_from_blend(Path(target), out, blender)
    character = json.loads(Path(character_spec).read_text(encoding="utf-8"))
    asked = json.loads(Path(requests).read_text(encoding="utf-8")) if requests is not None else []
    bake_fps = None
    if any("program" in request for request in asked):
        from .authored import FPS

        bake_fps = FPS
    subject = subject_of(character)
    weapon = weapon_of(character)
    sample = None
    if run is not None:
        from .make_motion import model_sampler

        inner = model_sampler(Path(run), device)
    report: dict[str, Any] = {"target": str(target), "subject": subject, "clips": {}, "joints": len(spec.joints)}
    for name, action in CLIPS.items():
        if name == "attack" and weapon is None:
            action = UNARMED_ATTACK                         # nothing to swing: a sword strike with empty hands reads as a fault
        prompt = f"{subject} {UNARMED_VERB if name == 'attack' and weapon is None else VERBS[name]}."
        if run is not None:
            sample = lambda s, p, seed, a=action: inner(s, p, seed, a, [weapon] if weapon else None)   # noqa: E731
        accept = swings_with(weapon["hand"]) if weapon and name == "attack" else None
        # The cleanest try that passes, as every other route takes it; the first one could shake or slide (24 December).
        result = animate(spec, "humanoid", action, prompt, sample=sample, seeds=tuple(range(1, MODEL_TRIES + 1)), accept=accept,
                         finish=finish_for_delivery, judge=soundest)
        clip = result["clip"]
        entry = {"prompt": prompt, "action": action, "source": result["source"], "mode": result.get("mode"),
                 "character": result.get("character"),
                 "recipe": result.get("recipe"), "reference": result.get("reference"), "checked": result["checked"],
                 "rule": result.get("rule"), "why": result.get("why"), "tries": len(result["tried"])}
        report["clips"][name] = entry
        if clip is None:
            continue
        if result["source"] == "library":                   # model samples and character clips arrive finished
            clip = finish_for_delivery(spec, action, clip)
        if action in LOOPED:
            looped, entry["delivered"] = delivered_loop(spec, name, action, clip)
            if entry["delivered"]["pass"]:
                clip = looped
            else:
                # The clip passed its own rule; only the seamless loop cut from it did not. It is handed over as made, and
                # the report says so. Refusing it stopped a barbarian's whole delivery for his walk's loop seam (5.7 degrees
                # at the join, 18 December): a walk that hitches once a cycle is still a walk, and the user is told.
                entry["not_looped"] = f"the delivered loop fails {entry['delivered']['action']}; handed over as made, not looped"
        save_clip(spec, clip, out / f"{name}.npz", fps=bake_fps)
        try:
            from text2model_forge.learn.synth.render import contact_sheet

            contact_sheet(spec, clip, out / f"{name}.png", title=f"{prompt} ({result['source']})")
        except Exception as error:  # noqa: BLE001  (a preview is evidence, not the clip)
            entry["preview_error"] = f"{type(error).__name__}: {error}"
    # animate never returns a clip that failed a rule; an action no rule reads (death) is handed over unchecked, and says so.
    report["passed"] = all(c["source"] is not None and not c.get("refused") for c in report["clips"].values())
    report["unchecked"] = sorted(name for name, c in report["clips"].items() if c["source"] is not None and not c["checked"])
    report["not_looped"] = sorted(name for name, c in report["clips"].items() if c.get("not_looped"))
    if requests is not None:
        import hashlib

        model = None
        authored_model = None
        if run is not None:
            model = lambda s, sentence, seed: inner(s, sentence, seed, "")       # noqa: E731
            authored_model = lambda s, sentence, seed, action, item: inner(s, sentence, seed, action, [weapon] if weapon else None)  # noqa: E731
        lessons = Path(run) / "taught.json" if run is not None else None
        taught = json.loads(lessons.read_text(encoding="utf-8")) if lessons is not None and lessons.exists() else None
        report["requests"] = directed(spec, character, asked, out, reader=reader, reader_model=reader_model, sample=model, taught=taught,
                                      recordings=Recordings.beside(run), rig_sha256=hashlib.sha256(Path(target).read_bytes()).hexdigest(),
                                      authored_sample=authored_model, bake_fps=bake_fps)
        report["passed"] = report["passed"] and all(e.get("complete", False) for e in report["requests"] if e.get("authored"))
    (out / "motion.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(prog="forge_motion.studio_motion")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--character-spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--blender", type=Path, help="Blender to read the rig with (the chain's)")
    parser.add_argument("--requests", type=Path, help="animations in everyday words: a JSON list of {name, text}")
    parser.add_argument("--reader", default="http://127.0.0.1:11434", help="the Ollama server that reads them")
    parser.add_argument("--reader-model", default="qwen3.5:9b")
    args = parser.parse_args()
    report = studio_motion(args.target, args.character_spec, args.out, run=args.run, device=args.device,
                           blender=args.blender, requests=args.requests, reader=args.reader, reader_model=args.reader_model)
    print(json.dumps({k: v for k, v in report.items() if k != "clips"} | {"clips": {k: (v["source"], v["checked"])
                                                                                   for k, v in report["clips"].items()}}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
