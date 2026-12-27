"""Checked motion for a rig from a sentence (docs/plan.md, "Next steps after run 7"; the owner's go, 11 December).

    python -m forge_motion.make_motion --rig warrior --prompt "An ogre walks forward." --out OUT [--run RUN] [--glb]
    python -m forge_motion.make_motion --rig RIG.json --prompt "The warrior swings a sword." --action attack_strike ...

``--rig`` is a frozen exam rig's id (warrior, forge-l1-00, quaternius-ual-mannequin, template-dragon, ...), an
articulation spec JSON, or a Blender file with one armature (exported through Blender). The action is read from the
prompt (``taxonomy.propose_actions``; "in place" makes a walk a walk in place) unless ``--action`` names it. With
``--run`` the trained model is sampled first (needs the motion environment and its GPU); without it, the character
lookup and the library answer. Every clip is handed over only through ``animate``: it passes the action's rule, or it
is not handed over.

Writes ``OUT/<action>.npz`` (the clip on the rig), ``.png`` (contact sheet), ``.gif`` and ``motion.json`` (where the
clip came from and every check it passed or failed). ``--glb`` writes a textured, skinned GLB for the warrior (the
typed asset; another rig's GLB is made by the Studio's motion stage).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip

from .animate import MODEL_TRIES, animate
from .check import soundest
from .deliver import finish_for_delivery


def action_of(prompt: str, family: str) -> str | None:
    """The action a sentence asks for: the taxonomy's keyword reader, "in place" for a walk in place, else a character's
    own verb from the lexicon ("lumbers", "shambles", "creeps": its walk)."""
    from text2model_forge.learn.curation import archetypes as A
    from text2model_forge.learn.curation import taxonomy as T

    found = T.propose_actions(prompt, family)
    if not found:
        text = prompt.lower()
        verbs = sorted(((verb, act) for entry in A.lexicon().values() for act, verb in entry.get("verbs", {}).items()),
                       key=lambda item: -len(item[0]))
        found = [act for verb, act in verbs if re.search(rf"\b{re.escape(verb.lower())}\b", text)][:1]
    if not found:
        return None
    if found[0] == "walk_forward" and re.search(r"\bin place\b|\bon the spot\b", prompt.lower()):
        return "walk_in_place"
    return found[0]


def load_rig(rig: str) -> ArticulationSpec:
    """A frozen exam rig by id, a spec JSON, or a Blender file's armature."""
    from .baseline import load_exam_set
    from .manifest import data_root

    path = Path(rig)
    if path.suffix.lower() == ".json" and path.is_file():
        return ArticulationSpec.model_validate_json(path.read_text(encoding="utf-8"))
    if path.suffix.lower() == ".blend" and path.is_file():
        from text2model_forge.articulation.blend_import import export_blend, load_export

        out = path.with_suffix(".rig.export.npz")
        export_blend(path, out)
        return load_export(out)["spec"]
    _, rigs, _ = load_exam_set(data_root() / "train" / "exam-set-v1")
    if rig not in rigs:
        raise SystemExit(f"--rig {rig!r} is not a spec JSON, a .blend or a frozen exam rig ({', '.join(sorted(rigs))})")
    return ArticulationSpec.model_validate_json(rigs[rig].read_text(encoding="utf-8"))


def model_sampler(run: Path, device: str = "cuda", cfg: float = 3.0):
    """Sample an unmodified clip from a trained T2 run, or from the bundle a release holds (22 December: the product took only a
    training folder with its cache, which nobody but its maker has)."""
    if (Path(run) / "model.safetensors").exists():
        from .portable import Sampler

        bundle = Sampler(Path(run), device)

        def from_bundle(spec: ArticulationSpec, prompt: str, seed: int, action: str = "", props: list[dict] | None = None) -> MotionClip:
            return bundle.sample_batch([dict(spec=spec, prompt=prompt, seed=seed, props=props, loop=False)], cfg)[0]

        return from_bundle
    from .core_body import sample_clips
    from .train import load_generator

    model, meta, stats, path = load_generator(run, "best", device)
    cache: dict = {}

    def sample(spec: ArticulationSpec, prompt: str, seed: int, action: str = "", props: list[dict] | None = None) -> MotionClip:
        clip, = sample_clips(model, meta, stats, [dict(spec=spec, prompt=prompt, seed=seed, props=props, loop=False)],
                             source=f"forge-t2:{run.name}/{path.name}", frames=120, cfg=cfg, device=device, text_cache=cache)
        return clip

    return sample


def make_motion(spec: ArticulationSpec, prompt: str, out: Path, *, action: str | None = None, run: Path | None = None,
                device: str = "cuda", seeds: tuple[int, ...] = tuple(range(1, MODEL_TRIES + 1)), glb: bool = False) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    family = spec.family
    action = action or action_of(prompt, family)
    if action is None:
        raise SystemExit(f"no action read from {prompt!r}; name one with --action")
    sample = None
    if run is not None:
        inner = model_sampler(Path(run), device)
        sample = lambda s, p, seed: inner(s, p, seed, action)          # noqa: E731
    started = time.monotonic()
    result = animate(spec, family, action, prompt, sample=sample, seeds=seeds, finish=finish_for_delivery, judge=soundest)
    record = {"prompt": prompt, "family": family, "action": action, "source": result["source"],
              "mode": result.get("mode"),
              "character": result.get("character"), "recipe": result.get("recipe"), "reference": result.get("reference"),
              "checked": result["checked"], "rule": result.get("rule"), "why": result.get("why"),
              "tried": result["tried"], "seconds": round(time.monotonic() - started, 1)}
    clip = result["clip"]
    if clip is not None:
        from text2model_forge.learn.synth.render import contact_sheet, gif

        np.savez_compressed(out / f"{action}.npz", rotations=clip.rotations.astype(np.float32),
                            root_translation=clip.root_translation.astype(np.float32), fps=np.float32(clip.fps),
                            joint_ids=np.array(clip.joint_ids), spec_json=np.array(spec.model_dump_json()))
        contact_sheet(spec, clip, out / f"{action}.png", title=f"{prompt} ({result['source']})")
        gif(spec, clip, out / f"{action}.gif", title=prompt)
        record["files"] = [f"{action}.npz", f"{action}.png", f"{action}.gif"]
        if glb:
            from .deliver import export_glb, warrior_asset

            asset = warrior_asset()
            record["glb"] = export_glb(asset, clip, out / f"{action}.glb", action)
    (out / "motion.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.make_motion", description=__doc__.split("\n\n")[0])
    parser.add_argument("--rig", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--action")
    parser.add_argument("--run", type=Path, help="a trained T2 run folder (its best checkpoint); omit for lookup and library")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", default=",".join(str(n) for n in range(1, MODEL_TRIES + 1)))
    parser.add_argument("--glb", action="store_true", help="also write a textured GLB (the warrior only)")
    args = parser.parse_args()
    record = make_motion(load_rig(args.rig), args.prompt, args.out, action=args.action, run=args.run, device=args.device,
                         seeds=tuple(int(s) for s in args.seeds.split(",")), glb=args.glb)
    print(json.dumps({k: v for k, v in record.items() if k != "tried"}, indent=1, default=str))


if __name__ == "__main__":
    main()
