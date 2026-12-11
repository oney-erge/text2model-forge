"""The Studio's D7 motion, checked (docs/plan.md, "Next steps after run 7"; the owner's go, 11 December).

Run in the motion environment by the D7 chain (``run_motion_candidate_pipeline.py --checked-motion-python``):

    python -m forge_motion.studio_motion --target D5_RIG.blend --character-spec asset_spec.json --out DIR
        [--run T2_RUN] [--device cuda]

The D5 rig is read from its Blender file (``blend_import.export_blend`` / ``load_export``: world-aligned joints named
as the bones). The four clips the chain bakes (idle, walk, attack, death) are each handed over through ``animate``:
the character the spec names first (``characters``), then the trained model's samples when ``--run`` is given, then
the library; every clip passes its action's rule, or the run fails. Each clip is written as ``DIR/<clip>.npz`` with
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

from .animate import animate
from .deliver import finish_for_delivery

CLIPS = {"idle": "idle", "walk": "walk_forward", "attack": "attack_strike", "death": "die"}
VERBS = {"idle": "stands idle", "walk": "walks forward", "attack": "swings a weapon down", "death": "collapses and dies"}


def subject_of(spec: dict) -> str:
    """The sentence's subject: the character the spec's title or description names ("A warrior"), else "A person"."""
    from text2model_forge.learn.curation import archetypes as A

    from .characters import archetype_of

    found = archetype_of(f"{spec.get('title', '')}. {spec.get('description', '')}")
    return A.article(found[1]) if found else "A person"


def rig_from_blend(target: Path, work: Path):
    """The D5 rig as an articulation spec (world-aligned, joints named as the bones)."""
    from text2model_forge.articulation.blend_import import export_blend, load_export

    raw = export_blend(target, work / f"{target.stem}.rig.export.npz")
    return load_export(raw, main_root_only=True)["spec"]


def studio_motion(target: Path, character_spec: Path, out: Path, *, run: Path | None = None,
                  device: str = "cuda") -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = rig_from_blend(Path(target), out)
    character = json.loads(Path(character_spec).read_text(encoding="utf-8"))
    subject = subject_of(character)
    sample = None
    if run is not None:
        from .make_motion import model_sampler

        inner = model_sampler(Path(run), device)
    report: dict[str, Any] = {"target": str(target), "subject": subject, "clips": {}, "joints": len(spec.joints)}
    for name, action in CLIPS.items():
        prompt = f"{subject} {VERBS[name]}."
        if run is not None:
            sample = lambda s, p, seed, a=action: inner(s, p, seed, a)        # noqa: E731
        result = animate(spec, "humanoid", action, prompt, sample=sample)
        clip = result["clip"]
        entry = {"prompt": prompt, "action": action, "source": result["source"], "character": result.get("character"),
                 "recipe": result.get("recipe"), "reference": result.get("reference"), "checked": result["checked"],
                 "rule": result.get("rule"), "why": result.get("why"), "tries": len(result["tried"])}
        report["clips"][name] = entry
        if clip is None:
            continue
        if result["source"] == "library":                   # model samples and character clips arrive finished
            clip = finish_for_delivery(spec, action, clip)
        order = [clip.joint_ids.index(j.joint_id) for j in spec.joints]
        world = clip_world(spec, clip)[:, order] if order != list(range(len(order))) else clip_world(spec, clip)
        np.savez_compressed(out / f"{name}.npz", joint_names=np.array([j.joint_id for j in spec.joints]),
                            world=world.astype(np.float64), fps=np.float64(clip.fps))
        try:
            from text2model_forge.learn.synth.render import contact_sheet

            contact_sheet(spec, clip, out / f"{name}.png", title=f"{prompt} ({result['source']})")
        except Exception as error:  # noqa: BLE001  (a preview is evidence, not the clip)
            entry["preview_error"] = f"{type(error).__name__}: {error}"
    report["passed"] = all(c["source"] is not None and c["checked"] for c in report["clips"].values())
    (out / "motion.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(prog="forge_motion.studio_motion")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--character-spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    report = studio_motion(args.target, args.character_spec, args.out, run=args.run, device=args.device)
    print(json.dumps({k: v for k, v in report.items() if k != "clips"} | {"clips": {k: (v["source"], v["checked"])
                                                                                   for k, v in report["clips"].items()}}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
