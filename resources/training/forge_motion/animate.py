"""One clip for an asked action on any rig, checked before it is handed over (docs/plan.md, "Next steps after run 7").

The model's samples come first, each scored by the exam's own rule for the action (``exam_rules.score``). When none
passes, the action's library clip is made instead: the generator that made the synthetic training data
(``learn.synth.v3``), a CC0 Mesh2Motion reference moved onto the rig, accepted by its own checks and scored by the
same rule. A clip that fails a rule is never returned. An action no rule reads takes the library's hand-made clip
when it has one, else the model's sample; either way it is marked unchecked (11 December: the model's death was
handed over unread while the library had a hand-made one).

    result = animate(spec, family, action, prompt, sample=sample, references=references)
    result["clip"], result["source"] ("character" | "model" | "library" | None), result["checked"], result["tried"]
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip

from .exam_rules import score

Sample = Callable[[ArticulationSpec, str, int], MotionClip]
LIBRARY_TRIES = 3              # variants of each library recipe tried before the next recipe
# Tries of the model for one request. Of the release model's 280 ruled requests for people 254 have a passing try among three and 272
# among eight, one without a measured fault 234 and 255 (23 December). A try costs about 40 joules and, in a batch, 0.3 s.
MODEL_TRIES = 8


def library_recipes(family: str, action: str) -> list:
    """The generator's plain recipes for the action (no held item, no body restriction, no persona), else any of its
    recipes for the action; a dive, the family's glide dived (``creature_edits.dive``). A walk in place is
    a walk cycle with no travel added (Mesh2Motion's cycles are made in place)."""
    from dataclasses import replace

    from text2model_forge.learn.synth import v3

    recipes = list(v3.RECIPES.get(family, {}).values()) + list(v3.FILL_RECIPES.get(family, {}).values())
    wanted = "walk_forward" if action == "walk_in_place" else action
    plain = [r for r in recipes if r.action == wanted and not r.props and not r.bodies and not r.persona_any_body]
    if not plain:                                   # a strike is a strike without the sword: the item is the asset's
        plain = [r for r in recipes if r.action == wanted]
    if action == "walk_in_place":
        return [replace(r, walk=False, travel=None, speed_words=False, name=f"{r.key}_in_place") for r in plain if r.walk]
    if action == "dive" and not plain and "glide" in v3.RECIPES.get(family, {}):
        # The dives set's recipe (train/d6-v3-dives): the family's glide, nose down on a falling path.
        glide = v3.RECIPES[family]["glide"]
        return [replace(glide, action="dive", edit="dive", envelope=False, checks=("no_glitch", "smooth"), name="dive")]
    return plain


def library_references(family: str, root: Path | None = None) -> dict:
    """The family's reference clips as the generator loads them (exports under the data root)."""
    from text2model_forge.learn.synth import v3

    from .manifest import data_root

    root = Path(root or data_root()) / "train"
    folder = root / ("d7-characters/rig-exports" if family in ("humanoid", "floating") else "d6-v3/shared-reference")
    return v3.load_family_references(family, folder)


def _strike_reference(recipe, references, side):
    """Choose handed source material before retargeting, planting or evaluating a strike."""
    from dataclasses import replace

    from text2model_forge.learn.synth.engine import mirror

    (kind, hand, grip), = recipe.props
    if hand == side:
        return recipe, references
    if "clips" in references:
        references = {references["rig"].split("/")[-1]: references}
    # Copy only the selected reference clips, including the weapon idle used
    # on both sides of the strike. Never modify the shared library or a result.
    selected = {name: dict(ref, clips=ref["clips"].copy()) for name, ref in references.items()}
    for item in sorted(set((*recipe.sources(), recipe.idle, recipe.hold, recipe.then)) - {""}):
        folder, name = item.split(":", 1) if ":" in item else (next(iter(references)), item)
        ref = references[folder]
        clip, rig = ref["clips"][name], ref["spec"]
        if (clip.translations is not None or not {"hand_l", "hand_r"} <= set(clip.joint_ids)
                or any(not np.allclose(j.rotation_xyzw, [0., 0., 0., 1.]) for j in rig.joints)):
            raise ValueError("handed synthesis needs paired hands and aligned rotation-only reference joints")
        selected[folder]["clips"][name] = mirror(clip, rig)
    return replace(recipe, props=((kind, side, grip),)), selected


def animate(spec: ArticulationSpec, family: str, action: str, prompt: str, *, sample: Sample | None = None,
            seeds: tuple[int, ...] = (1, 2, 3), references: dict | None = None, seed: int = 0,
            character: str | bool | None = None, character_references: tuple | None = None,
            accept: Callable[[ArticulationSpec, MotionClip], str | None] | None = None,
            finish: Callable[[ArticulationSpec, str, MotionClip], MotionClip] | None = None,
            use_library: bool = True, ruled: bool = True, strike_hand: str | None = None,
            judge: Callable[[ArticulationSpec, str, str, list[MotionClip]], Sequence[float]] | None = None) -> dict[str, Any]:
    """The first model sample that passes the action's rule, else a library clip that does (see the module).

    A humanoid prompt that names a character ("An ogre walks forward.") is looked up first (``characters``): the
    character's own checked clip when it has one for the action. ``character`` names the archetype; None reads it from
    the prompt; False skips the lookup. ``accept(spec, clip)`` is the asset's own check (its weapon in the right hand):
    a reason string refuses the clip, and the next source is tried. An explicit ``strike_hand`` selects the
    reference hand before synthesis. The hand-over never mirrors a generated clip.

    ``judge(spec, action, prompt, clips)`` scores clips, lower is better (the motion critic). With it every seed is tried,
    and the critic's best is taken among the samples that pass the rule, or among those no rule can read. The rule still
    decides what may be handed over: the critic never brings back a clip the rule failed.

    A judge with a ``perfect`` mark (the checker: no fault) ends the tries at the first clip that reaches it. The first of the best
    marks is what is handed over, so the clip is the same and the tries after it need not be made (24 December).

    ``ruled`` False: the action's rule cannot read this prompt (it fails the recordings the prompt was taught with), so a clip that
    fails it is handed over like one no rule reads, marked unchecked."""
    if strike_hand is not None and (strike_hand not in {"l", "r"} or action != "attack_strike" or family != "humanoid"):
        raise ValueError("strike_hand needs a humanoid attack_strike and l or r")
    tried: list[dict[str, Any]] = []
    if character is None and family == "humanoid":
        from .characters import archetype_of

        found = archetype_of(prompt)
        character = found[0] if found else None
    if character and family == "humanoid":
        from .characters import character_clip

        looked = character_clip(spec, family, character, action, seed=seed, references=character_references,
                                accept=accept)
        tried += [{"source": "character", **t} for t in looked["tried"]]
        if looked["clip"] is not None:
            return {"clip": looked["clip"], "source": "character", "character": character, "recipe": looked["recipe"],
                    "reference": looked["reference"], "checked": looked["checked"], "signs": looked["signs"],
                    "rule": "character", "tried": tried}
    unchecked = None
    passed: list[tuple] = []                                  # with a judge: each seed's passing version, to choose among
    unruled: list[tuple] = []
    marked: dict[tuple, float] = {}                           # (seed, mode) -> the judge's mark, where it was asked at once
    perfect = getattr(judge, "perfect", None)

    def enough(entry: tuple) -> bool:
        if perfect is None:
            return False
        marked[entry[:2]] = float(judge(spec, action, prompt, [entry[2]])[0])
        return marked[entry[:2]] <= perfect

    done = False
    for s in seeds if sample is not None else ():
        if done:
            break
        clip = sample(spec, prompt, s)
        versions = [("raw", clip)]
        if finish is not None:
            versions.insert(0, ("corrected", finish(spec, action, clip)))
        for mode, candidate in versions:
            verdict = score(spec, family, action, candidate)
            if not ruled and not verdict["pass"]:
                verdict = {"rule": None, "pass": None}
            refused = accept(spec, candidate) if accept is not None else None
            tried.append({"source": "model", "mode": mode, "seed": s, "rule": verdict["rule"],
                          "pass": verdict["pass"], "refused": refused})
            if refused:
                continue
            if verdict["pass"]:
                if judge is None:
                    return {"clip": candidate, "source": "model", "mode": mode, "seed": s, "checked": True,
                            "rule": verdict["rule"], "tried": tried}
                passed.append((s, mode, candidate, verdict["rule"]))
                done = enough(passed[-1])
                break
            if verdict["pass"] is None:
                if unchecked is None:
                    unchecked = (s, mode, candidate)
                if judge is not None:
                    unruled.append((s, mode, candidate))
                    done = enough(unruled[-1]) and not passed
                    break

    def best(found: list[tuple]) -> tuple:
        marks = ([marked[entry[:2]] for entry in found] if all(entry[:2] in marked for entry in found)
                 else list(judge(spec, action, prompt, [entry[2] for entry in found])))
        order = [n for n, mark in enumerate(marks) if mark == mark]       # a mark that is not a number decides nothing
        return found[min(order, key=lambda n: marks[n])] if order else found[0]

    if passed:
        s, mode, candidate, rule = best(passed)
        return {"clip": candidate, "source": "model", "mode": mode, "seed": s, "checked": True, "rule": rule,
                "picked_by": getattr(judge, "name", "critic"), "choices": len(passed), "tried": tried}
    if unruled:
        unchecked = best(unruled)
    from text2model_forge.learn.synth import v3

    recipes = library_recipes(family, action) if use_library else []
    if unchecked is not None and not recipes:      # no rule reads this action and the library has none: the model's
        return {"clip": unchecked[2], "source": "model", "mode": unchecked[1], "seed": unchecked[0], "checked": False, "rule": None,
                "tried": tried}
    if recipes:
        references = references if references is not None else library_references(family)
        rng = np.random.default_rng(seed)
        on_rig: dict = {}
        for recipe in recipes:
            chosen = references
            evidence = {}
            if strike_hand is not None:
                if len(recipe.props) != 1 or recipe.props[0][1] not in {"l", "r"}:
                    continue
                evidence = {"strike_hand": strike_hand, "reference_hand": recipe.props[0][1]}
                try:
                    recipe, chosen = _strike_reference(recipe, references, strike_hand)
                except (ValueError, KeyError) as error:
                    tried.append({"source": "library", "recipe": recipe.key, **evidence, "error": str(error)})
                    continue
                on_rig = {}
            for _ in range(LIBRARY_TRIES):
                try:
                    clip, params = v3.make_variant(recipe, chosen, spec, family, rng, on_rig, allow_mirror=False)
                    ok, reasons, _ = v3.accept(recipe, spec, clip, family, params)
                    refused = accept(spec, clip) if accept is not None else None
                    if refused:
                        ok, reasons = False, [refused]
                except Exception as error:  # noqa: BLE001  (a reference this rig cannot take: the next one)
                    tried.append({"source": "library", "recipe": recipe.key, "error": f"{type(error).__name__}: {error}"})
                    continue
                verdict = score(spec, family, action, clip)
                tried.append({"source": "library", "recipe": recipe.key, **evidence, "accepted": ok, "reasons": reasons[:2],
                              "rule": verdict["rule"], "pass": verdict["pass"]})
                if ok and verdict["pass"] is not False:
                    return {"clip": clip, "source": "library", "recipe": recipe.key, **evidence, "reference": params.get("reference"),
                            "checked": verdict["pass"] is True, "rule": verdict["rule"], "tried": tried}
    if unchecked is not None:                      # the library could not make one either
        return {"clip": unchecked[2], "source": "model", "mode": unchecked[1], "seed": unchecked[0], "checked": False, "rule": None,
                "tried": tried}
    return {"clip": None, "source": None, "checked": False, "rule": None, "tried": tried,
            "why": "no model sample passed the action's rule and the library had no clip that did"}
