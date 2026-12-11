"""Characters by style lookup (docs/plan.md, "Run 9 and the decision", 11 December).

Training T2 to move a character the way its words say did not work (run 8: character pairs 12.5%, under the agreed
25%). The character is looked up instead: the prompt's character word gives its archetype (the lexicon,
``resources/registry/archetypes.json``: its words, gendered words and held-out words), the archetype gives its moves:

- walking forward and standing: its 100STYLE seed styles (``learn.synth.style_library``), straightened, moved onto
  the rig as the persona-style set does;
- other actions: the generator's Mesh2Motion recipes whose personas include the archetype (an ogre's large walk, a
  zombie's shamble, a rogue's stealth run).

A clip is handed over only when the generator accepts it, it passes the exam's rule for the action, and, for a walk,
it differs from a plain walk on the same rig the way the archetype's measured signs say (the exam's contrast rule).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec

from .exam_rules import score

STYLE_ACTIONS = ("walk_forward", "idle")
TRIES = 3


def archetype_of(prompt: str) -> tuple[str, str] | None:
    """The archetype a prompt names and the word that named it ("A cyclops lumbers forward." -> ("ogre", "cyclops")); the
    longest word wins ("old person" over "person"). None when it names none."""
    from text2model_forge.learn.curation import archetypes as A

    text = prompt.lower()
    best = None
    for name, entry in A.lexicon().items():
        for word in (*entry["words"], *entry.get("words_female", []), *entry.get("words_male", []), *entry.get("held_out", [])):
            if re.search(rf"\b{re.escape(word.lower())}s?\b", text) and (best is None or len(word) > len(best[1])):
                best = (name, word)
    return best


@lru_cache(maxsize=4)
def style_references(root: str | None = None) -> tuple[dict, tuple]:
    """Every humanoid archetype's 100STYLE seed styles and the neutral style, as reference crops (built once)."""
    from text2model_forge.learn.curation import archetypes as A
    from text2model_forge.learn.synth.style_library import style_crops

    from .manifest import data_root

    styles = {"neutral"} | {s for a in A.lexicon().values() if a["family"] == "humanoid" for s in a["seeds"].get("100style", [])}
    references, crops = style_crops(Path(root or data_root()) / "train" / "t2-motion-data-v2.1", styles)
    return references, tuple(crops)


def character_recipes(archetype: str, action: str, crops: tuple) -> list:
    """The archetype's recipes for the action: its 100STYLE styles first, then Mesh2Motion recipes it is a persona of."""
    from text2model_forge.learn.curation import archetypes as A
    from text2model_forge.learn.synth import v3

    entry = A.lexicon()[archetype]
    recipes = []
    if action in STYLE_ACTIONS:
        for style in entry["seeds"].get("100style", []):
            refs = tuple(f"{c['key']}:{c['take_id']}" for c in crops if c["style100"] == style and c["action"] == action)
            if refs:
                taxonomy_style = next(c["style"] for c in crops if c["style100"] == style)
                recipes.append(v3.Recipe(action, refs, lead="none", retime=(0.95, 1.05), style=taxonomy_style,
                                         source_style="mocap", checks=v3.STANDING, personas=(archetype,),
                                         persona_any_body=True, name=f"{action}_{archetype}_{style}"))
    recipes += [r for r in v3.RECIPES.get(entry["family"], {}).values() if r.action == action and archetype in r.personas]
    return recipes


def _neutral_walk(spec: ArticulationSpec, references: dict, crops: tuple) -> dict[str, float] | None:
    """A plain walk's measured qualities on this rig: 100STYLE's neutral walks moved onto it, medians."""
    from text2model_forge.learn.motion_qualities import measure
    from text2model_forge.learn.synth import reference as R

    measured = []
    for c in crops:
        if c["style100"] == "neutral" and c["action"] == "walk_forward":
            ref = references[c["key"]]
            measured.append(measure(spec, R.to_rig(ref, next(iter(ref["clips"].values())), spec, "humanoid")[0]))
    if not measured:
        return None
    return {k: float(np.nanmedian([m[k] for m in measured])) for k in measured[0]}


def character_clip(spec: ArticulationSpec, family: str, archetype: str, action: str, *, seed: int = 0,
                   references: tuple | None = None, human_references: dict | None = None,
                   accept=None) -> dict[str, Any]:
    """A clip of ``archetype`` doing ``action`` on ``spec``, checked (see the module), or ``clip: None`` with the tries."""
    from forge_motion.deliver import finish_for_delivery
    from forge_motion.exam_archetypes import _differs
    from text2model_forge.learn.curation import archetypes as A
    from text2model_forge.learn.motion_qualities import measure
    from text2model_forge.learn.synth import v3

    style_refs, crops = references if references is not None else style_references()
    recipes = character_recipes(archetype, action, crops)
    tried: list[dict[str, Any]] = []
    if not recipes:
        return {"clip": None, "tried": tried, "why": f"no {archetype} recipe for {action}"}
    neutral = _neutral_walk(spec, style_refs, crops) if action == "walk_forward" else None
    style = A.main_style(archetype)
    marks = A.style_marks(style, action) if style else None
    rng = np.random.default_rng(seed)
    on_rig: dict = {}
    for recipe in recipes:
        refs = style_refs if recipe.persona_any_body else (human_references if human_references is not None else _human())
        for _ in range(TRIES):
            try:
                clip, params = v3.make_variant(recipe, refs, spec, family, rng, on_rig, allow_mirror=False)
                ok, reasons, _ = v3.accept(recipe, spec, clip, family, params)
                clip = finish_for_delivery(spec, action, clip)     # as delivery hands it over: path to facing, feet planted
                refused = accept(spec, clip) if accept is not None else None
                if refused:
                    ok = False
                    tried.append({"recipe": recipe.key, "refused": refused})
                    continue
            except Exception as error:  # noqa: BLE001
                tried.append({"recipe": recipe.key, "error": f"{type(error).__name__}: {error}"})
                continue
            rule = score(spec, family, action, clip)
            signs = None if neutral is None or not marks else _differs(marks, measure(spec, clip), neutral)
            tried.append({"recipe": recipe.key, "accepted": ok, "rule": rule["pass"], "signs": signs})
            if ok and rule["pass"] is not False and signs is not False:
                return {"clip": clip, "recipe": recipe.key, "reference": params.get("reference"), "archetype": archetype,
                        "checked": rule["pass"] is True, "signs": signs, "tried": tried}
    return {"clip": None, "tried": tried, "why": f"no {archetype} clip for {action} passed its checks"}


@lru_cache(maxsize=1)
def _human() -> dict:
    from .animate import library_references

    return library_references("humanoid")
