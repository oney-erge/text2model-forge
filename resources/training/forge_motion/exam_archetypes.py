"""The archetype exam (docs/plan.md "Characters from words"): does T2 move a character the way its words say?

Four sections, measured where they can be (``learn.motion_qualities`` and the lexicon's measured signs):

1. **Held-out words.** Characters no training caption names ("A cyclops lumbers forward."), each with the archetype it
   should move like. Pass: the clip differs from the family's plain prompt ("A person walks forward.") on the same body
   and seed the way that archetype's measured signs say, on 2 of 3 seeds, for at least 70% of the words that have
   signs. On the same body, as the contrast pairs are: against 100STYLE's own medians, a Forge rig's proportions alone
   moved some qualities (about 3.5 degrees less lean, a faster foot strike; reviewer, 10 December). A kaiju's or a
   spirit's words, whose family is its archetype, are held against 100STYLE's medians (``archetypes.fits``).
2. **Contrast pairs.** Two characters doing the same thing (an ogre and an elf walking): for each signed quality of
   the first, the first's value lies on its sign's side of the second's. Pass: 90% of pairs.
3. **Invariance pairs.** Words that change looks only (an ice ogre and a fire ogre): every quality differs by less than
   the seed-to-seed spread of either. Pass: 90% of pairs.
4. **Two-handed items.** A staff or a spear held in both hands is rigid, so the hands stay the same distance apart.
   Pass: every clip keeps the distance within 10% of its median in 95% of frames.

Words with no measured signs are reported, not scored (as exam actions with no rule are). The owner's board of 40
open character prompts is the last section and is judged by eye.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# Held-out word -> the archetype it should move like (the lexicon's held_out lists, which no caption may use).
HELD_OUT = {"cyclops": "ogre", "yeti": "ogre", "minotaur": "orc", "paladin": "knight", "gladiator": "warrior",
            "nymph": "elf", "huntress": "archer", "burglar": "rogue", "warlock": "wizard", "crone": "elder",
            "emperor": "noble", "ghoul": "zombie", "mummy": "zombie", "automaton": "golem", "kobold": "goblin",
            "gnome": "dwarf", "pugilist": "brawler", "raptor": "kaiju", "banshee": "spirit", "lich": "spirit"}
ACTION = "walk_forward"
CONTRASTS = [("ogre", "elf"), ("zombie", "knight"), ("ogre", "goblin"), ("elder", "noble"), ("golem", "elf"),
             ("rogue", "knight"), ("goblin", "noble"), ("kaiju", "ogre")]
INVARIANT = [("An ice ogre", "A fire ogre"), ("A red dragon", "A blue dragon"), ("A stone golem", "A crystal golem"),
             ("A shadow rogue", "A golden rogue"), ("A frost zombie", "A burning zombie")]
TWO_HANDED = ["A knight walks forward, holding a spear in both hands.", "A wizard stands idle, holding a staff in both hands.",
              "An orc swings a heavy axe, holding a greataxe in both hands."]
HELD_OUT_PASS, CONTRAST_PASS, INVARIANT_PASS, GRIP_FRAMES, GRIP_TOLERANCE = 0.70, 0.90, 0.90, 0.95, 0.10


def prompts() -> list[dict[str, Any]]:
    """Every generated prompt of the exam, with what it is scored against."""
    from text2model_forge.learn.curation import archetypes as A

    out = []
    for word, archetype in HELD_OUT.items():
        family = A.lexicon()[archetype]["family"]
        verb = {"floating": "drifts", "kaiju": "stomps"}.get(family, "walks")
        out.append({"section": "held_out", "prompt": f"{A.article(word)} {verb} forward.", "word": word,
                    "archetype": archetype, "family": family, "action": ACTION})
    for first, second in CONTRASTS:
        for name in (first, second):
            word = A.lexicon()[name]["words"][0]
            out.append({"section": "contrast", "prompt": f"{A.article(word)} walks forward.", "archetype": name,
                        "family": A.lexicon()[name]["family"], "action": ACTION, "pair": f"{first}|{second}"})
    from text2model_forge.learn.curation import taxonomy as T

    # A plain person on each body a held-out word goes on. A kaiju or a spirit is its own archetype, so its words keep
    # the absolute test.
    for family, body in sorted({(p["family"], held_out_body(p)) for p in out
                                if p["section"] == "held_out" and p["family"] == "humanoid"}):
        out.append({"section": "neutral", "prompt": T.caption(family, ACTION, direction="forward"), "family": family,
                    "action": ACTION, "body": body})
    for a, b in INVARIANT:
        for subject in (a, b):
            family = "dragon" if "dragon" in subject else "humanoid"
            out.append({"section": "invariant", "prompt": f"{subject} walks forward.", "family": family, "action": ACTION,
                        "pair": f"{a}|{b}"})
    for prompt in TWO_HANDED:
        out.append({"section": "two_handed", "prompt": prompt, "family": "humanoid",
                    "action": "attack_strike" if "swings" in prompt else ("idle" if "idle" in prompt else ACTION)})
    return out


def held_out_body(prompt: dict[str, Any]) -> str:
    """The body a held-out word is generated on: its archetype's first body, else the family's base."""
    from text2model_forge.learn.curation import archetypes as A

    if prompt["family"] != "humanoid":
        return ""
    return (A.lexicon()[prompt["archetype"]].get("bodies") or ["base"])[0]


def held_out_score(results: dict[str, list[dict[str, float]]],
                   neutral: dict[str, list[dict[str, float]]] | None = None) -> dict[str, Any]:
    """``results``: word -> the measured qualities of each seed's clip; ``neutral``: word -> the plain prompt's on the
    same body and seeds. A word passes when 2 of 3 seeds differ from the plain prompt the archetype's way. Without
    ``neutral``, each seed is held against 100STYLE's neutral medians (``archetypes.fits``)."""
    from text2model_forge.learn.curation import archetypes as A

    per_word, scored = {}, []
    for word, runs in results.items():
        if neutral is not None and neutral.get(word):
            style = A.main_style(HELD_OUT[word])
            fits = [None if style is None else _differs(A.style_marks(style, ACTION), q, plain)
                    for q, plain in zip(runs, neutral.get(word, []))]
        else:
            fits = [A.fits(HELD_OUT[word], ACTION, q) for q in runs]
        if all(f is None for f in fits):
            per_word[word] = None                                     # no measured signs: reported, not scored
            continue
        per_word[word] = sum(f is True for f in fits) >= 2
        scored.append(per_word[word])
    share = float(np.mean(scored)) if scored else None
    return {"words": per_word, "share": share, "pass": None if share is None else share >= HELD_OUT_PASS}


def contrast_passes(first: str, a: dict[str, float], b: dict[str, float]) -> bool | None:
    """Whether ``a`` (the first archetype's clip) differs from ``b`` the way the first archetype's signs say."""
    from text2model_forge.learn.curation import archetypes as A

    style = A.main_style(first)
    return _differs(A.style_marks(style, ACTION) if style else None, a, b)


def _differs(marks: dict[str, str] | None, a: dict[str, float], b: dict[str, float]) -> bool | None:
    """Whether ``a`` lies on each mark's side of ``b`` for two thirds of the marks both measure."""
    if not marks:
        return None
    agree = total = 0
    for q, way in marks.items():
        if q in a and q in b and np.isfinite(a[q]) and np.isfinite(b[q]):
            total += 1
            agree += (a[q] > b[q]) if way == "high" else (a[q] < b[q])
    return None if total == 0 else agree >= int(np.ceil(2 / 3 * total))


def invariant_passes(a: list[dict[str, float]], b: list[dict[str, float]]) -> bool:
    """Seeds of two look-only variants: every quality's medians differ by less than the larger seed-to-seed range."""
    for q in a[0]:
        xa = np.array([r[q] for r in a if np.isfinite(r.get(q, np.nan))])
        xb = np.array([r[q] for r in b if np.isfinite(r.get(q, np.nan))])
        if len(xa) < 2 or len(xb) < 2:
            continue
        spread = max(np.ptp(xa), np.ptp(xb), 1e-6)
        if abs(np.median(xa) - np.median(xb)) > spread:
            return False
    return True


TWO_HANDED_PROPS = ("spear", "staff", "greataxe")


def exam_rig(prompt: dict[str, Any]):
    """The rig a prompt is generated on: held-out words on their archetype's body, every compared pair on one body (so a
    difference comes from the words), and rig seeds no training set uses."""
    from text2model_forge.learn.curation import archetypes as A
    from text2model_forge.learn.synth.rigs import make_rig

    family = prompt["family"]
    if family == "humanoid":
        body = "base"
        if prompt["section"] == "held_out":
            body = held_out_body(prompt)
        elif prompt["section"] == "neutral":
            body = prompt["body"]
        return make_rig("humanoid", "L1", seed=9001, subject=body)
    return make_rig(family, seed=9001)


def run(generate_one, *, seeds: tuple[int, ...] = (1, 2, 3), generate_many=None) -> dict[str, Any]:
    """The whole exam. ``generate_one(spec, prompt, seed, props)`` returns a ``MotionClip``; ``generate_many``, given a
    list of such requests (dicts), returns their clips in order, sampled together (performance pass, 10 December)."""
    from text2model_forge.articulation.motion import clip_world, joint_positions
    from text2model_forge.learn.motion_qualities import measure

    held: dict[str, list] = {}
    plain: dict[tuple[str, str], list] = {}
    pairs: dict[str, dict[str, list]] = {}
    grips = []
    plan = []
    for prompt in prompts():
        spec = exam_rig(prompt)
        props = [{"category": TWO_HANDED_PROPS[TWO_HANDED.index(prompt["prompt"])], "hand": "both", "grip": "two_hands"}] \
            if prompt["section"] == "two_handed" else None
        plan.append((prompt, spec, props))
    requests = [dict(spec=spec, prompt=prompt["prompt"], seed=seed, props=props)
                for prompt, spec, props in plan for seed in seeds]
    clips = iter(generate_many(requests) if generate_many is not None else
                 [generate_one(r["spec"], r["prompt"], r["seed"], r["props"]) for r in requests])
    for prompt, spec, props in plan:
        for seed in seeds:
            clip = next(clips)
            if prompt["section"] == "two_handed":
                sem = {j.semantic: n for n, j in enumerate(spec.joints) if j.semantic}
                p = joint_positions(clip_world(spec, clip))
                grips.append(grip_holds(p[:, sem["hand_l"]], p[:, sem["hand_r"]]))
                continue
            q = measure(spec, clip)
            if prompt["section"] == "held_out":
                held.setdefault(prompt["word"], []).append(q)
            elif prompt["section"] == "neutral":
                plain.setdefault((prompt["family"], prompt["body"]), []).append(q)
            else:
                key = prompt["pair"]
                member = prompt.get("archetype") or prompt["prompt"]
                pairs.setdefault(f"{prompt['section']}|{key}", {}).setdefault(member, []).append(q)
    words = {p["word"]: (p["family"], held_out_body(p)) for p in prompts() if p["section"] == "held_out"}
    held_out = held_out_score(held, {word: plain.get(words[word], []) for word in held})
    contrast = {}
    for first, second in CONTRASTS:
        members = pairs.get(f"contrast|{first}|{second}", {})
        votes = [contrast_passes(first, a, b) for a, b in zip(members.get(first, []), members.get(second, []))]
        votes = [v for v in votes if v is not None]
        contrast[f"{first} vs {second}"] = None if not votes else sum(votes) * 2 >= len(votes)
    invariant = {}
    for a, b in INVARIANT:
        members = pairs.get(f"invariant|{a}|{b}", {})
        values = list(members.values())
        invariant[f"{a} vs {b}"] = invariant_passes(values[0], values[1]) if len(values) == 2 else None
    result = {"held_out": held_out, "contrast": _shares(contrast, CONTRAST_PASS),
              "invariant": _shares(invariant, INVARIANT_PASS),
              "two_handed": {"clips": len(grips), "held": int(sum(grips)), "pass": bool(grips) and all(grips)}}
    scored = [result[k]["pass"] for k in ("held_out", "contrast", "invariant", "two_handed")]
    result["pass"] = None if any(v is None for v in scored) else all(scored)
    return result


def _shares(cells: dict[str, bool | None], need: float) -> dict[str, Any]:
    scored = [v for v in cells.values() if v is not None]
    share = float(np.mean(scored)) if scored else None
    return {"pairs": cells, "share": share, "pass": None if share is None else share >= need}


def section_html(result: dict[str, Any]) -> str:
    """The character exam as a block of the exam page."""
    from html import escape

    def verdict(value) -> str:
        return "unscored" if value is None else "PASS" if value else "no"

    def cells(items: dict[str, Any]) -> str:
        return "".join(f"<tr><td>{escape(k)}</td><td class='{'ok' if v else 'no' if v is False else ''}'>{verdict(v)}</td></tr>"
                       for k, v in items.items())

    if "error" in result:
        return f"<h3>Character exam</h3><p class='no'>did not run: {escape(result['error'])}</p>"
    held, contrast, invariant, grip = (result[k] for k in ("held_out", "contrast", "invariant", "two_handed"))
    share = lambda x: "" if x.get("share") is None else f" ({x['share']:.0%} of scored)"
    return (f"<h3>Character exam: {verdict(result['pass'])}</h3>"
            f"<p>Words never trained, moving like their type: {verdict(held['pass'])}{share(held)}</p>"
            f"<table><tr><th>word</th><th>result</th></tr>{cells(held['words'])}</table>"
            f"<p>Different characters move differently: {verdict(contrast['pass'])}{share(contrast)}</p>"
            f"<table><tr><th>pair</th><th>result</th></tr>{cells(contrast['pairs'])}</table>"
            f"<p>Looks-only words do not change motion: {verdict(invariant['pass'])}{share(invariant)}</p>"
            f"<table><tr><th>pair</th><th>result</th></tr>{cells(invariant['pairs'])}</table>"
            f"<p>Two-handed items stay rigid: {verdict(grip['pass'])} ({grip['held']} of {grip['clips']} clips)</p>")


def grip_holds(left_hand: np.ndarray, right_hand: np.ndarray) -> bool:
    """A rigid two-handed item: the hands' distance stays within 10% of its median in 95% of frames."""
    distance = np.linalg.norm(np.asarray(left_hand) - np.asarray(right_hand), axis=-1)
    median = float(np.median(distance))
    if median <= 1e-6:
        return False
    return float(np.mean(np.abs(distance - median) <= GRIP_TOLERANCE * median)) >= GRIP_FRAMES
