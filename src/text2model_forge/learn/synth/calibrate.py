"""Check a visual judge before trusting it (11A): known-good clips under their own briefs and known-bad pairings.

The bad cases are worked-example clips under a brief they do not show (a trot called "lies down", a sword strike
called "walks forward"). The code judge catches these too; here they test whether the eyes tell actions apart
without being told, which is what catches a clip that passes the code but reads as another action. A judge is fit
for the loop when it rejects every bad look and agrees on at least 85% of all looks. This set is a floor, not the
calibration of 11A: the owner's pilot board is. On 5 December qwen3.8 27B scored 26/28 (all 12 bad
looks rejected); qwen3-vl 8B passed good and bad alike when it read the brief, and 13/20 with the forced choice.

The style question (after the owner's board of 5 December) has its own cases, ``STYLE_CASES``: three styled walks
under their own style and under a style of another kind. Its score is reported apart (``result["style"]``).

The judge's answers vary between runs even at temperature 0 (6 December: two looks flipped on pixel-identical
sheets, 25/28 then 23/28), so every look is shown ``--repeats`` times (default 3). A judge is fit when its **median**
agreement reaches 85% and it rejects every bad look in **every** repeat; the style score follows the same rule.

    python -m text2model_forge.learn.synth calibrate --out DIR [--judge MODEL] [--repeats 3]
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from . import briefs as B
from .engine import synthesize
from .judge import judge
from .llm import call, judge_messages, parse_verdict
from .program import parse
from .render import contact_sheet
from .rigs import make_rig

E = B.EXAMPLES
# (family, worked example, the brief's action, subject, is the pairing right?)
CASES = [
    ("quadruped", E["quadruped"][0], "trot", "a fox", True),
    ("humanoid", E["humanoid"][1], "attack_strike", "a knight", True),
    ("serpent", E["serpent"][0], "slither", "a snake", True),
    ("humanoid", E["humanoid"][0], "walk", "a person", True),
    ("bird", E["bird"][0], "fly_flap", "a crow", True),
    ("quadruped", E["quadruped"][1], "bite", "a wolf", True),
    ("humanoid", E["humanoid"][2], "die", "a person", True),
    ("dragon", E["dragon"][0], "roar", "a dragon", True),
    ("quadruped", E["quadruped"][0], "lie", "a fox", False),
    ("humanoid", E["humanoid"][0], "sit", "a person", False),
    ("quadruped", E["quadruped"][2], "gallop", "a dog", False),
    ("humanoid", E["humanoid"][1], "walk", "a person", False),
    ("serpent", E["serpent"][1], "slither", "a cobra", False),
    ("bird", E["bird"][1], "fly_flap", "a pigeon", False),
]


def _hold(joints: str, deg: float, seconds: float) -> dict:
    return {"joints": joints, "curve": "keys", "axis": "pitch", "keys": [[0, deg], [seconds, deg]]}


# The style question (added after the owner's board of 5 December): three walks that show a style, each under its
# own style (good) and under a style of another kind (bad). The walk always reads, so only the style is tested.
STYLED_WALKS = {
    "tiredly": {"brief": "a person walks forward, tiredly", "rig": "template:humanoid", "duration_s": 2.4, "loop": True,
                "root": {"path": "line", "speed_h_s": 0.45},
                "gait": {"pattern": "walk", "cycle_s": 1.2, "duty": 0.65, "lift_h": 0.03},
                "layers": [_hold("spine_02", 15, 2.4), _hold("neck", 25, 2.4), _hold("clavicle_?", 10, 2.4),
                           {"joints": "upper_arm_?", "curve": "sine", "axis": "pitch", "amp_deg": 6, "period_s": 1.2}]},
    "proudly": {"brief": "a person walks forward, proudly", "rig": "template:humanoid", "duration_s": 2.0, "loop": True,
                "root": {"path": "line", "speed_h_s": 0.8},
                "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.07},
                "layers": [_hold("spine_02", -8, 2.0), _hold("neck", -12, 2.0),
                           {"joints": "upper_arm_?", "curve": "sine", "axis": "pitch", "amp_deg": 22, "period_s": 1.0,
                            "lag_per_joint": 0.5}]},
    "sneakily": {"brief": "a person walks forward, sneakily", "rig": "template:humanoid", "duration_s": 2.8, "loop": True,
                 "root": {"path": "line", "speed_h_s": 0.35, "height_h": -0.12},
                 "gait": {"pattern": "walk", "cycle_s": 1.4, "duty": 0.7, "lift_h": 0.04},
                 "layers": [_hold("spine_02", 20, 2.8), _hold("neck", -10, 2.8), _hold("upper_arm_?", 25, 2.8),
                            _hold("lower_arm_?", 40, 2.8)]},
}
# (walk shown, style claimed): good when they agree; a bad claim is always a style of another kind.
STYLE_CASES = [("tiredly", "tiredly"), ("proudly", "proudly"), ("sneakily", "sneakily"),
               ("tiredly", "proudly"), ("proudly", "tiredly"), ("sneakily", "happily")]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return float(ordered[middle]) if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _fit(per_repeat: list[dict], looks: int) -> tuple[float, int, bool]:
    """(median agreement, fewest bad looks rejected in any repeat, fit): fit needs the median agreement at 85% of the
    looks and every bad look rejected in every repeat (reviewer, 6 December: the same sheet got different answers
    between runs at temperature 0, so one run decides nothing at the margin)."""
    median = _median([r["agreement"] for r in per_repeat])
    fewest = min(r["bad_rejected"] for r in per_repeat)
    bad_looks = per_repeat[0]["bad_looks"]
    return median, fewest, bool(fewest == bad_looks and median >= 0.85 * looks)


def calibrate(model, out: Path, *, repeats: int = 3, log: Callable[[str], None] = print) -> dict:
    """Every case's looks through ``model``, ``repeats`` times; writes ``calibration.json`` in ``out`` and returns it.

    The sheets are made once and the same pictures are shown each repeat. ``agreement`` is the median over the repeats,
    ``bad_rejected`` the fewest in any repeat, and ``unstable_looks`` counts looks whose verdict changed between
    repeats (the judge's own noise). ``fit_for_loop`` and ``style["fit"]`` follow ``_fit``."""
    out = Path(out)
    looks: list[dict] = []
    for family, program, action, subject, good in CASES:
        spec = make_rig(family, seed=11)
        clip, report = synthesize(parse(program)[0], spec)
        brief = B.Brief(id=f"calibrate-{family}-{action}-{int(good)}", family=family, action=action,
                        text=f"{subject} {B.ACTION_TEXT[action]}", rig_seed=11,
                        duration_s=clip.frames / clip.fps, loop=False, in_place=action in B.IN_PLACE)
        summary = judge(spec, clip, action=action, in_place=brief.in_place, report=report).summary()
        for layout in ("a", "b"):
            options, answer = B.choices(brief, salt=f"calibrate{layout}")
            looks.append({"kind": "action", "family": family, "brief": brief.text, "good": good, "layout": layout,
                          "summary": summary, "options": options, "answer": answer, "style_options": None, "style_answer": None,
                          "sheet": contact_sheet(spec, clip, out / f"{brief.id}-{layout}.png", layout=layout)})
    spec = make_rig("humanoid", seed=11)
    for shown, claimed in STYLE_CASES:
        clip, report = synthesize(parse(STYLED_WALKS[shown])[0], spec)
        brief = B.Brief(id=f"calibrate-style-{shown}-as-{claimed}", family="humanoid", action="walk",
                        text=f"a person {B.ACTION_TEXT['walk']}, {claimed}", rig_seed=11, duration_s=clip.frames / clip.fps,
                        loop=True, in_place=False, style=claimed)
        summary = judge(spec, clip, action="walk", report=report).summary()
        for layout in ("a", "b"):
            options, answer = B.choices(brief, salt=f"calibrate{layout}")
            style_options, style_answer = B.style_choices(brief, salt=f"calibrate{layout}")
            looks.append({"kind": "style", "family": "humanoid", "brief": brief.text, "shown": shown, "good": shown == claimed,
                          "layout": layout, "summary": summary, "options": options, "answer": answer,
                          "style_options": style_options, "style_answer": style_answer,
                          "sheet": contact_sheet(spec, clip, out / f"{brief.id}-{layout}.png", layout=layout)})

    rows, seconds = [], []
    per_repeat: list[dict] = []
    for repeat in range(1, max(1, repeats) + 1):
        mine = {"action": [], "style": []}
        for look in looks:
            started = time.monotonic()
            seen = parse_verdict(call(model, judge_messages(look["family"], look["summary"], [look["sheet"]], look["options"],
                                                            look["style_options"]), temperature=0.0),
                                 answer=look["answer"], style_answer=look["style_answer"])
            seconds.append(time.monotonic() - started)
            agrees = (seen["verdict"] == "pass") == look["good"]
            if look["kind"] == "action":
                k = "ABCDEFG".find(seen["choice"]) if seen["choice"] else -1
                picked = look["options"][k] if 0 <= k < len(look["options"]) else "?"
            else:
                k = "ABCDEFG".find(seen["style_choice"]) if seen["style_choice"] else -1
                picked = look["style_options"][k] if 0 <= k < len(look["style_options"]) else "?"
            row = {"kind": look["kind"], "repeat": repeat, "brief": look["brief"], "good": look["good"], "layout": look["layout"],
                   "verdict": seen["verdict"], "agrees": agrees, "picked": picked, "score": seen["score"],
                   "seconds": round(seconds[-1], 1)}
            mine[look["kind"]].append(row)
            rows.append(row)
            log(f"[repeat {repeat}] {'good' if look['good'] else 'bad '} {look['kind']:6s} {look['brief'][:34]:34s} {look['layout']}: "
                f"{seen['verdict']:4s} {'agrees' if agrees else 'DISAGREES'}  picked '{picked}'")
        per_repeat.append({"repeat": repeat,
                           "agreement": sum(r["agrees"] for r in mine["action"]), "looks": len(mine["action"]),
                           "bad_rejected": sum(r["agrees"] for r in mine["action"] if not r["good"]),
                           "bad_looks": sum(not r["good"] for r in mine["action"]),
                           "style_agreement": sum(r["agrees"] for r in mine["style"]), "style_looks": len(mine["style"]),
                           "style_bad_rejected": sum(r["agrees"] for r in mine["style"] if not r["good"]),
                           "style_bad_looks": sum(not r["good"] for r in mine["style"])})

    action_looks = per_repeat[0]["looks"]
    median, fewest, fit = _fit(per_repeat, action_looks)
    style_rows = [{"agreement": r["style_agreement"], "bad_rejected": r["style_bad_rejected"], "bad_looks": r["style_bad_looks"]}
                  for r in per_repeat]
    style_looks = per_repeat[0]["style_looks"]
    style_median, style_fewest, style_fit = _fit(style_rows, style_looks)
    verdicts: dict[tuple, set[str]] = {}
    for row in rows:
        verdicts.setdefault((row["kind"], row["brief"], row["layout"]), set()).add(row["verdict"])
    result = {"model": getattr(model, "model", str(model)), "repeats": per_repeat, "agreement": median, "looks": action_looks,
              "bad_rejected": fewest, "bad_looks": per_repeat[0]["bad_looks"],
              "unstable_looks": sum(len(v) > 1 for v in verdicts.values()),
              "median_seconds": sorted(seconds)[len(seconds) // 2] if seconds else 0.0, "rows": rows, "fit_for_loop": fit}
    # The style question is reported on its own: whether a judge that cannot see styles stops the loop, or the loop
    # runs without the style question, is the reviewer's call (11A).
    result["style"] = {"agreement": style_median, "looks": style_looks, "bad_rejected": style_fewest,
                       "bad_looks": per_repeat[0]["style_bad_looks"], "fit": style_fit}
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log(f"{result['model']}: {len(per_repeat)} repeats; actions: median {median:g}/{action_looks} agree, fewest bad looks rejected "
        f"{fewest}/{result['bad_looks']}, fit for the loop: {fit}; style: median {style_median:g}/{style_looks}, "
        f"{style_fewest}/{result['style']['bad_looks']} bad rejected, fit: {style_fit}; {result['unstable_looks']} looks changed "
        "verdict between repeats")
    return result
