"""``python -m text2model_forge.learn.synth <command>``: the D6 tools for the data worker (11A).

    examples --out DIR                       build every worked example (no models): sheets, GIFs, code verdicts
    pilot --out DIR [--per-cell 50]          the pilot cells (quadruped trot, humanoid sword strike)
    run --out DIR --cells fam:act,... [--per-cell N]
    board --out DIR                          the owner's blind board: accepted and rejected clips, shuffled
    calibrate --out DIR [--judge MODEL] [--repeats 3]   check a visual judge on known-good and known-bad clips first

Model options: --base-url (LocalDeploy, default http://127.0.0.1:8000/v1), --generator MODEL, --judge MODEL,
--judge2 MODEL (a second judge for the second look; default: the first judge again), --rounds 4, --limit N.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from .briefs import ACTION_TEXT, EXAMPLES, IN_PLACE, PILOT_CELLS, sample_briefs
from .engine import synthesize
from .judge import judge
from .llm import DEFAULT_BASE_URL, Endpoint
from .loop import run_briefs
from .program import parse
from .render import contact_sheet, gif
from .rigs import make_rig


def _examples(out: Path) -> int:
    failures = 0
    for family, examples in EXAMPLES.items():
        for n, example in enumerate(examples):
            program, problems = parse(example)
            spec = make_rig(family)
            clip, report = synthesize(program, spec)
            action = next((a for a, phrase in ACTION_TEXT.items() if phrase.split(",")[0] in program.brief), "other")
            action = {"collapses": "die"}.get(program.brief.split()[-1], action) if "collapses" in program.brief else action
            verdict = judge(spec, clip, action=action, in_place=action in IN_PLACE, report=report)
            stem = out / f"{family}_{n}"
            contact_sheet(spec, clip, stem.with_suffix(".png"), title=program.brief)
            gif(spec, clip, stem.with_suffix(".gif"), title=program.brief)
            failures += not verdict.passed
            print(f"{family}_{n}: {'ok' if verdict.passed else 'FAIL'}  {program.brief}  {verdict.issues[:1]}")
    return 1 if failures else 0


def _board(out: Path, seed: int = 1729) -> Path:
    """The owner's blind board. GIFs are copied under neutral names, so neither the page nor its source shows
    which clips the loop accepted; ``board/answer_key.json`` holds that, for the reviewer only."""
    import shutil

    from ..curation.board import write_board

    found = []
    for folder in ("accepted", "rejected"):
        for path in sorted((out / folder).glob("*/*/*.gif")):
            found.append((folder, path, json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))))
    random.Random(seed).shuffle(found)  # accepted and rejected mixed
    media = out / "board" / "media"
    if media.exists():
        shutil.rmtree(media)
    media.mkdir(parents=True)
    cards, key = [], {}
    for n, (folder, path, meta) in enumerate(found, 1):
        card_id = f"c{n:04d}"
        shutil.copyfile(path, media / f"{card_id}.gif")
        cards.append({"id": card_id, "media": f"media/{card_id}.gif", "title": meta["brief"]["text"],
                      "text": f"{meta['brief']['family']} · {meta['brief']['action']}"})
        visual = (meta.get("synthetic") or {}).get("visual") or []
        key[card_id] = {"loop": folder, "brief_id": path.stem, "family": meta["brief"]["family"],
                        "action": meta["brief"]["action"], "style": meta["brief"].get("style", ""),
                        "grip": meta["brief"].get("grip", ""), "rounds": (meta.get("synthetic") or {}).get("rounds"),
                        "judge_scores": [v.get("score") for v in visual], "last_issues": meta.get("last_issues", [])}
    (out / "board" / "answer_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return write_board(out / "board", cards, title=f"D6 board: {out.name}",
                       intro="Is each clip useful training data for its brief? Not useful needs a reason; only "
                             "'bad motion' counts against the motion itself.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.synth")
    parser.add_argument("command", choices=("examples", "pilot", "run", "board", "calibrate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cells", help="family:action,... (run)")
    parser.add_argument("--per-cell", type=int, default=50)
    parser.add_argument("--limit", type=int, help="only the first N briefs")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--generator", default="kilo_qwen36_35b")
    parser.add_argument("--judge", default="kilo_qwen38_27b",
                        help="a vision model, not the generator (26/28 on the calibration set; qwen3-vl 8B: 13/20)")
    parser.add_argument("--judge2")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3, help="calibrate: times every look is shown (median rule, 11A item 12)")
    parser.add_argument("--no-styles", action="store_true",
                        help="briefs without style words (when calibrate's style score is unfit; 11A item 10)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "examples":
        return _examples(args.out)
    if args.command == "calibrate":
        from .calibrate import calibrate

        result = calibrate(Endpoint(model=args.judge, base_url=args.base_url, max_tokens=6000), args.out, repeats=args.repeats)
        return 0 if result["fit_for_loop"] else 1
    if args.command == "board":
        print(_board(args.out, args.seed))
        return 0
    cells = PILOT_CELLS if args.command == "pilot" else [tuple(c.split(":", 1)) for c in (args.cells or "").split(",") if c]
    briefs = sample_briefs(cells, args.per_cell, seed=args.seed, styles=not args.no_styles)
    briefs = briefs[: args.limit] if args.limit else briefs
    if args.generator in (args.judge, args.judge2):
        parser.error("the generator and the judges must be different models (11A)")
    generator = Endpoint(model=args.generator, base_url=args.base_url, max_tokens=8000)
    judges = [Endpoint(model=args.judge, base_url=args.base_url, max_tokens=6000)]
    if args.judge2:
        judges.append(Endpoint(model=args.judge2, base_url=args.base_url, max_tokens=6000))
    run_briefs(briefs, args.out, generator, judges, rounds=args.rounds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
