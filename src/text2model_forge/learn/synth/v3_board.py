"""The owner's board for D6 v3 (``docs/data-curation-plan.md`` section 6 and 11A item 13): 24 GIFs per action.

    python -m text2model_forge.learn.synth.v3_board --run RUN [--per-action 24] [--seed 7]

Picks accepted clips at random, spread over rigs, renders each as a GIF and writes ``RUN/review/board/index.html``
(``curation.board``: Useful / Not useful / Unsure, a reason and a comment; "Export decisions" gives the JSON to save as
``RUN/review/decisions.json``). A section passes at 20 useful of 24.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..curation.board import write_board
from .loop import load_clip
from .render import gif


def _render(job: tuple[str, str, str]) -> str:
    """One board GIF (a top-level function, so a process pool can run it)."""
    source, target, title = job
    spec, clip = load_clip(Path(source))
    part = Path(target).with_suffix(".part.gif")   # renamed when whole, so a stopped run never leaves half a GIF
    gif(spec, clip, part, title=title)
    part.replace(target)
    return target


def build(run: Path, *, per_action: int = 24, seed: int = 7, log=print, workers: int = 1) -> Path:
    """``workers`` > 1 renders the missing GIFs in that many processes; the page is the same either way."""
    run = Path(run)
    rows = [json.loads(line) for line in (run / "manifest.jsonl").open(encoding="utf-8")]
    family = rows[0]["family"] if rows else "?"
    by_action: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_action[row["lineage"]["params"].get("recipe") or row["action"]].append(row)
    rng = random.Random(seed)
    folder = run / "review" / "board"
    (folder / "gifs").mkdir(parents=True, exist_ok=True)
    cards, jobs = [], []
    for recipe in sorted(by_action):
        pool = by_action[recipe]
        rng.shuffle(pool)
        # One per rig first, so the sample spreads over bodies.
        seen, pick = set(), []
        for row in pool:
            if row["rig_id"] not in seen:
                pick.append(row)
                seen.add(row["rig_id"])
        pick += [row for row in pool if row not in pick]
        for row in pick[:per_action]:
            media = f"gifs/{row['row_id']}.gif"
            if not (folder / media).exists():
                jobs.append((str(run / row["file"]), str(folder / media), row["text"]["caption_canonical"]))
            params = row["lineage"]["params"]
            personas = (row.get("text") or {}).get("persona_captions") or []
            held = ", ".join(f"{p['category']} ({p['hand']})" for p in row.get("props") or [])
            extra = (f"; also captioned: {' / '.join(personas)}" if personas else "") + (f"; holds {held}" if held else "")
            cards.append({"id": row["row_id"], "media": media, "section": recipe,
                          "title": f"{recipe}: {row['text']['caption_canonical']}",
                          "text": f"rig {row['rig_id']} ({row['split']}); from {params.get('reference')}{extra}",
                          "details": json.dumps({k: params.get(k) for k in ("retime", "travel_h_s", "altitude_h", "mirrored",
                                                                             "tail_sway_deg", "energy_ratio")}, indent=1)})
        log(f"{recipe}: {min(per_action, len(pool))} cards")
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_render, jobs):
                pass
    else:
        for job in jobs:
            _render(job)
    log(f"{len(jobs)} GIFs rendered")
    made = {"d6-v3-fills": "made in code from this body type's own clips (a turn, a flinch or a death added to them)",
            "d7-characters": "moved from Mesh2Motion's hand-made human animation (CC0) onto Forge bodies of many builds"}
    source = made.get(run.parent.name, f"moved from Mesh2Motion's hand-made {family} animation (CC0) onto Forge rigs")
    if run.name == "lizard":
        source = "moved from Mesh2Motion's hand-made iguana animation (CC0) onto lizard and crocodile bodies"
    intro = (f"{run.parent.name}, {run.name}: motion {source}, varied in code. Mark each clip Useful if it reads as its "
             f"caption on this body (the 'also captioned' line must fit too). A section passes at 20 useful of {per_action}.")
    return write_board(folder, cards, title=f"{run.parent.name} board: {run.name}", intro=intro, key=board_key(run, family),
                       pass_share=20 / 24)


def board_key(run: Path, family: str) -> str:
    """The board's storage key. D6 v3's own seven boards keep theirs (decisions already made stay); every other folder
    (the fills, the lizard set, D7) gets its own, or its decisions would mix with the family's original board."""
    run = Path(run)
    return f"d6-v3:{family}" if run.parent.name == "d6-v3" else f"{run.parent.name}:{run.name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.synth.v3_board")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--per-action", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=1, help="processes rendering GIFs")
    args = parser.parse_args(argv)
    print(build(args.run, per_action=args.per_action, seed=args.seed, workers=args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
