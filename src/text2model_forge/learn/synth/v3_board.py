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


def build(run: Path, *, per_action: int = 24, seed: int = 7, log=print) -> Path:
    run = Path(run)
    rows = [json.loads(line) for line in (run / "manifest.jsonl").open(encoding="utf-8")]
    family = rows[0]["family"] if rows else "?"
    by_action: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_action[row["lineage"]["params"].get("recipe") or row["action"]].append(row)
    rng = random.Random(seed)
    folder = run / "review" / "board"
    (folder / "gifs").mkdir(parents=True, exist_ok=True)
    cards = []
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
                spec, clip = load_clip(run / row["file"])
                gif(spec, clip, folder / media, title=row["text"]["caption_canonical"])
            params = row["lineage"]["params"]
            cards.append({"id": row["row_id"], "media": media, "title": f"{recipe}: {row['text']['caption_canonical']}",
                          "text": f"rig {row['rig_id']} ({row['split']}); from {params.get('reference')}",
                          "details": json.dumps({k: params.get(k) for k in ("retime", "travel_h_s", "altitude_h", "mirrored",
                                                                             "tail_sway_deg", "energy_ratio")}, indent=1)})
        log(f"{recipe}: {min(per_action, len(pool))} cards")
    intro = (f"D6 v3, {family}: motion moved from Mesh2Motion's hand-made {family} animation (CC0) onto Forge rigs and "
             f"varied in code. Mark each clip Useful if it reads as the caption on this body. A section passes at 20 "
             f"useful of {per_action}.")
    return write_board(folder, cards, title=f"D6 v3 board: {family}", intro=intro, key=f"d6-v3:{family}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.synth.v3_board")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--per-action", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    print(build(args.run, per_action=args.per_action, seed=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
