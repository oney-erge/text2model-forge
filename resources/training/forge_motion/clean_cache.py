"""A cache without the training windows in which a joint is thrown or a limb leaps in one frame (23 December).

    python -m forge_motion.clean_cache --cache CACHE --out NEW_CACHE

T2 gives back what it was shown: 99 of its 1,320 delivered people's clips threw a joint in one frame and 36 had a limb that
was somewhere else in the next. The checker (``check.py``) finds the same two faults in 756 and 104 of the 26,761 people's
windows it was trained on, and a leap in 309 of the 7,966 creatures' windows, 192 of them made by our own generator through the
foot planting that was repaired the same day. Such a window is left out of training; validation and test windows stay, and so
do the feature statistics, so a run on this cache is compared with the runs before it."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.learn.motion_features import features_to_clip

LEFT_OUT = ("jumps", "leaps")


def _work(job: tuple[str, list[tuple[int, str]]]) -> list[tuple[int, list[str]]]:
    """(skeleton file, [(position, clip file)]) -> (position, which of the two faults it has)."""
    from .check import check

    file, clips = job
    with np.load(file, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    out = []
    for position, source in clips:
        faults = {fault["fault"] for fault in check(spec, features_to_clip(spec, np.load(source).astype(np.float64)))["faults"]}
        out.append((position, sorted(faults & set(LEFT_OUT))))
    return out


def build(cache: Path, out: Path, *, workers: int | None = None, log=print) -> dict:
    from .mirror import copy_with_sentences

    cache, out = Path(cache), Path(out)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    by_skeleton: dict[str, list[tuple[int, str]]] = {}
    for position, clip in enumerate(index["clips"]):
        if clip["split"] == "train":
            by_skeleton.setdefault(clip["skeleton"], []).append((position, str((cache / clip["file"]).resolve())))
    jobs = [(str((cache / index["skeletons"][key]["file"]).resolve()), clips[n:n + 200])
            for key, clips in by_skeleton.items() for n in range(0, len(clips), 200)]
    workers = max(1, min(12, (os.cpu_count() or 2) - 2)) if workers is None else workers
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            found = dict(row for part in pool.map(_work, jobs, chunksize=2) for row in part)
    else:
        found = dict(row for job in jobs for row in _work(job))
    clips = [clip for position, clip in enumerate(index["clips"]) if not found.get(position)]
    gone = [index["clips"][position] for position, faults in found.items() if faults]
    census = {"left_out": len(gone), "of_training_windows": len(found),
              "by_fault": dict(Counter(fault for faults in found.values() for fault in faults)),
              "by_family": dict(Counter(clip.get("family") for clip in gone)),
              "by_action": dict(Counter(clip.get("action") for clip in gone).most_common()),
              "by_source": dict(Counter(clip.get("source_id") for clip in gone).most_common())}
    copy_with_sentences(cache, out, index, clips, set(), {"clean": census})
    log(f"{len(gone)} of {len(found)} training windows left out: {census['by_fault']}; by family {census['by_family']}")
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.cache, args.out)


if __name__ == "__main__":
    main()
