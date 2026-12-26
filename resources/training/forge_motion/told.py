"""Training windows that their source describes itself: when each starts, what it shows and in which words (24 December).

``events.py`` has to find a kick in a take. Some captures already say what happens and when: a guard follows a blow, a push was
recorded with the pole that gave it. Their converters (``guards.py``, ``pushes.py``) save the take with a list of ``Told``, and
``windows`` cuts those windows, each also mirrored with its own words, and ``add`` puts them into a cache:

    python -m forge_motion.told --cache CACHE --out NEW_CACHE --runs RUN [RUN ...]

Nothing that ``CACHE`` holds changes, and its statistics stay, so that a model trained on it can go on with the new one."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from text2model_forge.learn.curation import convert as pc
from text2model_forge.learn.curation import profile_d21

from .events import WINDOW

FAULTS = {"jumps", "leaps"}


@dataclass(frozen=True)
class Told:
    """One window: its first frame, its action, its sentences (the first is the caption) and those of its mirror image. ``part``:
    what is counted as one performance, so that many windows of the same thing weigh as one."""

    start: int
    action: str
    said: tuple[str, ...]
    mirrored: tuple[str, ...]
    part: str = ""


def swapped(text: str) -> str:
    """The sentence with left and right exchanged."""
    return text.replace("left", "\0").replace("right", "left").replace("\0", "right")


def save(done: dict, told: list[Told], *, source: str, take_id: str, performer: str, caption: str, rate: float, provenance: dict) -> None:
    """The converted take (``convert.canonicalize``'s answer) with what is told of it."""
    measured = done["measurements"]
    pc._save_converted(done["output"], done["spec"], done["clip"], source_id=source, take_id=take_id, performer_id=performer, rig_id=performer,
                       caption_original=caption, fps_source=rate, units_to_m=1.0, rest_height=float(measured["rest_height"]),
                       ground_z_source=float(measured["ground_z_source"]), transform=done["transform"], flags=done["flags"], measurements=measured,
                       provenance=json.dumps({"source_id": source, "bucket": "commercial", "use": "commercial", **provenance,
                                              "told": [asdict(one) for one in told]}, sort_keys=True))


def windows(job: tuple[str, str]) -> list[dict]:
    """The windows of one take: (file, folder) -> rows without their split, as ``event_cache`` makes them."""
    from text2model_forge.learn.motion_features import clip_features, features_to_clip

    from .check import check
    from .event_cache import _features
    from .mirror import mirror_clip, partners

    file, folder = job
    take, out = profile_d21.load_take(Path(file)), []
    for told in (Told(**one) for one in take.provenance.get("told", ())):
        if told.start < 0 or told.start + WINDOW > len(take.positions):
            continue
        window = profile_d21._window(take, told.start, told.start + WINDOW)[0]
        if {fault["fault"] for fault in check(take.spec, window, told.action)["faults"]} & FAULTS:
            continue
        spec, features = _features(take.spec, window)
        looks, pair = [("", features, told.said)], partners(spec)
        if pair is not None:
            looks.append(("|mirror", clip_features(spec, mirror_clip(spec, features_to_clip(spec, features.astype(np.float64)), pair)).astype(np.float32),
                          told.mirrored))
        for mark, data, said in looks:
            row = f"{take.take_id}-t{told.start:05d}-{told.action}{mark}"
            path = Path(folder) / f"event_{hashlib.sha1(row.encode()).hexdigest()[:16]}.npy"
            np.save(path, data)
            out.append({"row_id": row, "action": told.action, "caption": said[0], "said": list(said[1:]), "mirrored": bool(mark), "file": str(path.resolve()),
                        "spec": spec.model_dump_json(), "take_id": take.take_id, "source_id": take.source_id, "performer": take.performer_id,
                        "performance": f"{take.performer_id}-{told.part or take.take_id}"})
    return out


def add(cache: Path, out: Path, runs: list[Path], *, workers: int = 6, log=print) -> dict:
    """``cache`` with the told windows of the ``runs`` as ``out``. One performer in twelve is kept for validation where a source has
    twelve or more. A performance weighs what one of the same action did before."""
    from .event_cache import _clip, _exam_wordings, _skeleton, weigh
    from .manifest import data_root
    from .mirror import copy_with_sentences
    from .release import _name

    cache, out = Path(cache), Path(out)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    motion = out.parent / f"{out.name}-motion"
    motion.mkdir(parents=True, exist_ok=True)
    files = sorted(path for run in runs for path in Path(run).glob("converted/*/*.npz"))
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for found in pool.map(windows, [(str(path), str(motion)) for path in files], chunksize=4) for row in found]
    people = defaultdict(set)
    for row in rows:
        people[row["source_id"]].add(row["performer"])
    kept_back = {who for source in people.values() if len(source) >= 12 for who in sorted(source)[::12]}
    held, shown, new_skeletons, made = _exam_wordings(data_root() / "train"), Counter((r["performance"], r["mirrored"], r["action"]) for r in rows), {}, []
    for row in rows:
        key = _skeleton(row["spec"], index["skeletons"], new_skeletons, motion)
        made.append(_clip(row, [text for text in row["said"] if _name(text) not in held], key, "val" if row["performer"] in kept_back else "train",
                          f"{row['source_id']}:{row['performer']}", None, row["performance"], 1.0 / shown[row["performance"], row["mirrored"], row["action"]]))
    weigh(index["clips"], made)
    index["skeletons"] = {**index["skeletons"], **new_skeletons}
    train = [clip for clip in made if clip["split"] == "train"]
    census = {"windows": len(made), "train": dict(Counter(clip["action"] for clip in train)), "people": {source: len(who) for source, who in people.items()},
              "performances": {action: len({clip["performance_id"] for clip in train if clip["action"] == action}) for action in sorted({c["action"] for c in train})}}
    sentences = {text for clip in made for text in (clip["caption"], *clip["paraphrases"])}
    copy_with_sentences(cache, out, index, index["clips"] + made, sentences, {"told": census})
    log(json.dumps(census, indent=1))
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="what forge_motion.guards and forge_motion.pushes wrote")
    args = parser.parse_args()
    add(args.cache, args.out, args.runs)


if __name__ == "__main__":
    main()
