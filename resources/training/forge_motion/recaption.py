"""A cache with more wordings per clip, and everything else unchanged (plan step A1).

    python -m forge_motion.recaption --cache CACHE --out NEW_CACHE [--device cpu] [--falls-from-deaths RELEASE]

Motion and skeleton files stay where they are (the new index points at them), and the normalisation statistics, splits,
weights and canonical captions are copied. So a run on the new cache differs from one on the old cache by its sentences
alone. Sentences of the frozen exam, the open-prompt exam and the wording exam are refused."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from text2model_forge.learn.curation.wording import wordings

from .manifest import data_root
from .release import _name

CAPTION_FILES = ("captions.npz", "caption_tokens.npy", "caption_token_lengths.npy")


def exam_sentences(root: Path) -> set[str]:
    """Every sentence an exam asks, by its normalised name."""
    found = set()

    def walk(value):
        if isinstance(value, str):
            found.add(_name(value))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(json.loads((root / "exam-set-v1/exam_set.json").read_text(encoding="utf-8"))["prompts"])
    walk(json.loads((root / "exam-set-v1/open_prompts_v1.json").read_text(encoding="utf-8")))
    wording = json.loads((root / "exam-wording-v1/wording.json").read_text(encoding="utf-8"))
    walk([wording["dev"], wording["confirm"]])
    return found


FALL = "A person falls down."


def deaths_that_fall(release: Path, root: Path) -> set[str]:
    """The release's people "die" rows whose motion passes the exam's fall rule. On 19 December 91 of 103 did, all four
    true falls did and no standing clip did, while training had 3 windows of "fall" and none of these called one."""
    from .exam_rules import score
    from .manifest import _load_window

    found = set()
    for line in (release / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("family") == "humanoid" and row.get("action") == "die":
            spec, clip = _load_window(root / row["file"])
            if score(spec, "humanoid", "fall", clip).get("pass") is True:
                found.add(row["row_id"])
    return found


def recaption(index: dict, cache: Path, refused: set[str], *, common: int = 12, creature: int = 40, seed: int = 0,
              move: bool = True, falls: set[str] | None = None) -> tuple[dict, dict]:
    """The index with each training clip's paraphrases replaced by ``wordings`` (its old ones kept first), and a report.
    ``move``: the new index is for another folder, so it names the old one's files by their full paths."""
    at = (lambda name: str((cache / name).resolve())) if move else (lambda name: name)
    made: dict[tuple, list[str]] = {}
    clips, stats = [], Counter()
    for clip in index["clips"]:
        clip = {**clip, "file": at(clip["file"])}
        if clip["split"] == "train":
            action = "walk_in_place" if " in place" in clip["caption"] and clip["action"] == "walk_forward" else clip["action"]
            key = (clip["caption"], clip["family"], action)
            if key not in made:
                count = common if clip["family"] == "humanoid" else creature
                texts = [*clip.get("paraphrases", []), *wordings(*key, count, seed=seed)]
                made[key] = [t for t in dict.fromkeys(texts) if _name(t) not in refused]
            clip["paraphrases"] = made[key]
            if falls and clip.get("row_id") in falls and clip["family"] == "humanoid" and clip["action"] == "die":
                # The motion is a fall as well as a death: it keeps its own sentences and is also asked for as a fall.
                extra = [FALL, *wordings(FALL, "humanoid", "fall", common, seed=seed)]
                clip["paraphrases"] = list(dict.fromkeys([*made[key], *(t for t in extra if _name(t) not in refused)]))
                stats["deaths also called falls"] += 1
            stats["train clips"] += 1
            stats["reworded clips"] += len(made[key]) > 3
        clips.append(clip)
    skeletons = {key: {**value, **({"file": at(value["file"])} if "file" in value else {})}
                 for key, value in index["skeletons"].items()}
    train = [c for c in clips if c["split"] == "train"]
    sentences = {t for c in train for t in (c["caption"], *c["paraphrases"])}
    before = {t for c in index["clips"] if c["split"] == "train" for t in (c["caption"], *c.get("paraphrases", []))}
    words = lambda texts: len({w for t in texts for w in _name(t).split()})                    # noqa: E731
    report = {**stats, "sentences before": len(before), "sentences after": len(sentences),
              "words before": words(before), "words after": words(sentences),
              "by family": {f: len({t for c in train if c["family"] == f for t in (c["caption"], *c["paraphrases"])})
                            for f in sorted({c["family"] for c in train})}}
    return {**index, "clips": clips, "skeletons": skeletons,
            "wording": {"from_cache": cache.name, "seed": seed, "common": common, "creature": creature}}, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--falls-from-deaths", type=Path, metavar="RELEASE",
                        help="also teach a fall on the release's deaths that pass the exam's fall rule")
    args = parser.parse_args()
    from .data import embed_cache

    if args.out.exists():
        raise SystemExit(f"{args.out} exists; name a new folder")
    cache = args.cache.resolve()
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    falls = deaths_that_fall(args.falls_from_deaths, data_root()) if args.falls_from_deaths else None
    new, report = recaption(index, cache, exam_sentences(data_root() / "train"), falls=falls)
    args.out.mkdir(parents=True)
    for path in cache.iterdir():                                       # statistics and records; never the old sentences
        if path.is_file() and path.name not in (*CAPTION_FILES, "index.json") and not path.name.startswith(("clip_", "skel_")):
            shutil.copy2(path, args.out / path.name)
    (args.out / "index.json").write_text(json.dumps(new), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    embed_cache(args.out, args.device, tokens=True)
    (args.out / "recaption.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("ready:", args.out)


if __name__ == "__main__":
    main()
