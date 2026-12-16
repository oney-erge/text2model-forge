"""Score a T2 run on sentences it never trained on, beside the frozen exam's own wording.

The frozen D5 prompts are the training captions' wording ("A person jumps."), so D5 measures motion for a known
sentence. This exam keeps D5's rigs, actions, rules and seeds and changes only the sentence:

    python -m forge_motion.exam_wording --run RUN [--split dev] [--device cpu]

``dev`` sentences may choose between models; ``confirm`` is scored once, on the release candidate."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from text2model_forge.articulation.contracts import ArticulationSpec

from .baseline import load_exam_set
from .exam_rules import score
from .features import features_to_clip
from .manifest import data_root
from .release import _name


def wording_cases(exam: dict, wording: dict, split: str, seen: set[str]) -> list[dict]:
    """One case per frozen rig, action and sentence (the frozen prompt first). A sentence training saw is refused."""
    cases = []
    for rig in exam["rigs"]:
        for action, prompt in sorted(exam["prompts"].get(rig["family"], {}).items()):
            fresh = wording[split].get(rig["family"], {}).get(action)
            if not fresh:
                raise ValueError(f"No {split} sentence for {rig['family']} {action}")
            leaked = [text for text in fresh if _name(text) in seen or _name(text) == _name(prompt)]
            if leaked:
                raise ValueError(f"Training captions or the frozen exam already use: {leaked}")
            base = {"rig": rig["id"], "family": rig["family"], "action": action}
            cases += [{**base, "kind": "frozen", "prompt": prompt},
                      *({**base, "kind": "fresh", "prompt": text} for text in fresh)]
    return cases


def summarise(rows: list[dict], seeds: int) -> dict:
    """Sentences passing on two of three seeds, by kind and family; and the cases each kind passes."""
    need = math.ceil(2 * seeds / 3)
    by_kind: dict = defaultdict(Counter)
    by_family: dict = defaultdict(Counter)
    by_action: dict = defaultdict(Counter)
    for row in rows:
        passed = row["passes"] >= need
        by_kind[row["kind"]].update(passed=passed, sentences=1)
        by_family[f"{row['family']} {row['kind']}"].update(passed=passed, sentences=1)
        by_action[f"{row['family']} {row['action']} {row['kind']}"].update(passed=passed, sentences=1)
    return {name: {k: dict(v) for k, v in table.items()}
            for name, table in (("kind", by_kind), ("family", by_family), ("action", by_action))}


def run_wording_exam(run: Path, *, split: str = "dev", seeds: tuple[int, ...] = (1, 2, 3), device: str = "cpu",
                     wording_file: Path | None = None, checkpoint: str | None = None, log=print) -> dict:
    from .train import generate_batch, load_generator

    root = data_root() / "train"
    wording = json.loads((wording_file or root / "exam-wording-v1/wording.json").read_text(encoding="utf-8"))
    exam, rigs, refused = load_exam_set(root / "exam-set-v1")
    if refused:
        raise ValueError(f"Frozen rigs changed: {refused}")
    model, meta, stats, path = load_generator(run, checkpoint, device)
    index = json.loads((Path(meta["cache"]) / "index.json").read_text(encoding="utf-8"))
    seen = {_name(text) for clip in index["clips"] if clip["split"] == "train"
            for text in (clip["caption"], *clip.get("paraphrases", []), *clip.get("persona_captions", []))}
    cases = wording_cases(exam, wording, split, seen)
    specs = {key: ArticulationSpec.model_validate_json(p.read_text(encoding="utf-8")) for key, p in rigs.items()}
    text_cache: dict = {}
    rows, started = [], time.monotonic()
    for rig in exam["rigs"]:                                            # one rig at a time: progress, and small batches
        mine = [case for case in cases if case["rig"] == rig["id"]]
        spec = specs[rig["id"]]
        requests = [dict(spec=spec, prompt=case["prompt"], seed=seed) for case in mine for seed in seeds]
        features = generate_batch(model, meta, stats, requests, frames=int(index["window"]), device=device,
                                  text_cache=text_cache, max_batch=16 if device == "cpu" else 64)
        for n, case in enumerate(mine):
            got = [bool(score(spec, case["family"], case["action"], features_to_clip(
                spec, features[n * len(seeds) + k], name=case["prompt"], source=f"forge-t2:{path.name}",
                licence=meta["licence"]["use"]))["pass"]) for k in range(len(seeds))]
            rows.append({**case, "passes": sum(got), "by_seed": got})
        log(f"{rig['id']}: {len(mine)} sentences, {time.monotonic() - started:.0f} s")
    result = {"run": run.name, "checkpoint": path.name, "split": split, "wording_version": wording["version"],
              "seeds": list(seeds), "device": device, "summary": summarise(rows, len(seeds)), "rows": rows,
              "distinct_training_sentences": len(seen), "seconds": round(time.monotonic() - started, 1)}
    out = run / "exam" / f"wording-{split}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    log(json.dumps(result["summary"]["kind"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    run_wording_exam(args.run, split=args.split, device=args.device, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
