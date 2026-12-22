"""Score a T2 run on sentences it never trained on, beside the frozen exam's own wording.

The frozen D5 prompts are the training captions' wording ("A person jumps."), so D5 measures motion for a known
sentence. This exam keeps D5's rigs, actions, rules and seeds and changes only the sentence:

    python -m forge_motion.exam_wording --run RUN [--split dev] [--device cpu] [--rigs RIG ...] [--seeds 1 2 3]

``dev`` sentences may choose between models; ``confirm`` is scored once, on the release candidate. All nine rigs with
three seeds take minutes on a GPU and hours on a CPU: there, name a few rigs and one seed. Results are saved after each
rig and action, and a rerun with the same settings continues."""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from text2model_forge.articulation.contracts import ArticulationSpec

from .baseline import load_exam_set
from .exam_rules import RULES_VERSION, score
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


def read_sentences(cases: list[dict], ask=None) -> dict[tuple[str, str], dict]:
    """The product's route for a sentence (``direct``): the local 9B names the actions, and the motion model gets the
    sentence it learned for each. The reader sees only the sentence and the body's family, never the case's action. An
    unreadable sentence goes to the model as it is.

    The product animates every step it reads. So when the case's action is one of the steps, that step is the one
    examined: "crouches a little and then leaps straight up" read as a crouch and a jump is a jump made, where taking
    the first step alone called it a miss (20 December). Otherwise the first step is examined."""
    from .direct import ask_ollama, known_sentence, read_request

    ask = ask or ask_ollama
    out: dict[tuple[str, str], dict] = {}
    for case in cases:
        key = (case["family"], case["prompt"])
        if key in out:
            continue
        try:
            steps = read_request(case["prompt"], case["family"], ask=ask)
            step = next((s for s in steps if s.action == case["action"]), steps[0])
            out[key] = {"read_as": step.action, "sentence": known_sentence(case["family"], step.action, step.style, step.direction, step.holding),
                        "steps": [s.action for s in steps]}
        except (ValueError, KeyError) as error:
            out[key] = {"read_as": None, "sentence": case["prompt"], "reader_error": str(error)[:200]}
    return out


def unload_reader(url: str = "http://127.0.0.1:11434") -> None:
    """Give the reader's GPU memory back before the motion model's batches."""
    try:
        with urllib.request.urlopen(f"{url}/api/ps", timeout=10) as reply:
            loaded = json.loads(reply.read()).get("models", [])
        for model in loaded:
            body = json.dumps({"model": model["name"], "keep_alive": 0}).encode()
            urllib.request.urlopen(urllib.request.Request(f"{url}/api/generate", body, {"Content-Type": "application/json"}),
                                   timeout=60).read()
    except OSError as error:
        print(f"the reader stayed loaded: {error}")


def run_wording_exam(run: Path, *, split: str = "dev", seeds: tuple[int, ...] = (1, 2, 3), device: str = "cpu",
                     wording_file: Path | None = None, checkpoint: str | None = None, only: list[str] | None = None,
                     reader: bool = False, ask=None, cfg: float = 3.0, reader_model: Path | None = None, log=print) -> dict:
    from .core_body import sample_clips
    from .deliver import finish_for_delivery
    from .train import load_generator

    if reader_model is not None:                  # the stand-alone reader (reader_small) in place of the 9B
        from .reader_small import SmallReader

        reader, ask = True, SmallReader.load(Path(reader_model)).ask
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
    started = time.monotonic()
    partial = "" if not only and len(seeds) == 3 else f"-{'+'.join(only or ['all'])}-seeds{''.join(map(str, seeds))}"
    guided = "" if cfg == 3.0 else f"-cfg{cfg:g}"                # the usual guidance keeps the usual file name
    kind = "-small" if reader_model is not None else "-reader2" if reader else ""
    out = run / "exam" / f"wording-{split}{partial}{kind}{guided}.json"
    settings = {"run": run.name, "checkpoint": path.name, "split": split, "wording_version": wording["version"],
                "rules": RULES_VERSION, "judged": "as delivered",
                "seeds": list(seeds), "rigs": only, "device": device, "distinct_training_sentences": len(seen),
                **({"reader": "small:" + Path(reader_model).name if reader_model is not None else "any-step-v2"} if reader else {}),
                **({"cfg": cfg} if cfg != 3.0 else {})}
    readings: dict = {}
    if reader:
        readings = read_sentences(cases, ask)
        if ask is None:                           # the 9B was the reader: give its memory back to the motion model
            unload_reader()
    rows = []
    if out.exists():
        saved = json.loads(out.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in settings} == settings:
            rows = saved["rows"]
    done = {(row["rig"], row["action"]) for row in rows}
    groups: dict[tuple, list[dict]] = {}
    for case in cases:
        if (not only or case["rig"] in only) and (case["rig"], case["action"]) not in done:
            groups.setdefault((case["rig"], case["action"]), []).append(case)
    for (rig, action), mine in groups.items():
        spec = specs[rig]
        said = [readings.get((case["family"], case["prompt"]), {"sentence": case["prompt"]}) for case in mine]
        requests = [dict(spec=spec, prompt=read["sentence"], seed=seed) for read in said for seed in seeds]
        sampled = sample_clips(model, meta, stats, requests, source=f"forge-t2:{path.name}", frames=int(index["window"]), device=device,
                               text_cache=text_cache, cfg=cfg)
        for n, case in enumerate(mine):
            got = [bool(score(spec, case["family"], action, finish_for_delivery(spec, action, sampled[n * len(seeds) + k]))["pass"])
                   for k in range(len(seeds))]                       # as delivered, by today's rules (22 December)
            rows.append({**case, "passes": sum(got), "by_seed": got,
                         **({"read_as": said[n]["read_as"], "sent": said[n]["sentence"],
                             "steps": said[n].get("steps")} if reader else {})})
        result = {**settings, "summary": summarise(rows, len(seeds)), "rows": rows, "seconds": round(time.monotonic() - started, 1)}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        log(f"{rig} {action}: {[row['passes'] for row in rows[-len(mine):]]} of {len(seeds)}, {time.monotonic() - started:.0f} s")
    result = {**settings, "summary": summarise(rows, len(seeds)), "rows": rows, "seconds": round(time.monotonic() - started, 1)}
    log(json.dumps(result["summary"]["kind"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint")
    parser.add_argument("--rigs", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--cfg", type=float, default=3.0, help="guidance strength of the sampler (3 is the usual)")
    parser.add_argument("--reader-model", type=Path, help="a folder made by reader_small train: read the sentences with it, not the 9B")
    parser.add_argument("--reader", action="store_true",
                        help="send each sentence through the local 9B reader first, as the product does")
    args = parser.parse_args()
    run_wording_exam(args.run, split=args.split, device=args.device, checkpoint=args.checkpoint, only=args.rigs,
                     seeds=tuple(args.seeds), reader=args.reader, cfg=args.cfg,
                     reader_model=args.reader_model)


if __name__ == "__main__":
    main()
