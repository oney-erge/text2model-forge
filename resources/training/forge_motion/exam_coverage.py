"""Score a T2 run on every action the reader offers (the coverage exam, plan of 20 December).

The new-sentence exam asks people for nine actions. The reader offers some forty, and block, dodge, cast, die and the
rest were sampled in the release exam without a rule, so nobody had judged them. This exam asks each frozen rig for
every action its family is offered, in the sentence the product sends (``direct.known_sentence``) and in the cell's
commonest training captions, three tries each:

    python -m forge_motion.exam_coverage --run RUN [--device cuda] [--seeds 1 2 3] [--sentences 4] [--cfg 3]

The exam's rule judges a try where it has one. A try no rule reads is kept unjudged (``None``); every clip is saved
under ``RUN/exam/coverage/``, so a critic can judge those and be compared with the rules on the rest. Each cell is
reported with the number of distinct performances training holds for it. Results are saved after each rig and action,
and a rerun with the same settings continues.

The GPU only samples (``--sample-only``, 22 December): ``--rescore`` then judges the saved clips on the processor, side by side,
each as the product hands it over (feet planted, settled) and by today's rules, whose version is written into the result. A
request is answered when one of its tries passes; the share of single tries, and both by skeleton, stand beside it.

``--creatures`` is the creatures' own exam (21 December): the exam above gives a creature's action one sentence on one rig, so
three draws decide it. Here every action is asked in the product's sentence on three bodies a family, the frozen one and two
new ones checked against every training skeleton, four tries each: twelve draws a cell, in ``coverage-creatures.json``."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.learn.synth.rigs import make_rig

from .baseline import load_exam_set
from .direct import actions_for, as_asked, known_sentence
from .exam_rules import RULES_VERSION, score
from .manifest import data_root
from .release import _name, skeleton_key


def training_cells(index: dict) -> dict[tuple[str, str], dict]:
    """For every family and action of the training split: its windows, its distinct performances and its captions,
    commonest first."""
    cells: dict[tuple[str, str], dict] = defaultdict(lambda: {"windows": 0, "performances": set(), "captions": Counter()})
    for clip in index["clips"]:
        if clip["split"] != "train":
            continue
        cell = cells[(clip["family"], clip["action"])]
        cell["windows"] += 1
        cell["performances"].add(clip.get("performance_id") or clip.get("row_id"))
        cell["captions"][clip["caption"]] += 1
    return {key: {"windows": cell["windows"], "performances": len(cell["performances"]),
                  "captions": [text for text, _ in cell["captions"].most_common()]} for key, cell in cells.items()}


def coverage_cases(exam: dict, cells: dict[tuple[str, str], dict], sentences: int = 4) -> list[dict]:
    """One case per frozen rig, offered action and sentence: the product's sentence first, then the cell's commonest
    training captions that differ from it."""
    cases = []
    for rig in exam["rigs"]:
        family = rig["family"]
        for action in actions_for(family):
            cell = cells.get((family, action), {"windows": 0, "performances": 0, "captions": []})
            texts = [known_sentence(family, action)]
            for caption in cell["captions"]:
                if len(texts) >= sentences:
                    break
                if _name(caption) not in {_name(text) for text in texts}:
                    texts.append(caption)
            cases += [{"rig": rig["id"], "family": family, "action": action, "prompt": text,
                       "kind": "product" if n == 0 else "training", "sentence": n,
                       # The action is taught, but never in this sentence: a failure may be the question's (21 December).
                       "untaught": bool(cell["captions"]) and _name(text) not in {_name(caption) for caption in cell["captions"]}}
                      for n, text in enumerate(texts)]
    return cases


# The exam's name says how it asks. "coverage" (to 21 December) asked some cells in words they were never taught ("steps sideways
# forward", a creature's turn without its side) and a creature to walk on the spot in words; "coverage-v2" asks as the product now does.
# Results of the two are kept apart and never compared with each other.
EXAM = "coverage-v2"
NEW_BODY_SEEDS = (90001, 90002)          # far from the seeds data was made with; each body is still checked against training


def creature_set(exam: dict, specs: dict[str, ArticulationSpec], index: dict) -> tuple[dict, dict[str, ArticulationSpec]]:
    """The frozen creature rigs and two new bodies for each of their families, none on a skeleton training holds."""
    frozen = [rig for rig in exam["rigs"] if rig["family"] != "humanoid"]
    families = list(dict.fromkeys(rig["family"] for rig in frozen))
    used = {clip["skeleton"] for clip in index["clips"] if clip["family"] in families}
    trained = set()
    for key in used:
        with np.load(index["skeletons"][key]["file"], allow_pickle=False) as data:
            trained.add(skeleton_key(str(data["spec_json"])))
    rigs, out = list(frozen), {rig["id"]: specs[rig["id"]] for rig in frozen}
    for family in families:
        for seed in NEW_BODY_SEEDS:
            spec, name = make_rig(family, seed=seed), f"new-{family}-{seed}"
            if skeleton_key(spec.model_dump_json()) in trained:
                raise ValueError(f"{name} is a training skeleton")
            rigs.append({"id": name, "family": family})
            out[name] = spec
    return {**exam, "rigs": rigs}, out


def summarise(rows: list[dict], cells: dict[tuple[str, str], dict]) -> dict:
    """By family and action: tries, judged tries and passes, sentences that pass within their tries, and what training
    holds. Then the totals over judged cells, and the cells no rule reads."""
    table: dict[str, dict] = {}
    for row in rows:
        cell = cells.get((row["family"], row["action"]), {"windows": 0, "performances": 0})
        entry = table.setdefault(f"{row['family']} {row['action']}", {
            "tries": 0, "judged": 0, "passed": 0, "sentences": 0, "sentences_judged": 0, "sentences_delivered": 0,
            "performances": cell["performances"], "windows": cell["windows"]})
        judged = [verdict for verdict in row["by_seed"] if verdict is not None]
        entry["tries"] += len(row["by_seed"])
        entry["judged"] += len(judged)
        entry["passed"] += sum(judged)
        entry["sentences"] += 1
        entry["sentences_judged"] += bool(judged)
        entry["sentences_delivered"] += any(judged)
    for entry in table.values():
        entry["try_rate"] = round(entry["passed"] / entry["judged"], 3) if entry["judged"] else None
        entry["delivered_rate"] = (round(entry["sentences_delivered"] / entry["sentences_judged"], 3)
                                   if entry["sentences_judged"] else None)
    judged = {name: entry for name, entry in table.items() if entry["judged"]}
    rigs: dict[str, dict] = {}
    for row in rows:
        verdicts = [verdict for verdict in row["by_seed"] if verdict is not None]
        if verdicts:
            rig = rigs.setdefault(row["rig"], {"family": row["family"], "tries": 0, "passed": 0, "requests": 0, "answered": 0})
            rig["tries"] += len(verdicts)
            rig["passed"] += sum(verdicts)
            rig["requests"] += 1
            rig["answered"] += any(verdicts)
    tries, passed = sum(rig["tries"] for rig in rigs.values()), sum(rig["passed"] for rig in rigs.values())
    asked = sum(entry["sentences_judged"] for entry in judged.values())
    return {"cells": dict(sorted(table.items())), "by_rig": rigs, "tries_judged": tries, "tries_passed": passed,
            "judged_cells": len(judged), "unjudged_cells": sorted(set(table) - set(judged)),
            "sentences_delivered": sum(entry["sentences_delivered"] for entry in judged.values()), "sentences_judged": asked,
            "delivered_rate": round(sum(e["sentences_delivered"] for e in judged.values()) / asked, 3) if asked else None,
            "asked_in_untaught_words": sorted({f"{row['family']} {row['action']}: {row['prompt']}" for row in rows if row.get("untaught")}),
            "cells_under_70": sorted(name for name, entry in judged.items() if entry["delivered_rate"] < 0.7)}


def run_coverage_exam(run: Path, *, seeds: tuple[int, ...] = (1, 2, 3), device: str = "cpu", checkpoint: str | None = None,
                      sentences: int = 4, only: list[str] | None = None, cfg: float = 3.0, steps: int | None = None, creatures: bool = False,
                      early_cfg: float | None = None, actions: list[str] | None = None, judge: bool = True, asked_of: Path | None = None,
                      log=print) -> dict:
    from .core_body import sample_clips
    from .train import load_generator

    root = data_root() / "train"
    exam, rigs, refused = load_exam_set(root / "exam-set-v1")
    if refused:
        raise ValueError(f"Frozen rigs changed: {refused}")
    model, meta, stats, path = load_generator(run, checkpoint, device)
    sampler = {"steps": getattr(model, "STEPS", None), "shift": getattr(model, "SHIFT", None), "guided_until": getattr(model, "GUIDED_UNTIL", None)}
    index = json.loads((Path(meta["cache"]) / "index.json").read_text(encoding="utf-8"))
    # Two runs are compared on the same sentences: ``asked_of`` is the cache whose commonest captions are asked, where the run's own differ.
    cells = training_cells(index if asked_of is None else json.loads((Path(asked_of) / "index.json").read_text(encoding="utf-8")))
    specs = {key: ArticulationSpec.model_validate_json(p.read_text(encoding="utf-8")) for key, p in rigs.items()}
    if creatures:
        exam, specs = creature_set(exam, specs, index)
        sentences, seeds = 1, (1, 2, 3, 4)
    cases = coverage_cases(exam, cells, sentences)
    partial = "-creatures" if creatures and not only else "" if not only and len(seeds) == 3 else f"-{'+'.join(only or ['all'])}-seeds{''.join(map(str, seeds))}"
    guided = ("" if cfg == 3.0 else f"-cfg{cfg:g}") + ("" if early_cfg is None else f"-early{early_cfg:g}") + ("" if not actions else f"-{'+'.join(actions)}") + ("" if steps is None else f"-steps{steps}")
    name = f"{EXAM}{partial}{guided}"
    out, clips = run / "exam" / f"{name}.json", run / "exam" / name
    settings = {"run": run.name, "checkpoint": path.name, "seeds": list(seeds), "rigs": only, "sentences": sentences,
                "device": device, **({"asked_of": Path(asked_of).name} if asked_of is not None else {}), **({"cfg": cfg} if cfg != 3.0 else {}), **({"early_cfg": early_cfg} if early_cfg is not None else {}), "sampler": sampler if steps is None else {**sampler, "steps": steps}}
    rows = []
    if out.exists():
        saved = json.loads(out.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in settings} == settings:
            rows = saved["rows"]
    done = {(row["rig"], row["action"]) for row in rows}
    if creatures:
        (clips / "rigs").mkdir(parents=True, exist_ok=True)
        for key, spec in specs.items():
            (clips / "rigs" / f"{key}.json").write_text(spec.model_dump_json(), encoding="utf-8")
    groups: dict[tuple, list[dict]] = {}
    for case in cases:
        if (not actions or case["action"] in actions) and (not only or case["rig"] in only) and (case["rig"], case["action"]) not in done:
            groups.setdefault((case["rig"], case["action"]), []).append(case)
    text_cache: dict = {}
    started = time.monotonic()

    def result() -> dict:
        return {**settings, "rules": RULES_VERSION if judge else None, "judged": "as sampled" if judge else "not yet", "summary": summarise(rows, cells), "rows": rows, "seconds": round(time.monotonic() - started, 1)}

    for (rig, action), mine in groups.items():
        spec = specs[rig]
        requests = [dict(spec=spec, prompt=case["prompt"], seed=seed, action=action) for case in mine for seed in seeds]
        sampled = sample_clips(model, meta, stats, requests, source=f"forge-t2:{path.name}", frames=int(index["window"]), device=device,
                               text_cache=text_cache, cfg=cfg, steps=steps, **({} if early_cfg is None else {"early_cfg": early_cfg}))
        (clips / rig).mkdir(parents=True, exist_ok=True)
        for n, case in enumerate(mine):
            got, files, rule = [], [], None
            for k, seed in enumerate(seeds):
                clip = sampled[n * len(seeds) + k]
                clip = as_asked(case["family"], action, clip) if case["kind"] == "product" else clip
                verdict = score(spec, case["family"], action, clip) if judge else {"pass": None}
                rule = verdict.get("rule") or rule
                got.append(None if verdict["pass"] is None else bool(verdict["pass"]))
                files.append(f"{rig}/{action}_{case['sentence']}_{seed}.npz")
                clip.save(clips / files[-1])
            rows.append({**case, "rule": rule, "by_seed": got, "files": files})
        out.write_text(json.dumps(result(), indent=1), encoding="utf-8")
        log(f"{rig} {action}: {[row['by_seed'] for row in rows[-len(mine):]]}, {time.monotonic() - started:.0f} s")
    final = result()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(final, indent=1), encoding="utf-8")
    summary = final["summary"]
    if summary["asked_in_untaught_words"]:
        log(f"asked in words training never had: {'; '.join(summary['asked_in_untaught_words'])}")
    log(f"coverage: {summary['sentences_delivered']} of {summary['sentences_judged']} judged sentences delivered within "
        f"{len(seeds)} tries, {summary['judged_cells']} cells judged, {len(summary['unjudged_cells'])} without a rule, "
        f"{len(summary['cells_under_70'])} judged cells under 70%")
    return final


_SPECS: dict[str, ArticulationSpec] = {}          # a judging process keeps the skeletons it has read


def _judge(job: tuple[str, str, str, str, bool]) -> tuple[bool | None, str | None, bool]:
    """One saved clip's verdict, its rule and whether a limb leaps in it: (skeleton as JSON, family, action, file, as delivered)."""
    from .check import leaps

    spec_json, family, action, file, delivered = job
    spec = _SPECS.get(spec_json)
    if spec is None:
        spec = _SPECS[spec_json] = ArticulationSpec.model_validate_json(spec_json)
    clip = MotionClip.load(Path(file))
    if delivered:
        from .deliver import finish_for_delivery

        clip = finish_for_delivery(spec, action, clip)
    verdict = score(spec, family, action, clip)
    return None if verdict["pass"] is None else bool(verdict["pass"]), verdict.get("rule"), bool(leaps(spec, clip))


def rescore(run: Path, name: str = EXAM, *, delivered: bool = True, workers: int | None = None, log=print) -> dict:
    """Judge the saved clips of an exam with today's rules (no model, no GPU), as they are delivered. The first result stays as it
    was; the new one goes to ``NAME-rescored.json`` with the rules' version, and two runs are compared only under the same one."""
    exam, rigs, refused = load_exam_set(data_root() / "train" / "exam-set-v1")
    if refused:
        raise ValueError(f"Frozen rigs changed: {refused}")
    saved = json.loads((run / "exam" / f"{name}.json").read_text(encoding="utf-8"))
    specs = {key: p.read_text(encoding="utf-8") for key, p in rigs.items()}
    for path in sorted((run / "exam" / name / "rigs").glob("*.json")):       # an exam with bodies of its own keeps them beside its clips
        specs[path.stem] = path.read_text(encoding="utf-8")
    jobs = [(specs[row["rig"]], row["family"], row["action"], str(run / "exam" / name / file), delivered)
            for row in saved["rows"] for file in row["files"]]
    workers = max(1, min(12, (os.cpu_count() or 2) - 2)) if workers is None else workers
    if workers > 1 and len(jobs) > 50:
        with ProcessPoolExecutor(workers) as pool:
            verdicts = iter(list(pool.map(_judge, jobs, chunksize=8)))
    else:
        verdicts = iter([_judge(job) for job in jobs])
    rows = []
    for row in saved["rows"]:
        got = [next(verdicts) for _ in row["files"]]
        rows.append({**row, "rule": next((rule for _, rule, _ in got if rule), None), "by_seed": [passed for passed, _, _ in got],
                     "leaps": [leap for _, _, leap in got]})
    # No rule sees a limb that is somewhere else in the next frame (23 December): counted for every clip, ruled or not.
    leaping = {kind: [sum(sum(row["leaps"]) for row in rows if (row["family"] == "humanoid") == (kind == "people")),
                      sum(len(row["leaps"]) for row in rows if (row["family"] == "humanoid") == (kind == "people"))]
               for kind in ("people", "creatures")}
    cells = {tuple(key.split(" ", 1)): cell for key, cell in saved["summary"]["cells"].items()}
    final = {**saved, "rows": rows, "summary": summarise(rows, cells), "rescored_from": f"{name}.json",
             "rules": RULES_VERSION, "judged": "as delivered" if delivered else "as sampled", "clips_with_a_leap": leaping}
    (run / "exam" / f"{name}-rescored.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    s = final["summary"]
    log(f"{run.name} {name}, rules {RULES_VERSION}: {s['sentences_delivered']} of {s['sentences_judged']} requests answered, "
        f"{s['tries_passed']} of {s['tries_judged']} tries, {s['judged_cells']} cells judged, {len(s['unjudged_cells'])} without a rule; "
        f"under 70%: {', '.join(s['cells_under_70']) or 'none'}")
    log("  clips with a limb that leaps in one frame: " + ", ".join(f"{kind} {n} of {of}" for kind, (n, of) in leaping.items()))
    for rig, r in s["by_rig"].items():
        log(f"  {rig}: {r['answered']} of {r['requests']} requests, {r['passed']} of {r['tries']} tries ({r['passed'] / r['tries']:.0%})")
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--rescore", nargs="?", const=EXAM, metavar="NAME",
                        help="judge the saved clips of this exam again with today's rules; no model runs")
    parser.add_argument("--as-sampled", action="store_true", help="with --rescore: judge the raw samples, not what is delivered")
    parser.add_argument("--sample-only", action="store_true", help="only sample and save; judge afterwards with --rescore, off the GPU")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--sentences", type=int, default=4, help="sentences a cell: the product's and its commonest captions")
    parser.add_argument("--creatures", action="store_true", help="the creatures' own exam: three bodies a family, twelve tries an action")
    parser.add_argument("--rigs", nargs="+", help="only these frozen rigs")
    parser.add_argument("--cfg", type=float, default=3.0, help="guidance strength of the sampler (3 is the usual)")
    parser.add_argument("--actions", nargs="+", help="only these actions")
    parser.add_argument("--asked-of", type=Path, metavar="CACHE", help="ask this cache's commonest captions, to compare with the run trained on it")
    parser.add_argument("--early-cfg", type=float, help="guidance strength while the sentence decides the action (the first fifth)")
    parser.add_argument("--steps", type=int, help="sampler steps (default: the model's own, FlowT2.STEPS)")
    args = parser.parse_args()
    if args.rescore:
        rescore(args.run, args.rescore, delivered=not args.as_sampled)
        return
    run_coverage_exam(args.run, seeds=tuple(args.seeds), device=args.device, checkpoint=args.checkpoint,
                      sentences=args.sentences, only=args.rigs, cfg=args.cfg, steps=args.steps, creatures=args.creatures,
                      early_cfg=args.early_cfg, actions=args.actions, judge=not args.sample_only, asked_of=args.asked_of)


if __name__ == "__main__":
    main()
