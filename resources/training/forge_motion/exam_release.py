"""Score M4 checkpoints on the frozen D5 rigs and the release holdout sets."""

from __future__ import annotations

import html
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.ik import plant_feet

from .baseline import load_exam_set
from .exam_rules import score
from .features import features_to_clip
from .manifest import _action, data_root
from .release import _name, exam_matches


def release_cases(cache: Path, index: dict, exam_folder: Path) -> list[dict]:
    """Use the same native representatives as the CPU reference audit."""
    exam_hash = index["release_cache"].get("exam_sha256")
    if exam_hash and not exam_matches(exam_folder, "exam_set.json", exam_hash):
        raise ValueError("The frozen D5 exam changed after the release cache was built")
    exam, rigs, refused = load_exam_set(exam_folder)
    if refused or not rigs:
        raise ValueError(f"The release exam needs all frozen D5 rigs. Failed rig checks: {refused}")

    seen = {_name(text) for clip in index["clips"] if clip["split"] == "train"
            for text in (clip["caption"], *clip.get("paraphrases", []), *clip.get("persona_captions", []))}
    frozen = {key: ArticulationSpec.model_validate_json(path.read_text(encoding="utf-8")) for key, path in rigs.items()}
    cases = [{"cohort": "frozen D5", "rig": rig["id"], "family": rig["family"], "action": action,
              "prompt": prompt, "caption_seen_in_train": _name(prompt) in seen, "spec": frozen[rig["id"]]}
             for rig in exam["rigs"] for action, prompt in sorted(exam["prompts"].get(rig["family"], {}).items())]

    representatives = {}
    for clip in index["clips"]:
        if clip["split"] == "test" and clip["rig"] == "native" and clip.get("holdout"):
            representatives.setdefault((clip["holdout"], clip["family"], _action(clip)), clip)
    if not representatives:
        raise ValueError("The release cache has no native holdout cases")
    skeletons = {}
    for (cohort, family, action), example in sorted(representatives.items()):
        rig = example["skeleton"]
        if rig not in skeletons:
            with np.load(cache / index["skeletons"][rig]["file"], allow_pickle=False) as saved:
                skeletons[rig] = ArticulationSpec.model_validate_json(str(saved["spec_json"]))
        caption = example["caption"]
        cases.append({"cohort": cohort, "rig": rig, "family": family, "action": action, "prompt": caption,
                      "caption_seen_in_train": _name(caption) in seen, "spec": skeletons[rig],
                      "props": example.get("props"), "loop": example.get("loop", False),
                      "reference_row_id": example["row_id"], "performance_id": example["performance_id"]})
    return cases


def evaluate(cases: list[dict], make_clip, out: Path, *, seeds: tuple[int, ...], gifs: bool) -> dict:
    """Measure generated or saved clips identically, leaving unruled cases for visual review."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("The exam seeds must be nonempty and distinct")
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    cells = []
    rig_files = {}
    need = math.ceil(2 * len(seeds) / 3)
    previews: list[tuple] = []
    for number, case in enumerate(cases, 1):
        record = {k: v for k, v in case.items() if k != "spec"}
        spec = case["spec"]
        spec_json = spec.model_dump_json()
        if spec_json not in rig_files:
            rig_path = out / f"rig-{len(rig_files) + 1:03d}.json"
            rig_path.write_text(spec_json, encoding="utf-8")
            rig_files[spec_json] = rig_path.name
        record["rig_file"] = rig_files[spec_json]
        scores = []
        for seed in seeds:
            clip = make_clip(case, seed)
            stem = f"case-{number:03d}-{seed}"
            clip_path = out / f"{stem}.npz"
            clip.save(clip_path)
            verdict = score(spec, case["family"], case["action"], clip)
            row = {"seed": seed, "file": clip_path.name, **verdict}
            scores.append(row)
            if gifs and seed == seeds[0]:
                image = out / f"{stem}.gif"
                previews.append(((spec, clip), image, case["prompt"]))
                row["preview"] = image.name
        judged = [s["pass"] for s in scores if s["pass"] is not None]
        passes = sum(judged)
        status = "visual review" if len(judged) < len(seeds) else "pass" if passes >= need else "fail"
        counts[case["cohort"]][status] += 1
        cells.append({**record, "verdict": status, "passes": passes, "scored": len(judged), "samples": scores})
    _render_previews(previews)
    return {"seeds": list(seeds), "gate_needs": need, "counts": counts, "cases": cells,
            "seconds": round(time.monotonic() - started, 1)}


def _preview(job: tuple) -> None:
    from text2model_forge.learn.previews import motion_gif

    rig_and_clip, image, title = job
    motion_gif(rig_and_clip, image, target_fps=8, size_px=200, title=title)


def _render_previews(jobs: list[tuple], workers: int | None = None) -> None:
    """Draw the exam's GIFs in parallel processes. One at a time they took about 2 s each, so the final exam's 225 GIFs
    held the GPU idle for about 8 minutes between runs (M4 queue, 10 December). Falls back to one process on failure."""
    if not jobs:
        return
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2, len(jobs)))
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_preview, jobs, chunksize=4))
            return
        except Exception:                                               # a pool problem must not lose the exam
            pass
    for job in jobs:
        if not Path(job[1]).exists():
            _preview(job)


def write_page(path: Path, result: dict) -> None:
    parts = ["<!doctype html><meta charset='utf-8'><title>M4 checkpoint exam</title>",
             "<style>body{font:16px system-ui;margin:24px}table{border-collapse:collapse}td,th{padding:5px 8px;"
             "border:1px solid #ccc;text-align:left}img{width:240px}.pass{background:#e6f5e7}.fail{background:#fde6e6}</style>",
             "<h1>M4 checkpoint exam</h1>",
             f"<p>Rules require {result['gate_needs']} of {len(result['seeds'])} seeds for a pass. "
             "The caption column shows whether training used the same wording. Review unscored cases from their clips.</p>"]
    for cohort, counts in result["counts"].items():
        parts.append(f"<h2>{html.escape(cohort)}</h2><p>{counts.get('pass', 0)} pass, {counts.get('fail', 0)} fail, "
                     f"{counts.get('visual review', 0)} for visual review</p>")
        parts.append("<table><tr><th>Family</th><th>Action</th><th>Rig</th><th>Caption</th><th>Result</th><th>Clips</th></tr>")
        for case in result["cases"]:
            if case["cohort"] != cohort:
                continue
            clips = " ".join(f'<a href="{s["file"]}">Seed {s["seed"]}</a>' for s in case["samples"])
            preview = case["samples"][0].get("preview")
            if preview:
                clips += f'<br><img src="{preview}" alt="Motion preview" loading="lazy">'
            score_label = (f"{case['passes']}/{case['scored']} · {case['verdict']}" if case["scored"]
                           else case["verdict"])
            prompt = html.escape(case["prompt"])
            seen = "Exact caption in train" if case["caption_seen_in_train"] else "Exact caption absent from train"
            cols = [html.escape(case["family"]), html.escape(case["action"]),
                    f'<a href="{case["rig_file"]}">{html.escape(case["rig"])}</a>',
                    f"{prompt}<br>{seen}", score_label, clips]
            parts.append(f"<tr class='{case['verdict']}'>" + "".join(f"<td>{cell}</td>" for cell in cols) + "</tr>")
        parts.append("</table>")
    if result.get("characters"):
        from .exam_archetypes import section_html

        parts.append(section_html(result["characters"]))
    path.write_text("\n".join(parts), encoding="utf-8")


def run_release_exam(run: Path, path: Path, step: int, model, meta: dict, stats: dict, *,
                     seeds: tuple[int, ...], gifs: bool, device: str, cfg: float, log, plant: bool = False) -> dict:
    from . import exam_archetypes
    from .train import generate, generate_batch

    cache = Path(meta["cache"])
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    if index.get("release_cache") != meta["release_cache"]:
        raise ValueError("The release checkpoint and its cache belong to different releases")
    cases = release_cases(cache, index, data_root() / "train/exam-set-v1")
    label = (("best" if path.name == "best.pt" else f"step_{step:07d}") + ("" if cfg == 3.0 else f"_cfg{cfg:g}")
             + ("_planted" if plant else ""))
    out = run / "exam" / label
    # ``plant``: every clip goes through the delivery path's foot planting (ik.plant_feet) before it is scored.
    finish = (lambda spec, clip: plant_feet(clip, spec)) if plant else (lambda spec, clip: clip)
    text_cache = {}
    frames = int(index["window"])

    def generate_one(spec, prompt, seed, props=None, loop=False):
        feature, = generate(model, meta, stats, spec, [prompt], frames=frames, seed=seed, device=device, cfg=cfg,
                            text_cache=text_cache, props=props, loop=loop)
        return finish(spec, features_to_clip(spec, feature, name=prompt, source=f"forge-t2:{path.name}",
                                             licence=meta["licence"]["use"]))

    # Every case and seed sampled together first (performance pass, 9 December): one at a time, each clip ran 80
    # batch-one forward passes. Each request keeps its own seed's noise, so the clips are the ones sampled alone.
    requests = [dict(spec=case["spec"], prompt=case["prompt"], seed=seed, props=case.get("props"),
                     loop=case.get("loop", False)) for case in cases for seed in seeds]
    features = generate_batch(model, meta, stats, requests, frames=frames, cfg=cfg, device=device, text_cache=text_cache)
    sampled = {(id(r["spec"]), r["prompt"], r["seed"], bool(r["loop"]), json.dumps(r["props"], sort_keys=True)): f
               for r, f in zip(requests, features)}

    def make_clip(case, seed):
        key = (id(case["spec"]), case["prompt"], seed, bool(case.get("loop", False)),
               json.dumps(case.get("props"), sort_keys=True))
        return finish(case["spec"], features_to_clip(case["spec"], sampled[key], name=case["prompt"],
                                                     source=f"forge-t2:{path.name}", licence=meta["licence"]["use"]))

    result = evaluate(cases, make_clip, out, seeds=seeds, gifs=gifs)
    result.update(label=label, step=step, checkpoint=path.name, cfg=cfg, release_cache=meta["release_cache"], planted=plant)
    try:
        def generate_many(requests):
            features = generate_batch(model, meta, stats, requests, frames=frames, cfg=cfg, device=device,
                                      text_cache=text_cache)
            return [finish(r["spec"], features_to_clip(r["spec"], f, name=r["prompt"], source=f"forge-t2:{path.name}",
                                                       licence=meta["licence"]["use"])) for r, f in zip(requests, features)]

        result["characters"] = exam_archetypes.run(generate_one, seeds=seeds, generate_many=generate_many)
    except Exception as error:
        log(f"character exam failed: {type(error).__name__}: {error}")
        result["characters"] = {"error": f"{type(error).__name__}: {error}"}
    (out / "release-metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_page(out / "release-exam.html", result)
    summary_path = run / "exam" / "release-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    summary = [s for s in summary if s["label"] != label and s.get("release_cache") == meta["release_cache"]]
    summary.append({k: result[k] for k in ("label", "step", "seeds", "counts", "release_cache")})
    summary.sort(key=lambda s: (s["label"].startswith("best"), s["step"]))
    temp = summary_path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    temp.replace(summary_path)
    log(f"M4 exam {label}: {len(cases)} cases across {len(result['counts'])} groups ({result['seconds']} s)")
    return result
