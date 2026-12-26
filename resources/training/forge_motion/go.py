"""One command per training milestone (``docs/plan.md``, "Training roadmap").

    python -m forge_motion.go list
    python -m forge_motion.go t2-loco            # M1: T2 walk / in-place / idle on dataset D1.1
    python -m forge_motion.go t2-loco --smoke    # the one-hit check that the whole chain runs (~3 min)
    python -m forge_motion.go t2-loco --resume   # continue after a stop; PAUSE in the run folder pauses
    python -m forge_motion.go t2-loco-long       # M1b: train more on the same data if M1 is close
    python -m forge_motion.go t3-loco            # M2: the critic on the same data

M1's fail ladder, one change per rerun (plan, "Training roadmap"):

    python -m forge_motion.go t2-loco --separate-root-stats
    python -m forge_motion.exam --run RUN --checkpoint best --cfg 5          # no retraining
    python -m forge_motion.go t2-loco --retarget-per-window 4

Each recipe builds its cache from the curated dataset once (CPU), trains with the guardrails on,
runs the exam at every checkpoint and writes ``REPORT.md`` with the gate verdict in the run folder.
Paths are under the data root (``FORGE_TRAIN_ROOT``, default ``~/t2mf-native``); ``--dataset`` and
``--run`` override them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .manifest import data_root

T2_BASE = {"kind": "t2", "dim": 384, "depth": 8, "heads": 6, "batch": 8, "lr": 2e-4, "max_tokens": 24_000,
           "uniform_timestep_fraction": 1.0, "root_loss_weight": 0.35, "log_every": 50}

RECIPES = {
    "t2-loco": {
        "milestone": "M1",
        "what": "T2 (31M) on D1.1 locomotion, the pilot recipe: walk forward, walk in place, idle",
        "dataset": "train/t2-loco-data-v1.1", "run": "train/m1-t2-loco",
        "cache": {"retarget_per_window": 2, "native": True, "screen": True},
        "train": {**T2_BASE, "steps": 5000, "warmup": 250, "schedule": "cosine", "save_every": 500},
        "exam_every": 1000,
    },
    "t2-loco-long": {
        "milestone": "M1b",
        "what": "M1's model trained longer (WSD, so it can be paused and extended)",
        "dataset": "train/t2-loco-data-v1.1", "run": "train/m1b-t2-loco-long",
        "cache": {"retarget_per_window": 2, "native": True, "screen": True},
        "train": {**T2_BASE, "steps": 30000, "warmup": 500, "schedule": "wsd", "save_every": 2500},
        "exam_every": 5000,
    },
    "t3-loco": {
        "milestone": "M2",
        "what": "T3 critic (7M) on D1.1 windows and their automatic corruptions",
        "dataset": "train/t2-loco-data-v1.1", "run": "train/m2-t3-loco",
        "cache": {"retarget_per_window": 2, "native": True, "screen": True},
        "train": {"kind": "t3", "dim": 256, "depth": 4, "heads": 4, "batch": 32, "lr": 2e-4, "max_tokens": 60_000,
                  "steps": 6000, "warmup": 300, "schedule": "cosine", "save_every": 1000, "log_every": 100,
                  "uniform_timestep_fraction": 0.0, "root_loss_weight": 0.0},
        "exam_every": None,
    },
    "t2-any": {
        "milestone": "M4",
        "what": "T2 v2 (29.9M: 384 wide, 6 layers) on D2.1, D6 v3 and its fills, and D7's characters, 4 s windows",
        # D1.1 (2 s windows of CMU and ACCAD) is left out: D2.1 holds the same sources at 4 s. Every dataset must be
        # ready_for_training, so the recipe waits for the owner's boards (plan, M4).
        "datasets": ["train/t2-motion-data-v2.1", "train/d6-v3/dragon", "train/d6-v3/quadruped", "train/d6-v3/bird",
                     "train/d6-v3/serpent", "train/d6-v3/arthropod", "train/d6-v3/marine", "train/d6-v3/kaiju",
                     "train/d7-characters/human", "train/d7-characters/floating",
                     # The procedural fills and the iguana (data plan 11C, 11D). Skip them with --skip-datasets
                     # d6-v3-fills until the owner's boards; they must be ready_for_training like every dataset. No
                     # arthropod fill: the spider turn was dropped (11D).
                     "train/d6-v3-fills/quadruped", "train/d6-v3-fills/bird", "train/d6-v3-fills/dragon",
                     "train/d6-v3-fills/serpent", "train/d6-v3-fills/marine",
                     "train/d6-v3-fills/kaiju", "train/d6-v3-fills/floating", "train/d6-v3-fills/lizard",
                     # The intake (data plan 11E, 9 December): KayKit weapon attacks, blocks and casts (CC0), Quaternius
                     # monsters (CC0) and RoboMoCap walks (CC BY 4.0), board-reviewed. Skip with --skip-datasets
                     # review-corpus.
                     "train/forge-curation-20261208-v1/review-corpus",
                     # Kaiju walking styles from 100STYLE (CC BY 4.0; data plan 11E), board-reviewed.
                     "train/d6-v3/kaiju-style",
                     # Persona styles: the archetypes' 100STYLE styles on every body, with persona captions (CC BY 4.0;
                     # data plan 11E, 10 December), board-reviewed. Skip with --skip-datasets persona-style.
                     "train/d7-characters/persona-style",
                     # Walks in place from Mesh2Motion's walk cycles (CC0; plan "Fix plan after run 7", row 2, 11 December),
                     # board-reviewed. Skip with --skip-datasets in-place.
                     "train/d7-characters/in-place",
                     # Dives made from each family's glide (CC0; plan "Fix plan after run 7", row 4, 11 December),
                     # board-reviewed. Skip with --skip-datasets d6-v3-dives.
                     "train/d6-v3-dives/bird", "train/d6-v3-dives/dragon",
                     # Plain walks and idles: 100STYLE's neutral style, straightened, on the body bank (CC BY 4.0;
                     # 11 December), board-reviewed. Skip with --skip-datasets plain-walks.
                     "train/d7-characters/plain-walks",
                     # Release data (plan R1, 11 December): RoboMoCap (CC BY 4.0, confirmed at the source) read by
                     # task text, and synthetic fills for the thin cells. Skip with --skip-datasets robomocap or r1-fills.
                     "train/t2-robomocap-v1",
                     "train/r1-fills/quadruped", "train/r1-fills/dragon", "train/r1-fills/serpent",
                     "train/r1-fills/kaiju", "train/r1-fills/humanoid",
                     # Walks in place derived from plain forward walks (D2.1, RoboMoCap), the root's slow path removed
                     # (12 December): R4' asked to walk in place mostly stood still. Skip with --skip-datasets in-place-derived.
                     "train/r1-in-place-derived",
                     # Animals that never trained before (data plan 15, 16 December): Quaternius and poly.pizza creatures, 25 cleared
                     # Sketchfab animals, a captured Labrador, and procedural slithers, swims and landings; and KayKit's and
                     # Quaternius's characters for people's thin actions. Looked at sheet by sheet. Skip with --skip-datasets packs-v1.
                     "train/packs-v1/quadruped", "train/packs-v1/dog-capture", "train/packs-v1/kaiju", "train/packs-v1/arthropod",
                     "train/packs-v1/bird", "train/packs-v1/marine", "train/packs-v1/slither", "train/packs-v1/swim",
                     "train/packs-v1/land-bird", "train/packs-v1/land-dragon", "train/packs-v1/people"],
        "run": "train/m4-t2-any",
        "cache": {"retarget_per_window": 1, "native": True, "screen": False, "window": 120,
                  "family_root_stats": True, "text_tokens": True},
        "train": {**T2_BASE, "depth": 6, "v2": True, "steps": 50000, "warmup": 1000, "schedule": "wsd",
                  "save_every": 2500, "log_every": 100},
        "exam_every": 10000,
    },
    "t1-d4": {
        "milestone": "M3",
        "what": "T1 (anatomy: parts, behaviour, joints, weights) on D4 v1, gated on the welded warrior statue",
        "dataset": "train/t1-anatomy-data-v1", "run": "train/m3-t1-d4",
        "train": {"kind": "t1", "steps": 30000, "batch": 8, "lr": 2e-4, "warmup": 1000, "schedule": "wsd",
                  "points": 4096, "val_every": 2000, "exam_every": 5000, "log_every": 100},
        "exam_every": 5000,
    },
    "t1-d4b": {
        "milestone": "M3",
        "what": "T1 v2 on D4 v1.2: gentler class weights, batch 32, early best (v1 overfit after 6,000 steps and called "
                "the warrior's body rigid_mounted)",
        "dataset": "train/t1-anatomy-data-v1", "run": "train/m3-t1-d4b",
        "train": {"kind": "t1", "steps": 4000, "batch": 32, "lr": 4e-4, "warmup": 200, "schedule": "wsd",
                  "points": 4096, "val_every": 500, "exam_every": 1000, "log_every": 50,
                  "class_power": 0.5, "class_cap": 5.0},
        "exam_every": 1000,
    },
    "t1-d4c": {
        "milestone": "M3",
        "what": "T1 v3 on D4 v1.2: v2's recipe with mounted parts taught as body (the class could not be read from a fused "
                "shape) and the warrior read on five point samples",
        "dataset": "train/t1-anatomy-data-v1", "run": "train/m3-t1-d4c",
        "train": {"kind": "t1", "steps": 4000, "batch": 32, "lr": 4e-4, "warmup": 200, "schedule": "wsd",
                  "points": 4096, "val_every": 500, "exam_every": 1000, "log_every": 50,
                  "class_power": 0.5, "class_cap": 5.0, "merge_mounted": True, "warrior_samples": 5},
        "exam_every": 1000,
    },
    "t1-d4d": {
        "milestone": "M3",
        "what": "T1 v4: v3 with rough, stretched, leaning copies, like a generator's meshes",
        "dataset": "train/t1-anatomy-data-v1", "run": "train/m3-t1-d4d",
        "train": {"kind": "t1", "steps": 4000, "batch": 32, "lr": 4e-4, "warmup": 200, "schedule": "wsd",
                  "points": 4096, "val_every": 500, "exam_every": 2000, "log_every": 50,
                  "class_power": 0.5, "class_cap": 5.0, "merge_mounted": True, "warrior_samples": 5, "augment": True},
        "exam_every": 2000,
    },
    "t1-d4e": {
        "milestone": "M3",
        "what": "T1 v5: v4 with the held weapon thinned and turned in the hand, and arms lowered, on the training copies",
        "dataset": "train/t1-anatomy-data-v1", "run": "train/m3-t1-d4e",
        "train": {"kind": "t1", "steps": 4000, "batch": 32, "lr": 4e-4, "warmup": 200, "schedule": "wsd",
                  "points": 4096, "val_every": 500, "exam_every": 2000, "log_every": 50,
                  "class_power": 0.5, "class_cap": 5.0, "merge_mounted": True, "warrior_samples": 5, "augment": True,
                  "reposed": True},
        "exam_every": 2000,
    },
}


def _log(path: Path):
    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    return log


def chosen_datasets(datasets: list[str], skip: str) -> list[str]:
    """The recipe's datasets without those whose path contains one of ``skip``'s comma-separated parts."""
    parts = [p.strip() for p in skip.split(",") if p.strip()]
    kept = [d for d in datasets if not any(p in d for p in parts)]
    if not kept:
        raise SystemExit("every dataset of the recipe was skipped")
    return kept


def preflight(log) -> None:
    """Say what the card is doing before starting; the trainer itself waits while it is busy."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.free,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        name, used, free, temperature = [v.strip() for v in out.stdout.strip().splitlines()[0].split(",")]
        log(f"GPU {name}: {used} MiB used, {free} MiB free, {temperature} C")
        if float(used) > 3000:
            log("another process holds the GPU (Strata, Ollama, ComfyUI or a game?); training waits until it is free")
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        log("nvidia-smi unavailable; the trainer still checks free memory itself")
    log("reminder: NVIDIA Control Panel > CUDA Sysmem Fallback Policy = Prefer No Sysmem Fallback for this "
        f"python.exe ({sys.executable}); the trainer's memory cap covers PyTorch's own allocations")


def build_cache(dataset: Path | list[Path], cache: Path, options: dict, log, *, release: Path | None = None, device: str = "cuda") -> dict:
    from .data import compute_stats, embed_cache, pack_windows
    from .manifest import build_cache_from_manifest, build_cache_from_manifests, check_dataset

    if release is not None:
        from .release import check_release

        receipt = check_release(release, dataset, approved=True, window=options["window"])
        signature = {**receipt, "options": options}
        index_path = cache / "index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            if index.get("release_cache") == signature:
                if not (cache / "windows.npy").exists():       # cut short while packing: the signature is written before the pack
                    pack_windows(cache)
                return index
            if (index.get("release_cache") is not None or index.get("manifest_sha256") != receipt["manifest_sha256"]
                    or index.get("splits_sha256") != receipt["audit_sha256"]):
                raise ValueError(f"{cache} has a different cache recipe. Use a separate --cache path.")
        index = build_cache_from_manifest(dataset, cache, release=release, retarget_per_window=0,
                                          window=options["window"], log=log)
        if options.get("wordings"):                            # many ways to say each clip; the exams' own sentences are refused
            from .recaption import exam_sentences, recaption

            index, report = recaption(index, cache, exam_sentences(data_root() / "train"), move=False)
            (cache / "recaption.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
            log(f"sentences: {report['sentences before']} -> {report['sentences after']}")
        index_path.write_text(json.dumps(index), encoding="utf-8")
        compute_stats(cache, window=options["window"], separate_root=options.get("separate_root_stats", False),
                      family_root=options.get("family_root_stats", False))
        log(f"embedding the sentences ({device})")
        embed_cache(cache, device, tokens=options.get("text_tokens", False))
        index["release_cache"] = signature                     # last, so a cache cut short is never taken for a finished one
        temp = index_path.with_suffix(".tmp")
        temp.write_text(json.dumps(index), encoding="utf-8")
        temp.replace(index_path)
        pack_windows(cache)
        log("windows packed")
        return index

    if isinstance(dataset, list):                              # several datasets (M4): one merged cache
        index_path = cache / "index.json"
        if index_path.exists():
            for item in dataset:
                check_dataset(item)
            index = json.loads(index_path.read_text(encoding="utf-8"))
            log(f"cache ready: {len(index['clips'])} clips ({cache})")
            return index
        log(f"building the cache from {len(dataset)} datasets (CPU)")
        index = build_cache_from_manifests(dataset, cache, retarget_per_window=options.get("retarget_per_window", 1),
                                           native=options.get("native", True), screen=options.get("screen", False),
                                           window=options.get("window", 60), log=log)
        compute_stats(cache, window=options.get("window", 60), separate_root=options.get("separate_root_stats", False),
                      family_root=options.get("family_root_stats", False))
        embed_cache(cache, tokens=options.get("text_tokens", False))
        return index

    index_path = cache / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        check_dataset(dataset, actions=options.get("actions"))
        from .manifest import _sha256

        if index.get("manifest_sha256") != _sha256(dataset / "manifest.jsonl"):
            raise SystemExit(f"{cache} was built from a different manifest; delete it or pass --cache")
        log(f"cache ready: {len(index['clips'])} clips ({cache})")
        return index
    log(f"building the cache from {dataset} (CPU, a few minutes)")
    index = build_cache_from_manifest(dataset, cache, actions=options.get("actions"),
                                      retarget_per_window=options.get("retarget_per_window", 2),
                                      native=options.get("native", True), screen=options.get("screen", False),
                                      log=log)
    compute_stats(cache, separate_root=options.get("separate_root_stats", False))
    embed_cache(cache)
    return index


def write_report(run: Path, recipe: str, spec: dict, result: dict, index: dict) -> Path:
    summary_path = run / "exam" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    lines = [f"# {spec['milestone']}: {spec['what']}", "",
             f"Recipe `{recipe}`, finished {time.strftime('%Y-%m-%d %H:%M')}.", "",
             f"- Steps: {result['steps']}; best validation loss {result['best'].get('loss')} at step "
             f"{result['best'].get('step')}.",
             f"- Cache: {len(index['clips'])} clips, census {json.dumps(index.get('census'))}; "
             f"licence `{index['licence']['use']}`.", ""]
    if summary and not index.get("release_cache"):
        lines += ["| checkpoint | gate | " + " | ".join(f"{rig}" for rig in summary[-1]["passes"]) + " |",
                  "| --- | --- | " + " | ".join("---" for _ in summary[-1]["passes"]) + " |"]
        for entry in summary:
            cells = [" ".join(f"{a}:{c[0]}/{c[1]}" for a, c in sorted(entry["passes"].get(rig, {}).items()))
                     for rig in summary[-1]["passes"]]
            lines.append(f"| {entry['label']} | {'PASS' if entry['gate_numeric_pass'] else 'no'} | "
                         + " | ".join(cells) + " |")
        lines += ["", "Open `exam/index.html` for the GIFs. The numeric gate is a screen: the milestone passes only "
                  "when you can name each action from the GIF without the prompt (plan, M1 exit)."]
    release_summary = run / "exam" / "release-summary.json"
    if index.get("release_cache") and release_summary.exists():
        lines += ["", "| Checkpoint | Seeds | Cohort | Passed | Failed | Visual review |", "| --- | --- | --- | ---: | ---: | ---: |"]
        for entry in json.loads(release_summary.read_text(encoding="utf-8")):
            label = entry["label"]
            for cohort, counts in entry["counts"].items():
                lines.append(f"| [{label}](exam/{label}/release-exam.html) | {len(entry['seeds'])} | {cohort} | "
                             f"{counts.get('pass', 0)} | {counts.get('fail', 0)} | {counts.get('visual review', 0)} |")
    for record_path in sorted((run / "deliver").glob("*/deliver.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        folder = record_path.parent.relative_to(run).as_posix()
        lines += ["", f"## Deliverables ({record['checkpoint']}): `{folder}/`", "",
                  "| clip | loop | seam (wrap over a normal step) | exam check, two loops | GLB | textured preview |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for item in record["items"]:
            glb = item.get("glb") or {}
            lines.append(f"| {item['name']} (seed {item.get('seed')}) | {item['loop']['seconds']} s | "
                         f"x{item['loop']['wrap_jump_h']} | {'pass' if item['exam_check_on_two_loops'] else 'FAIL'} | "
                         f"{glb.get('glb') or ('failed' if glb else '-')} | "
                         f"{(item.get('preview') or {}).get('gif') or '-'} |")
        lines += [f"- skipped: {s['action']}: {s['why']}" for s in record.get("skipped", [])]
    report = run / "REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.go")
    parser.add_argument("recipe", choices=["list", *RECIPES])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--release", action="store_true",
                        help="M4: train on the release selection of the chosen datasets (built here from the approved boards: "
                             "native rigs, performance holdouts, no exam or benchmark clips, no exact copies)")
    parser.add_argument("--balanced-sampling", action="store_true", help="use the release sampling weights (needs --release)")
    parser.add_argument("--in-place-share", type=float, default=0.0, help="set the fraction of draws for in-place walks")
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--steps", type=int, help="override the recipe's step count")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="60 steps, one exam seed: proves the chain runs")
    parser.add_argument("--no-exam", action="store_true")
    parser.add_argument("--no-deliver", action="store_true", help="skip M1's loops and GLBs after a passing gate")
    parser.add_argument("--separate-root-stats", action="store_true", help="M1 fail step 1: UniMate-style root normalisation")
    parser.add_argument("--retarget-per-window", type=int, help="Forge-rig copies per window (recipe default 2)")
    parser.add_argument("--cfg", type=float, default=3.0, help="sampling guidance for the exam (no retraining)")
    parser.add_argument("--init-from", type=Path, help="start from another run's EMA checkpoint (fine-tune)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-personas", action="store_true", help="M4 ablation: train without persona captions")
    parser.add_argument("--no-props", action="store_true", help="M4 ablation: train without held-item tokens")
    parser.add_argument("--paired-props", action="store_true", help="M4 ablation: learn a token that binds each item to its hand")
    parser.add_argument("--skip-datasets", default="", help="comma-separated parts of dataset paths to leave out")
    parser.add_argument("--pause-file", type=Path, help="while this file exists the run saves, frees the GPU and exits 75")
    parser.add_argument("--compile", action="store_true", help="train through torch.compile (needs Triton)")
    parser.add_argument("--power-target", type=float, help="hold the GPU's power draw near this many watts")
    parser.add_argument("--relabel", action="store_true",
                        help="M4: read humanoid walk, turn and wave labels from the motion (release.measured_relabel)")
    parser.add_argument("--contact-loss", type=float, default=0.0,
                        help="weight of the foot-contact term (feet on the ground stay put; M4 results, 10 December)")
    parser.add_argument("--predict", choices=("velocity", "clean"), default="velocity",
                        help="what T2's network outputs: the flow's velocity, or the clean motion (interim check, 21 December)")
    parser.add_argument("--uniform-time", type=float,
                        help="share of flow times drawn evenly, the rest from the bell curve (default: the recipe's)")
    parser.add_argument("--time-mean", type=float, default=0.0, help="centre of the bell curve of flow times (logit)")
    parser.add_argument("--time-sd", type=float, default=1.0, help="width of the bell curve of flow times (logit)")
    parser.add_argument("--accel-loss", type=float, default=0.0,
                        help="weight of the acceleration term on the clean-sample estimate (against shake)")
    parser.add_argument("--heading-root", action="store_true",
                        help="plan R2: train on heading-frame features (travel in the root's own facing frame)")
    parser.add_argument("--action-tokens", action="store_true", help="give T2 the asked action as an input beside the sentence (actions.py)")
    parser.add_argument("--style-tokens", action="store_true", help="plan R2: the style input (styles.py), T2 v2 only")
    parser.add_argument("--wordings", action="store_true", help="give each training clip many sentences (recaption.py; needs --release)")
    parser.add_argument("--validation-windows", type=int, default=0,
                        help="validate on this many fixed windows, spread over the cells (0: every one)")
    parser.add_argument("--exam-every", type=int, help="exam every N steps (0: only the finished model)")
    parser.add_argument("--cell-power", type=float, default=0.0,
                        help="weigh each body and action by (its performances) ** this, not all equally (needs --balanced-sampling)")
    parser.add_argument("--people-share", type=float, default=0.0, help="share of all draws that show a person")
    parser.add_argument("--show-more", nargs="+", default=[], metavar="ACTION=TIMES",
                        help="draw these people's actions this many times as often (lie=4 sit=3; needs --balanced-sampling)")
    parser.add_argument("--batch", type=int, help="override the recipe's clips a step")
    parser.add_argument("--max-tokens", type=int, help="override the recipe's token budget a step (clips x frames x joints)")
    parser.add_argument("--lr", type=float, help="override the recipe's learning rate")
    parser.add_argument("--save-every", type=int, help="override the recipe's checkpoint interval")
    parser.add_argument("--cache-only", action="store_true", help="build the cache and stop (with --device cpu it needs no GPU)")
    parser.add_argument("--degrade", action="store_true",
                        help="T1: train on damaged copies too (fused handle, missing edges, cloth on the weapon)")
    args = parser.parse_args()
    if args.recipe == "list":
        for name, spec in RECIPES.items():
            print(f"{name:14s} {spec['milestone']:4s} {spec['what']}")
        return
    spec = RECIPES[args.recipe]
    root = data_root()
    if spec["train"]["kind"] == "t1":                       # M3: T1 on D4 (t1_d4); exits 75 when paused
        from .t1_d4 import run_recipe

        raise SystemExit(run_recipe(spec, args, root))
    if args.balanced_sampling and not args.release:
        parser.error("--balanced-sampling requires --release")
    if (args.cell_power or args.people_share or args.show_more) and not args.balanced_sampling:
        parser.error("--cell-power, --people-share and --show-more require --balanced-sampling")
    if args.in_place_share and (not args.balanced_sampling or not 0 < args.in_place_share < 1):
        parser.error("--in-place-share requires balanced sampling and a fraction between zero and one")
    if args.paired_props and not spec["train"].get("v2"):
        parser.error("--paired-props requires a T2 v2 recipe")
    if args.release and (args.recipe != "t2-any" or args.dataset or args.retarget_per_window):
        parser.error("--release uses the selection's native rigs: no --dataset or --retarget-per-window (--skip-datasets is fine)")
    chosen = chosen_datasets(spec["datasets"], args.skip_datasets) if "datasets" in spec else []
    dataset = args.dataset or ([root / d for d in chosen] if "datasets" in spec else root / spec["dataset"])
    run = args.run or root / (spec["run"] + ("-smoke" if args.smoke else ""))
    if args.wordings and not args.release:
        parser.error("--wordings requires --release")
    cache_options = {**spec["cache"], **({"wordings": True} if args.wordings else {})}
    release_dir = None
    if args.release:
        from .release import ensure_release

        # The selection is a function of the datasets, so it lives beside the caches and is rebuilt when a source changes.
        release_dir = root / "train" / "releases" / (args.recipe + ("-skip-" + args.skip_datasets.replace(",", "-").replace("/", "-")
                                                                    if args.skip_datasets else "") + ("-relabel" if args.relabel else ""))
        try:
            receipt = ensure_release(root, release_dir, chosen, cache_options["window"], relabel=args.relabel)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        dataset = root
        cache_options["retarget_per_window"] = 0
    if args.separate_root_stats:
        cache_options["separate_root_stats"] = True
    if args.retarget_per_window is not None:
        cache_options["retarget_per_window"] = args.retarget_per_window
    cache_name = args.recipe if isinstance(dataset, list) or args.release else dataset.name
    if args.skip_datasets and "datasets" in spec:                # a different set of datasets is a different cache
        cache_name += "-skip-" + args.skip_datasets.replace(",", "-").replace("/", "-")
    cache = args.cache or root / "train" / "caches" / (f"{cache_name}-rt{cache_options['retarget_per_window']}"
                                                       + ("-screened" if cache_options.get("screen") else "")
                                                       + ("-rootstats" if cache_options.get("separate_root_stats") else ""))
    variant = "".join([f"-release-{receipt['manifest_sha256'][:12]}" if args.release else "",
                       "-balanced" if args.balanced_sampling else "",
                       f"-in-place{args.in_place_share:g}" if args.in_place_share else "",
                       f"-seed{args.seed}" if args.seed else "",
                       "-paired-props" if args.paired_props else "",
                       f"-rt{args.retarget_per_window}" if args.retarget_per_window is not None else "",
                       "-rootstats" if args.separate_root_stats else "", "-init" if args.init_from else "",
                       "-no-personas" if args.no_personas else "", "-no-props" if args.no_props else "",
                       "-skip" if args.skip_datasets else "", f"-contact{args.contact_loss:g}" if args.contact_loss else "",
                       "-heading" if args.heading_root else "", "-style" if args.style_tokens else "", "-action" if args.action_tokens else "",
                       "-words" if args.wordings else "", "-clean" if args.predict == "clean" else "",
                       f"-ut{args.uniform_time:g}" if args.uniform_time is not None else "",
                       f"-tm{args.time_mean:g}" if args.time_mean else "", f"-ts{args.time_sd:g}" if args.time_sd != 1.0 else "",
                       f"-accel{args.accel_loss:g}" if args.accel_loss else ""])
    if variant and not args.run:
        run = run.with_name(run.name + variant)
    if args.release and not args.cache:
        cache = cache.with_name(f"{cache.name}-{receipt['manifest_sha256'][:12]}" + ("-words" if args.wordings else ""))
    run.mkdir(parents=True, exist_ok=True)
    log = _log(run / "go.log")
    log(f"{spec['milestone']} {args.recipe}: {spec['what']}")
    log(f"dataset {dataset}; cache {cache}; run {run}")
    if not args.cache_only:
        preflight(log)
    index = build_cache(dataset, cache, cache_options, log, release=release_dir, device=args.device)
    if args.cache_only:
        log(f"cache ready: {len(index['clips'])} clips ({cache})")
        return
    t = dict(spec["train"])
    if args.smoke:
        t.update(steps=60, warmup=10, save_every=30, log_every=10)
    if args.steps:
        t["steps"] = args.steps
    for key in ("batch", "max_tokens", "lr", "save_every"):
        if getattr(args, key) is not None:
            t[key] = getattr(args, key)
    seeds = (1,) if args.smoke else (1, 2, 3)
    exam_every = None if args.no_exam or spec["exam_every"] is None else (30 if args.smoke else spec["exam_every"])
    final_exam = exam_every is not None
    if args.exam_every is not None:
        exam_every = args.exam_every or None

    def on_checkpoint(step: int, path: Path) -> None:
        if exam_every and (step % exam_every == 0 or step >= t["steps"]):
            from .exam import run_exam

            run_exam(run, path.name, seeds=seeds[:1] if args.release else seeds, gifs=not args.release,
                     device=args.device, cfg=args.cfg, log=log)

    from .train import build_t3_data, train

    if t["kind"] == "t3" and not (cache / "t3_index.json").exists():
        log("building T3 corruption data (CPU)")
        build_t3_data(cache, per_clip=3, limit=20_000, log=log)
    result = train(t["kind"], cache, run, steps=t["steps"], batch_size=t["batch"], lr=t["lr"],
                   save_every=t["save_every"], resume=args.resume, dim=t["dim"], depth=t["depth"], heads=t["heads"],
                   device=args.device, warmup_steps=t["warmup"], log_every=t["log_every"], max_tokens=t["max_tokens"],
                   min_free_gib=8.0, root_loss_weight=t["root_loss_weight"],
                   uniform_timestep_fraction=(t["uniform_timestep_fraction"] if args.uniform_time is None
                                              else args.uniform_time), schedule=t["schedule"],
                   predicts=args.predict, time_mean=args.time_mean, time_sd=args.time_sd,
                   acceleration_loss_weight=args.accel_loss,
                   require_manifest_split=True, memory_cap_gib=24.0, max_temp=83.0, min_disk_gib=50.0,
                   on_checkpoint=on_checkpoint,
                   init_from=args.init_from.expanduser() if args.init_from else None,
                   # T2 v2 (a recipe sets "v2": True; there is none until D2.1 is ready for training)
                   v2=t.get("v2", False), loop_loss_weight=t.get("loop_loss_weight", 0.0),
                   joint_budget=t.get("joint_budget", 64), known_probability=t.get("known_probability", 0.3),
                   persona_probability=0.0 if args.no_personas else None, prop_dropout=1.0 if args.no_props else None,
                   balanced_sampling=args.balanced_sampling, paired_props=args.paired_props,
                   pause_file=args.pause_file, compile_model=args.compile, power_target_w=args.power_target,
                   contact_loss_weight=args.contact_loss, root_mode="heading" if args.heading_root else "world",
                   style_tokens=args.style_tokens, action_tokens=args.action_tokens, in_place_share=args.in_place_share, seed=args.seed,
                   validation_windows=args.validation_windows, cell_power=args.cell_power, people_share=args.people_share,
                   show_more={action: float(times) for action, times in (pair.split("=", 1) for pair in args.show_more)})
    if result.get("paused"):
        log(f"paused at step {result['steps']}: remove {args.pause_file} and run again with --resume")
        raise SystemExit(75)
    if t["kind"] == "t3":
        from .eval_t3 import evaluate

        scores = evaluate(cache, run, args.device)
        (run / "t3_eval.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
        log(f"T3 held-out: clip AUC {scores['clip_auc']}, frame AUC {scores['frame_auc']}, by kind "
            f"{scores['clip_auc_by_kind']}")
    elif final_exam and (run / "best.pt").exists():
        from .exam import run_exam

        best = run_exam(run, "best", seeds=seeds, device=args.device, cfg=args.cfg, log=log)
        if args.wordings:                                      # the same cases in sentences it never read
            from .exam_wording import run_wording_exam

            run_wording_exam(run, split="dev", seeds=seeds, device=args.device)
        if best.get("gate_numeric_pass") and not args.no_deliver and not args.smoke:
            # M1's deliverables (plan, "Training roadmap"): loops, in-place walk and textured GLBs on the warrior,
            # made as soon as the numeric gate passes, so the owner judges them with the GIFs.
            from .deliver import deliver

            try:
                deliver(run, "best", seeds=seeds, device=args.device, cfg=args.cfg, preview=True, log=log)
            except Exception as error:  # a failed export is reported, never a lost training run
                log(f"deliver failed: {error}")
    report = write_report(run, args.recipe, spec, result, index)
    log(f"done: {report}")


if __name__ == "__main__":
    main()
