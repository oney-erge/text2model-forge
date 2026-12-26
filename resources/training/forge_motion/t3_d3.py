"""T3 v2: the motion critic trained on D3 (docs/plan.md, "Next: trained models on Hugging Face", R6; 11 December).

    python -m forge_motion.t3_d3 build --d3 train/t3-critic-data-v1 --release train/releases/t2-any-relabel --cache CACHE
    python -m forge_motion.t3_d3 train --cache CACHE --run RUN [--steps 20000] [--seed 0] [--pause-file F] [--resume]
    python -m forge_motion.t3_d3 eval --cache CACHE --run RUN
    python -m forge_motion.t3_d3 samples --t2-run RUN --base CACHE --out NEW_CACHE    (T2's own tries, judged by the exam's rules)

D3 (data plan 9.7) holds every window of the M4 selection clean, by reference, and 71,357 damaged copies in eight
kinds (pop, jitter, frozen limb, limit violation, foot skate, crushed amplitude, time reversal, text mismatch), each
above its kind's visible floor, with the damaged frames and joints marked. T3 v2 reads a balanced sample of it:

* each item is a 120-frame crop (a damaged crop holds its first damaged frame), prepared as the T2 cache prepares
  windows (``manifest._load_window``, the ASF fix, ``canonical_root``), as heading-frame features (plan R2);
* the caption goes in as CLIP's pooled embedding: a clip that does not do what its caption says is damage too
  (``text_mismatch``);
* the critic (``model.Critic`` with text) gives a logit per joint and frame and a clip logit; bad is positive.

R6's line: clip AUROC at least 0.95 on the test split; at most 5% false alarms on clean real mocap at the threshold
the validation split sets for 95% specificity; agreement with the exam's rules on T2's samples (``agree``) at least 85%.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np

WINDOW = 120
LIMITS = {"train": 40_000, "val": 4_000, "test": 4_000}
CLEAN_SHARE = 0.35                      # of each split's items; the rest are damaged, kinds drawn evenly
REAL_MOCAP = {"100style", "aistpp", "cmu-mocap", "sam", "adult2child", "accad-open-motion", "motion-matching-env",
              "robomocap"}


# --------------------------------------------------------------------------- build

def _release_rows(release: Path) -> tuple[dict[str, str], dict[str, Path]]:
    """Each release row's caption and window file. Release files are relative to the data root (``t2mf-native``),
    two folders above the release; D3 refers to its clean rows by these files (D3's own verifier reads them so)."""
    root = release.resolve().parents[2]
    captions, files = {}, {}
    with (release / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            text = row.get("text") or {}
            captions[row["row_id"]] = text.get("caption_canonical") or row.get("caption") or ""
            files[row["row_id"]] = root / row["file"]
    return captions, files


def _pick(rows: list[dict], split: str, rng: np.random.Generator) -> list[dict]:
    mine = [r for r in rows if r["split"] == split]
    clean = [r for r in mine if r["kind"] == "clean"]
    kinds: dict[str, list[dict]] = {}
    for r in mine:
        if r["kind"] != "clean":
            kinds.setdefault(r["kind"], []).append(r)
    limit = LIMITS[split]
    n_clean = min(len(clean), int(limit * CLEAN_SHARE))
    per_kind = (limit - n_clean) // max(len(kinds), 1)
    picked = [clean[i] for i in rng.choice(len(clean), n_clean, replace=False)]
    for items in kinds.values():
        picked += [items[i] for i in rng.choice(len(items), min(per_kind, len(items)), replace=False)]
    return picked


def _prepare(job: tuple) -> dict | None:
    """One item: its 120-frame crop as features (spec joint order), damage masks, skeleton key and arrays."""
    path, kind, seed = job
    from text2model_forge.learn.motion_features import clip_features

    from .features import graph_distances, skeleton_features
    from .manifest import _load_window, asf_end_placed, canonical_root, fix_asf_placement, joint_text, reground

    spec, clip = _load_window(Path(path))
    with np.load(path, allow_pickle=False) as data:
        bad_frames = data["bad_frames"].astype(bool) if "bad_frames" in data.files else np.zeros(clip.frames, bool)
        bad_joints = data["bad_joints"].astype(bool) if "bad_joints" in data.files else np.zeros(len(clip.joint_ids), bool)
    ids = list(clip.joint_ids)
    if asf_end_placed(spec):
        spec, clip = fix_asf_placement(spec, clip)
        clip = reground(spec, clip)
    spec, clip = canonical_root(spec, clip)
    if clip.frames < WINDOW:
        return None
    rng = np.random.default_rng(seed)
    if kind != "clean" and bad_frames.any():
        first = int(np.argmax(bad_frames))
        start = int(rng.integers(max(0, first - WINDOW + 1), min(first, clip.frames - WINDOW) + 1))
    else:
        start = int(rng.integers(0, clip.frames - WINDOW + 1))
    from text2model_forge.articulation.motion import MotionClip

    crop = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[start:start + WINDOW],
                      root_translation=clip.root_translation[start:start + WINDOW], name=clip.name)
    features = clip_features(spec, crop)
    order = [ids.index(j.joint_id) if j.joint_id in ids else -1 for j in spec.joints]
    joints = np.array([bad_joints[o] if o >= 0 else False for o in order])
    frames = bad_frames[start:start + WINDOW]
    if kind not in ("clean", "text_mismatch") and not frames.any():
        return None                                          # the crop missed the damage
    spec_json = spec.model_dump_json()
    return {"features": features.astype(np.float16), "bad_frames": frames, "bad_joints": joints,
            "skeleton": "skel_" + hashlib.sha1(spec_json.encode()).hexdigest()[:16], "spec_json": spec_json,
            "skeleton_features": skeleton_features(spec), "graph": graph_distances(spec).astype(np.int16),
            "names": [joint_text(j) for j in spec.joints]}


def build(d3: Path, release: Path, cache: Path, *, seed: int = 0, workers: int = 6, device: str = "cuda",
          log=print) -> dict:
    from .data import embed_texts

    cache.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (d3 / "manifest.jsonl").open(encoding="utf-8")]
    captions, release_files = _release_rows(release)
    rng = np.random.default_rng(seed)
    picked = {split: _pick(rows, split, rng) for split in LIMITS}
    jobs, meta = [], []
    for split, items in picked.items():
        for r in items:
            path = release_files.get(r["row_id"]) if r["kind"] == "clean" else (d3 / r["file"]).resolve()
            if path is None or not Path(path).exists():
                continue
            caption = r.get("caption") if r["kind"] == "text_mismatch" else captions.get(r.get("parent_row_id") or r["row_id"])
            if not caption:
                continue
            jobs.append((str(path), r["kind"], int(rng.integers(2 ** 31))))
            meta.append({"row_id": r["row_id"], "kind": r["kind"], "split": split, "caption": caption,
                         "source_id": r.get("source_id"), "family": r.get("family"), "action": r.get("action")})
    items, skeletons, names = [], {}, set()
    started = time.time()
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    prepared = pool.map(_prepare, jobs, chunksize=64) if pool else map(_prepare, jobs)
    try:
        for n, (m, out) in enumerate(zip(meta, prepared)):
            if out is None:
                continue
            stem = f"t3_{n:06d}"
            np.save(cache / f"{stem}.npy", out["features"])
            np.savez_compressed(cache / f"{stem}_bad.npz", frames=out["bad_frames"], joints=out["bad_joints"])
            key = out["skeleton"]
            if key not in skeletons:
                np.savez_compressed(cache / f"{key}.npz", skeleton=out["skeleton_features"], graph=out["graph"],
                                    names=np.array(out["names"]), spec_json=np.array(out["spec_json"]))
                skeletons[key] = {"file": f"{key}.npz", "joints": len(out["names"])}
                names.update(out["names"])
            items.append({**m, "file": f"{stem}.npy", "bad": f"{stem}_bad.npz", "skeleton": key})
            if (n + 1) % 2000 == 0:
                log(f"t3 build: {n + 1}/{len(jobs)} ({time.time() - started:.0f} s)")
    finally:
        if pool:
            pool.shutdown()
    texts = sorted({i["caption"] for i in items})
    np.savez(cache / "captions.npz", texts=np.array(texts), embeddings=embed_texts(texts, device))
    joint_names = sorted(names)
    np.savez(cache / "joint_names.npz", texts=np.array(joint_names), embeddings=embed_texts(joint_names, device))
    index = {"kind": "t3-d3", "window": WINDOW, "d3": str(d3), "release": str(release), "seed": seed, "items": items,
             "skeletons": skeletons, "census": {s: {k: sum(1 for i in items if i["split"] == s and i["kind"] == k)
                                                    for k in sorted({i["kind"] for i in items})} for s in LIMITS}}
    _stats(cache, index)
    (cache / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    log(f"t3 build: {len(items)} items, census {json.dumps(index['census'])}")
    return index


def _stats(cache: Path, index: dict) -> None:
    """Heading-frame channel statistics from clean training items (T2's convention, plan R2)."""
    from .data import as_mode, skeleton_root

    rows = [i for i in index["items"] if i["split"] == "train" and i["kind"] == "clean"][:8000]
    arrays = []
    for item in rows:
        with np.load(cache / index["skeletons"][item["skeleton"]]["file"], allow_pickle=False) as data:
            root = skeleton_root(data["skeleton"])
        arrays.append(as_mode(np.load(cache / item["file"]).astype(np.float32), root, "heading").reshape(-1, 12))
    stacked = np.concatenate(arrays)
    np.savez(cache / "stats.npz", mean=stacked.mean(axis=0), std=stacked.std(axis=0) + 1e-4)


def balance_captions(base: Path, out: Path, seed: int = 42) -> dict:
    """Replace reversed-motion negatives with reciprocal caption swaps over the same cached motion."""
    base, out = base.resolve(), out.resolve()
    if base == out:
        raise ValueError("Write the balanced index to a new cache directory")
    index = json.loads((base / "index.json").read_text(encoding="utf-8"))
    features = Path(index.get("feature_cache", base))
    rng = np.random.default_rng(seed)
    items = [item for item in index["items"] if item["kind"] != "text_mismatch"]
    actions = {"idle", "walk_forward", "walk_backward", "run", "jump", "climb", "dance", "sit",
               "crawl", "turn", "fly_flap", "land", "take_off", "glide", "trot", "slither"}
    eligible = [item for item in items if item["kind"] == "clean" and item["action"] in actions]
    swapped = []
    def pair_within(rows, rig_group, scope):
        buckets = defaultdict(lambda: defaultdict(list))
        for item in rows:
            key = (item["split"], item["family"], item["source_id"], rig_group(item))
            buckets[key][item["action"]].append(item)
        for by_action in buckets.values():
            for group in by_action.values():
                rng.shuffle(group)
            while True:
                biggest = sorted(by_action.values(), key=len, reverse=True)[:2]
                if len(biggest) < 2 or not biggest[1]:
                    break
                left, right = [group.pop() for group in biggest]
                if left["caption"] == right["caption"]:
                    continue
                for motion, caption in ((left, right), (right, left)):
                    swapped.append({**motion, "kind": "text_mismatch", "caption": caption["caption"],
                                    "row_id": motion["row_id"] + "__caption_swap", "match_file": motion["file"],
                                    "caption_file": caption["file"], "swap_scope": scope})

    # Held-out comparisons always use the same rig and source. Training can use
    # the remaining single-action rigs when source, family and joint count match.
    pair_within(eligible, lambda r: r["skeleton"], "same_rig")
    used = {r["file"] for r in swapped}
    remaining = [r for r in eligible if r["split"] == "train" and r["file"] not in used]
    pair_within(remaining, lambda r: index["skeletons"][r["skeleton"]]["joints"], "same_joint_count")
    counts = {split: sum(item["split"] == split for item in swapped) for split in LIMITS}
    if not all(counts.values()):
        raise ValueError(f"Every split needs caption swaps. Found {counts}")
    out.mkdir(parents=True, exist_ok=True)
    result = {**index, "feature_cache": str(features), "items": [*items, *swapped],
              "caption_swaps": counts, "caption_swap_seed": seed, "caption_swap_version": 2}
    result["census"] = {split: {kind: sum(i["split"] == split and i["kind"] == kind for i in result["items"])
                                for kind in sorted({i["kind"] for i in result["items"]})} for split in LIMITS}
    pending = out / "index.json.tmp"
    pending.write_text(json.dumps(result, indent=1), encoding="utf-8")
    pending.replace(out / "index.json")
    return counts


def _extra_text(folder: Path) -> dict[str, np.ndarray]:
    """The sentences and joint names a folder's index needs beyond its feature cache (none: empty arrays)."""
    if (folder / "extra_text.npz").exists():
        with np.load(folder / "extra_text.npz", allow_pickle=False) as data:
            return {key: data[key] for key in ("captions", "caption_embeddings", "names", "name_embeddings")}
    empty = np.zeros((0, 512), np.float32)
    return {"captions": np.array([], dtype=str), "caption_embeddings": empty, "names": np.array([], dtype=str), "name_embeddings": empty}


def _save_extra_text(folder: Path, before: dict[str, np.ndarray], captions: list[str], names: list[str], device: str) -> None:
    from .data import embed_texts

    out = {}
    for texts, vectors, new in (("captions", "caption_embeddings", captions), ("names", "name_embeddings", names)):
        new = sorted(set(new) - {str(t) for t in before[texts]})
        out[texts] = np.array([*(str(t) for t in before[texts]), *new], dtype=str)
        out[vectors] = np.concatenate([before[vectors].astype(np.float32), embed_texts(new, device).astype(np.float32)]) if new else before[vectors]
    np.savez(folder / "extra_text.npz", **out)


def corrected_sides(base: Path, captions_from: Path, out: Path, *, device: str = "cpu", log=print) -> dict:
    """``base``'s index with the turn sides ``forge_motion.turn_sides`` corrected in a T2 cache (21 December: a turn past 180 degrees was
    captioned with the other side). A swapped caption is another row's, so it is corrected as that row's."""
    base, out = Path(base).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; name a new folder")
    index = json.loads((base / "index.json").read_text(encoding="utf-8"))
    source = json.loads((Path(captions_from) / "index.json").read_text(encoding="utf-8"))
    if "turn_sides" not in source:
        raise ValueError(f"{captions_from} was not made by forge_motion.turn_sides")
    right = {clip["row_id"]: clip["caption"] for clip in source["clips"] if "turn_side_corrected" in clip}
    row_of = {item["file"]: item["row_id"] for item in index["items"] if item["kind"] == "clean"}
    items, changed = [], 0
    for item in index["items"]:
        row = row_of.get(item.get("caption_file")) if item["kind"] == "text_mismatch" else item["row_id"].split("__")[0]
        caption = right.get(row) if item["kind"] not in GENERATED else None
        changed += caption is not None and caption != item["caption"]
        items.append({**item, "caption": caption} if caption else item)
    out.mkdir(parents=True, exist_ok=True)
    features_at = Path(index.get("feature_cache", base))
    with np.load(features_at / "captions.npz", allow_pickle=False) as known:
        have = {str(t) for t in known["texts"]}
    _save_extra_text(out, _extra_text(base), sorted({i["caption"] for i in items if i["kind"] not in GENERATED} - have), [], device)
    (out / "index.json").write_text(json.dumps({**index, "feature_cache": str(features_at), "items": items, "turn_sides": changed}), encoding="utf-8")
    log(f"t3 captions: {changed} items name the side their clip turns to ({out})")
    return {"items": len(items), "corrected": changed}


def generated_samples(t2_run: Path, base: Path, out: Path, *, prompts: int = 4000, tries: int = 3, repeat: int = 3,
                      hold_out: tuple[str, ...] = (), seed: int = 0, device: str = "cuda", resume: bool = False,
                      pause_file: Path | None = None, rules: tuple[str, ...] = (), log=print) -> dict:
    """A training index of ``base`` plus the motion model's own tries, each judged by the exam's rule for the action it
    was asked for. The critic scored well on damaged real clips and could not tell the generator's passing tries from
    its failing ones (20 December: its pick passed 53% of the time where chance was 50%).

    Tries are made for training rows only (training rigs and sentences); the exam's rigs and sentences stay unseen.
    ``hold_out`` actions are left out, to see whether the critic carries over to an action it has no examples of.
    ``repeat`` lists each try that many times, so they are a fair share of the draws. ``rules`` keeps the cells these exam rules
    judge ("posture-v1"), to add tries to a ``base`` that has them for the rest.

    Each finished batch of rows is written to ``progress.jsonl``. When ``pause_file`` exists the job exits 75 after the
    batch in hand, and ``resume`` continues from the next one with the same tries: a batch's seeds come from ``seed``
    and the batch's place, never from how far an earlier process got."""
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.motion_features import clip_features

    from .dpo import _prompts, _sample
    from .exam_rules import score
    from .features import graph_distances, skeleton_features
    from .manifest import canonical_root, joint_text
    from .train import load_generator

    base, out = Path(base).resolve(), Path(out).resolve()
    progress = out / "progress.jsonl"
    if resume and not progress.is_file():
        resume = False                                             # paused before its first batch: start as new
    elif not resume and out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; name a new folder")
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((base / "index.json").read_text(encoding="utf-8"))
    features_at = Path(index.get("feature_cache", base))
    model, meta, stats, checkpoint = load_generator(Path(t2_run), "best", device)
    rng = np.random.default_rng(seed)
    ruled: dict[tuple[str, str], str | None] = {}

    def has_rule(row: dict) -> bool:
        """Whether the exam has a rule for this body and action, asked once with a clip that stands still: a try no
        rule can judge is not worth making."""
        key = (row["family"], row["action"])
        if key not in ruled:
            rest = MotionClip.rest(row["spec"])
            still = MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations[:1], WINDOW, axis=0),
                               root_translation=np.repeat(rest.root_translation[:1], WINDOW, axis=0), name="still")
            try:
                verdict = score(row["spec"], row["family"], row["action"], still)
                ruled[key] = None if verdict["pass"] is None else str(verdict.get("rule") or "rule")
            except Exception:  # noqa: BLE001  (a rule that cannot read a still clip may read a real one)
                ruled[key] = "unread"
        return ruled[key] is not None and (not rules or ruled[key] in rules)

    rows = [r for r in _prompts(Path(meta["cache"]), "train", prompts * 3, rng) if r["action"] not in hold_out and has_rule(r)]
    rows = [rows[int(i)] for i in sorted(rng.permutation(len(rows))[:prompts])]
    items, skeletons, census, text_cache = [], {}, {}, {}
    setting = {"t2_run": str(t2_run), "checkpoint": checkpoint.name, "rows": len(rows), "tries": tries,
               "hold_out": list(hold_out), "seed": seed, **({"rules": list(rules)} if rules else {})}
    done: set[int] = set()
    if resume:
        lines = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines or lines[0].get("setting") != setting:
            raise ValueError(f"{out} was started with other settings; name a new folder")
        for line in lines[1:]:
            done.add(int(line["start"]))
            items.extend(line["items"])
            skeletons.update(line["skeletons"])
        for item in items:
            census.setdefault(item["action"], {"generated_pass": 0, "generated_fail": 0})[item["kind"]] += 1
        log(f"t3 samples: resumed with {len(done) * 50} rows done, {len(items)} judged tries")
    else:
        progress.write_text(json.dumps({"setting": setting}) + "\n", encoding="utf-8")
    started = time.time()
    for start in range(0, len(rows), 50):
        if start in done:
            continue
        if pause_file is not None and Path(pause_file).exists():
            log(f"t3 samples: paused at {start}/{len(rows)} rows; --resume continues")
            raise SystemExit(75)
        chunk = rows[start:start + 50]
        seeds = [int(v) for v in np.random.default_rng([seed, start]).integers(1, 2 ** 30, size=tries)]
        before, known = len(items), set(skeletons)
        groups = _sample(model, meta, stats, chunk, seeds, device, text_cache)
        for row, group in zip(chunk, groups):
            for _, clip in group:
                verdict = score(row["spec"], row["family"], row["action"], clip)["pass"]
                if verdict is None:                                   # no rule reads this action
                    continue
                spec, moved = canonical_root(row["spec"], clip)
                if moved.frames < WINDOW:
                    continue
                crop = MotionClip(fps=moved.fps, joint_ids=list(moved.joint_ids), rotations=moved.rotations[:WINDOW],
                                  root_translation=moved.root_translation[:WINDOW], name=moved.name)
                spec_json = spec.model_dump_json()
                key = "gen_skel_" + hashlib.sha1(spec_json.encode()).hexdigest()[:16]
                if key not in skeletons:
                    names = [joint_text(j) for j in spec.joints]
                    np.savez_compressed(out / f"{key}.npz", skeleton=skeleton_features(spec),
                                        graph=graph_distances(spec).astype(np.int16), names=np.array(names),
                                        spec_json=np.array(spec_json))
                    skeletons[key] = {"file": str(out / f"{key}.npz"), "joints": len(names), "names": names}
                name = f"gen_{start:06d}_{len(items) - before:03d}.npy"
                np.save(out / name, clip_features(spec, crop).astype(np.float16))
                kind = "generated_pass" if verdict else "generated_fail"
                items.append({"row_id": name[:-4], "kind": kind, "split": "train", "caption": row["prompt"],
                              "file": str(out / name), "skeleton": key, "family": row["family"], "action": row["action"],
                              "source_id": "t2-sample"})
                census.setdefault(row["action"], {"generated_pass": 0, "generated_fail": 0})[kind] += 1
        with progress.open("a", encoding="utf-8") as handle:        # a batch counts once its line is written
            handle.write(json.dumps({"start": start, "items": items[before:],
                                     "skeletons": {k: v for k, v in skeletons.items() if k not in known}}) + "\n")
        log(f"t3 samples: {min(start + 50, len(rows))}/{len(rows)} rows, {len(items)} judged tries ({time.time() - started:.0f} s)")
    with np.load(features_at / "captions.npz", allow_pickle=False) as known:
        captions = sorted({i["caption"] for i in items} - {str(t) for t in known["texts"]})
    with np.load(features_at / "joint_names.npz", allow_pickle=False) as known:
        names = sorted({n for s in skeletons.values() for n in s["names"]} - {str(t) for t in known["texts"]})
    _save_extra_text(out, _extra_text(base), captions, names, device)
    summary = {**setting, "repeat": repeat, "judged": len(items),
               "failed": sum(i["kind"] == "generated_fail" for i in items), "by_action": census}
    merged = {**index, "feature_cache": str(features_at), "items": [*index["items"], *(items * repeat)],
              "skeletons": {**index["skeletons"], **{k: {"file": v["file"], "joints": v["joints"]} for k, v in skeletons.items()}},
              "generated": {**summary, **({"before": index["generated"]} if index.get("generated") else {})}}
    (out / "index.json").write_text(json.dumps(merged), encoding="utf-8")
    log(f"t3 samples: {len(items)} judged tries, {summary['failed']} failed ({out})")
    return summary


def judge_coverage(critic: Path, t2_run: Path, *, exam: str = "coverage", device: str = "cuda", log=print) -> dict:
    """The critic's action output over a run's coverage exam (``exam_coverage``): for every try, the share it gives the action
    that was asked and whether that action is the one it names. Where the exam has a rule, the rule's verdict is the
    reference: the critic's agreement with it (AUROC of the share separating passes from failures, and how often "names
    the asked action" matches a pass). Where the exam has no rule, the critic's verdict stands for the cell, and the
    table says so."""
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import MotionClip

    from .baseline import load_exam_set
    from .eval_t3 import auc
    from .manifest import data_root

    folder = Path(t2_run) / "exam"
    saved = json.loads((folder / f"{exam}.json").read_text(encoding="utf-8"))
    _, rigs, _ = load_exam_set(data_root() / "train" / "exam-set-v1")
    specs = {key: ArticulationSpec.model_validate_json(p.read_text(encoding="utf-8")) for key, p in rigs.items()}
    scorer = Scorer(critic, device)
    items, owner = [], []
    for row in saved["rows"]:
        for verdict, name in zip(row["by_seed"], row["files"]):
            items.append((specs[row["rig"]], MotionClip.load(folder / exam / name), row["prompt"]))
            owner.append((row, verdict))
    shares = scorer(items, "probabilities")
    listed = {action: n for n, action in enumerate(scorer.actions)}
    cells: dict[str, dict] = {}
    ruled_share, ruled_pass, ruled_named = [], [], []
    for (row, verdict), share in zip(owner, shares):
        place = listed.get(row["action"])
        if place is None:
            continue
        named = int(share.argmax()) == place
        cell = cells.setdefault(f"{row['family']} {row['action']}", {"tries": 0, "named": 0, "rule_judged": 0, "rule_passed": 0})
        cell["tries"] += 1
        cell["named"] += named
        if verdict is not None:
            cell["rule_judged"] += 1
            cell["rule_passed"] += bool(verdict)
            ruled_share.append(float(share[place]))
            ruled_pass.append(bool(verdict))
            ruled_named.append(named)
    for cell in cells.values():
        cell["named_rate"] = round(cell["named"] / cell["tries"], 3)
        cell["rule_rate"] = round(cell["rule_passed"] / cell["rule_judged"], 3) if cell["rule_judged"] else None
        cell["judged_by"] = "rule and critic" if cell["rule_judged"] else "critic"
    passed = np.array(ruled_pass)
    agreement = {"tries": len(passed), "passes": int(passed.sum()),
                 "auroc_of_share": float(auc(-np.array(ruled_share), (~passed).astype(float))) if passed.any() and (~passed).any() else None,
                 "named_matches_rule": float((np.array(ruled_named) == passed).mean()) if len(passed) else None}
    result = {"critic": str(critic), "t2_run": str(t2_run), "exam": exam, "agreement_with_rules": agreement, "cells": dict(sorted(cells.items())),
              "cells_judged_by_critic_only": sorted(k for k, v in cells.items() if v["judged_by"] == "critic")}
    (folder / f"{exam}-judged.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log(json.dumps(agreement))
    return result


def caption_pair_metrics(items: list[dict], logits: np.ndarray) -> dict | None:
    clean = {item["file"]: float(logit) for item, logit in zip(items, logits) if item["kind"] == "clean"}
    gaps = [float(logit) - clean[item["match_file"]] for item, logit in zip(items, logits) if item.get("match_file")]
    if not gaps:
        return None
    wins = sum(gap > 0 for gap in gaps)
    ties = sum(gap == 0 for gap in gaps)
    return {"clips": len(gaps), "wins": wins, "ties": ties, "accuracy": (wins + 0.5 * ties) / len(gaps)}


# --------------------------------------------------------------------------- data

class D3Dataset:
    def __init__(self, cache: Path, split: str):
        self.cache = Path(cache)
        folder = self.cache
        index = json.loads((self.cache / "index.json").read_text(encoding="utf-8"))
        self.cache = Path(index.get("feature_cache", self.cache))
        self.items = [i for i in index["items"] if i["split"] == split]
        self.skeletons = index["skeletons"]
        captions = np.load(self.cache / "captions.npz", allow_pickle=False)
        self.caption_index = {str(t): n for n, t in enumerate(captions["texts"])}
        self.caption_embeddings = captions["embeddings"].astype(np.float32)
        names = np.load(self.cache / "joint_names.npz", allow_pickle=False)
        self.name_index = {str(t): n for n, t in enumerate(names["texts"])}
        self.name_embeddings = names["embeddings"].astype(np.float32)
        if (folder / "extra_text.npz").exists():               # sentences and joint names of the generator's tries
            with np.load(folder / "extra_text.npz", allow_pickle=False) as extra:
                for texts, vectors, index_of, attribute in (
                        (extra["captions"], extra["caption_embeddings"], self.caption_index, "caption_embeddings"),
                        (extra["names"], extra["name_embeddings"], self.name_index, "name_embeddings")):
                    new = [n for n, t in enumerate(texts) if str(t) not in index_of]
                    for n in new:
                        index_of[str(texts[n])] = len(index_of)
                    if new:
                        setattr(self, attribute, np.concatenate([getattr(self, attribute), vectors[new].astype(np.float32)]))
        with np.load(self.cache / "stats.npz") as data:
            self.mean, self.std = data["mean"].astype(np.float32), data["std"].astype(np.float32)
        self._skeleton: dict[str, dict] = {}
        self.clips = [{"skeleton": i["skeleton"]} for i in self.items]          # for the trainer's batching
        self.action_index: dict[str, int] = {}

    def use_actions(self, actions: list[str]) -> None:
        """Give every item its action's place in ``actions`` (a critic with an action output)."""
        self.action_index = {action: n for n, action in enumerate(actions)}

    def _action(self, item: dict) -> dict:
        """What the item says about the action its motion shows. A clean clip, a clip under a swapped caption and a try
        that passed its rule show their action. A try that failed its rule does not show the action it was asked for,
        and nothing says which one it shows. A damaged clip is left out: reversed or flattened, it may show another."""
        if not self.action_index:
            return {}
        place = self.action_index.get(item.get("action") or "", -1)
        shows = place >= 0 and item["kind"] in ("clean", "text_mismatch", "generated_pass")
        return {"action": max(place, 0), "action_known": float(shows),
                "action_not": float(place >= 0 and item["kind"] == "generated_fail")}

    def __len__(self) -> int:
        return len(self.items)

    def joints_used(self, clip: dict) -> int:
        return int(self.skeletons[clip["skeleton"]]["joints"])

    def skeleton(self, key: str) -> dict:
        from .data import skeleton_root

        if key not in self._skeleton:
            with np.load(self.cache / self.skeletons[key]["file"], allow_pickle=False) as data:
                self._skeleton[key] = {"skeleton": data["skeleton"].astype(np.float32), "graph": data["graph"].astype(np.int64),
                                       "names": self.name_embeddings[[self.name_index[str(n)] for n in data["names"]]],
                                       "root": skeleton_root(data["skeleton"])}
        return self._skeleton[key]

    def __getitem__(self, i: int, rng: np.random.Generator | None = None) -> dict:
        from .data import as_mode

        item = self.items[i]
        skeleton = self.skeleton(item["skeleton"])
        features = as_mode(np.load(self.cache / item["file"]).astype(np.float32), skeleton["root"], "heading")
        generated = item["kind"] in GENERATED
        if generated:
            # One of the generator's own tries, judged by the exam's rule for what it was asked: that verdict is about
            # the sentence. Nothing says whether its physics is sound, so the physical output learns nothing from it.
            failed = item["kind"] == "generated_fail"
            blank = np.zeros((WINDOW, features.shape[1]), np.float32)
            return {"x": (features - self.mean) / self.std, "skeleton": skeleton["skeleton"], "graph": skeleton["graph"],
                    "names": skeleton["names"], "text": self.caption_embeddings[self.caption_index[item["caption"]]],
                    "has_text": 1.0, "frame_mask": np.ones(WINDOW, np.float32), "bad": blank, "clip_bad": float(failed),
                    "dense_supervision": False, "bad_physical": blank, "physical_bad": 0.0, "physical_known": 0.0,
                    "caption_bad": float(failed), "caption_known": 1.0, **self._action(item)}
        with np.load(self.cache / item["bad"], allow_pickle=False) as data:
            frames, joints = data["frames"].astype(bool), data["joints"].astype(bool)
        if item["kind"] == "clean":
            bad = np.zeros((WINDOW, features.shape[1]), np.float32)
        elif item["kind"] == "text_mismatch":                  # the whole clip disagrees with its caption
            bad = np.ones((WINDOW, features.shape[1]), np.float32)
        else:
            bad = (frames[:, None] & joints[None, :]).astype(np.float32)
        # For a critic with two outputs: a wrong caption leaves the motion itself clean, and a damaged motion says
        # nothing about its caption.
        wrong_caption = item["kind"] == "text_mismatch"
        physical = np.zeros_like(bad) if wrong_caption else bad
        return {"x": (features - self.mean) / self.std, "skeleton": skeleton["skeleton"], "graph": skeleton["graph"],
                "names": skeleton["names"], "text": self.caption_embeddings[self.caption_index[item["caption"]]],
                "has_text": 1.0, "frame_mask": np.ones(WINDOW, np.float32), "bad": bad,
                "clip_bad": float(item["kind"] != "clean"), "dense_supervision": not bool(item.get("match_file")),
                "bad_physical": physical, "physical_bad": float(item["kind"] not in ("clean", "text_mismatch")),
                "physical_known": 1.0,
                "caption_bad": float(wrong_caption), "caption_known": float(item["kind"] in ("clean", "text_mismatch")),
                **self._action(item)}


def collate(items: list[dict]) -> dict:
    from .train import collate_corruptions

    out = {**collate_corruptions(items),
           "dense_supervision": np.asarray([i.get("dense_supervision", True) for i in items], np.float32)}
    if "bad_physical" in items[0]:
        physical = np.zeros_like(out["bad"])
        for b, item in enumerate(items):
            physical[b, :, :item["bad_physical"].shape[1]] = item["bad_physical"]
        out["bad_physical"] = physical
        for key in ("physical_bad", "physical_known", "caption_bad", "caption_known"):
            out[key] = np.asarray([i[key] for i in items], np.float32)
    if "action" in items[0]:
        out["action"] = np.asarray([i["action"] for i in items], np.int64)
        for key in ("action_known", "action_not"):
            out[key] = np.asarray([i[key] for i in items], np.float32)
    return out


# --------------------------------------------------------------------------- train and evaluate

TEXT_DROPOUT = 0.15         # two outputs: the share of training items read without their caption, so the physical
#                             output also works for a clip that has none
ACTION_TEXT_DROPOUT = 0.5   # with an action output: half are read without it, and only those teach the action output
GENERATED = ("generated_pass", "generated_fail")
MAX_TOKENS = 60_000         # frames x the batch's largest joint count x items (T2's T3 recipe; a fixed 32 ran out of memory)


def budget_chunks(joints: list[int], max_tokens: int = MAX_TOKENS, max_items: int = 64) -> list[list[int]]:
    """Indices in groups whose padded size (items x WINDOW x the group's most joints) stays within the budget."""
    order = sorted(range(len(joints)), key=lambda i: joints[i])
    chunks, current, widest = [], [], 0
    for i in order:
        wider = max(widest, joints[i])
        if current and (len(current) + 1 > max_items or (len(current) + 1) * WINDOW * wider > max_tokens):
            chunks.append(current)
            current, wider = [], joints[i]
        current.append(i)
        widest = wider
    if current:
        chunks.append(current)
    return chunks


def _budget_batch(dataset: D3Dataset, rng: np.random.Generator, max_items: int = 32) -> list[int]:
    picks, widest = [], 0
    while len(picks) < max_items:
        i = int(rng.integers(len(dataset)))
        wider = max(widest, dataset.joints_used(dataset.clips[i]))
        if picks and (len(picks) + 1) * WINDOW * wider > MAX_TOKENS:
            break
        picks.append(i)
        widest = wider
    return picks


def two_output_loss(logits, physical, caption, batch: dict):
    """The loss of a critic with two outputs: physical damage per frame and joint and per clip, where the item says what
    its physics is, and the caption output where the item says whether the sentence is shown."""
    import torch

    bce = torch.nn.functional.binary_cross_entropy_with_logits
    sure = batch["physical_known"]
    weight = batch["joint_mask"][:, None, :] * batch["frame_mask"][:, :, None] * sure[:, None, None]
    known = batch["caption_known"]
    return ((bce(logits.float(), batch["bad_physical"], reduction="none") * weight).sum() / weight.sum().clamp(min=1)
            + (bce(physical.float(), batch["physical_bad"], reduction="none") * sure).sum() / sure.sum().clamp(min=1)
            + (bce(caption.float(), batch["caption_bad"], reduction="none") * known).sum() / known.sum().clamp(min=1))


def action_loss(named, batch: dict):
    """The action output's loss, over items read without their caption: the action shown where the item says which,
    and "not the action asked for" for a try that failed its rule."""
    import torch

    blind = 1.0 - batch["has_text"]
    log_p = torch.log_softmax(named.float(), dim=-1).gather(1, batch["action"][:, None])[:, 0]
    shows, lacks = batch["action_known"] * blind, batch["action_not"] * blind
    not_asked = -torch.log1p(-log_p.exp().clamp(max=1 - 1e-6))
    return (-(log_p * shows).sum() + (not_asked * lacks).sum()) / (shows.sum() + lacks.sum()).clamp(min=1)


def action_accuracy(model, dataset: D3Dataset, device: str) -> dict | None:
    """How often the action output names the action of a clean clip, read without its caption."""
    import torch

    from .train import _to_device

    clean = [n for n, item in enumerate(dataset.items)
             if item["kind"] == "clean" and item.get("action") in dataset.action_index]
    if not clean or not getattr(model, "actions", 0):
        return None
    right = 0
    model.eval()
    with torch.no_grad():
        for chunk in budget_chunks([dataset.joints_used(dataset.clips[n]) for n in clean]):
            batch = _to_device(collate([dataset[clean[i]] for i in chunk]), device)
            batch["has_text"] = torch.zeros_like(batch["has_text"])
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                named = model.outputs(batch)[3]
            right += int((named.float().argmax(dim=-1) == batch["action"]).sum())
    model.train()
    return {"clips": len(clean), "right": right, "accuracy": right / len(clean)}


def scores(model, dataset: D3Dataset, device: str, which: str = "clip", text: bool = True) -> np.ndarray:
    """Each item's clip logit; ``which``: "clip" (bad for either reason), "physical" or "caption". ``text=False`` reads
    the motion without its caption."""
    import torch

    from .train import _to_device

    out = np.zeros(len(dataset), np.float32)
    model.eval()
    with torch.no_grad():
        for chunk in budget_chunks([dataset.joints_used(c) for c in dataset.clips]):
            batch = _to_device(collate([dataset[i] for i in chunk]), device)
            if not text:
                batch["has_text"] = torch.zeros_like(batch["has_text"])
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                if which == "clip":
                    _, pooled = model(batch)
                else:
                    _, physical, caption = model.parts(batch)
                    pooled = physical if which == "physical" else caption
            out[chunk] = pooled.float().cpu().numpy()
    model.train()
    return out


class Batches:
    """Training batches built on a background thread while the GPU trains, with the draw state after each one, so a
    paused run draws on from the last batch it trained on."""

    def __init__(self, dataset: D3Dataset, batch_size: int, rng: np.random.Generator, depth: int = 4):
        self.queue: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(dataset, batch_size, rng), name="t3-batches", daemon=True)
        self.thread.start()

    def _run(self, dataset: D3Dataset, batch_size: int, rng: np.random.Generator) -> None:
        try:
            while not self.stop.is_set():
                picks = _budget_batch(dataset, rng, batch_size)
                entry = (collate([dataset[int(i)] for i in picks]), copy.deepcopy(rng.bit_generator.state), None)
                while not self.stop.is_set():
                    try:
                        self.queue.put(entry, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as error:                                     # surfaced in the training loop
            self.queue.put((None, None, error))

    def next(self):
        batch, state, error = self.queue.get()
        if error is not None:
            raise error
        return batch, state

    def close(self) -> None:
        self.stop.set()
        while self.thread.is_alive():
            try:
                self.queue.get(timeout=0.1)
            except queue.Empty:
                pass


def train(cache: Path, run: Path, *, steps: int = 20_000, batch_size: int = 32, lr: float = 3e-4, dim: int = 256,
          depth: int = 4, heads: int = 4, eval_every: int = 2000, device: str = "cuda", seed: int = 0,
          resume: bool = False, pause_file: Path | None = None, power_target_w: float | None = None,
          two_outputs: bool = False, action_output: bool = False, log=print) -> dict:
    """Train the critic. ``latest.pt`` and ``best.pt`` hold the moving average (what scoring reads); ``state.pt`` holds
    everything a resume needs. A pause saves and returns ``{"paused": True}`` (the caller exits 75).

    ``action_output`` adds an output that names the action a motion shows, taught by the items read without their
    caption (half of them, instead of 15%)."""
    import torch

    from .eval_t3 import auc
    from .model import Critic
    from .train import PowerHold, _to_device, _wait_if_paused, cap_memory, gpu_power_mean, keep_awake

    torch.manual_seed(seed)
    run.mkdir(parents=True, exist_ok=True)
    fused = device.startswith("cuda") and torch.cuda.is_available()
    cap_memory(20.0, device)
    keep_awake(True)
    train_set, val_set = D3Dataset(cache, "train"), D3Dataset(cache, "val")
    if not two_outputs and any(item["kind"] in GENERATED for item in train_set.items):
        raise ValueError("the generator's tries are only for a critic with two outputs")
    val_labels = np.array([i["kind"] != "clean" for i in val_set.items], float)
    actions: list[str] = []
    if action_output:
        if not two_outputs:
            raise ValueError("the action output is for a critic with two outputs")
        actions = sorted({i["action"] for i in train_set.items if i.get("action")})
        train_set.use_actions(actions)
        val_set.use_actions(actions)
    model = Critic(dim=dim, depth=depth, heads=heads, use_text=True, two_outputs=two_outputs, actions=len(actions)).to(device)
    ema = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    meta = {"kind": "t3-d3", "dim": dim, "depth": depth, "heads": heads, "use_text": True, "cache": str(Path(cache).resolve()),
            "root_mode": "heading", "steps": steps, "batch_size": batch_size, "lr": lr, "seed": seed}
    if two_outputs:
        meta["two_outputs"] = True
    if actions:
        meta["actions"] = actions
    (run / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    best = {"auc": -1.0, "step": 0}
    done = 0
    state_path = run / "state.pt"
    if resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["meta"] != meta:
            raise ValueError(f"{state_path} was trained with other settings")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if "cuda_rng" in state and fused:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
        done, best = state["step"], state["best"]
        log(f"resumed at step {done}")
    rng_state = copy.deepcopy(rng.bit_generator.state)

    def save() -> None:
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "step": done,
                 "best": best, "numpy_rng": rng_state, "torch_rng": torch.get_rng_state(), "meta": meta}
        if fused:
            state["cuda_rng"] = torch.cuda.get_rng_state(device=device)
        torch.save(state, run / "state.tmp")
        (run / "state.tmp").replace(state_path)

    batches = Batches(train_set, batch_size, rng)
    hold = PowerHold(power_target_w) if power_target_w and fused else None
    pause_ms = 0.0
    started, first = time.time(), done
    try:
        while done < steps:
            if pause_file is not None and Path(pause_file).exists():
                save()
                log(f"paused at step {done} ({pause_file}); resume continues from here")
                return {"paused": True, "step": done}
            if done % 50 == 0:
                _wait_if_paused(run, log, min_free_gib=8.0 if fused else 0.0, device=device)
            host, rng_state = batches.next()
            if two_outputs:                                    # some items are read without their caption
                dropout = ACTION_TEXT_DROPOUT if actions else TEXT_DROPOUT
                read = (torch.rand(len(host["has_text"])) >= dropout).numpy().astype(np.float32)
                host = {**host, "has_text": host["has_text"] * read, "caption_known": host["caption_known"] * read}
            batch = _to_device(host, device)
            step = done + 1
            warm = min(1.0, step / 500)
            for group in optimizer.param_groups:
                group["lr"] = lr * warm * 0.5 * (1 + np.cos(np.pi * step / steps))
            bce = torch.nn.functional.binary_cross_entropy_with_logits
            weight = batch["joint_mask"][:, None, :] * batch["frame_mask"][:, :, None]
            if two_outputs:
                with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    logits, physical, caption, named = model.outputs(batch)
                loss = two_output_loss(logits, physical, caption, batch)
                if actions:
                    loss = loss + action_loss(named, batch)
            else:
                with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    logits, pooled = model(batch)
                weight = weight * batch["dense_supervision"][:, None, None]
                dense = bce(logits.float(), batch["bad"], reduction="none")
                loss = (dense * weight).sum() / weight.sum().clamp(min=1) + bce(pooled.float(), batch["clip_bad"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for e, p in zip(ema.parameters(), model.parameters()):
                    e.mul_(0.999).add_(p.detach(), alpha=0.001)
            done = step
            if hold is not None and step % 10 == 0:
                pause_ms = hold.update(gpu_power_mean(60.0)) if step % 50 == 0 else hold.pause_ms
                if pause_ms:
                    torch.cuda.synchronize()
                    time.sleep(10 * pause_ms / 1000)
            if step % 200 == 0:
                log(f"step {step} loss {loss.item():.4f} {(time.time() - started) / (step - first) * 1000:.0f} ms/step")
            if step % eval_every == 0 or step == steps:
                val_scores = scores(ema, val_set, device, "physical" if two_outputs else "clip")
                paired = caption_pair_metrics(val_set.items, scores(ema, val_set, device, "caption") if two_outputs
                                              else val_scores)
                physical = np.array([i["kind"] != "text_mismatch" for i in val_set.items])
                value = auc(val_scores[physical], val_labels[physical]) if paired else auc(val_scores, val_labels)
                combined = (value + paired["accuracy"]) / 2 if paired else value
                named_right = action_accuracy(ema, val_set, device)
                log(f"step {step} validation AUROC {value:.4f}, caption pairs {paired}"
                    + (f", action named {named_right}" if named_right else ""))
                torch.save({"ema": ema.state_dict(), "meta": meta, "step": step}, run / "latest.pt")
                if combined > best.get("selection_score", -1.0):
                    best = {"auc": value, "selection_score": combined, "caption_pairs": paired, "step": step,
                            **({"action_named": named_right} if named_right else {})}
                    torch.save({"ema": ema.state_dict(), "meta": meta, "step": step}, run / "best.pt")
                save()
    finally:
        batches.close()
        keep_awake(False)
    (run / "train_summary.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    return best


def load(run: Path, device: str = "cuda"):
    import torch

    from .model import Critic

    bundle = (run / "model.safetensors").exists()                         # a release, or a training run
    meta = json.loads((run / ("config.json" if bundle else "meta.json")).read_text(encoding="utf-8"))
    model = Critic(dim=meta["dim"], depth=meta["depth"], heads=meta["heads"], use_text=True,
                   two_outputs=meta.get("two_outputs", False), actions=len(meta.get("actions", []))).to(device)
    if bundle:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(run / "model.safetensors"))
    else:
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True)["ema"])
    return model.eval(), meta


def feature_folder(run: Path, meta: dict) -> Path:
    """Where a critic's feature statistics lie: beside a release, else in the cache it was trained on."""
    if (Path(run) / "stats.npz").exists():
        return Path(run)
    cache = Path(meta["cache"])
    index_file = cache / "index.json"
    if index_file.exists():
        cache = Path(json.loads(index_file.read_text(encoding="utf-8")).get("feature_cache", cache))
    return cache


def export_critic(run: Path, out: Path, *, calibration: dict | None = None) -> dict:
    """A trained critic as a bundle that needs nothing else: weights, feature statistics, and the scores that mean "damaged"."""
    import shutil

    import torch
    from safetensors.torch import save_file

    run, out = Path(run), Path(out)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if out.exists() and any(out.iterdir()):
        raise ValueError("Export to an empty bundle directory")
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    save_file({name: tensor.contiguous() for name, tensor in state["ema"].items()}, out / "model.safetensors")
    shutil.copyfile(feature_folder(run, meta) / "stats.npz", out / "stats.npz")
    config = {key: meta[key] for key in ("kind", "dim", "depth", "heads", "two_outputs", "actions") if key in meta}
    config.update(format=1, window=WINDOW, fps=30, calibration=calibration or {})
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return config


class Scorer:
    """The critic's clip logit (bad = positive) for any rig, clip and caption: prepared as the T3 cache prepares an item
    (canonical root, first 120 frames, heading frame), with the joint names and caption embedded by CLIP."""

    def __init__(self, run: Path, device: str = "cuda"):
        self.model, self.meta = load(Path(run), device)
        with np.load(feature_folder(run, self.meta) / "stats.npz") as data:
            self.mean, self.std = data["mean"].astype(np.float32), data["std"].astype(np.float32)
        self.device, self.embedded = device, {}
        self.actions: list[str] = list(self.meta.get("actions", []))

    def _embed(self, texts: list[str]) -> None:
        from .data import embed_texts

        missing = sorted(set(texts) - set(self.embedded))
        if missing:
            self.embedded.update(zip(missing, embed_texts(missing, self.device)))

    def _prepare(self, items: list[tuple]) -> list[dict]:
        from text2model_forge.articulation.motion import MotionClip
        from text2model_forge.learn.motion_features import clip_features

        from .data import as_mode, skeleton_root
        from .features import graph_distances, skeleton_features
        from .manifest import canonical_root, joint_text

        prepared = []
        # One CLIP load for every name and caption of the batch: ``embed_texts`` loads the model on each call, and a
        # call per clip stalled R7's pair step for half an hour (11 December).
        self._embed(sorted({joint_text(j) for spec, _, _ in items for j in canonical_root(spec, MotionClip.rest(spec))[0].joints}
                           | {caption for _, _, caption in items}))
        for spec, clip, caption in items:
            spec, clip = canonical_root(spec, clip)
            crop = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=clip.rotations[:WINDOW],
                              root_translation=clip.root_translation[:WINDOW], name=clip.name)
            names = [joint_text(j) for j in spec.joints]
            self._embed(names + [caption])                      # nothing new after the batch's single load
            skeleton = skeleton_features(spec)
            features = as_mode(clip_features(spec, crop).astype(np.float32), skeleton_root(skeleton), "heading")
            frames = features.shape[0]
            if frames < WINDOW:
                features = np.concatenate([features, np.repeat(features[-1:], WINDOW - frames, axis=0)])
            prepared.append({"x": (features - self.mean) / self.std, "skeleton": skeleton,
                             "graph": graph_distances(spec).astype(np.int64),
                             "names": np.stack([self.embedded[n] for n in names]), "text": self.embedded[caption],
                             "has_text": 1.0, "frame_mask": (np.arange(WINDOW) < frames).astype(np.float32),
                             "bad": np.zeros((WINDOW, len(names)), np.float32), "clip_bad": 0.0})
        return prepared

    def look(self, spec, clip) -> dict:
        """One clip read without a caption: ``damage`` (the physical score), ``where`` (T, J) and the share of each listed action."""
        import torch

        from .manifest import canonical_root
        from .train import _to_device

        item, = self._prepare([(spec, clip, "")])
        batch = _to_device(collate([item]), self.device)
        batch["has_text"] = torch.zeros_like(batch["has_text"])
        with torch.no_grad(), torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            where, damage, _, named = self.model.outputs(batch)
        frames = min(clip.frames, WINDOW)
        return {"damage": float(damage[0]), "where": where[0, :frames].float().cpu().numpy(),
                "joints": [joint.joint_id for joint in canonical_root(spec, clip)[0].joints],
                "actions": dict(zip(self.actions, named[0].float().softmax(-1).cpu().tolist())) if named is not None else {}}

    def __call__(self, items: list[tuple], which: str = "clip", asked: list[str] | None = None) -> np.ndarray:
        """``items``: (spec, clip, caption) each. Returns one clip logit per item; ``which``: "clip" (bad for either
        reason), "physical" or "caption". ``which="action"`` reads each motion without its caption and returns how
        unlikely it is to show the action in ``asked`` (minus the log of its share; NaN for an action not listed).
        ``which="probabilities"`` returns each motion's share of every listed action (rows in ``self.actions`` order)."""
        if which == "action" and (not self.actions or asked is None or len(asked) != len(items)):
            raise ValueError("the action score needs a critic with an action output and one asked action per item")
        if which == "probabilities" and not self.actions:
            raise ValueError("the critic has no action output")
        import torch

        from .train import _to_device

        prepared = self._prepare(items)
        out = np.zeros((len(prepared), len(self.actions)) if which == "probabilities" else len(prepared), np.float32)
        with torch.no_grad():
            for chunk in budget_chunks([item["skeleton"].shape[0] for item in prepared]):
                batch = _to_device(collate([prepared[i] for i in chunk]), self.device)
                if which in ("action", "probabilities"):
                    batch["has_text"] = torch.zeros_like(batch["has_text"])
                with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                    if which == "probabilities":
                        pooled = self.model.outputs(batch)[3].float().softmax(dim=-1)
                    elif which == "action":
                        places = [self.actions.index(asked[i]) if asked[i] in self.actions else -1 for i in chunk]
                        shares = torch.log_softmax(self.model.outputs(batch)[3].float(), dim=-1)
                        pooled = -shares.gather(1, torch.tensor(places, device=shares.device).clamp(min=0)[:, None])[:, 0]
                        pooled[torch.tensor(places, device=shares.device) < 0] = float("nan")
                    elif which == "clip":
                        _, pooled = self.model(batch)
                    else:
                        _, physical, caption = self.model.parts(batch)
                        pooled = physical if which == "physical" else caption
                out[chunk] = pooled.float().cpu().numpy()
        return out


def critic_judge(run: Path, which: str | None = None, device: str = "cuda"):
    """The critic as ``animate``'s judge: ``judge(spec, action, prompt, clips)`` gives each clip a score, lower is better.
    ``which``: the output to read; by default the caption output of a two-output critic (its pick passed 69% where T2's
    tries disagreed, the whole clip score 52%, 20 December), else the clip score."""
    scorer = Scorer(run, device)
    which = which or ("caption" if getattr(scorer.model, "two_outputs", False) else "clip")

    def judge(spec, action: str, prompt: str, clips: list) -> list[float]:
        items = [(spec, clip, prompt) for clip in clips]
        scores = scorer(items, "action", asked=[action] * len(clips)) if which == "action" else scorer(items, which)
        return [float(v) for v in scores]

    return judge


def agree(run: Path, t2_run: Path, label: str = "best", device: str = "cuda") -> dict:
    """R6's third line: on T2's saved exam samples (``t2_run/exam/label``), how often the critic's verdict (bad above the
    validation threshold) agrees with the exam's rule (fail). Cases whose rule is visual are left out."""
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import MotionClip

    from .exam_rules import score

    threshold = json.loads((Path(run) / "t3_eval.json").read_text(encoding="utf-8"))["threshold"]
    folder = Path(t2_run) / "exam" / label
    cases = json.loads((folder / "release-metrics.json").read_text(encoding="utf-8"))["cases"]
    scorer, rows = Scorer(run, device), []
    for n, case in enumerate(cases, 1):
        spec = ArticulationSpec.model_validate_json((folder / case["rig_file"]).read_text(encoding="utf-8"))
        for path in sorted(folder.glob(f"case-{n:03d}-*.npz")):
            clip = MotionClip.load(path)
            verdict = score(spec, case["family"], case["action"], clip)
            if verdict["pass"] is None:
                continue
            rows.append((spec, clip, case["prompt"], bool(verdict["pass"])))
    logits = scorer([(s, c, p) for s, c, p, _ in rows])
    critic_bad = logits > threshold
    rule_fail = np.array([not r[3] for r in rows])
    out = {"samples": len(rows), "agreement": float((critic_bad == rule_fail).mean()) if rows else None,
           "critic_bad_when_rule_fails": float(critic_bad[rule_fail].mean()) if rule_fail.any() else None,
           "critic_bad_when_rule_passes": float(critic_bad[~rule_fail].mean()) if (~rule_fail).any() else None}
    out["line_ge_0.85"] = out["agreement"] is not None and out["agreement"] >= 0.85
    (Path(run) / f"t3_agree_{Path(t2_run).name[-40:]}_{label}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def evaluate(cache: Path, run: Path, device: str = "cuda") -> dict:
    """R6's numbers: test clip AUROC overall and per kind; the false-alarm rate on clean real mocap and each kind's
    recall at the validation threshold for 95% specificity."""
    from .eval_t3 import auc

    model, meta = load(run, device)
    two = bool(meta.get("two_outputs"))
    val_set, test_set = D3Dataset(cache, "val"), D3Dataset(cache, "test")
    val_scores = scores(model, val_set, device)
    # The threshold is set where 95% of clean real mocap in the validation split passes: the false-alarm line is about
    # real motion (R6 first critic, 11 December: a threshold from every clean item, synthetic included, let 10.6% of the
    # test split's real mocap through as damaged).
    val_clean = np.array([s for s, i in zip(val_scores, val_set.items)
                          if i["kind"] == "clean" and i.get("source_id") in REAL_MOCAP])
    threshold = float(np.quantile(val_clean, 0.95))
    test_scores = scores(model, test_set, device)
    kinds = [i["kind"] for i in test_set.items]
    labels = np.array([k != "clean" for k in kinds], float)
    out = {"test_auroc": auc(test_scores, labels), "threshold": threshold, "by_kind": {}}
    paired = caption_pair_metrics(test_set.items, scores(model, test_set, device, "caption") if two else test_scores)
    if paired:
        physical = np.array([i["kind"] != "text_mismatch" for i in test_set.items])
        of_motion = scores(model, test_set, device, "physical") if two else test_scores
        out.update(caption_pairs=paired, physical_auroc=auc(of_motion[physical], labels[physical]))
        if two:                                               # the leakage control: the same motions with no caption at all
            blind = scores(model, test_set, device, "physical", text=False)
            out.update(outputs=2, physical_auroc_without_caption=auc(blind[physical], labels[physical]))
    clean = np.array([k == "clean" for k in kinds])
    for kind in sorted(set(kinds) - {"clean"}):
        mask = np.array([k == kind for k in kinds])
        both = mask | clean
        out["by_kind"][kind] = {"auroc": auc(test_scores[both], labels[both]),
                                "recall_at_threshold": float((test_scores[mask] > threshold).mean()), "n": int(mask.sum())}
    real = np.array([k == "clean" and i.get("source_id") in REAL_MOCAP for k, i in zip(kinds, test_set.items)])
    out["false_alarms_clean_real_mocap"] = float((test_scores[real] > threshold).mean()) if real.any() else None
    out["n_clean_real_mocap"] = int(real.sum())
    out["line"] = {"auroc_ge_0.95": out["test_auroc"] >= 0.95,
                   "false_alarms_le_5pct": out["false_alarms_clean_real_mocap"] is not None
                   and out["false_alarms_clean_real_mocap"] <= 0.05}
    (run / "t3_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.t3_d3")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--d3", type=Path, required=True)
    b.add_argument("--release", type=Path, required=True)
    b.add_argument("--cache", type=Path, required=True)
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--device", default="cuda")
    swap = sub.add_parser("balance-captions")
    swap.add_argument("--base", type=Path, required=True)
    swap.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--steps", type=int, default=20_000)
    t.add_argument("--dim", type=int, default=256)
    t.add_argument("--depth", type=int, default=4)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--device", default="cuda")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--pause-file", type=Path, help="save and exit 75 when this file exists")
    t.add_argument("--power-target", type=float, help="hold the mean power draw near this many watts")
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--two-outputs", action="store_true",
                   help="one output for physical damage and one for a caption the motion does not show")
    t.add_argument("--action-output", action="store_true",
                   help="also name the action the motion shows, read without its caption")
    made = sub.add_parser("samples")
    made.add_argument("--t2-run", type=Path, required=True)
    made.add_argument("--base", type=Path, required=True)
    made.add_argument("--out", type=Path, required=True)
    made.add_argument("--prompts", type=int, default=4000)
    made.add_argument("--tries", type=int, default=3)
    made.add_argument("--repeat", type=int, default=3)
    made.add_argument("--hold-out", default="", help="actions left out, comma separated")
    made.add_argument("--rules", default="", help="only cells judged by these exam rules, comma separated (posture-v1)")
    made.add_argument("--device", default="cuda")
    made.add_argument("--seed", type=int, default=0)
    made.add_argument("--resume", action="store_true", help="continue a paused build of the same settings")
    made.add_argument("--pause-file", type=Path, help="exit 75 after the batch in hand when this file exists")
    side = sub.add_parser("turn-sides", help="correct the turn sides in an index's captions from a cache turn_sides made")
    for name in ("--base", "--captions-from", "--out"):
        side.add_argument(name, type=Path, required=True)
    side.add_argument("--device", default="cpu")
    j = sub.add_parser("judge-coverage")
    j.add_argument("--run", type=Path, required=True, help="the critic's run")
    j.add_argument("--t2-run", type=Path, required=True)
    j.add_argument("--exam", default="coverage")
    j.add_argument("--device", default="cuda")
    g = sub.add_parser("agree")
    g.add_argument("--run", type=Path, required=True)
    g.add_argument("--t2-run", type=Path, required=True)
    g.add_argument("--label", default="best")
    g.add_argument("--device", default="cuda")
    e = sub.add_parser("eval")
    e.add_argument("--cache", type=Path, required=True)
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "build":
        build(args.d3, args.release, args.cache, workers=args.workers, device=args.device)
    elif args.command == "samples":
        print(json.dumps(generated_samples(args.t2_run, args.base, args.out, prompts=args.prompts, tries=args.tries,
                                           repeat=args.repeat, device=args.device, seed=args.seed, resume=args.resume,
                                           pause_file=args.pause_file, rules=tuple(r for r in args.rules.split(",") if r),
                                           hold_out=tuple(a for a in args.hold_out.split(",") if a)), indent=1))
    elif args.command == "turn-sides":
        corrected_sides(args.base, args.captions_from, args.out, device=args.device)
    elif args.command == "judge-coverage":
        judge_coverage(args.run, args.t2_run, exam=args.exam, device=args.device)
    elif args.command == "balance-captions":
        print(json.dumps(balance_captions(args.base, args.out), indent=1))
    elif args.command == "train":
        args.run.mkdir(parents=True, exist_ok=True)
        log_file = (args.run / "train.log").open("a", encoding="utf-8")

        def log(line: str) -> None:
            stamped = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}"
            print(stamped, flush=True)
            log_file.write(stamped + "\n")
            log_file.flush()

        result = train(args.cache, args.run, steps=args.steps, dim=args.dim, depth=args.depth, heads=args.heads,
                       eval_every=args.eval_every, device=args.device, seed=args.seed, resume=args.resume,
                       pause_file=args.pause_file, power_target_w=args.power_target, two_outputs=args.two_outputs,
                       action_output=args.action_output,
                       log=log)
        print(json.dumps(result))
        if result.get("paused"):
            raise SystemExit(75)
    elif args.command == "agree":
        print(json.dumps(agree(args.run, args.t2_run, args.label, device=args.device), indent=1))
    else:
        print(json.dumps(evaluate(args.cache, args.run, device=args.device), indent=1))


if __name__ == "__main__":
    main()
