"""Build the CPU-only M4 release selection from the frozen source boards."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from text2model_forge.learn.curation.benchmarks import is_benchmark_reference, shared_performance
from text2model_forge.learn.sources import SOURCES

from .manifest import _action, _rows, _sha256, data_root


def _name(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold()).strip()


def _reference(value: str) -> str:
    rig, clip = shared_performance(value).rsplit(":", 1)
    if rig.casefold() == "human":  # D7's hold layers use "human:Clip" for the same Mesh2Motion library.
        rig = f"mesh2motion/{rig}"
    return f"{rig.casefold()}:{clip.casefold()}"


def _performance(row: dict, rows: dict[str, dict]) -> tuple[str, set[str]]:
    lineage = row["lineage"]
    params = lineage.get("params") or {}
    primary = lineage.get("reference") or params.get("reference")
    extras = {params[key] for key in ("hold", "lead_idle") if params.get(key)}
    parent = lineage.get("parent_row_id")
    if parent:
        original, inherited = _performance(rows[parent], rows)
        return original, inherited | extras | ({primary} if primary else set())
    if primary:
        rig, _, clip = primary.rpartition(":")
        if rig in TAKE_RIGS:
            # A reference rig whose clips are a source's own takes: the performance is that take's, as on the source's
            # own rows ("100style:<take>"), so a take used on people and on a kaiju sits in one split.
            return f"{TAKE_RIGS[rig]}:{clip}", extras | {primary}
        return _reference(primary), extras | {primary}
    take = row["take_id"]
    if row["source_id"] == "aistpp":
        # Camera fields and dancers can differ for the same AIST++ choreography.
        match = re.fullmatch(r"aistpp-(g\w+_s\w+)_c\w+_d\w+_(m\w+_ch\w+)", take)
        if not match:
            raise ValueError(f"Unrecognized AIST++ take ID {take}")
        take = "_".join(match.groups())
    return f"{row['source_id']}:{take}", extras


# Bumped whenever the selection rules change, so a saved selection built under older rules is rebuilt, not reused.
RULES_VERSION = "2026-12-11d: frozen rigs, shared performances, and measured in-place walk cells"
# Reference rigs whose clips are takes of a source in the release (data plan 11E: 100STYLE walks on kaiju bodies).
TAKE_RIGS = {"100style/human": "100style"}


def skeleton_key(spec_json: str) -> str:
    """The skeleton's structure, whatever file it came from: joint ids, parents and rest positions in body heights (to 3
    decimals). Two exports of one rig differ in their recorded source fields but share this key."""
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import rest_world

    spec = ArticulationSpec.model_validate_json(spec_json)
    rest = rest_world(spec)[:, :3, 3]
    height = float(np.ptp(rest[:, 2])) or 1.0
    digest = hashlib.sha256(json.dumps([(j.joint_id, j.parent_id) for j in spec.joints]).encode())
    digest.update(np.round((rest - rest[0]) / height, 3).astype(np.float32).tobytes())
    return digest.hexdigest()


def frozen_rig_keys(exam_dir: Path) -> dict[str, str]:
    """``skeleton_key`` of every frozen exam rig (D5), by rig file. A training row on one of these skeletons would show the
    model a rig the exam holds out (Opus, 9 December: UAL2's takes are on benchmark rig 2, the UAL mannequin)."""
    return {skeleton_key(path.read_text(encoding="utf-8")): path.stem for path in sorted((exam_dir / "rigs").glob("*.json"))}


def _window_fingerprint(path: Path, row: dict) -> tuple[str, str]:
    if _sha256(path) != row["file_sha256"]:
        raise ValueError(f"Motion file hash mismatch for {row['row_id']}")
    with np.load(path, allow_pickle=False) as motion:
        spec = str(motion["spec_json"]).encode()
        skeleton = hashlib.sha256(spec).hexdigest()
        digest = hashlib.sha256(spec)
        if (float(motion["fps"]) != 30 or len(motion["rotations"]) != row["window"]["frames"]
                or str(motion["family"]) != row["family"] or str(motion["action"]) != row["action"]):
            raise ValueError(f"Window metadata mismatch for {row['row_id']}")
        for key in ("joint_ids", "rotations", "root_translation", "translations", "scales"):
            if key in motion:
                array = motion[key]
                if array.dtype.kind == "f" and not np.isfinite(array).all():
                    raise ValueError(f"Non-finite motion in {row['row_id']}: {key}")
                digest.update(f"{key}:{array.shape}:{array.dtype}".encode())
                digest.update(array.tobytes())
    return skeleton, digest.hexdigest()


def _cell(row: dict) -> str:
    return f"{row['family']}/{_action(row)}"


def _correct_mirrored_props(row: dict) -> dict:
    """Repair the captions and hands of legacy mirrored D7 rows in the review selection."""
    lineage = row["lineage"]
    params = lineage.get("params") or {}
    props = row.get("props") or []
    if (lineage.get("generator") != "synth.v3" or not params.get("mirrored")
            or params.get("prop_hands_mirrored") or not any(p["hand"] in ("l", "r") for p in props)):
        return row

    from text2model_forge.learn.synth import v3

    family = row["family"]
    recipe = v3.RECIPES[family][params["recipe"]]
    original = {**params, "mirrored": False}
    body = row["body"]["bank_id"]
    caption = v3.caption(family, recipe, original)
    persona = v3.persona_captions(family, recipe, original, body, row["row_id"])
    text = row["text"]
    if (tuple((p["category"], p["hand"], p["grip"]) for p in props) != recipe.props
            or text["caption_canonical"] != caption or text["caption_original"] != caption
            or text["persona_captions"] != persona):
        raise ValueError(f"Review the legacy prop labels on {row['row_id']}: they differ from its original recipe")
    updated_caption = v3.caption(family, recipe, params)
    updated_persona = v3.persona_captions(family, recipe, params, body, row["row_id"])
    mirrored = v3.props_for_clip(recipe, params)
    return {**row, "props": [{**p, "hand": updated[1]} for p, updated in zip(props, mirrored, strict=True)],
            "text": {**text, "caption_canonical": updated_caption, "caption_original": updated_caption,
                     "persona_captions": updated_persona},
            "lineage": {**lineage, "params": {**params, "prop_hands_mirrored": True}},
            "review_correction": "mirrored prop handedness"}


def propose_splits(rows: list[dict], window: int = 120) -> tuple[list[dict], set[str], set[str]]:
    """Reserve test performances across cells while preserving training coverage."""
    fixed = [r for r in rows if r["window"]["frames"] == window]
    train = [r for r in fixed if r["original_split"] == "train"]
    by_cell = defaultdict(set)
    for row in fixed:
        by_cell[_cell(row)].add(row["performance_id"])
    roles = defaultdict(set)
    dependent = defaultdict(set)
    for row in fixed:
        for contributor in row["contributors"]:
            roles[contributor].add(row["original_split"])
    for i, row in enumerate(train):
        for contributor in row["contributors"]:
            dependent[contributor].add(i)
    available = Counter((_cell(r), r["performance_id"]) for r in train)
    remaining = Counter(cell for cell, _ in available)
    held = set()
    independent_cells = set()
    reserved_indices = set()
    for cell, options in sorted(by_cell.items(), key=lambda item: (len(item[1]), item[0])):
        if cell in independent_cells:
            continue
        for performance in sorted(options, key=lambda key: (len(dependent[key]), key)):
            if performance in held or roles[performance] == {"val"}:
                continue
            removed = dependent[performance] - reserved_indices
            cost = Counter((_cell(train[i]), train[i]["performance_id"]) for i in removed)
            lost = Counter(c for (c, donor), n in cost.items() if n == available[c, donor])
            if any(remaining[c] <= n for c, n in lost.items()):
                continue
            held.add(performance)
            reserved_indices.update(removed)
            available.subtract(cost)
            remaining.subtract(lost)
            independent_cells.update(_cell(r) for r in fixed if r["performance_id"] == performance)
            break
    result = []
    for row in rows:
        performance = row["performance_id"]
        if (held.intersection(row["contributors"]) - {performance}):
            # A held-out performance used as a lead-in or layer would leak through this row.
            continue
        result.append({**row, "split": "test" if performance in held else row["original_split"]})
    train_fixed = [r for r in result if r["split"] == "train" and r["window"]["frames"] == window]
    observed = {c for r in train_fixed for c in r["contributors"]}
    if held & observed or {_cell(r) for r in train_fixed} != {_cell(r) for r in train}:
        raise ValueError("Holdout overlaps training or removes an existing training cell")
    seen_rig = {r["rig_id"] for r in train_fixed}
    seen_skeleton = {r["skeleton_sha256"] for r in train_fixed}
    for row in result:
        if row["split"] == "test":
            performance = row["performance_id"] in held
            rig = row["rig_id"] not in seen_rig and row["skeleton_sha256"] not in seen_skeleton
            row["holdout"] = "both" if rig and performance else "rig" if rig else "performance" if performance else None
    return result, held, observed


RELABEL_VERSION = ("2026-12-16: humanoid walk_forward, turn and wave labels read from the motion; walks in place kept "
                   "and said as such; verb paraphrases; retired references; facing over the first second; CMU's own style words; "
                   "the snake's sidewinding says so; ducking is not a duck")
# Reference clips whose motion is not their label, by reference -> (action, why). Their rows leave the selection under
# ``--relabel``; with them gone, the holdout keeps the cell's remaining performance in training (it never empties a cell).
RETIRED_REFERENCES = {
    "mesh2motion/horse:Trot": ("trot", "not a trot: the same side's legs move together (diagonals -0.22 and -0.55, "
                                       "same side +0.47; the fox's Trot +1.00), and all 25 training trots failed the "
                                       "exam's trot rule (reviewer, 11 December)"),
}
# References whose motion is real and whose label is another motion's: reference -> (action, new action, verb). Mesh2Motion's only
# snake gait is sidewinding, the body sliding across its own line. As "slithers forward" it was the whole cell, and no run passed
# the exam's slither (reviewer, 16 December); the slither cell now has ``synth.trails``' snakes, which follow their own track.
RENAMED_REFERENCES = {"mesh2motion/snake:Side winding": ("slither", "sidewind", "sidewinds")}
IN_PLACE_RANGE_H = 0.12        # the exam's walk_in_place range (exam.passes)
NOUN = "A person"


def measured_relabel(row: dict, path: Path) -> tuple[dict | None, dict | None]:
    """A humanoid walk, turn or wave whose motion does not show its label gets the label it shows (reviewer, 10 December).

    The labels of these three came from sources whose words disagree with the motion: 52 of 60 sampled "walk forward"
    windows curve or drift (100STYLE's performers walk in circles), half the turns are quarter turns, and 51 of 60 waves
    never raise a hand. The model learnt exactly that. Measured with the exam's own rules:
    - walk_forward that stays within the exam's in-place range is "walks in place" when it steps (the exam's walk_in_place
      rule) and leaves otherwise; one that goes forward (at least 0.25 h, heading within 30 degrees, drift within 0.15 h)
      stays; otherwise it is walk_curve, "walks along a curve to the left/right";
    - turn stays "turns around" at 135 degrees or more, is turn_side, "turns to the side", from 45, and leaves the
      selection below 45 (it is not a turn);
    - wave stays when a hand is raised and swings (the exam's wave rule); otherwise it is gesture, "gestures with a hand".
    Returns (row, None), (changed row, record) or (None, record) for a row that leaves."""
    if row.get("family") != "humanoid" or row.get("action") not in ("walk_forward", "turn", "wave"):
        return row, None
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import MotionClip

    from .exam import measure, passes
    from .exam_rules import humanoid_numbers, score

    with np.load(path, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        clip = MotionClip(fps=float(data["fps"]), joint_ids=[str(j) for j in data["joint_ids"]],
                          rotations=data["rotations"].astype(np.float64),
                          root_translation=data["root_translation"].astype(np.float64))
    action, caption, numbers = row["action"], None, {}
    if action == "walk_forward":
        m = measure(spec, clip)
        numbers = {k: round(m[k], 3) for k in ("forward_h", "heading_max_deg", "lateral_h", "horizontal_range_h")}
        if m["horizontal_range_h"] <= IN_PLACE_RANGE_H:
            # A walk that stays put is a walk in place, not a curve (reviewer, 11 December: all 28 were captioned
            # "walks along a curve", and run 7 failed "walks in place" on every rig). Said as the exam says it.
            if not passes("walk_in_place", m):
                return None, {"from": "walk_forward", "to": None, "numbers": numbers}
            caption = f"{NOUN} walks in place."
            record = {"from": "walk_forward", "to": "walk_in_place", "numbers": numbers}
            text = dict(row.get("text") or {})
            text.update(caption_canonical=caption, caption_original=caption, caption_detailed=None,
                        paraphrase_set=[], paraphrases=[])
            return {**row, "compat_action": "walk_in_place", "in_place": True, "text": text, "relabel": record}, record
        if not (m["forward_h"] >= 0.25 and m["heading_max_deg"] <= 30 and m["lateral_h"] <= 0.15):
            heading = clip_heading_change(spec, clip)
            action, caption = "walk_curve", f"{NOUN} walks along a curve to the {'left' if heading > 0 else 'right'}."
    elif action == "turn":
        turned = float(humanoid_numbers(spec, clip)["turn_deg"])
        numbers = {"turn_deg": round(turned, 1)}
        if turned < 45:
            return None, {"from": "turn", "to": None, "numbers": numbers}
        if turned < 135:
            action, caption = "turn_side", f"{NOUN} turns to the side."
    elif not score(spec, "humanoid", "wave", clip).get("pass"):
        action, caption = "gesture", f"{NOUN} gestures with a hand."
    if caption is None:
        return row, None
    record = {"from": row["action"], "to": action, "numbers": numbers}
    text = dict(row.get("text") or {})
    text.update(caption_canonical=caption, caption_original=caption, caption_detailed=None, persona_captions=[],
                paraphrase_set=[], paraphrases=[])
    return {**row, "action": action, "text": text, "relabel": record}, record


def with_paraphrases(row: dict) -> dict:
    """The row with other wordings of its caption (``taxonomy.verb_paraphrases``) where it has none: M4's selection had one
    wording per motion (reviewer, 11 December)."""
    from text2model_forge.learn.curation import taxonomy as T

    text = dict(row.get("text") or {})
    if text.get("paraphrases"):
        return row
    action = "walk_in_place" if row.get("compat_action") == "walk_in_place" else row.get("action", "")
    text["paraphrases"] = T.verb_paraphrases(text.get("caption_canonical") or "", row.get("family", ""), action)
    return {**row, "text": text}


def clip_heading_change(spec, clip) -> float:
    """Signed change of the hips' facing over the clip, radians (positive turns left, z up)."""
    from text2model_forge.articulation.motion import clip_world

    index = {j.semantic or j.joint_id: i for i, j in enumerate(spec.joints)}
    world = clip_world(spec, clip)[..., :3, 3]
    if {"thigh_l", "thigh_r"} <= set(index):
        lateral = world[:, index["thigh_l"], :2] - world[:, index["thigh_r"], :2]
        angles = np.unwrap(np.arctan2(lateral[:, 1], lateral[:, 0]))
        return float(angles[-1] - angles[0])
    return 0.0


def renamed(row: dict) -> dict:
    """The row under the action its reference really shows (``RENAMED_REFERENCES``)."""
    change = RENAMED_REFERENCES.get((row.get("lineage") or {}).get("reference") or "")
    if change is None or row.get("action") != change[0]:
        return row
    text = dict(row["text"])
    old = {"slither": "slithers"}[change[0]]
    for key in ("caption_canonical", "caption_original"):
        if text.get(key):
            text[key] = text[key].replace(f" {old}", f" {change[2]}", 1)
    text.update(paraphrases=[], persona_captions=[c.replace(f" {old}", f" {change[2]}", 1) for c in text.get("persona_captions") or []])
    return {**row, "action": change[1], "text": text}


def unducked(row: dict) -> dict:
    """Quaternius's clip "Duck" is the verb, and its monsters' names are not how they move: "A person crouches like a duck."
    and "stands idle like a frog" lose the animal."""
    text = row.get("text") or {}
    if row.get("source_id") != "quaternius-animated" or " like a " not in (text.get("caption_canonical") or ""):
        return row
    plain = {key: re.sub(r" like an? \w+", "", text[key]) for key in ("caption_canonical", "caption_original") if text.get(key)}
    return {**row, "text": {**text, **plain, "caption_detailed": None, "paraphrase_set": [], "paraphrases": []}}


def _examine(job: tuple[Path, dict, bool]) -> tuple[str, str, dict | None, dict | None]:
    """One row's file work: its skeleton and motion hashes and, with ``relabel``, the row under its measured label. Pure, so
    rows are examined in parallel and the selection is the same as one by one."""
    path, row, relabel = job
    skeleton, fingerprint = _window_fingerprint(path, row)
    if not relabel:
        return skeleton, fingerprint, row, None
    from text2model_forge.learn.curation.cmu_styles import describe

    described = describe(unducked(row))
    if described is None:
        return skeleton, fingerprint, None, {"from": row["action"], "to": None, "numbers": {"trial": row["text"].get("caption_original")}}
    changed, record = measured_relabel(renamed(described), path)
    return skeleton, fingerprint, with_paraphrases(changed) if changed is not None else None, record


def examine_rows(jobs: list[tuple[Path, dict, bool]], workers: int | None = None) -> list[tuple]:
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or min(12, max(1, (os.cpu_count() or 2) // 2))
    if workers == 1 or len(jobs) < 400:
        return [_examine(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_examine, jobs, chunksize=64))


def build(root: Path, out: Path, datasets: list[str] | None = None, *, relabel: bool = False) -> dict:
    """Write the selection for these datasets (default: every M4 dataset). The original manifests and approvals stay on disk.
    ``relabel``: humanoid walk, turn and wave labels are read from the motion (``measured_relabel``)."""
    from .go import RECIPES

    datasets = list(RECIPES["t2-any"]["datasets"] if datasets is None else datasets)

    exam_dir = root / "train/exam-set-v1"
    exam = exam_dir / "exam_set.json"
    open_exam = exam_dir / "open_prompts_v1.json"
    excluded_hashes = set(json.loads(exam.read_text(encoding="utf-8"))["excluded_hashes"])
    frozen_rigs = frozen_rig_keys(exam_dir)
    rig_keys: dict[str, str] = {}
    prompt_data = json.loads(open_exam.read_text(encoding="utf-8"))
    excluded_text = {_name(p["text"]): p["id"] for p in prompt_data["prompts"]}
    receipts = {}
    rows = []
    exclusions = []
    fingerprints: dict[str, list[dict]] = defaultdict(list)
    registry_excluded = {"uniml3d-objaverse"}  # Item-level motion and caption clearance is still open.
    relabels: list[dict] = []
    for dataset in datasets:
        directory = root / dataset
        originals = _rows(directory)
        by_id = {r["row_id"]: r for r in originals}
        if len(by_id) != len(originals):
            raise ValueError(f"Duplicate row ID in {dataset}")
        receipts[dataset] = {name: _sha256(directory / name) for name in ("manifest.jsonl", "splits.json", "status.json")}
        receipts[dataset]["status"] = json.loads((directory / "status.json").read_text(encoding="utf-8"))["status"]
        kept: list[tuple[dict, dict]] = []
        for row in originals:
            evidence = {"dataset": dataset, "row_id": row["row_id"]}
            rights = row["rights"]
            source = SOURCES.get(rights["source_id"])
            review = row.get("review")
            if isinstance(review, dict):
                review = review.get("status") or review.get("decision")
            if (row["source_id"] in registry_excluded or source is None or source.use != "commercial"
                    or rights["bucket"] != "commercial" or not all(rights.get(k) for k in ("terms_url", "licence"))
                    or ("CC BY" in rights["licence"] and not rights.get("attribution"))):
                exclusions.append({**evidence, "reason": "release rights"})
                continue
            if review not in (None, "accepted"):
                exclusions.append({**evidence, "reason": "source board review", "details": review})
                continue
            kept.append((_correct_mirrored_props(row), evidence))
        examined = examine_rows([(directory / row["file"], row, relabel) for row, _ in kept])
        for (row, evidence), (skeleton, fingerprint, changed, record) in zip(kept, examined, strict=True):
            performance, aliases = _performance(row, by_id)
            benchmark = sorted(a for a in aliases if is_benchmark_reference(a))
            text = row.get("text") or {}
            captions = [text.get(key) for key in ("caption_canonical", "caption_original", "caption_detailed")]
            captions.extend(text.get("persona_captions") or [])
            collisions = sorted({excluded_text[_name(c)] for c in captions if isinstance(c, str) and _name(c) in excluded_text})
            if skeleton not in rig_keys:
                with np.load(directory / row["file"], allow_pickle=False) as motion:
                    rig_keys[skeleton] = skeleton_key(str(motion["spec_json"]))
            if rig_keys[skeleton] in frozen_rigs:
                exclusions.append({**evidence, "reason": "frozen exam rig", "rig": frozen_rigs[rig_keys[skeleton]]})
                continue
            if benchmark or collisions or {skeleton, row["file_sha256"]} & excluded_hashes:
                exclusions.append({**evidence, "reason": "frozen exam", "references": benchmark, "prompts": collisions})
                continue
            retired = RETIRED_REFERENCES.get((row.get("lineage") or {}).get("reference") or "")
            if relabel and retired and row.get("action") == retired[0]:
                exclusions.append({**evidence, "reason": f"retired reference: {retired[1]}"})
                continue
            if relabel:                          # after the fingerprint, which checks the file's own stored label
                if record is not None:
                    relabels.append({**evidence, **record})
                if changed is None:
                    exclusions.append({**evidence, "reason": f"measured: not a {record['from'].replace('_', ' ')}",
                                       "details": record})
                    continue
                row = changed
            fingerprints[fingerprint].append({**row, **evidence, "original_split": row["split"],
                 "file": f"{dataset}/{row['file']}", "skeleton_sha256": skeleton, "performance_id": performance,
                 "contributors": sorted({performance} | {_reference(alias) for alias in aliases})})
    for duplicates in fingerprints.values():
        # An exact copy already marked for evaluation must never be moved back to training.
        ordered = sorted(duplicates, key=lambda r: ({"test": 0, "val": 1, "train": 2}[r["split"]], r["row_id"]))
        first = ordered[0]
        if any(r["performance_id"] != first["performance_id"] for r in ordered):
            # Different provenance for identical bytes needs a source review before any copy trains.
            for row in ordered:
                exclusions.append({"dataset": row["dataset"], "row_id": row["row_id"], "reason": "duplicate provenance conflict"})
            continue
        first["contributors"] = sorted({c for r in ordered for c in r["contributors"]})
        rows.append(first)
        for row in ordered[1:]:
            exclusions.append({"dataset": row["dataset"], "row_id": row["row_id"], "reason": "exact copy", "retained": first["row_id"]})

    window = RECIPES["t2-any"]["cache"]["window"]
    selection, held, observed = propose_splits(rows, window)
    selected_ids = {(r["dataset"], r["row_id"]) for r in selection}
    for row in rows:
        if (row["dataset"], row["row_id"]) not in selected_ids:
            exclusions.append({"dataset": row["dataset"], "row_id": row["row_id"], "reason": "held-out contributing performance"})
    fixed_train = [r for r in selection if r["split"] == "train" and r["window"]["frames"] == window]
    donor_count = Counter((_cell(r), r["performance_id"]) for r in fixed_train)
    totals = Counter()
    for (cell, _), count in donor_count.items():
        totals[cell] += math.sqrt(count)
    for row in fixed_train:
        cell = _cell(row)
        row["sampling_weight"] = 1 / (math.sqrt(donor_count[cell, row["performance_id"]]) * totals[cell])
    coverage = defaultdict(Counter)
    for row in selection:
        if row["window"]["frames"] == window:
            cohort = (row["holdout"] or "test_other") if row["split"] == "test" else row["split"]
            coverage[_cell(row)][cohort] += 1
    report = {"rules": RULES_VERSION + (" + " + RELABEL_VERSION if relabel else ""), "datasets": datasets,
              "relabel_counts": dict(Counter(f"{r['from']}->{r['to']}" for r in relabels)), "sources": receipts, "exam_sha256": _sha256(exam), "open_exam_sha256": _sha256(open_exam),
              "open_exam_approved": prompt_data["approved"], "window": window, "held_out_performances": sorted(held),
              "training_contributors": len(observed), "coverage_120": coverage,
              "training_performances_by_cell": dict(Counter(cell for cell, _ in donor_count)),
              "selection_counts": dict(Counter(f"{r['split']}/{r['window']['frames']}" for r in selection)),
              "mirrored_prop_label_corrections": dict(Counter(
                  r["split"] for r in selection if r.get("review_correction") == "mirrored prop handedness")),
              "exclusion_counts": dict(Counter(r["reason"] for r in exclusions))}
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in (("manifest.jsonl", selection), ("exclusions.jsonl", exclusions), ("relabels.jsonl", relabels)):
        with (out / filename).open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                print(json.dumps(record), file=handle)
    audit = out / "audit.json"
    audit.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    waiting = sorted(d for d, r in receipts.items() if r["status"] != "ready_for_training")
    # No second approval: the selection is a function of the datasets, so it is ready when every source board is.
    status = {"status": "waiting_for_sources" if waiting else "ready_for_training", "sources_waiting": waiting,
              "manifest_sha256": _sha256(out / "manifest.jsonl"), "audit_sha256": _sha256(audit), "window": window}
    path = out / "status.json.tmp"
    path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    path.replace(out / "status.json")
    return report


def check_release(directory: Path, root: Path, *, approved: bool, window: int) -> dict:
    """Check the selection and its source receipts before a cache can be used."""
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    for name in ("manifest", "audit"):
        path = directory / ("manifest.jsonl" if name == "manifest" else "audit.json")
        if status[f"{name}_sha256"] != _sha256(path):
            raise ValueError(f"Release {name} changed: {directory}")
    audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    if status["window"] != window or audit["window"] != window:
        raise ValueError(f"Release selection requires {audit['window']} frames")
    for source, receipts in audit["sources"].items():
        for file in ("manifest.jsonl", "splits.json", "status.json"):
            if receipts[file] != _sha256(root / source / file):
                raise ValueError(f"Source {file} changed for {source}. Rebuild the release selection.")
        if approved and receipts["status"] != "ready_for_training":
            raise ValueError(f"Source board awaits approval: {source}")
    exam_dir = root / "train/exam-set-v1"
    for filename, key in (("exam_set.json", "exam_sha256"), ("open_prompts_v1.json", "open_exam_sha256")):
        if not exam_matches(exam_dir, filename, audit[key]):
            raise ValueError(f"Frozen exam changed: {filename}. Rebuild the release selection.")
    return {"manifest_sha256": status["manifest_sha256"], "audit_sha256": status["audit_sha256"],
            "exam_sha256": audit["exam_sha256"]}


EXAM_CASE_KEYS = ("version", "seeds", "rigs", "prompts")


def exam_matches(exam_dir: Path, filename: str, recorded: str) -> bool:
    """Whether the frozen exam is the one a selection recorded: the same file, or the same cases. The D5 baseline appends
    its clips' hashes to ``exam_set.json``'s training exclusions, which changes no case (11 December: 15 to 171 hashes,
    and run 7's cache refused its exam). The recorded file is found among the baseline's backups (``_scratch/*/``)."""
    current = exam_dir / filename
    if _sha256(current) == recorded:
        return True
    if filename != "exam_set.json":
        return False

    def cases(path: Path) -> dict:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: data.get(k) for k in EXAM_CASE_KEYS}

    for old in sorted(exam_dir.glob("_scratch/*/exam_set.json")):
        if _sha256(old) == recorded:
            return cases(old) == cases(current)
    return False


def ensure_release(root: Path, directory: Path, datasets: list[str], window: int, *, relabel: bool = False) -> dict:
    """The selection of ``datasets``, built when missing or stale and checked against every source's receipts. It is refused
    while a source awaits the owner's board (``check_release(approved=True)``): that approval is the only one."""
    rules = RULES_VERSION + (" + " + RELABEL_VERSION if relabel else "")
    try:
        audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
        if audit["datasets"] != list(datasets) or audit.get("rules") != rules:
            raise ValueError("built for other datasets or under older rules")
        check_release(directory, root, approved=False, window=window)
    except (OSError, ValueError, KeyError):
        build(root, directory, datasets, **({"relabel": True} if relabel else {}))     # the plain call stays as it was
    return check_release(directory, root, approved=True, window=window)


def score_reference_windows(directory: Path, root: Path) -> dict:
    """Use D5's rule on one saved window per holdout type, family and action."""
    from .exam_rules import score
    from .manifest import _load_window

    window = 120
    receipt = check_release(directory, root, approved=False, window=window)
    selected = {}
    for row in _rows(directory):
        if row.get("holdout") and row["window"]["frames"] == window:
            selected.setdefault((row["holdout"], row["family"], row["action"]), row)
    metrics = []
    for (holdout, family, action), row in sorted(selected.items()):
        path = root / row["file"]
        if _sha256(path) != row["file_sha256"]:
            raise ValueError(f"Reference file changed: {path}")
        spec, clip = _load_window(path)
        metric = score(spec, family, action, clip)
        metrics.append({"holdout": holdout, "family": family, "action": action, "row_id": row["row_id"], **metric})
    counts = Counter("visual review" if m["pass"] is None else "pass" if m["pass"] else "fail" for m in metrics)
    return {**receipt, "counts": counts, "reference_windows": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_root())
    parser.add_argument("--out", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--check", action="store_true", help="check a review candidate and its receipts on CPU")
    operation.add_argument("--score-references", action="store_true", help="score saved test clips with the D5 rules on CPU")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check_release(args.out, args.root, approved=False, window=120), indent=2))
        return
    if args.score_references:
        evidence = score_reference_windows(args.out, args.root)
        path = args.out / "reference-scores.json"
        path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(evidence["counts"], indent=2))
        return
    report = build(args.root, args.out)
    print(json.dumps({"120_frame_splits": {k: n for k, n in report["selection_counts"].items() if k.endswith("/120")},
                      "held_out_performances": len(report["held_out_performances"]),
                      "exclusions": report["exclusion_counts"]}, indent=2))


if __name__ == "__main__":
    main()
