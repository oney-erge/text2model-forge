"""A cache whose one-shot actions are cut around their movement, with more of them, and whose dancers' legs are put right (23 December).

    python -m forge_motion.event_cache --cache CACHE --out NEW_CACHE --takes CONVERTED [CONVERTED ...] --tasks TAKES_BY_TASK.json [...]

What changes against ``CACHE``, and nothing else does:

* the capture sources' kicks, throws, bow shots, crouches, sits and pick-ups are cut again from their takes (``events.py``): one
  window for each movement, the movement at the same place, the limb or the side in the sentence;
* tasks of RoboMoCap that were set aside come in: dodging punches, two-handed swings, lying down, getting up, standing up from a
  chair and from the floor, and losing the balance and catching it. Fourteen people each, or the few who did the task;
* karate capture comes in (``karate.py``): named kicks and punches, and blocks, cut where the source says a blow lands;
* hit reactions are laid over standing people (``flinch.py``);
* a dancer's leg that is stored half a turn round is turned back (``untwist.limbs_turned_back``) after its flips are taken out, and a
  dance window whose joints still jump is left out;
* the new windows are also mirrored, so that left and right are shown alike.

A performer keeps the split they had. Statistics are computed anew, because the features of the dancers' legs change."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions
from text2model_forge.learn.curation import profile_d21
from text2model_forge.learn.curation.wording import wordings
from text2model_forge.learn.motion_features import clip_features, features_to_clip, skeleton_features

from . import events as E

# RoboMoCap's tasks: what the whole take repeats, and the plain sentence for it.
TASKS: dict[str, tuple[tuple[str, str], ...]] = {
    "D25": (("dodge", "A person dodges."),), "D24": (("kick", "A person kicks."),), "D20": (("kick", "A person kicks as if kicking a ball."),),
    "D16": (("attack_strike", "A person swings a heavy weapon with both hands."),),
    "D10": (("lie", "A person lies down on the back."), ("get_up", "A person gets up from the ground.")),
    "D11": (("lie", "A person lies down on the front."), ("get_up", "A person gets up from the ground.")),
    "D08": (("crouch", "A person crouches down on one knee."), ("stand_up", "A person stands up from one knee.")),
    "D03": (("crouch", "A person crouches."),),
    "D09": (("sit", "A person sits down on the floor."), ("stand_up", "A person stands up from the ground.")),
    "D02": (("sit", "A person sits down."), ("stand_up", "A person stands up.")),
    "D17": (("throw", "A person throws."),), "D19": (("throw", "A person throws as if bowling a ball."),),
    "D22": (("shoot_bow", "A person draws a bow and shoots."),),
    "DR01": (("hit_react", "A person staggers forward and catches the balance."),),
    "DR02": (("hit_react", "A person staggers backward and catches the balance."),),
    "DR03": (("hit_react", "A person staggers sideways and catches the balance."),),
}
RECUT = {"kick", "throw", "shoot_bow", "crouch", "sit", "pick_up"}          # one-shot actions of the capture sources
CAPTURED = {"robomocap", "adult2child", "cmu-mocap", "accad-open-motion"}
OTHER_WORDS = {                                                             # wordings for sentences the bank has no verb for
    "staggers": ("stumbles {rest}", "loses the balance and staggers {rest}", "reels {rest}"),
}
MOST_OF_A_TAKE, STAGGER_LEAST = 8, 1.4
FLINCHES = 600


def _features(spec: ArticulationSpec, clip: MotionClip) -> tuple[ArticulationSpec, np.ndarray]:
    """What the cache holds of a window: the same steps as ``manifest._release_window`` and ``core_cache``."""
    from .core_body import core_of
    from .manifest import asf_end_placed, canonical_root, fix_asf_placement, reground

    if asf_end_placed(spec):
        spec, clip = fix_asf_placement(spec, clip)
        clip = reground(spec, clip)
    spec, clip = canonical_root(spec, clip)
    core = core_of(spec)
    if not core.same:
        keep = [[joint.joint_id for joint in spec.joints].index(joint.joint_id) for joint in core.spec.joints]
        clip = MotionClip(fps=clip.fps, joint_ids=[joint.joint_id for joint in core.spec.joints], rotations=clip.rotations[:, keep],
                          root_translation=clip.root_translation)
        spec = core.spec
    return spec, clip_features(spec, clip).astype(np.float32)


def _turn(spec: ArticulationSpec, clip: MotionClip, h: float) -> float:
    return float(profile_d21.measure(spec, joint_positions(clip_world(spec, clip)), h, clip.fps)["turn_deg"])


def _cut_take(job: tuple[str, str, tuple[tuple[str, str], ...], str]) -> list[dict]:
    """The windows of one take: (file, take id, ((action, plain sentence), ...), folder) -> rows without their split."""
    from .check import check
    from .mirror import mirror_clip, partners

    file, take_id, readings, folder = job
    take = profile_d21.load_take(Path(file))
    out = []
    for action, plain in readings:
        found = E.events(take.spec, take.positions, take.h, take.clip.fps, action)
        if action == "hit_react":
            found = [event for event in found if event.size >= STAGGER_LEAST]
        for event in E.spread(found, MOST_OF_A_TAKE):
            shift = int(hashlib.sha1(f"{take_id}{event.frame}".encode()).hexdigest(), 16) % 9 - 4      # 0.13 s either way
            window = E.cut(take, event, action, jitter=shift)
            if window is None or {f["fault"] for f in check(take.spec, window, action)["faults"]} & {"jumps", "leaps"}:
                continue
            spec, features = _features(take.spec, window)
            back = features_to_clip(spec, features.astype(np.float64))
            pair = partners(spec)
            flipped = None if pair is None else mirror_clip(spec, back, pair)
            turn = _turn(take.spec, window, take.h)
            row = f"{take_id}-e{event.frame:05d}-{action}"
            sides = [(row, features, E.sentence(plain, action, event, turn), False)]
            if flipped is not None:
                other = E.Event(event.frame, event.size, {"left": "right", "right": "left"}.get(event.side, ""), event.low)
                sides.append((f"{row}|mirror", clip_features(spec, flipped).astype(np.float32), E.sentence(plain, action, other, -turn), True))
            for row_id, data, caption, mirrored in sides:
                path = Path(folder) / f"event_{hashlib.sha1(row_id.encode()).hexdigest()[:16]}.npy"
                np.save(path, data)
                out.append({"row_id": row_id, "action": action, "caption": caption, "plain": plain, "mirrored": mirrored, "file": str(path.resolve()),
                            "spec": spec.model_dump_json(), "take_id": take_id, "source_id": take.source_id, "performer": take.performer_id})
    return out


def _cut_blows(job: tuple[str, str, str, str]) -> list[dict]:
    """The windows of one karate take: (file, take id, task, folder) -> rows without their split. The source says when a blow lands."""
    from . import karate as K
    from .check import check
    from .mirror import mirror_clip, partners

    file, take_id, task, folder = job
    take = profile_d21.load_take(Path(file))
    action, technique, role = K.SAID[task][0], *task.split("-")[1:]
    at, calibration, out = take.provenance["at"], K.arms_out(take.spec, take.positions, take.h), []
    struck = E.events(take.spec, take.positions, take.h, take.clip.fps, action) if role == "attack" else []
    for frame in at:
        if role == "attack":
            event = min(struck, key=lambda found: abs(found.frame - frame), default=None)
            if event is None or abs(event.frame - frame) > 8:
                continue
        else:
            event = E.Event(frame + 4, 0.0)                                      # the answer is at its height a moment after the blow is fastest
        shift = int(hashlib.sha1(f"{take_id}{frame}".encode()).hexdigest(), 16) % 9 - 4
        start = event.frame - E.MOVEMENTS[action].at + shift
        window = E.cut(take, event, action, jitter=shift)
        if window is None or calibration[start:start + E.WINDOW].any() or {f["fault"] for f in check(take.spec, window, action)["faults"]} & {"jumps", "leaps"}:
            continue
        shown = sum(start + 8 <= other <= start + E.WINDOW - 6 for other in at)
        spec, features = _features(take.spec, window)
        pair = partners(spec)
        looks = [(f"{take_id}-e{frame:05d}-{action}", features, event.side, False)]
        if pair is not None:
            looks.append((f"{looks[0][0]}|mirror", clip_features(spec, mirror_clip(spec, features_to_clip(spec, features.astype(np.float64)), pair)).astype(np.float32),
                          {"left": "right", "right": "left"}.get(event.side, ""), True))
        for row_id, data, side, mirrored in looks:
            caption, others = K.said(task, shown, side)
            path = Path(folder) / f"event_{hashlib.sha1(row_id.encode()).hexdigest()[:16]}.npy"
            np.save(path, data)
            out.append({"row_id": row_id, "action": action, "caption": caption, "said": others, "mirrored": mirrored, "file": str(path.resolve()),
                        "spec": spec.model_dump_json(), "take_id": take_id, "source_id": take.source_id, "performer": take.performer_id,
                        "performance": f"{take.performer_id}-{technique}-{role}"})
    return out


def _flinch(job: tuple[str, str, dict, str, int]) -> dict | None:
    """One hit reaction on a standing window: (skeleton file, clip file, its row, folder, seed) -> a row, or None where it fails its rule."""
    from .check import check
    from .exam_rules import hit_rule
    from .flinch import SIDES, flinch

    skeleton, file, base, folder, seed = job
    rng = np.random.default_rng(seed)
    with np.load(skeleton, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    clip = features_to_clip(spec, np.load(file).astype(np.float64))
    way = list(SIDES)[int(rng.choice(4, p=(0.45, 0.15, 0.2, 0.2)))]
    hit = flinch(spec, clip, way=way, strength=float(rng.uniform()), at=int(rng.integers(38, 53)), rng=rng)
    if not hit_rule(spec, "humanoid", "hit_react", hit)["pass"] or check(spec, hit, "hit_react")["faults"]:
        return None
    path = Path(folder) / f"flinch_{hashlib.sha1((base['row_id'] + str(seed)).encode()).hexdigest()[:16]}.npy"
    np.save(path, clip_features(spec, hit).astype(np.float32))
    return {**base, "row_id": f"{base['row_id']}|flinch{seed}", "clip": f"{base['row_id']}|flinch{seed}", "action": "hit_react", "file": str(path.resolve()),
            "caption": f"A person is hit and flinches {way}.", "plain": "A person is hit and flinches.", "derived": True, "loop": False,
            "loop_error_h": None, "props": [], "persona_captions": [], "style_token": None,       # what was said of the stand is not said of the hit
            "performance_id": f"{base['performance_id']}|flinch", "sampling_weight": 1.0}


def _dancer(job: tuple[str, list[tuple[int, str]], str]) -> list[tuple[int, str, int]]:
    """The dance windows put right: (position, its new file or "" where a joint is still thrown, limbs turned back).

    The flips come out first: they are the same half turn, taken back and forth inside a window, and with them in it no single turn
    puts a leg right (308 of 373 windows kept a thrown joint; in this order 13 do, and no joint moves)."""
    from .check import check
    from .untwist import limbs_turned_back, without_flips

    skeleton, clips, folder = job
    with np.load(skeleton, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    out = []
    for position, file in clips:
        steady, flips = without_flips(spec, features_to_clip(spec, np.load(file).astype(np.float64)))
        fixed, turned = limbs_turned_back(spec, steady)
        if {fault["fault"] for fault in check(spec, fixed, "dance")["faults"]} & {"jumps", "leaps"}:
            out.append((position, "", turned))
        elif turned or flips:
            path = Path(folder) / f"{Path(file).stem}-legs.npy"
            np.save(path, clip_features(spec, fixed).astype(np.float32))
            out.append((position, str(path.resolve()), turned))
    return out


def _exam_wordings(root: Path) -> set[str]:
    """The sentences the wording exams ask, by their normalised name: no clip may learn them."""
    from .release import _name

    found = set()
    for path in root.glob("exam-wording-v*/*.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        found |= {_name(text) for split in ("dev", "confirm") for by in saved.get(split, {}).values() for texts in by.values() for text in texts}
    return found


def _wordings(caption: str, plain: str, action: str, held: set[str]) -> list[str]:
    """The plain sentence twice, so that it is asked for often too, and other words for the full one."""
    from .release import _name

    said = [w for w in wordings(caption, "humanoid", action, 8) if "foot with the" not in w and "hand with the" not in w]
    for verb, others in OTHER_WORDS.items():
        if f" {verb} " in caption:
            rest = caption.split(f" {verb} ", 1)[1]
            said += [f"{who} {other.format(rest=rest)}" for who in ("A person", "The character") for other in others]
    return [w for w in dict.fromkeys([plain, *said]) if w != caption and _name(w) not in held] + ([plain] if plain != caption else [])


def _skeleton(spec_json: str, known: dict, new: dict, motion: Path) -> str:
    """The key of a skeleton in the cache; one that it lacks is written to ``motion`` and entered in ``new``."""
    from .features import graph_distances
    from .manifest import joint_text

    key = "skel_" + hashlib.sha1(spec_json.encode()).hexdigest()[:16]
    if key not in known and key not in new:
        spec = ArticulationSpec.model_validate_json(spec_json)
        path = motion / f"{key}.npz"
        np.savez_compressed(path, skeleton=skeleton_features(spec), graph=graph_distances(spec).astype(np.int16),
                            names=np.array([joint_text(joint) for joint in spec.joints]), spec_json=np.array(spec_json))
        root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
        new[key] = {"file": str(path.resolve()), "joints": len(spec.joints), "root": root}
    return key


def _clip(row: dict, words: list[str], skeleton: str, split: str, group: str, holdout, performance: str, weight: float) -> dict:
    """A new window as the cache's index has it."""
    return {"row_id": row["row_id"], "split": split, "group_id": group, "action": row["action"], "caption": row["caption"], "paraphrases": words,
            "source_id": row["source_id"], "persona_captions": [], "props": [], "source_style": "neutral", "style_token": None, "derived": False,
            "mirrored": row["mirrored"], "frames": E.WINDOW, "loop": False, "loop_error_h": None, "holdout": holdout,
            "performance_id": f"{row['source_id']}:{performance}" + ("|mirror" if row["mirrored"] else ""), "sampling_weight": weight,
            "clip": f"{row['row_id']}|native", "file": row["file"], "rig": "native", "skeleton": skeleton, "family": "humanoid", "retarget": None}


def weigh(clips: list[dict], made: list[dict]) -> None:
    """Inside a cell a new performance weighs what an old one of ``clips`` did, the replaced ones included: a cell can be all new."""
    weights = defaultdict(lambda: defaultdict(float))
    for clip in clips:
        if clip["split"] == "train" and clip["sampling_weight"]:
            weights[clip["family"], clip["action"]][clip["performance_id"]] += clip["sampling_weight"]
    for clip in made:
        old = weights.get((clip["family"], clip["action"]))
        clip["sampling_weight"] *= float(np.median(list(old.values()))) if old else 1.0


def build(cache: Path, out: Path, takes: list[Path], tasks: list[Path], *, workers: int | None = None, flinches: int = FLINCHES, log=print) -> dict:
    from .data import compute_stats
    from .manifest import data_root
    from .release import _name
    from .mirror import copy_with_sentences

    cache, out = Path(cache), Path(out)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    clips, skeletons = index["clips"], index["skeletons"]
    motion = out.parent / f"{out.name}-motion"
    motion.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(12, (os.cpu_count() or 2) - 2)) if workers is None else workers
    where = {path.stem: path for root in takes for path in Path(root).rglob("*.npz")}
    split_of = {clip["group_id"].split(":", 1)[1]: (clip["split"], clip["group_id"], clip.get("holdout")) for clip in clips if ":" in str(clip["group_id"])}

    jobs, blows, again = [], [], defaultdict(set)
    for task, listed in (item for path in tasks for item in json.loads(Path(path).read_text(encoding="utf-8")).items()):
        if task.startswith("karate-"):
            from .karate import SAID

            blows += [(str(where[take]), take, task, str(motion)) for take, *_ in listed if take in where and task in SAID]
        elif task in TASKS:
            jobs += [(str(where[take]), take, TASKS[task], str(motion)) for take, *_ in listed if take in where]
    rows_of = defaultdict(list)
    for position, clip in enumerate(clips):
        if clip["family"] == "humanoid" and clip["action"] in RECUT and clip["source_id"] in CAPTURED and clip["split"] == "train":
            rows_of[clip["row_id"].rsplit("-s", 1)[0], clip["action"]].append(position)
    done = {(take, action) for _, take, readings, _ in jobs for action, _ in readings}
    for (take, action), positions in rows_of.items():
        if (take, action) in done or take not in where:
            continue
        plain = E.sentence(clips[positions[0]]["caption"], action, E.Event(0, 0.0))
        again[take].add((action, plain))
    jobs += [(str(where[take]), take, tuple(sorted(readings)), str(motion)) for take, readings in again.items()]
    with ProcessPoolExecutor(workers) as pool:
        cut = [row for rows in pool.map(_cut_take, jobs, chunksize=4) for row in rows]
        cut += [row for rows in pool.map(_cut_blows, blows, chunksize=4) for row in rows]
        dancers = defaultdict(list)
        for position, clip in enumerate(clips):
            if clip["source_id"] == "aistpp":
                dancers[clip["skeleton"]].append((position, str((cache / clip["file"]).resolve())))
        legs = [row for rows in pool.map(_dancer, [(str((cache / skeletons[key]["file"]).resolve()), listed[n:n + 100], str(motion))
                                                    for key, listed in dancers.items() for n in range(0, len(listed), 100)]) for row in rows]
        rng = np.random.default_rng(23)
        standing = [clip for clip in clips if clip["family"] == "humanoid" and clip["action"] == "idle" and clip["split"] == "train"
                    and clip["source_id"] in ("robomocap", "100style", "sam", "cmu-mocap", "adult2child") and not clip.get("props")]
        by_person = defaultdict(list)
        for clip in standing:
            by_person[clip["performance_id"]].append(clip)
        chosen = [listed[int(rng.integers(len(listed)))] for _, listed in sorted(by_person.items())]
        chosen = [chosen[int(i)] for i in rng.permutation(len(chosen))]
        hit_jobs = [(str((cache / skeletons[clip["skeleton"]]["file"]).resolve()), str((cache / clip["file"]).resolve()), clip, str(motion), n)
                    for n, clip in enumerate(chosen)]
        hits = [row for row in pool.map(_flinch, hit_jobs, chunksize=8) if row][:flinches]

    held = _exam_wordings(data_root() / "train")
    made, new_skeletons = [], {}
    of = {id(row): row.get("performance", row["take_id"]) for row in cut}
    shown = Counter((of[id(row)], row["mirrored"], row["action"]) for row in cut)
    for row in cut:
        split, group, holdout = split_of.get(row["performer"], split_of.get(row["take_id"], (None, None, None)))
        old = next((clips[n] for n in rows_of.get((row["take_id"], row["action"]), ())), None)
        if split is None and old is not None:
            split, group, holdout = old["split"], old["group_id"], old.get("holdout")
        if split is None and row["performer"].startswith("kyokushin-karate"):       # new people: one in twelve is kept for validation
            split = "val" if int(hashlib.sha1(row["performer"].encode()).hexdigest(), 16) % 12 == 0 else "train"
            group = f"{row['source_id']}:{row['performer']}"
        if split is None:
            continue
        key = _skeleton(row["spec"], skeletons, new_skeletons, motion)
        words = [text for text in row["said"] if _name(text) not in held] if "said" in row else _wordings(row["caption"], row["plain"], row["action"], held)
        made.append(_clip(row, words, key, split, group, holdout, of[id(row)], 1.0 / shown[of[id(row)], row["mirrored"], row["action"]]))
    for row in hits:
        plain = row.pop("plain")
        made.append({**row, "paraphrases": _wordings(row["caption"], plain, "hit_react", held)})
    replaced = {(row["take_id"], row["action"]) for row in cut}
    gone = {n for (take, action), positions in rows_of.items() if (take, action) in replaced for n in positions}
    fixed = {position: file for position, file, _ in legs if file}
    thrown = {position for position, file, _ in legs if not file}
    gone |= thrown
    kept = [{**clip, "file": fixed.get(n, clip["file"])} for n, clip in enumerate(clips) if n not in gone]
    weigh(clips, made)
    index["skeletons"] = {**skeletons, **new_skeletons}
    everything = kept + made
    sentences = {text for clip in made for text in (clip["caption"], *clip["paraphrases"])}
    census = {"windows_cut": len(cut), "by_action": dict(Counter(row["action"] for row in made if row["split"] == "train")),
              "performances": {a: len({r["performance_id"] for r in made if r["action"] == a and r["split"] == "train"}) for a in sorted({r["action"] for r in made})},
              "replaced": len(gone - thrown),
              "dance": {"put_right": len(fixed), "limbs_turned_back": sum(turned for *_, turned in legs), "dropped": len(thrown)}, "flinches": len(hits),
              "new_skeletons": len(new_skeletons)}
    copy_with_sentences(cache, out, index, everything, sentences, {"events": census})
    compute_stats(out, window=int(index["window"]), family_root=True)
    log(json.dumps(census, indent=1))
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--takes", type=Path, nargs="+", required=True)
    parser.add_argument("--tasks", type=Path, nargs="+", required=True, help="takes by task: RoboMoCap's, and what forge_motion.karate wrote")
    args = parser.parse_args()
    build(args.cache, args.out, args.takes, args.tasks)


if __name__ == "__main__":
    main()
