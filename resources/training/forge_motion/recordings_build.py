"""Which recordings a bundle takes along (24 December): for every sentence a person can be asked, up to four real windows of the cache.

    python -m forge_motion.recordings_build --cache CACHE --taught TAUGHT.json --rights MANIFEST.jsonl --out recordings.npz

Only sources whose licence lets the clips be handed on as data. Up to 24 windows a sentence are carried onto four bodies of the
training data; the best are those that come out whole on most of them (carried over, the rule still passes, no fault) and in which a
judge of the action's sentences still sees the right one: a window can hold the end of a salute, not the salute. The exam's bodies are not looked at. A side
nobody recorded is taken from a mirrored window.

Numbers do not see everything: of the first twelve pictures four were wrong with every measure in order (a salute that froze with a
straight raised arm, a nod that was a squat). So every chosen window is looked at. What ``--refused`` names (a row, a
pattern such as ``*-run_ninja-*`` for one clip on many bodies, a sentence, or a sentence and a pattern, each with its reason) is never chosen again; build again,
and look at what took its place, until nothing new is chosen. A nod and a shake of the head do not show in a picture of joints."""

from __future__ import annotations

import argparse
import fnmatch
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.learn.motion_features import features_to_clip

from . import guards, karate, pushes
from .recordings import carried, pack
from .said import RULE_READS

NOT_AS_DATA = {"cmu-mocap"}                                # free to use, also in what is sold, but not to be handed on as data
MOST, LOOKED_AT, LEAST_BODIES = 3, 24, 2
BODIES = ("robomocap", "kaykit-character-animations", "poly-pizza", "100style")          # a captured person, a toy, a chunky one, a slim one
JOINTS = ("head", "hand_l", "hand_r", "lower_arm_l", "lower_arm_r", "foot_l", "foot_r", "calf_l", "calf_r", "pelvis")
LESSONS = 60                                               # windows a sentence the judge learns from
OWN_CREDIT = {
    karate.SOURCE: {"credit": "Szczesna et al., Multimodal dataset of 37 Kyokushin karate athletes, figshare, 2021, CC0 1.0", "licence": karate.LICENCE, "url": karate.URL},
    pushes.SOURCE: {"credit": f"{pushes.CREDIT}, CC BY 4.0", "licence": pushes.LICENCE, "url": pushes.URL},
    guards.SOURCE: {"credit": f"{guards.CREDIT}, CC BY 4.0", "licence": guards.LICENCE, "url": guards.URL}}


def rights(manifest: Path) -> dict[str, dict]:
    """Credit, licence and link by row and, for the sources that have one credit for everything, by source."""
    found, sources = {}, defaultdict(dict)
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            right = row["rights"]
            entry = {"credit": right["attribution"], "licence": right["licence"], "url": right["terms_url"]}
            found[row["row_id"]] = entry
            sources[right["source_id"]][entry["credit"]] = entry
    return found | {source: next(iter(credits.values())) for source, credits in sources.items() if len(credits) == 1} | OWN_CREDIT


def right_of(clip: dict, known: dict[str, dict]) -> dict:
    for key in (clip["row_id"], clip["row_id"].split("|")[0], clip["source_id"]):
        if key in known:
            return known[key]
    raise ValueError(f"No credit is known for {clip['row_id']}")


def numbers(spec: ArticulationSpec, clip) -> np.ndarray | None:
    """What the hands, the feet, the head and the trunk do in a clip, from the person's own point of view: means, ranges and speeds."""
    from text2model_forge.articulation.motion import clip_world, joint_positions, matrix_to_quat
    from text2model_forge.learn.curation.profile_d21 import _facing

    from .exam_rules import body_scale

    world = clip_world(spec, clip)
    places = joint_positions(world)
    p = places / body_scale(spec)
    at = {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    by_id = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    for name, below in (("chest", "neck"), ("chest", "upper_arm_l"), ("calf_l", "foot_l"), ("calf_r", "foot_r"), ("lower_arm_l", "hand_l"), ("lower_arm_r", "hand_r")):
        if name not in at and below in at:
            at[name] = by_id[spec.joints[at[below]].parent_id]
    if any(name not in at for name in (*JOINTS, "chest")):
        return None
    mean = lambda x: np.stack([np.convolve(np.pad(c, 2, mode="edge"), np.ones(5) / 5, "valid") for c in x.T], 1)      # noqa: E731
    front = _facing(spec, places)[:, :2]
    front = mean(front / np.linalg.norm(front, axis=1, keepdims=True))
    front /= np.linalg.norm(front, axis=1, keepdims=True)

    def own(d: np.ndarray, f: np.ndarray) -> np.ndarray:
        return np.stack([(d[..., :2] * f).sum(-1), d[..., 1] * f[..., 0] - d[..., 0] * f[..., 1], d[..., 2]], -1)

    pelvis = p[:, at["pelvis"]]
    limbs = own(p[:, [at[name] for name in JOINTS[:-1]]] - (pelvis * [1, 1, 0])[:, None], front[:, None]).reshape(len(p), -1)
    turn = np.unwrap(np.arctan2(front[:, 1], front[:, 0]))
    middle = front.mean(0) / (np.linalg.norm(front.mean(0)) + 1e-9)
    first = front[:5].mean(0) / np.linalg.norm(front[:5].mean(0))
    parts = [limbs, own(pelvis - pelvis[:1] * [1, 1, 0], first[None]), (turn - turn[0])[:, None]]
    for name in ("head", "chest"):                          # how it turns about its own middle: a nod and a shake differ only here
        turned = world[:, at[name], :3, :3]
        u, _, v = np.linalg.svd(turned.mean(0))
        quats = matrix_to_quat(turned @ (u @ np.diag([1.0, 1.0, np.linalg.det(u @ v)]) @ v).T)
        quats = quats * np.where(quats[:, 3:] < 0, -1.0, 1.0)
        parts.append(own(2.0 * np.arccos(quats[:, 3:].clip(-1.0, 1.0)) * quats[:, :3] / np.maximum(np.linalg.norm(quats[:, :3], axis=1, keepdims=True), 1e-9), middle[None]))
    x = mean(np.concatenate(parts, 1))
    speed = np.abs(np.diff(x, axis=0)) * clip.fps
    return np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0), speed.mean(0), speed.max(0), x[0], x[-1]]).astype(np.float32)


def refuses(refused: dict[str, str]):
    """Whether a row or a sentence is one of those left out after a look at their pictures."""
    named = re.compile("|".join(fnmatch.translate(name) for name in refused) or r"(?!)")
    return lambda name: named.match(name) is not None


def judge_of(x: np.ndarray, y: np.ndarray, classes: int):
    """A linear discriminant with equal priors: the class means against the shared spread."""
    centre, spread = x.mean(0), x.std(0) + 1e-6
    z = np.clip((x - centre) / spread, -6, 6)
    means = np.stack([z[y == k].mean(0) for k in range(classes)])
    error = z - means[y]
    weights = np.linalg.solve(error.T @ error / len(z) + 0.3 * np.eye(z.shape[1]), means.T).T
    return lambda new: int((np.clip((new - centre) / spread, -6, 6) @ weights.T - 0.5 * (weights * means).sum(1)).argmax())


_SPECS: dict[str, ArticulationSpec] = {}


def _spec(path: str) -> ArticulationSpec:
    if path not in _SPECS:
        with np.load(path, allow_pickle=False) as data:
            _SPECS[path] = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    return _SPECS[path]


def _read(job: tuple[str, str]) -> np.ndarray | None:
    spec = _spec(job[0])
    return numbers(spec, features_to_clip(spec, np.load(job[1]).astype(np.float64)))


def _tried(job: tuple) -> list[tuple[bool, np.ndarray | None]]:
    """For each body: whether the window comes out whole on it, and its numbers there."""
    from .check import check
    from .exam_rules import score

    skeleton, file, action, ruled, bodies = job
    spec = _spec(skeleton)
    clip = features_to_clip(spec, np.load(file).astype(np.float64))
    out = []
    for body in bodies:
        target = _spec(body)
        try:
            moved = carried(spec, clip, target, action)
        except (ValueError, KeyError):
            moved = None
        if moved is None:
            out.append((False, None))
            continue
        whole = not check(target, moved, action)["faults"] and not (ruled and score(target, "humanoid", action, moved)["pass"] is False)
        out.append((whole, numbers(target, moved)))
    return out


def build(cache: Path, taught: dict[str, dict[str, float | None]], manifest: Path, out: Path, workers: int = 12, seed: int = 3,
          refused: dict[str, str] | None = None, log=print) -> dict:
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    skeletons = {key: str(cache / entry["file"]) for key, entry in index["skeletons"].items()}
    known, rng = rights(manifest), random.Random(seed)
    people = [clip for clip in index["clips"] if clip["family"] == "humanoid" and clip["caption"] in taught.get(clip["action"], {})]
    bodies = [next(skeletons[clip["skeleton"]] for clip in people if clip["source_id"] == source) for source in BODIES]
    windows: dict = defaultdict(list)
    for clip in people:
        if clip["source_id"] not in NOT_AS_DATA:
            windows[clip["action"], clip["caption"]].append(clip)
    chosen = []
    for key, found in windows.items():
        found = [clip for clip in found if not clip["mirrored"]] or found
        by_performance = defaultdict(list)
        for clip in found:
            by_performance[clip["performance_id"] or clip["row_id"]].append(clip)
        queues = list(by_performance.values())
        rng.shuffle(queues)
        for queue in queues:
            rng.shuffle(queue)
        take: list[dict] = []
        while len(take) < LOOKED_AT and any(queues):        # one window of each performance, then a second of each
            take += [queue.pop() for queue in queues if queue][:LOOKED_AT - len(take)]
        chosen += [(key, clip) for clip in take]
    log(f"{len(windows)} sentences have recordings that may be handed on; {len(chosen)} windows are tried on {len(bodies)} bodies")

    learn = defaultdict(list)
    for clip in people:
        if clip["split"] == "train":
            learn[clip["action"], clip["caption"]].append(clip)
    lessons = [(key, clip) for key, found in learn.items() if len(taught[key[0]]) > 1 for clip in rng.sample(found, min(LESSONS, len(found)))]
    ruled = lambda key: (taught[key[0]][key[1]] or 0.0) >= RULE_READS       # noqa: E731
    place = lambda clip: (skeletons[clip["skeleton"]], str(cache / clip["file"]))      # noqa: E731
    jobs = [place(clip) for _, clip in lessons], [(*place(clip), key[0], ruled(key), bodies) for key, clip in chosen]
    if workers:
        with ProcessPoolExecutor(workers) as pool:
            read, tried = list(pool.map(_read, jobs[0], chunksize=16)), list(pool.map(_tried, jobs[1], chunksize=8))
    else:
        read, tried = list(map(_read, jobs[0])), list(map(_tried, jobs[1]))
    judges = {}
    for action in {key[0] for key, _ in lessons}:
        mine = [(key[1], x) for (key, _), x in zip(lessons, read) if key[0] == action and x is not None]
        names = sorted({sentence for sentence, _ in mine})
        if len(names) > 1:
            judges[action] = names, judge_of(np.stack([x for _, x in mine]), np.array([names.index(s) for s, _ in mine]), len(names))

    left_out = refuses(refused or {})
    marks = defaultdict(list)
    for ((action, sentence), clip), results in zip(chosen, tried):
        names, says = judges.get(action, ([], None))
        whole = sum(ok for ok, _ in results)
        seen = sum(names[says(x)] == sentence for _, x in results if x is not None) if sentence in names else 0
        if whole >= LEAST_BODIES and not (left_out(clip["row_id"]) or left_out(sentence) or left_out(f"{sentence} {clip['row_id']}")):
            marks[action, sentence].append((whole + 0.5 * seen, clip))
    entries = []
    for (action, sentence), found in sorted(marks.items()):
        found.sort(key=lambda item: -item[0])
        first, more, used = [], [], set()
        for _, clip in found:                               # another performance before another window of the same one
            performance = clip["performance_id"] or clip["row_id"]
            (more if performance in used else first).append(clip)
            used.add(performance)
        for clip in (first + more)[:MOST]:
            spec = _spec(skeletons[clip["skeleton"]])
            entries.append({"action": action, "sentence": sentence, "ruled": ruled((action, sentence)), "spec": spec, "row": clip["row_id"],
                            "clip": features_to_clip(spec, np.load(cache / clip["file"]).astype(np.float64)), **right_of(clip, known)})
    done = pack(entries, out)
    packed = {(entry["action"], entry["sentence"]) for entry in entries}
    missing = sorted(sentence for action, sentences in taught.items() for sentence in sentences if (action, sentence) not in packed)
    return {**done, "without": missing}


def main() -> None:
    parser = argparse.ArgumentParser(prog="forge_motion.recordings_build")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--taught", type=Path, required=True, help="the sentences, as said.lessons writes them")
    parser.add_argument("--rights", type=Path, required=True, help="the release manifest with every row's rights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refused", type=Path, help="JSON: rows, patterns and sentences left out after a look, each with the reason")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(build(args.cache, json.loads(args.taught.read_text(encoding="utf-8"))["humanoid"], args.rights, args.out, args.workers,
                           refused=json.loads(args.refused.read_text(encoding="utf-8")) if args.refused else None), indent=1))


if __name__ == "__main__":
    main()
