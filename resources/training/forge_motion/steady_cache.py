"""A cache whose limbs do not flip about their own length, and everything else unchanged (23 December, see ``untwist``).

    python -m forge_motion.steady_cache --cache CACHE --out NEW_CACHE

Every person's window with a jumping twist is written again with a continuous one. A training window in which an arm, a leg or the
spine still turns by more than 60 degrees in a frame, ten times what it does around it, is left out: no body does that, and the
model would learn it. The feature statistics are the old cache's, so a trained model can go on from where it is."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.learn.motion_features import clip_features, features_to_clip

from .untwist import without_flips

THROWN_DEG, THROWN_TIMES = 60.0, 10.0
BODY = ("clavicle", "upper_arm", "lower_arm", "thigh", "calf", "spine", "chest", "pelvis", "neck", "head")


def thrown_joints(spec: ArticulationSpec, clip: MotionClip) -> list[str]:
    """The joints that are thrown out of their path in a single frame."""
    order = [clip.joint_ids.index(joint.joint_id) for joint in spec.joints]
    rotations = clip.rotations[:, order]
    turned = np.degrees(2.0 * np.arccos(np.abs((rotations[1:] * rotations[:-1]).sum(axis=-1)).clip(0.0, 1.0)))
    out = []
    for n in np.flatnonzero(turned.max(axis=0) > THROWN_DEG):
        frame = int(turned[:, n].argmax())
        near = np.concatenate([turned[max(0, frame - 4):max(0, frame - 1), n], turned[frame + 2:frame + 5, n]])
        if len(near) and turned[frame, n] > THROWN_TIMES * max(float(np.median(near)), 1.0):
            out.append(spec.joints[n].semantic or spec.joints[n].joint_id)
    return out


def _work(job: tuple[str, list[tuple[int, str]], str]) -> list[tuple[int, str | None, bool]]:
    """(skeleton file, [(position, clip file)], folder) -> (position, its new file if it was changed, whether it is still broken)."""
    file, clips, folder = job
    with np.load(file, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    out = []
    for position, source in clips:
        clip, jumps = without_flips(spec, features_to_clip(spec, np.load(source).astype(np.float64)))
        path = None
        if jumps:
            path = Path(folder) / f"{Path(source).stem}-steady.npy"
            np.save(path, clip_features(spec, clip).astype(np.float32))
        out.append((position, str(path.resolve()) if path else None, any(name.startswith(BODY) for name in thrown_joints(spec, clip))))
    return out


def build(cache: Path, out: Path, *, workers: int | None = None, log=print) -> dict:
    from .mirror import copy_with_sentences

    cache, out = Path(cache), Path(out)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    by_skeleton: dict[str, list[tuple[int, str]]] = {}
    for position, clip in enumerate(index["clips"]):
        if clip.get("family") == "humanoid":
            by_skeleton.setdefault(clip["skeleton"], []).append((position, str((cache / clip["file"]).resolve())))
    jobs = [(str((cache / index["skeletons"][key]["file"]).resolve()), clips, str(out)) for key, clips in by_skeleton.items()]
    workers = max(1, min(10, (os.cpu_count() or 2) - 2)) if workers is None else workers
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = [row for part in pool.map(_work, jobs, chunksize=8) for row in part]
    else:
        done = [row for job in jobs for row in _work(job)]
    changed, broken = {p: path for p, path, _ in done if path}, {p for p, _, bad in done if bad}
    clips, left_out = [], Counter()
    for position, clip in enumerate(index["clips"]):
        if position in broken and clip["split"] == "train":
            left_out[clip["action"]] += 1
            continue
        clips.append({**clip, "file": changed[position]} if position in changed else clip)
    census = {"made_steady": len(changed), "left_out": sum(left_out.values()), "left_out_by_action": dict(left_out)}
    copy_with_sentences(cache, out, index, clips, set(), {"steady": census})
    log(f"{len(changed)} windows made steady, {sum(left_out.values())} training windows left out: {dict(left_out.most_common(12))}")
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.cache, args.out)


if __name__ == "__main__":
    main()
