"""A cache whose people have no fingers, and everything else unchanged (22 December).

T2 is asked about a body without fingers and a floor bone (``core_body``), so it trains on such bodies too. Before, 4,755 of
people's 21,020 training windows were on skeletons of 41 joints and more, mostly standing and turning: the model learned that a
body with fingers stands, and most of what it read there was fingers.

    python -m forge_motion.core_cache --cache CACHE --out NEW_CACHE

Motion on a body without fingers stays where it is; the rest is written again, in body units of the smaller skeleton, and the
statistics are computed anew. Captions and splits are the old cache's."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.learn.motion_features import clip_features, features_to_clip, skeleton_features

from .core_body import core_of


def _skeleton(job: tuple[str, str, str]) -> tuple[str, dict | None]:
    """Write one skeleton's core. (key, file, folder) -> (key, its new entry), None when it has no fingers."""
    key, file, folder = job
    with np.load(file, allow_pickle=False) as data:
        old = {name: data[name] for name in data.files}
    spec = ArticulationSpec.model_validate_json(str(old["spec_json"]))
    core = core_of(spec)
    if core.same:
        return key, None
    names = [joint.joint_id for joint in spec.joints]
    keep = [names.index(joint.joint_id) for joint in core.spec.joints]
    features = skeleton_features(core.spec)
    features[:, -2:] = old["skeleton"][keep, -2:]                                  # what a joint holds is not the skeleton's to say
    path = Path(folder) / f"skel_{key.removeprefix('skel_')}-core.npz"
    np.savez_compressed(path, **{**old, "skeleton": features, "graph": old["graph"][np.ix_(keep, keep)], "names": old["names"][keep],
                                 "spec_json": np.array(core.spec.model_dump_json())})
    root = next(n for n, joint in enumerate(core.spec.joints) if joint.parent_id is None)
    return key, {"file": str(path.resolve()), "joints": len(keep), "root": root}


def _clips(job: tuple[str, list[tuple[int, str]], str]) -> list[tuple[int, str]]:
    """Write again the clips of one skeleton: (skeleton file, [(position, clip file)], folder)."""
    file, clips, folder = job
    with np.load(file, allow_pickle=False) as data:
        spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
    core = core_of(spec)
    names = [joint.joint_id for joint in spec.joints]
    keep = [names.index(joint.joint_id) for joint in core.spec.joints]
    out = []
    for position, source in clips:
        whole = features_to_clip(spec, np.load(source).astype(np.float64))
        body = MotionClip(fps=whole.fps, joint_ids=[joint.joint_id for joint in core.spec.joints], rotations=whole.rotations[:, keep],
                          root_translation=whole.root_translation)
        path = Path(folder) / f"{Path(source).stem}-core.npy"
        np.save(path, clip_features(core.spec, body).astype(np.float32))
        out.append((position, str(path.resolve())))
    return out


def build(cache: Path, out: Path, *, workers: int | None = None, log=print) -> dict:
    from .data import compute_stats
    from .mirror import copy_with_sentences

    cache, out = Path(cache), Path(out)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    people = {clip["skeleton"] for clip in index["clips"] if clip.get("family") == "humanoid"}
    files = {key: str((cache / index["skeletons"][key]["file"]).resolve()) for key in people}
    workers = max(1, min(12, (os.cpu_count() or 2) - 2)) if workers is None else workers
    with ProcessPoolExecutor(workers) as pool:
        made = {key: entry for key, entry in pool.map(_skeleton, [(key, files[key], str(out)) for key in sorted(people)], chunksize=16) if entry}
        by_skeleton: dict[str, list[tuple[int, str]]] = {}
        for position, clip in enumerate(index["clips"]):
            if clip["skeleton"] in made:
                by_skeleton.setdefault(clip["skeleton"], []).append((position, str((cache / clip["file"]).resolve())))
        written = dict(pair for part in pool.map(_clips, [(files[key], clips, str(out)) for key, clips in by_skeleton.items()], chunksize=4) for pair in part)
    before = after = 0
    clips = []
    for position, clip in enumerate(index["clips"]):
        old = index["skeletons"][clip["skeleton"]]["joints"]
        if position in written:
            clip = {**clip, "file": written[position], "skeleton": f"{clip['skeleton']}-core"}
        if clip["split"] == "train":
            before, after = before + old, after + (made[clip["skeleton"].removesuffix("-core")]["joints"] if position in written else old)
        clips.append(clip)
    index["skeletons"] = {**{k: {**v, "file": str((cache / v["file"]).resolve())} for k, v in index["skeletons"].items()},
                          **{f"{key}-core": entry for key, entry in made.items()}}
    census = {"skeletons": len(made), "windows": len(written), "joints_before": before, "joints_after": after}
    copy_with_sentences(cache, out, index, clips, set(), {"core_bodies": census})
    compute_stats(out, window=int(index["window"]), family_root=True)
    log(f"{census['windows']} windows on {census['skeletons']} skeletons lost their fingers; joints in training {before:,} -> {after:,}")
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.cache, args.out)


if __name__ == "__main__":
    main()
