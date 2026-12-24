"""Mirrored copies of thin actions, checked joint by joint (plan of 20 December, 4.2).

People's block, dodge, cast, hit reaction and the like have 4 to 13 performances. A clip mirrored left to right is a
second performance of the same action: the other hand, the other side. Nothing is assumed about how a rig's joint frames
are laid out. The mirroring is done on world rotations, and each mirrored clip is checked: its joint positions must be
the original's reflected, with left and right joints exchanged, to within 2% of the body's height. A rig that is not
symmetric, or a clip that fails the check, is left out.

    python -m forge_motion.mirror --cache CACHE --out NEW_CACHE --actions block,dodge,cast [--family humanoid] [--device cpu]

The new cache holds every clip of ``CACHE`` and the mirrored training windows of the named actions. A mirrored window
counts as its own performance ("...|mirror"), its captions say left where they said right, and its held items change
hands."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.articulation.motion import (MotionClip, bind_matrices, clip_world, matrix_to_quat, rest_world,
                                                  standing_height, topological_order)
from text2model_forge.learn.motion_features import clip_features, features_to_clip

MIRROR = np.diag([-1.0, 1.0, 1.0])          # z up, characters face -y: left and right differ in x
TOLERANCE = 0.02                            # of the body's height
SIDE_WORDS = {"left": "right", "right": "left"}
_SIDE = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def mirrored_name(name: str) -> str:
    """"hand_l" <-> "hand_r", "left_hand" <-> "right_hand"; a name with no side is itself."""
    parts = name.split("_")
    swapped = [{"l": "r", "r": "l", "left": "right", "right": "left", "L": "R", "R": "L"}.get(p, p) for p in parts]
    return "_".join(swapped)


def mirrored_text(text: str) -> str:
    def swap(found: re.Match) -> str:
        word = found.group(1)
        other = SIDE_WORDS[word.lower()]
        return other.capitalize() if word[0].isupper() else other

    return _SIDE.sub(swap, text)


def partners(spec: ArticulationSpec) -> list[int] | None:
    """For each joint, the index of the joint it becomes in a mirror, or None when the rig is not symmetric."""
    names = [joint.semantic or joint.joint_id for joint in spec.joints]
    index = {name: n for n, name in enumerate(names)}
    if len(index) != len(names):
        index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
        names = [joint.joint_id for joint in spec.joints]
    found = []
    for name in names:
        other = mirrored_name(name)
        if other not in index:
            return None
        found.append(index[other])
    rest = rest_world(spec)[:, :3, 3]
    height = standing_height(spec) or 1.0
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    centred = rest - np.array([rest[root, 0], 0.0, 0.0])
    if np.abs(centred[found] - centred @ MIRROR).max() > TOLERANCE * height:
        return None
    return found


def mirror_clip(spec: ArticulationSpec, clip: MotionClip, pair: list[int]) -> MotionClip | None:
    """``clip`` in a mirror, or None when it cannot be made exactly (a joint translation, or a check that fails)."""
    if clip.translations is not None and np.abs(clip.translations).max() > 1e-6:
        return None
    order = [clip.joint_ids.index(joint.joint_id) for joint in spec.joints]
    world, rest = clip_world(spec, clip), rest_world(spec)
    turned = world[..., :3, :3] @ np.swapaxes(rest[:, :3, :3], -1, -2)           # each joint's world turn from the bind
    mirrored = np.empty_like(turned)
    mirrored[:, pair] = MIRROR @ turned @ MIRROR
    target = mirrored @ rest[:, :3, :3]                                          # the world orientation asked for
    bind = bind_matrices(spec)
    index = {joint.joint_id: n for n, joint in enumerate(spec.joints)}
    delta = np.tile(np.eye(3), (clip.frames, len(spec.joints), 1, 1))
    for n in topological_order(spec):
        joint = spec.joints[n]
        parent = np.eye(3) if joint.parent_id is None else target[:, index[joint.parent_id]]
        delta[:, n] = np.swapaxes(parent @ bind[n, :3, :3], -1, -2) @ target[:, n]
    root = next(n for n, joint in enumerate(spec.joints) if joint.parent_id is None)
    at = bind[root, :3, 3]
    translation = (clip.root_translation + at) @ MIRROR - at + np.array([2.0 * rest[root, 0, 3], 0.0, 0.0])
    rotations = np.empty_like(clip.rotations)
    rotations[:, order] = matrix_to_quat(delta)
    out = MotionClip(fps=clip.fps, joint_ids=list(clip.joint_ids), rotations=rotations, root_translation=translation,
                     name=clip.name, source=clip.source, licence=clip.licence)
    expected = (world[..., :3, 3] - np.array([rest[root, 0, 3], 0.0, 0.0])) @ MIRROR + np.array([rest[root, 0, 3], 0.0, 0.0])
    got = clip_world(spec, out)[..., :3, 3]
    if np.abs(got[:, pair] - expected).max() > TOLERANCE * (standing_height(spec) or 1.0):
        return None
    return out


def mirrored_row(clip: dict, file: str) -> dict:
    """The index entry of a mirrored window."""
    hands = {"l": "r", "r": "l"}
    return {**clip, "row_id": f"{clip['row_id']}|mirror", "clip": f"{clip.get('clip', clip['row_id'])}|mirror", "file": file,
            "caption": mirrored_text(clip["caption"]), "mirrored": True,
            "performance_id": f"{clip.get('performance_id') or clip['row_id']}|mirror",
            "paraphrases": [mirrored_text(t) for t in clip.get("paraphrases", [])],
            "persona_captions": [mirrored_text(t) for t in clip.get("persona_captions", [])],
            "props": [{**p, "hand": hands.get(p.get("hand"), p.get("hand"))} for p in clip.get("props", [])]}


def with_rights(index: dict, clips: list[dict]) -> dict:
    """``index`` with the sources of ``clips`` in its rights record, which goes into every model trained on the cache and its credits."""
    from text2model_forge.learn.sources import weights_licence

    known = index.get("licence", {}).get("sources", {})
    added = sorted({clip["source_id"] for clip in clips if clip.get("source_id")} - set(known))
    if not added or not known:
        return index
    every = sorted([*known, *added])
    merged = weights_licence(every)
    return {**index, "sources": every, "licence": {"use": merged["use"], "sources": {**merged["sources"], **known}}}


def copy_with_sentences(cache: Path, out: Path, index: dict, clips: list[dict], sentences: set[str], census: dict, *,
                        device: str = "cpu") -> int:
    """Write ``out`` as ``cache`` with ``clips`` in its index and embeddings for the ``sentences`` it lacks; how many were new.
    ``census`` goes into the index: what was changed, under its own name."""
    from .data import embed_text_tokens, embed_texts

    out.mkdir(parents=True, exist_ok=True)
    if (out / "index.json").exists():
        raise ValueError(f"{out} holds a cache already; name a new folder")
    index = with_rights(index, clips)
    # The pooled vector and the token states of each new sentence.
    with np.load(cache / "captions.npz", allow_pickle=False) as known:
        texts, vectors = [str(t) for t in known["texts"]], known["embeddings"].astype(np.float32)
    new = sorted(sentences - set(texts))
    if new:
        vectors = np.concatenate([vectors, embed_texts(new, device).astype(np.float32)])
    np.savez(out / "captions.npz", texts=np.array(texts + new, dtype=str), embeddings=vectors)
    if (cache / "caption_tokens.npy").exists():
        states = np.load(cache / "caption_tokens.npy", mmap_mode="r")
        lengths = np.load(cache / "caption_token_lengths.npy")
        if new:
            more, counts = embed_text_tokens(new, device)
            width = max(states.shape[1], more.shape[1])
            every = np.lib.format.open_memmap(out / "caption_tokens.npy", mode="w+", dtype=states.dtype,
                                              shape=(len(states) + len(new), width, states.shape[2]))
            every[:len(states), :states.shape[1]] = states
            every[len(states):, :more.shape[1]] = more.astype(states.dtype)
            every.flush()
            del every
            np.save(out / "caption_token_lengths.npy", np.concatenate([lengths, counts.astype(lengths.dtype)]))
        else:
            shutil.copyfile(cache / "caption_tokens.npy", out / "caption_tokens.npy")
            shutil.copyfile(cache / "caption_token_lengths.npy", out / "caption_token_lengths.npy")
    for name in ("joint_names.npz", "recaption.json", *(p.name for p in cache.glob("stats*.npz"))):
        if (cache / name).exists():
            shutil.copyfile(cache / name, out / name)
    # Skeleton files may be named relative to the old cache: keep them reachable from the new one.
    skeletons = {k: ({**v, "file": str((cache / v["file"]).resolve())} if "file" in v else v) for k, v in index["skeletons"].items()}
    clips = [{**c, "file": str((cache / c["file"]).resolve())} for c in clips]
    for change in census.values():
        change["new_sentences"] = len(new)
    (out / "index.json").write_text(json.dumps({**index, "clips": clips, "skeletons": skeletons, **census}), encoding="utf-8")
    return len(new)


def build(cache: Path, out: Path, actions: set[str], *, family: str = "humanoid", device: str = "cpu", log=print) -> dict:
    """A copy of ``cache`` in ``out`` with mirrored training windows of ``actions`` for ``family``."""
    cache, out = Path(cache), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; name a new folder")
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    specs: dict[str, tuple[ArticulationSpec, list[int] | None]] = {}
    made, skipped = [], {"rig not symmetric": 0, "check failed": 0}
    for clip in index["clips"]:
        if clip["split"] != "train" or clip.get("family") != family or clip.get("action") not in actions or clip.get("mirrored"):
            continue
        key = clip["skeleton"]
        if key not in specs:
            with np.load(cache / index["skeletons"][key]["file"], allow_pickle=False) as data:
                spec = ArticulationSpec.model_validate_json(str(data["spec_json"]))
            specs[key] = (spec, partners(spec))
        spec, pair = specs[key]
        if pair is None:
            skipped["rig not symmetric"] += 1
            continue
        features = np.load(cache / clip["file"]).astype(np.float64)
        flipped = mirror_clip(spec, features_to_clip(spec, features, name=clip["row_id"]), pair)
        if flipped is None:
            skipped["check failed"] += 1
            continue
        name = out / f"mirror_{hashlib.sha1(clip['row_id'].encode()).hexdigest()[:16]}.npy"
        np.save(name, clip_features(spec, flipped).astype(np.float32))
        made.append(mirrored_row(clip, str(name.resolve())))
    census = {"mirrored": len(made), **skipped, "by_action": {a: sum(r["action"] == a for r in made) for a in sorted(actions)}}
    sentences = {t for row in made for t in (row["caption"], *row["paraphrases"], *row["persona_captions"])}
    census["new_sentences"] = copy_with_sentences(cache, out, index, index["clips"] + made, sentences, {"mirror": census}, device=device)
    log(json.dumps(census))
    return census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--actions", required=True, help="comma separated")
    parser.add_argument("--family", default="humanoid")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build(args.cache, args.out, {a for a in args.actions.split(",") if a}, family=args.family, device=args.device)


if __name__ == "__main__":
    main()
