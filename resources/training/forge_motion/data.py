"""Training data: UniML3D (and Forge-made clips) as cached feature shards, and a windowed dataset.

``build_cache`` converts every clip once into Forge features (``features.clip_features``) and
stores per-skeleton conditioning, so training never re-runs FK. Text (captions and joint names) is
embedded once with a frozen CLIP text encoder and cached beside the features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from text2model_forge.learn.records import iter_uniml3d, uniml3d_clip, uniml3d_spec

from .features import CHANNELS, clip_features, graph_distances, skeleton_features

MAX_JOINTS = 128


REFUSED_DATASETS = {"mixamo", "truebones"}


def build_cache(uniml3d_root: Path, out: Path, *, datasets: tuple[str, ...], limit: int | None = None,
                min_frames: int = 24, log=print) -> dict:
    """Research cache straight from UniML3D, with a random whole-skeleton split.

    Curated datasets go through ``manifest.build_cache_from_manifest`` instead; this path never
    takes Mixamo or Truebones content (their terms forbid ML training).
    """
    refused = REFUSED_DATASETS.intersection(d.lower() for d in datasets)
    if refused or not datasets:
        raise ValueError(f"refused datasets: {sorted(refused) or 'none given'}")
    log("building a RESEARCH cache with a random skeleton split; curated data uses cache-manifest")
    out.mkdir(parents=True, exist_ok=True)
    skeletons: dict[str, dict] = {}
    clips = []
    skipped = {"too_many_joints": 0, "too_short": 0, "conversion": 0}
    for dataset, object_type, cond, stem, data, caption in iter_uniml3d(uniml3d_root, datasets, limit=limit):
        key = f"{dataset}:{object_type}"
        if key not in skeletons:
            if len(cond["parents"]) > MAX_JOINTS:
                skipped["too_many_joints"] += 1
                skeletons[key] = {"skip": True}
                continue
            spec = uniml3d_spec(cond, object_type)
            np.savez_compressed(out / f"skel_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz",
                                skeleton=skeleton_features(spec), graph=graph_distances(spec).astype(np.int16),
                                names=np.array([j.description.split(" (")[0] for j in spec.joints]),
                                spec_json=np.array(spec.model_dump_json()))
            skeletons[key] = {"file": f"skel_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz", "joints": len(spec.joints),
                              "spec": spec, "category": str(cond.get("category", ""))}
        entry = skeletons[key]
        if entry.get("skip"):
            continue
        try:
            clip = uniml3d_clip(cond, data, entry["spec"], name=stem)
        except Exception:
            skipped["conversion"] += 1
            continue
        if clip.frames < min_frames:
            skipped["too_short"] += 1
            continue
        features = clip_features(entry["spec"], clip)
        name = f"clip_{hashlib.sha1(stem.encode()).hexdigest()[:16]}.npy"
        np.save(out / name, features.astype(np.float16))
        clips.append({"clip": stem, "skeleton": key, "file": name, "frames": int(clip.frames), "caption": caption or "",
                      "dataset": dataset})
        if len(clips) % 500 == 0:
            log(f"cached {len(clips)} clips")
    index = {"clips": clips, "skeletons": {k: {kk: vv for kk, vv in v.items() if kk != "spec"} for k, v in skeletons.items()},
             "skipped": skipped, "channels": CHANNELS, "licence": "research (UniML3D mixed per-source terms)"}
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


def _held_out_skeletons(index: dict, holdout: float, seed: int) -> set[str]:
    """Choose the same whole-skeleton holdout for statistics and training."""
    skeleton_keys = sorted(k for k, v in index["skeletons"].items() if "file" in v)
    if len(skeleton_keys) < 2 or not 0 < holdout < 1:
        raise ValueError("a whole-skeleton split needs at least two skeletons and 0 < holdout < 1")
    count = min(len(skeleton_keys) - 1, max(1, int(len(skeleton_keys) * holdout)))
    rng = np.random.default_rng(seed)
    return set(rng.choice(skeleton_keys, size=count, replace=False).tolist())


def manifest_split(index: dict) -> bool:
    return index.get("split_source") == "manifest"


def skeleton_root(skeleton_features_array: np.ndarray) -> int:
    """The root joint's row: depth (channel 6) is zero only at the root."""
    return int(np.argmin(skeleton_features_array[:, 6]))


def compute_stats(cache: Path, sample: int = 2000, *, holdout: float = 0.05, seed: int = 0,
                  window: int = 60, separate_root: bool = False) -> dict:
    """Channel statistics from training clips only.

    Manifest caches use every train window (up to 20,000) and nothing else. ``separate_root`` adds
    statistics for the root token alone (its channels carry travel, unlike every other joint's),
    as UniMate normalises root and non-root features separately.
    """
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    if manifest_split(index):
        clips = [c for c in index["clips"] if c["split"] == "train"]
        sample = max(sample, min(len(clips), 20_000))
        holdout = 0.0
    else:
        held = _held_out_skeletons(index, holdout, seed)
        clips = [c for c in index["clips"] if c["skeleton"] not in held and c["frames"] >= window // 2]
    if not clips or sample < 1:
        raise ValueError("normalization needs at least one eligible training clip and a positive sample size")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(clips), size=min(sample, len(clips)), replace=False)
    arrays = [np.load(cache / clips[int(i)]["file"]).astype(np.float32) for i in picks]
    stacked = np.concatenate([a.reshape(-1, CHANNELS) for a in arrays])
    mean, std = stacked.mean(axis=0), stacked.std(axis=0) + 1e-4
    extra = {}
    if separate_root:
        roots = []
        for i, a in zip(picks, arrays):
            with np.load(cache / index["skeletons"][clips[int(i)]["skeleton"]]["file"], allow_pickle=False) as data:
                roots.append(a[:, skeleton_root(data["skeleton"])])
        roots = np.concatenate(roots)
        extra = {"root_mean": roots.mean(axis=0), "root_std": roots.std(axis=0) + 1e-4}
    np.savez(cache / "stats.npz", mean=mean, std=std, split_seed=seed, holdout=holdout,
             window=window, sample_count=len(picks), **extra)
    return {"mean": mean.tolist(), "std": std.tolist(), "split_seed": seed, "holdout": holdout,
            "window": window, "sample_count": len(picks), "separate_root": separate_root}


def load_stats(cache: Path) -> dict:
    with np.load(Path(cache) / "stats.npz") as data:
        stats = {"mean": data["mean"].astype(np.float32), "std": data["std"].astype(np.float32)}
        if "root_mean" in data:
            stats["root_mean"] = data["root_mean"].astype(np.float32)
            stats["root_std"] = data["root_std"].astype(np.float32)
    return stats


def normalize(features: np.ndarray, stats: dict, root: int) -> np.ndarray:
    x = (features - stats["mean"]) / stats["std"]
    if "root_mean" in stats:
        x[:, root] = (features[:, root] - stats["root_mean"]) / stats["root_std"]
    return x


def denormalize(x: np.ndarray, stats: dict, root: int) -> np.ndarray:
    features = x * stats["std"] + stats["mean"]
    if "root_mean" in stats:
        features[:, root] = x[:, root] * stats["root_std"] + stats["root_mean"]
    return features


def embed_texts(texts: list[str], device: str = "cuda", batch: int = 256) -> np.ndarray:
    """Frozen CLIP ViT-B/32 text features (512-D, L2-normalised). MIT licence."""
    import clip
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model, _ = clip.load("ViT-B/32", device=device, jit=False)
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            tokens = clip.tokenize([t[:300] for t in texts[start:start + batch]], truncate=True).to(device)
            features = model.encode_text(tokens).float()
            result.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
    return np.concatenate(result) if result else np.zeros((0, 512), dtype=np.float32)


def embed_cache(cache: Path, device: str = "cuda") -> None:
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    captions = sorted({c["caption"] for c in index["clips"]} |
                      {p for c in index["clips"] for p in c.get("paraphrases", [])})
    np.savez(cache / "captions.npz", texts=np.array(captions), embeddings=embed_texts(captions, device))
    names = set()
    for skeleton in index["skeletons"].values():
        if "file" in skeleton:
            with np.load(cache / skeleton["file"], allow_pickle=False) as data:
                names.update(str(n) for n in data["names"])
    names = sorted(names)
    np.savez(cache / "joint_names.npz", texts=np.array(names), embeddings=embed_texts(names, device))


class WindowDataset:
    """Fixed-length windows, joints padded to the batch maximum (PyTorch-style indexing).

    A manifest cache (``index["split_source"] == "manifest"``) uses the dataset's own ``split`` per
    clip (train, val, test), exact windows with no sub-window or padding, and in training samples
    the canonical caption half the time and an approved paraphrase otherwise. A legacy cache draws a
    random whole-skeleton holdout and random sub-windows, padding short clips.
    """

    def __init__(self, cache: Path, *, window: int = 60, split: str = "train", holdout: float = 0.05, seed: int = 0,
                 text_dropout: float = 0.1):
        self.cache = Path(cache)
        index = json.loads((self.cache / "index.json").read_text(encoding="utf-8"))
        self.manifest = manifest_split(index)
        if self.manifest:
            window = int(index.get("window", window))
            self.clips = [c for c in index["clips"] if c["split"] == split]
            held = set()
        else:
            held = _held_out_skeletons(index, holdout, seed)
            self.clips = [c for c in index["clips"] if c["frames"] >= window // 2 and ((c["skeleton"] in held) == (split == "test"))]
        self.split = split
        self.skeletons = {k: v for k, v in index["skeletons"].items() if "file" in v}
        self.window = window
        self.text_dropout = text_dropout if split == "train" else 0.0
        captions = np.load(self.cache / "captions.npz", allow_pickle=False)
        self.caption_index = {str(t): i for i, t in enumerate(captions["texts"])}
        self.caption_embeddings = captions["embeddings"].astype(np.float32)
        names = np.load(self.cache / "joint_names.npz", allow_pickle=False)
        self.name_index = {str(t): i for i, t in enumerate(names["texts"])}
        self.name_embeddings = names["embeddings"].astype(np.float32)
        self.stats = load_stats(self.cache)
        self.mean, self.std = self.stats["mean"], self.stats["std"]
        self._skeleton_cache: dict[str, dict] = {}
        self.held_out = sorted(held)

    def __len__(self) -> int:
        return len(self.clips)

    def skeleton(self, key: str) -> dict:
        if key not in self._skeleton_cache:
            with np.load(self.cache / self.skeletons[key]["file"], allow_pickle=False) as data:
                names = [str(n) for n in data["names"]]
                self._skeleton_cache[key] = {
                    "skeleton": data["skeleton"].astype(np.float32), "graph": data["graph"].astype(np.int64),
                    "names": self.name_embeddings[[self.name_index[n] for n in names]],
                    "root": skeleton_root(data["skeleton"])}
        return self._skeleton_cache[key]

    def __getitem__(self, i: int, rng: np.random.Generator | None = None) -> dict:
        rng = rng or np.random.default_rng()
        clip = self.clips[i]
        features = np.load(self.cache / clip["file"]).astype(np.float32)
        frames = features.shape[0]
        if self.manifest:
            if frames != self.window:
                raise ValueError(f"{clip['clip']}: {frames} frames, the dataset's windows are {self.window}")
            window, valid_frames = features, frames
            caption = clip["caption"]
            if self.split == "train" and clip.get("paraphrases") and rng.random() < 0.5:
                caption = clip["paraphrases"][int(rng.integers(len(clip["paraphrases"])))]
        else:
            start = int(rng.integers(0, max(frames - self.window, 0) + 1))
            window = features[start:start + self.window]
            valid_frames = window.shape[0]
            if valid_frames < self.window:
                window = np.concatenate([window, np.repeat(window[-1:], self.window - valid_frames, axis=0)])
            caption = clip["caption"]
        skeleton = self.skeleton(clip["skeleton"])
        text = self.caption_embeddings[self.caption_index[caption]]
        keep_text = rng.random() >= self.text_dropout
        return {"x": normalize(window, self.stats, skeleton["root"]), "skeleton": skeleton["skeleton"], "graph": skeleton["graph"],
                "names": skeleton["names"], "text": text * keep_text, "has_text": float(keep_text),
                "frame_mask": (np.arange(self.window) < valid_frames).astype(np.float32)}


def collate(items: list[dict]) -> dict:
    """Pad joints to the batch maximum; returns numpy arrays (converted to tensors by the trainer)."""
    joints = max(item["x"].shape[1] for item in items)
    batch = len(items)
    frames = items[0]["x"].shape[0]
    out = {"x": np.zeros((batch, frames, joints, CHANNELS), np.float32),
           "skeleton": np.zeros((batch, joints, items[0]["skeleton"].shape[1]), np.float32),
           "graph": np.full((batch, joints, joints), 64, np.int64),
           "names": np.zeros((batch, joints, items[0]["names"].shape[1]), np.float32),
           "joint_mask": np.zeros((batch, joints), np.float32), "text": np.stack([i["text"] for i in items]),
           "has_text": np.array([i["has_text"] for i in items], np.float32),
           "frame_mask": np.stack([i["frame_mask"] for i in items])}
    for b, item in enumerate(items):
        j = item["x"].shape[1]
        out["x"][b, :, :j] = item["x"]
        out["skeleton"][b, :j] = item["skeleton"]
        out["graph"][b, :j, :j] = np.minimum(item["graph"], 64)
        out["names"][b, :j] = item["names"]
        out["joint_mask"][b, :j] = 1.0
    return out
