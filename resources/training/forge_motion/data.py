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
from .families import FAMILIES as FAMILY_NAMES, family_index, prop_tokens

MAX_JOINTS = 128
JOINT_BUDGET = 64                  # v2 trains on at most this many joints of a larger skeleton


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


MIN_FAMILY_WINDOWS = 30            # a family with fewer training windows keeps the shared root statistics


def stats_file(root_mode: str = "world") -> str:
    """World features keep ``stats.npz``; heading-frame features (plan R2) have their own statistics beside them."""
    return "stats.npz" if root_mode == "world" else f"stats_{root_mode}.npz"


def as_mode(features: np.ndarray, root: int, root_mode: str) -> np.ndarray:
    """Cached (world) features in the run's root mode (``motion_features.to_heading`` for ``heading``)."""
    if root_mode == "world":
        return features
    from text2model_forge.learn.motion_features import to_heading

    return to_heading(features, root)


def compute_stats(cache: Path, sample: int = 2000, *, holdout: float = 0.05, seed: int = 0,
                  window: int = 60, separate_root: bool = False, family_root: bool = False,
                  root_mode: str = "world") -> dict:
    """Channel statistics from training clips only.

    Manifest caches use every train window (up to 20,000) and nothing else. ``separate_root`` adds
    statistics for the root token alone (its channels carry travel, unlike every other joint's),
    as UniMate normalises root and non-root features separately. ``family_root`` (T2 v2) also
    keeps them per skeleton family, because speeds in standing heights differ by family; it implies
    ``separate_root``, and a family with fewer than ``MIN_FAMILY_WINDOWS`` training windows keeps the shared ones.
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
    if root_mode != "world":
        roots_of = {}
        for i in picks:
            key = clips[int(i)]["skeleton"]
            if key not in roots_of:
                with np.load(cache / index["skeletons"][key]["file"], allow_pickle=False) as data:
                    roots_of[key] = skeleton_root(data["skeleton"])
        arrays = [as_mode(a, roots_of[clips[int(i)]["skeleton"]], root_mode) for i, a in zip(picks, arrays)]
    stacked = np.concatenate([a.reshape(-1, CHANNELS) for a in arrays])
    mean, std = stacked.mean(axis=0), stacked.std(axis=0) + 1e-4
    extra = {}
    families: dict[str, int] = {}
    if separate_root or family_root:
        roots, root_family = [], []
        for i, a in zip(picks, arrays):
            with np.load(cache / index["skeletons"][clips[int(i)]["skeleton"]]["file"], allow_pickle=False) as data:
                roots.append(a[:, skeleton_root(data["skeleton"])])
            root_family.append(np.full(len(roots[-1]), FAMILY_NAMES[family_index(clips[int(i)].get("family"))]))
        root_family = np.concatenate(root_family)
        roots = np.concatenate(roots)
        extra = {"root_mean": roots.mean(axis=0), "root_std": roots.std(axis=0) + 1e-4}
        if family_root:
            window_length = max(int(arrays[0].shape[0]), 1)
            for name in FAMILY_NAMES:
                rows = roots[root_family == name]
                if len(rows) // window_length >= MIN_FAMILY_WINDOWS:
                    extra[f"root_mean__{name}"] = rows.mean(axis=0)
                    extra[f"root_std__{name}"] = rows.std(axis=0) + 1e-4
                    families[name] = len(rows) // window_length
    np.savez(cache / stats_file(root_mode), mean=mean, std=std, split_seed=seed, holdout=holdout,
             window=window, sample_count=len(picks), **extra)
    return {"mean": mean.tolist(), "std": std.tolist(), "split_seed": seed, "holdout": holdout,
            "window": window, "sample_count": len(picks), "separate_root": separate_root or family_root,
            "family_root": families}


def load_stats(cache: Path, root_mode: str = "world") -> dict:
    with np.load(Path(cache) / stats_file(root_mode)) as data:
        stats = {"mean": data["mean"].astype(np.float32), "std": data["std"].astype(np.float32)}
        if "root_mean" in data:
            stats["root_mean"] = data["root_mean"].astype(np.float32)
            stats["root_std"] = data["root_std"].astype(np.float32)
        by_family = {name: (data[f"root_mean__{name}"].astype(np.float32), data[f"root_std__{name}"].astype(np.float32))
                     for name in FAMILY_NAMES if f"root_mean__{name}" in data}
        if by_family:
            stats["family_root"] = by_family
    return stats


def _root_stats(stats: dict, family: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The root token's mean and std for a family (its own when the cache has them), else the shared ones, else None."""
    own = stats.get("family_root", {}).get(FAMILY_NAMES[family_index(family)])
    if own is not None:
        return own
    return (stats["root_mean"], stats["root_std"]) if "root_mean" in stats else None


def normalize(features: np.ndarray, stats: dict, root: int, family: str | None = None) -> np.ndarray:
    x = (features - stats["mean"]) / stats["std"]
    root_stats = _root_stats(stats, family)
    if root_stats is not None:
        x[:, root] = (features[:, root] - root_stats[0]) / root_stats[1]
    return x


def denormalize(x: np.ndarray, stats: dict, root: int, family: str | None = None) -> np.ndarray:
    features = x * stats["std"] + stats["mean"]
    root_stats = _root_stats(stats, family)
    if root_stats is not None:
        features[:, root] = x[:, root] * root_stats[1] + root_stats[0]
    return features


CLIP_TRANSFORMERS = "openai/clip-vit-base-patch32"          # the same weights as OpenAI's own package, as Hugging Face holds them


_CLIP_LOADED: dict[str, tuple] = {}


def _clip_through_transformers(device: str) -> tuple:
    """CLIP's tokenizer and text model as Hugging Face holds them, loaded once for a process and without the loader's report.

    The file also holds CLIP's picture half, which is not read, and the loader prints thirty lines of "UNEXPECTED" about it. A request of
    two actions loaded the model twice and showed that table twice to everyone who had installed the release (26 December)."""
    if device not in _CLIP_LOADED:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
        from transformers.utils import logging

        level = logging.get_verbosity()
        logging.set_verbosity_error()
        try:
            _CLIP_LOADED[device] = (CLIPTokenizer.from_pretrained(CLIP_TRANSFORMERS),
                                    CLIPTextModelWithProjection.from_pretrained(CLIP_TRANSFORMERS, use_safetensors=True).eval().to(device))
        finally:
            logging.set_verbosity(level)
    return _CLIP_LOADED[device]


def _clip_states(texts: list[str], device: str, batch: int):
    """For each batch: the text transformer's normed states (N, 77, 512), the end token's place, and the projected sentence vector.

    OpenAI's ``clip`` package is on no index, so a person who installs the release does not have it: then the same weights are read
    through ``transformers`` (22 December; the two agree to rounding, tests/test_text_encoder.py)."""
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    texts = [text[:300] for text in texts]
    try:
        import clip
    except ImportError:
        clip = None
    if clip is not None:
        model, _ = clip.load("ViT-B/32", device=device, jit=False)
        model.eval()
        projection = model.text_projection
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                tokens = clip.tokenize(texts[start:start + batch], truncate=True).to(device)
                x = model.token_embedding(tokens).type(model.dtype) + model.positional_embedding.type(model.dtype)
                x = model.ln_final(model.transformer(x.permute(1, 0, 2)).permute(1, 0, 2))
                end = tokens.argmax(dim=-1)                                    # the end token has the largest id
                yield x.float(), end, (x[torch.arange(len(x)), end] @ projection).float()
        return
    tokenizer, model = _clip_through_transformers(device)
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            coded = tokenizer(texts[start:start + batch], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
            tokens = coded["input_ids"].to(device)
            end = coded["attention_mask"].sum(-1).to(device) - 1
            out = model(input_ids=tokens, attention_mask=None)                 # as OpenAI's model reads it: the padding is not hidden
            x = out.last_hidden_state.float()
            yield x, end, (x[torch.arange(len(x), device=device), end] @ model.text_projection.weight.T.float())


def clip_tokens(texts: list[str]) -> np.ndarray:
    """CLIP's number for each word piece of each text (N, 77): the start token, the pieces, the end token, then zeros, as OpenAI's
    ``clip.tokenize`` writes them. Without that package the same tokenizer is read through ``transformers``, as the states are.

    26 December: the people's model asked for the package itself. It is on no index, so the first request of everyone who had
    installed the release failed, and no test on this machine could see it."""
    texts = [text[:300] for text in texts]
    try:
        import clip
    except ImportError:
        clip = None
    if clip is not None:
        return clip.tokenize(texts, truncate=True).numpy()
    import html

    from transformers import CLIPTokenizer

    texts = [html.unescape(html.unescape(text)) for text in texts]                     # as that package cleans a text
    tokenizer = next(iter(_CLIP_LOADED.values()))[0] if _CLIP_LOADED else CLIPTokenizer.from_pretrained(CLIP_TRANSFORMERS)
    coded = tokenizer(texts, padding="max_length", max_length=77, truncation=True, return_tensors="np")
    return (coded["input_ids"] * coded["attention_mask"]).astype(np.int64)


def embed_texts(texts: list[str], device: str = "cuda", batch: int = 256) -> np.ndarray:
    """Frozen CLIP ViT-B/32 text features (512-D, L2-normalised). MIT licence."""
    import torch

    result = [torch.nn.functional.normalize(vector, dim=-1).cpu().numpy() for _, _, vector in _clip_states(texts, device, batch)]
    return np.concatenate(result) if result else np.zeros((0, 512), dtype=np.float32)


def embed_text_tokens(texts: list[str], device: str = "cuda", batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """CLIP ViT-B/32's per-token text states (the transformer's output after its final norm, 512-D), for T2 v2's
    cross-attention. Returns float16 states (N, L, 512) trimmed to the longest prompt, and the token counts (N,),
    which include the start and end tokens. Frozen weights, MIT licence, the same model as ``embed_texts``."""
    if not texts:
        return np.zeros((0, 1, 512), np.float16), np.zeros(0, np.int64)
    parts = [(states.cpu().numpy(), (end + 1).cpu().numpy()) for states, end, _ in _clip_states(texts, device, batch)]
    lengths = np.concatenate([count for _, count in parts]).astype(np.int64)
    return np.concatenate([states for states, _ in parts])[:, :int(lengths.max())].astype(np.float16), lengths


def embed_cache(cache: Path, device: str = "cuda", *, tokens: bool = False) -> None:
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    captions = sorted({c["caption"] for c in index["clips"]} |
                      {p for c in index["clips"] for p in c.get("paraphrases", [])} |
                      {p for c in index["clips"] for p in c.get("persona_captions", [])})
    np.savez(cache / "captions.npz", texts=np.array(captions), embeddings=embed_texts(captions, device))
    if tokens:
        add_token_states(cache, device)
    names = set()
    for skeleton in index["skeletons"].values():
        if "file" in skeleton:
            with np.load(cache / skeleton["file"], allow_pickle=False) as data:
                names.update(str(n) for n in data["names"])
    names = sorted(names)
    np.savez(cache / "joint_names.npz", texts=np.array(names), embeddings=embed_texts(names, device))


def add_token_states(cache: Path, device: str = "cuda") -> None:
    """Write ``caption_tokens.npy`` (float16, N x L x 512) and ``caption_token_lengths.npy`` in the order of
    ``captions.npz``, so a cache built for T2 v1 can train v2 without a rebuild."""
    texts = [str(t) for t in np.load(cache / "captions.npz", allow_pickle=False)["texts"]]
    states, lengths = embed_text_tokens(texts, device)
    np.save(cache / "caption_tokens.npy", states)
    np.save(cache / "caption_token_lengths.npy", lengths)


def select_joints(graph: np.ndarray, root: int, budget: int, rng: np.random.Generator) -> np.ndarray:
    """The sorted indices of at most ``budget`` joints, for training on a skeleton with more (T2 v2 joint dropout).

    Always kept first: the root, then the spine (every joint on the way from the root to a joint that branches into
    limbs), then the limbs' end effectors (joints with no children), then random others. A skeleton with fewer joints than
    the budget is returned whole. If even the spine and end effectors do not fit, the spine stays and a random part of
    the end effectors is kept. Hop distances are those of the whole skeleton, so the kept joints keep their relations.

    Parents come from the hop distances alone (a joint's parent is its neighbour one hop nearer the root): the cached
    skeleton features hold depth divided by 16, which an equality test on depth - 1 never matches.
    """
    count = len(graph)
    if count <= budget:
        return np.arange(count)
    depth = graph[root]
    parent = np.full(count, -1)
    for joint in range(count):
        if joint != root:
            parent[joint] = int(np.flatnonzero((graph[joint] == 1) & (depth == depth[joint] - 1))[0])
    children = np.bincount(parent[parent >= 0], minlength=count)
    spine: set[int] = set()
    for joint in np.flatnonzero(children >= 2):
        while joint >= 0 and joint != root:
            spine.add(int(joint))
            joint = parent[joint]
    chosen = [root] + sorted(spine)[:budget - 1]
    taken = set(chosen)
    for group in (np.flatnonzero(children == 0), np.arange(count)):
        rest = [int(j) for j in rng.permutation(group) if int(j) not in taken]
        room = budget - len(chosen)
        chosen += rest[:room]
        taken.update(rest[:room])
    return np.array(sorted(chosen))


PERSONA_PROBABILITY = 0.5
PROP_DROPOUT = 0.3


CONTACT_HEIGHT, CONTACT_SPEED = 0.04, 0.3      # skeleton extents above the clip's lowest foot, extents a second


def foot_joints(spec_json: str) -> list[int]:
    """Indices (spec order, as in the features) of the rig's feet and paws (``skeletons.effectors``)."""
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.skeletons import effectors

    spec = ArticulationSpec.model_validate_json(spec_json)
    feet = set(effectors(spec, "foot") + effectors(spec, "paw"))
    return [i for i, joint in enumerate(spec.joints) if joint.joint_id in feet]


def contact_mask(features: np.ndarray, feet: list[int], root: int) -> np.ndarray:
    """(T, J) 1 where a foot or paw is on the ground in raw ``clip_features``: within CONTACT_HEIGHT of the clip's
    lowest foot and slower than CONTACT_SPEED horizontally (both in skeleton extents, the features' unit)."""
    frames, joints = features.shape[:2]
    mask = np.zeros((frames, joints), np.float32)
    if not feet:
        return mask
    root_position = features[:, root, 6:9]
    height = features[:, feet, 8] + root_position[:, None, 2]                 # relative z + the root's own z
    speed = np.linalg.norm(features[:, feet, 9:11], axis=-1)
    mask[:, feet] = ((height - height.min() < CONTACT_HEIGHT) & (speed < CONTACT_SPEED)).astype(np.float32)
    return mask


class WindowDataset:
    """Fixed-length windows, joints padded to the batch maximum (PyTorch-style indexing).

    A manifest cache (``index["split_source"] == "manifest"``) uses the dataset's own ``split`` per
    clip (train, val, test), exact windows with no sub-window or padding, and in training samples
    the canonical caption half the time and an approved paraphrase otherwise. A legacy cache draws a
    random whole-skeleton holdout and random sub-windows, padding short clips.
    """

    def __init__(self, cache: Path, *, window: int = 60, split: str = "train", holdout: float = 0.05, seed: int = 0,
                 text_dropout: float = 0.1, v2: bool = False, joint_budget: int = JOINT_BUDGET,
                 known_probability: float = 0.3, persona_probability: float = PERSONA_PROBABILITY,
                 prop_dropout: float = PROP_DROPOUT, contacts: bool = False, root_mode: str = "world",
                 styles: list[str] | None = None, style_dropout: float = 0.3, actions: list[str] | None = None,
                 action_dropout: float = 0.15):
        self.cache = Path(cache)
        # Plan R2: ``root_mode`` "heading" gives the model heading-frame features (``as_mode``); ``styles`` (a vocabulary
        # from ``styles.vocabulary``) adds each row's style index, dropped to 0 this often in training.
        self.root_mode, self.styles = root_mode, styles
        self.actions, self.action_dropout = actions, action_dropout if split == "train" else 0.0          # ``actions.py``
        self.style_dropout = style_dropout if split == "train" else 0.0
        # ``contacts``: each item also carries ``contact`` (T, J), the frames a foot or paw is on the ground in the real
        # motion, for the trainer's contact term (generated feet slid; M4 results, 10 December). Off, nothing changes.
        self.contacts = contacts
        self._contact_masks: dict[int, np.ndarray] = {}
        # A row's persona captions ("An ogre lumbers forward."; data plan 11B D7.4) replace its caption this often in
        # training; 0 trains without them (M4's with-and-without ablation). Validation always reads the caption.
        self.persona_probability = persona_probability if split == "train" else 0.0
        # Random dropout applies in training. The no-props run masks every split.
        self.prop_dropout = prop_dropout if split == "train" or prop_dropout == 1.0 else 0.0
        self.v2, self.joint_budget, self.known_probability = v2, joint_budget, known_probability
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
        self.stats = load_stats(self.cache, root_mode)
        self.mean, self.std = self.stats["mean"], self.stats["std"]
        if v2:
            if not (self.cache / "caption_tokens.npy").exists():
                raise FileNotFoundError("T2 v2 needs the prompt token states: run `forge_motion.train embed-tokens --cache ...`")
            self.token_states = np.load(self.cache / "caption_tokens.npy", mmap_mode="r")
            self.token_lengths = np.load(self.cache / "caption_token_lengths.npy")
        self._skeleton_cache: dict[str, dict] = {}
        # Windows kept in memory after their first read (a manifest window, already normalized): each training step read
        # eight files from disk before (performance pass, 9 December). The arrays are read, never written.
        self._windows: dict[int, np.ndarray] = {}
        self.held_out = sorted(held)
        self._packed = self._starts = None
        if self.manifest and (self.cache / "windows.npy").exists() and (self.cache / "windows.json").exists():
            record = json.loads((self.cache / "windows.json").read_text(encoding="utf-8"))
            if record["index_sha256"] == _index_mark(self.cache):          # a pack of another index is ignored
                self._starts = record["starts"]
                self._packed = np.load(self.cache / "windows.npy")          # one sequential read, kept in memory

    def __len__(self) -> int:
        return len(self.clips)

    def joints_used(self, clip: dict) -> int:
        """Joints a training item of this clip has: v2 drops joints above the budget while training."""
        joints = int(self.skeletons[clip["skeleton"]]["joints"])
        return min(joints, self.joint_budget) if self.v2 and self.split == "train" else joints

    def skeleton(self, key: str) -> dict:
        if key not in self._skeleton_cache:
            with np.load(self.cache / self.skeletons[key]["file"], allow_pickle=False) as data:
                names = [str(n) for n in data["names"]]
                self._skeleton_cache[key] = {
                    "skeleton": data["skeleton"].astype(np.float32), "graph": data["graph"].astype(np.int64),
                    "names": self.name_embeddings[[self.name_index[n] for n in names]],
                    "root": skeleton_root(data["skeleton"]),
                    "feet": foot_joints(str(data["spec_json"])) if self.contacts and "spec_json" in data.files else []}
        return self._skeleton_cache[key]

    def __getitem__(self, i: int, rng: np.random.Generator | None = None) -> dict:
        rng = rng or np.random.default_rng()
        clip = self.clips[i]
        skeleton = self.skeleton(clip["skeleton"])
        if self.manifest:
            x = self._windows.get(i)
            if x is None:
                span = self._starts.get(clip["clip"]) if self._packed is not None else None
                features = (np.load(self.cache / clip["file"]) if span is None else
                            self._packed[span[0]:span[1]].reshape(self.window, -1, CHANNELS)).astype(np.float32)
                if features.shape[0] != self.window:
                    raise ValueError(f"{clip['clip']}: {features.shape[0]} frames, the dataset's windows are {self.window}")
                if self.contacts:
                    self._contact_masks[i] = contact_mask(features, skeleton["feet"], skeleton["root"])
                x = self._windows[i] = normalize(as_mode(features, skeleton["root"], self.root_mode), self.stats,
                                                 skeleton["root"], clip.get("family"))
            valid_frames = self.window
            caption = clip["caption"]
            if clip.get("persona_captions") and rng.random() < self.persona_probability:
                caption = clip["persona_captions"][int(rng.integers(len(clip["persona_captions"])))]
            elif self.split == "train" and clip.get("paraphrases") and rng.random() < 0.5:
                caption = clip["paraphrases"][int(rng.integers(len(clip["paraphrases"])))]
        else:
            features = self._windows.get(i)
            if features is None:
                features = self._windows[i] = np.load(self.cache / clip["file"]).astype(np.float32)
            frames = features.shape[0]
            start = int(rng.integers(0, max(frames - self.window, 0) + 1))
            window = features[start:start + self.window]
            valid_frames = window.shape[0]
            if valid_frames < self.window:
                window = np.concatenate([window, np.repeat(window[-1:], self.window - valid_frames, axis=0)])
            caption = clip["caption"]
            x = normalize(as_mode(window, skeleton["root"], self.root_mode), self.stats, skeleton["root"], clip.get("family"))
            if self.contacts:
                self._contact_masks[i] = contact_mask(window, skeleton["feet"], skeleton["root"])
        text = self.caption_embeddings[self.caption_index[caption]]
        keep_text = rng.random() >= self.text_dropout
        item = {"x": x, "skeleton": skeleton["skeleton"], "graph": skeleton["graph"],
                "names": skeleton["names"], "text": text * keep_text, "has_text": float(keep_text),
                "frame_mask": (np.arange(self.window) < valid_frames).astype(np.float32)}
        if self.contacts:
            item["contact"] = self._contact_masks[i]
        if self.v2:
            item.update(self._v2_item(clip, caption, keep_text, valid_frames, rng))
            if self.split == "train" and item["x"].shape[1] > self.joint_budget:
                kept = select_joints(skeleton["graph"], skeleton["root"], self.joint_budget, rng)
                item["x"], item["skeleton"], item["names"] = item["x"][:, kept], item["skeleton"][kept], item["names"][kept]
                if "contact" in item:
                    item["contact"] = item["contact"][:, kept]
                item["graph"] = item["graph"][np.ix_(kept, kept)]
        return item

    def _v2_item(self, clip: dict, caption: str, keep_text: bool, valid_frames: int, rng: np.random.Generator) -> dict:
        """The prompt's token states, the family token, the loop flag and (training) a known-frames prefix."""
        row = self.caption_index[caption]
        length = int(self.token_lengths[row])
        states = np.zeros((self.token_states.shape[1], self.token_states.shape[2]), np.float32)
        states[:length] = self.token_states[row, :length]
        known = np.zeros(self.window, np.float32)
        if self.split == "train" and valid_frames == self.window and rng.random() < self.known_probability:
            known[:int(rng.integers(1, self.window // 2 + 1))] = 1.0                    # continue a given beginning
        categories, hands = prop_tokens(clip.get("props"))
        if self.prop_dropout and rng.random() < self.prop_dropout:
            categories, hands = [0] * len(categories), [0] * len(hands)
        style = 0
        if self.styles is not None:
            from .styles import clip_style, index_of

            style = index_of(self.styles, clip_style(clip))
            if self.style_dropout and rng.random() < self.style_dropout:
                style = 0
        action = 0
        if self.actions is not None and keep_text:                    # without its sentence a window is unconditional: no action either
            from .actions import index_of as action_index

            action = action_index(self.actions, clip.get("action"))
            if self.action_dropout and rng.random() < self.action_dropout:
                action = 0
        return {"style": np.int64(style), "action": np.int64(action), "text_tokens": states * keep_text,
                "text_token_mask": (np.arange(len(states)) < length).astype(np.float32) * keep_text,
                "family": family_index(clip.get("family")), "loop": float(bool(clip.get("loop"))), "known": known,
                "prop_category": np.array(categories, np.int64), "prop_hand": np.array(hands, np.int64)}


def trim(batch: dict) -> dict:
    """The collated batch without work that changes nothing (performance pass, 15 December).

    - ``whole``: True when no frame is padding, as in every manifest cache; the model then attends over time without a mask.
    - Prompt tokens past the batch's longest prompt are dropped. The cache pads every prompt to its longest (33 tokens now),
      and a batch's longest is usually 10 to 15. Lengths go up in eights, so a compiled model sees few shapes."""
    out = dict(batch)
    out["whole"] = bool(np.asarray(batch["frame_mask"]).min() >= 1.0)
    if "text_token_mask" in batch:
        mask = np.asarray(batch["text_token_mask"])
        longest = int(np.flatnonzero(mask.any(axis=0)).max(initial=0)) + 1
        keep = min(max(8, -(-longest // 8) * 8), mask.shape[1])
        out["text_tokens"], out["text_token_mask"] = batch["text_tokens"][:, :keep], batch["text_token_mask"][:, :keep]
    return out


def pack_windows(cache: Path) -> Path:
    """Every training and validation window of a manifest cache in one file, in index order (``windows.npy``, float32 rows of
    12 channels, with each clip's start in ``windows.json``), so training reads exactly what the single files hold.

    A run's first pass read about 19,000 small files in random order, which held its first thousand steps to half speed."""
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    if not manifest_split(index):
        raise ValueError("only a manifest cache has fixed windows to pack")
    clips = [c for c in index["clips"] if c["split"] in ("train", "val")]
    window = int(index["window"])
    sizes = [int(index["skeletons"][c["skeleton"]]["joints"]) * window for c in clips]
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    pending = cache / "windows.tmp.npy"
    out = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=(int(starts[-1]), CHANNELS))
    from concurrent.futures import ThreadPoolExecutor

    def read(n: int) -> None:
        features = np.load(cache / clips[n]["file"])
        if features.shape[0] != window or features.shape[0] * features.shape[1] != sizes[n]:
            raise ValueError(f"{clips[n]['clip']}: the cached window does not match its skeleton")
        out[starts[n]:starts[n + 1]] = features.reshape(-1, CHANNELS)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read, range(len(clips)), chunksize=64))
    out.flush()
    del out
    (cache / "windows.json").write_text(json.dumps({"starts": {c["clip"]: [int(starts[n]), int(starts[n + 1])] for n, c in enumerate(clips)},
                                                    "index_sha256": _index_mark(cache)}), encoding="utf-8")
    pending.replace(cache / "windows.npy")
    return cache / "windows.npy"


def _index_mark(cache: Path) -> str:
    import hashlib

    return hashlib.sha256((cache / "index.json").read_bytes()).hexdigest()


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
    if "text_tokens" in items[0]:
        out.update(text_tokens=np.stack([i["text_tokens"] for i in items]),
                   text_token_mask=np.stack([i["text_token_mask"] for i in items]),
                   family=np.array([i["family"] for i in items], np.int64),
                   loop=np.array([i["loop"] for i in items], np.float32), known=np.stack([i["known"] for i in items]))
        if "style" in items[0]:
            out["style"] = np.array([i["style"] for i in items], np.int64)
        if "action" in items[0]:
            out["action"] = np.array([i["action"] for i in items], np.int64)
        if "prop_category" in items[0]:
            out.update(prop_category=np.stack([i["prop_category"] for i in items]),
                       prop_hand=np.stack([i["prop_hand"] for i in items]))
    if "contact" in items[0]:
        out["contact"] = np.zeros((batch, frames, joints), np.float32)
    for b, item in enumerate(items):
        j = item["x"].shape[1]
        out["x"][b, :, :j] = item["x"]
        if "contact" in out:
            out["contact"][b, :, :j] = item["contact"]
        out["skeleton"][b, :j] = item["skeleton"]
        out["graph"][b, :j, :j] = np.minimum(item["graph"], 64)
        out["names"][b, :j] = item["names"]
        out["joint_mask"][b, :j] = 1.0
    return out
