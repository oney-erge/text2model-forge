"""M3: T1, the anatomy model, on D4 v1 (``docs/data-curation-plan.md`` 10.6; ``docs/plan.md``, M3).

The gate (plan, M3): on the welded warrior statue, at least 50% of the sword's points called ``rigid_held`` with at most
10% of body points called rigid; on the held-out fused statues (val), at least 70% of the weapon's points found.

What changed from the 3 December trainer (``t1.train_t1``), so the GPU, not Python, sets the pace:

- records come from D4's manifest and splits, all held in memory (about 4 GB);
- each record has a few fixed point subsets whose patch centres are found once on the GPU at the start; the
  farthest-point loop (512 steps a batch) no longer runs in the training step;
- the losses are batched: no per-sample Python loops (the discriminative loss looped over every part);
- batches are built on a background thread; one GPU sync every ``log_every`` steps;
- a run pauses (``pause_file``: saves, frees the GPU, returns), resumes, and holds the power draw (``PowerHold``).

Behaviour recall is strict: a weapon point counts as found when it is called ``rigid_held``. The 3 December script
also counted any non-skin class; both are reported, the gate reads the strict one (reviewer, 10 December).
"""
from __future__ import annotations

import copy
import json
import math
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from text2model_forge.learn.anatomy_data import VOCABULARY, sample_surface
from text2model_forge.learn.autolabel import BEHAVIOUR_CLASSES

from .t1 import BEHAVIOURS, AnatomyModel, assign_targets, farthest_point_sample
from .t1_degrade import KINDS, damaged, repose, roughen

SKIN, HELD, CLOTH = 0, BEHAVIOUR_CLASSES.index("rigid_held"), BEHAVIOUR_CLASSES.index("cloth")
MOUNTED = BEHAVIOUR_CLASSES.index("rigid_mounted")
FIELDS = ("points", "normals", "part", "behaviour", "joints", "parents", "joint_vocab", "weight_index", "weight_value")
WARRIOR = Path.home() / "t2mf-native/any-motion-20261202/imports"
GATE = {"sword_recall": 0.5, "body_false_rigid": 0.1, "held_out_recall": 0.7}
WEIGHTS = 4                                            # skin influences a point keeps (anatomy_data.convert_record)
VALIDATION_SEED = 1                                    # validation points and patch centres: the same for every training seed
MAX_PARTS, MIN_PART_POINTS = 32, 8                     # parts the discriminative loss separates in one item


# ---------------------------------------------------------------- data

class D4Dataset:
    """One split of D4, in memory. ``subsets`` fixed point subsets per record; ``prepare_centres`` finds their patch
    centres once. ``limit`` keeps that many records spread evenly over the split (smoke runs, tests)."""

    def __init__(self, data: Path, split: str, *, points: int = 4096, subsets: int = 4, seed: int = 0, free: int = 64,
                 limit: int | None = None, degrade: bool = False, merge_mounted: bool = False, augment: bool = False,
                 reposed: bool = False):
        self.degrade, self.augment, self.reposed, self.seed = degrade, augment, reposed, seed
        rows = [json.loads(line) for line in (Path(data) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        self.rows = [r for r in rows if r["split"] == split]
        if limit is not None and limit < len(self.rows):                      # evenly spread: every source appears
            self.rows = [self.rows[int(k * len(self.rows) / limit)] for k in range(limit)]
        self.vocabulary, self.free, self.points = len(VOCABULARY), free, points
        self.records = []
        for row in self.rows:
            with np.load(Path(data) / row["file"], allow_pickle=False) as record:
                item = {k: record[k] for k in FIELDS}
            item["normals"] = item["normals"].astype(np.float32)
            if merge_mounted:
                # A part that follows one joint (armour, a helmet) is taught as body. On a fused surface the class cannot
                # be read from the shape: on validation statues 30% of its points were found and 69% called skin, while
                # each seed painted a different share of the warrior's body with it (19 December). The skin weights
                # still say which joint such a point follows.
                item["behaviour"] = np.where(item["behaviour"] == MOUNTED, SKIN, item["behaviour"]).astype(item["behaviour"].dtype)
            width = item["weight_index"].shape[1]
            if width < WEIGHTS:                                # rigs of 2-3 joints keep fewer influences: pad, weight 0
                item["weight_index"] = np.pad(item["weight_index"], ((0, 0), (0, WEIGHTS - width)))
                item["weight_value"] = np.pad(item["weight_value"], ((0, 0), (0, WEIGHTS - width)))
            item["slots"] = assign_targets(item, self.vocabulary, free)["slots"]
            self.records.append(item)
        rng = np.random.default_rng(seed)
        self.subsets = [np.stack([rng.choice(len(r["points"]), points, replace=len(r["points"]) < points)
                                  for _ in range(subsets)]) for r in self.records]
        self.centres: list[np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.records)

    def prepare_centres(self, patches: int, device: str, *, batch: int = 64, seed: int = 0) -> None:
        """Farthest-point patch centres for every subset, on ``device`` in batches (seconds, once)."""
        torch.manual_seed(seed)
        flat = [(i, s) for i in range(len(self.records)) for s in range(len(self.subsets[i]))]
        found: dict[tuple[int, int], np.ndarray] = {}
        for start in range(0, len(flat), batch):
            chunk = flat[start:start + batch]
            points = torch.as_tensor(np.stack([self.records[i]["points"][self.subsets[i][s]] for i, s in chunk]),
                                     device=device).float()
            with torch.no_grad():
                index = farthest_point_sample(points, patches).cpu().numpy().astype(np.int16)
            for k, key in enumerate(chunk):
                found[key] = index[k]
        self.centres = [np.stack([found[(i, s)] for s in range(len(self.subsets[i]))]) for i in range(len(self.records))]

    def item(self, i: int, rng: np.random.Generator, *, subset: int | None = None, rotate: bool = True) -> dict:
        record = self.records[i]
        s = int(rng.integers(len(self.subsets[i]))) if subset is None else subset
        pick = self.subsets[i][s]
        angle = rng.uniform(0.0, 2 * math.pi) if rotate else 0.0           # D4 is mostly z-up (10 December census)
        c, n = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -n, 0.0], [n, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        slots = record["slots"]
        chosen = {"points": record["points"][pick].astype(np.float32), "normals": record["normals"][pick],
                  "behaviour": record["behaviour"][pick].astype(np.int64), "part": record["part"][pick].astype(np.int64),
                  "weight_slot": slots[record["weight_index"][pick].astype(np.int64)],
                  "weight_value": record["weight_value"][pick].astype(np.float32)}
        if self.degrade:
            # The copy and its damage follow from the draw itself, never from ``rng``: both arms of the study then draw the
            # same records, subsets and rotations, and a resumed run needs no extra random state.
            own = np.random.default_rng([self.seed, i, s, int(angle * 1e6)])
            chosen = damaged(chosen, KINDS[int(own.integers(len(KINDS)))], own, held=HELD, skin=SKIN, cloth=CLOTH)
        joints = record["joints"].astype(np.float32)
        if self.reposed:
            own = np.random.default_rng([self.seed, i, s, int(angle * 1e6), 2])
            chosen = repose({**chosen, "joints": joints}, record["weight_index"][pick].astype(np.int64),
                            record["parents"].astype(np.int64), [VOCABULARY[n] for n in record["joint_vocab"]], own, held=HELD)
            joints = chosen["joints"]
        if self.augment:
            # Like the damage, from the draw itself: never from ``rng``, so arms stay paired and resumes need no state.
            own = np.random.default_rng([self.seed, i, s, int(angle * 1e6), 1])
            chosen = roughen({**chosen, "joints": joints}, own)
            joints = chosen["joints"]
        parents = record["parents"].astype(np.int64)
        parent_slot = np.where(parents >= 0, slots[np.maximum(parents, 0)] + 1, 0)
        parent_slot[(parents >= 0) & (slots[np.maximum(parents, 0)] < 0)] = -1   # a parent without a slot is ignored
        parent_slot[slots < 0] = -1
        _, part, counts = np.unique(chosen["part"], return_inverse=True, return_counts=True)
        # The largest MAX_PARTS parts with MIN_PART_POINTS points or more keep an id; scraps are -1 and the part loss skips
        # them. A mesh of thousands of strands gave 3,301 parts, and the loss compares every part with every other.
        order = np.argsort(-counts, kind="stable")[:MAX_PARTS]
        keep = order[counts[order] >= MIN_PART_POINTS]
        remap = np.full(len(counts), -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        part = remap[part.reshape(-1)]
        return {"points": chosen["points"] @ rotation.T,
                "normals": chosen["normals"].astype(np.float32) @ rotation.T,
                "behaviour": chosen["behaviour"], "part": part.astype(np.int64),
                "centres": (self.centres[i][s] if self.centres is not None else np.zeros(0, np.int16)).astype(np.int64),
                "joints": joints @ rotation.T, "slot": slots.astype(np.int64),
                "parent_slot": parent_slot.astype(np.int64), "weight_slot": chosen["weight_slot"].astype(np.int64),
                "weight_value": chosen["weight_value"]}


def collate(items: list[dict]) -> dict[str, np.ndarray]:
    """Stack a batch; joint arrays are padded to the batch's largest skeleton (slot -1 = padding)."""
    joints = max(len(item["slot"]) for item in items)

    def pad(key: str, fill, width=None):
        out = np.full((len(items), joints) + ((width,) if width else ()), fill, dtype=items[0][key].dtype)
        for b, item in enumerate(items):
            out[b, :len(item[key])] = item[key]
        return out

    batch = {k: np.stack([item[k] for item in items]) for k in ("points", "normals", "behaviour", "part", "centres",
                                                                 "weight_slot", "weight_value")}
    batch.update(joints=pad("joints", 0.0, 3), slot=pad("slot", -1), parent_slot=pad("parent_slot", -1))
    return batch


class Prefetcher:
    """Batches drawn on a background thread (random records, with replacement) while the GPU trains."""

    def __init__(self, dataset: D4Dataset, batch_size: int, rng: np.random.Generator, *, pin: bool, depth: int = 4):
        self.queue: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.args = (dataset, batch_size, rng, pin)
        self.thread = threading.Thread(target=self._run, name="t1-prefetch", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        dataset, batch_size, rng, pin = self.args
        try:
            while not self.stop.is_set():
                index = rng.integers(len(dataset), size=batch_size)
                batch = {k: torch.as_tensor(v) for k, v in collate([dataset.item(int(i), rng) for i in index]).items()}
                if pin:
                    batch = {k: v.pin_memory() for k, v in batch.items()}
                entry = (batch, copy.deepcopy(rng.bit_generator.state), None)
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


# ---------------------------------------------------------------- losses (batched)

def discriminative_loss(embedding: torch.Tensor, part: torch.Tensor, *, pull: float = 0.1, push: float = 1.0) -> torch.Tensor:
    """``t1.discriminative_loss`` for a whole batch: part means, pull to them, push them apart (parts 0..k-1; -1 is
    skipped)."""
    b, _, d = embedding.shape
    valid = (part >= 0).float()
    part = part.clamp(min=0)
    k = MAX_PARTS                                    # items keep at most MAX_PARTS parts; a fixed k needs no GPU sync
    counts = torch.zeros(b, k, device=embedding.device).scatter_add_(1, part, valid)
    sums = torch.zeros(b, k, d, device=embedding.device).scatter_add_(1, part[..., None].expand(-1, -1, d),
                                                                       embedding * valid[..., None])
    means = sums / counts.clamp(min=1)[..., None]
    present = counts > 0
    spread = F.relu((embedding - torch.gather(means, 1, part[..., None].expand(-1, -1, d))).norm(dim=-1) - pull).pow(2)
    per_part = torch.zeros(b, k, device=embedding.device).scatter_add_(1, part, spread * valid) / counts.clamp(min=1)
    parts = present.sum(1).float()
    variance = (per_part * present).sum(1) / parts.clamp(min=1)
    gaps = torch.cdist(means, means) + torch.eye(k, device=embedding.device) * 2 * push
    pairs = present[:, :, None] & present[:, None, :]
    distance = (F.relu(2 * push - gaps).pow(2) * pairs).sum((1, 2)) / parts.pow(2).clamp(min=1)
    keep = (parts >= 2).float()                     # a masked mean: no host sync for ``keep.any()`` or a boolean index
    return ((variance + distance) * keep).sum() / keep.sum().clamp(min=1)


def batch_loss(output: dict, batch: dict, queries: int, *, class_power: float = 1.0,
               class_cap: float = 20.0) -> tuple[torch.Tensor, dict]:
    """The 3 December loss terms, batched. Behaviour classes are weighted by inverse frequency in the batch raised to
    ``class_power`` and capped at ``class_cap``. The full weighting (1, 20) made rigid_mounted count about 8 times skin,
    and T1 v1 called the welded warrior's whole body rigid_mounted (10 December); v2 uses 0.5 and 5."""
    behaviour = batch["behaviour"]
    flat = behaviour.reshape(-1)                      # scatter_add, not bincount: bincount reads its size back from the GPU
    counts = torch.zeros(BEHAVIOURS, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float))
    weight = (counts.sum() / counts.clamp(min=1) / BEHAVIOURS).pow(class_power).clamp(max=class_cap)
    weight = torch.where(counts > 0, weight, torch.zeros_like(weight))
    terms = {"behaviour": F.cross_entropy(output["behaviour"].reshape(-1, BEHAVIOURS).float(), behaviour.reshape(-1), weight=weight),
             "part": discriminative_loss(output["part"].float(), batch["part"])}
    slot, valid = batch["slot"], batch["slot"] >= 0                                     # (B, J)
    present = torch.zeros(slot.shape[0], queries, device=slot.device)
    present.scatter_reduce_(1, slot.clamp(min=0), valid.float(), reduce="amax")       # slot 0 is never a target
    terms["presence"] = F.binary_cross_entropy_with_logits(output["presence"].float(), present)
    position = torch.gather(output["position"].float(), 1, slot.clamp(min=0)[..., None].expand(-1, -1, 3))
    terms["position"] = 10 * ((position - batch["joints"]).abs().sum(-1) * valid).sum() / (3 * valid.sum().clamp(min=1))
    rows = torch.gather(output["parent"].float(), 1, slot.clamp(min=0)[..., None].expand(-1, -1, queries + 1))
    ok = (valid & (batch["parent_slot"] >= 0)).float()
    parent = F.cross_entropy(rows.reshape(-1, queries + 1), batch["parent_slot"].clamp(min=0).reshape(-1), reduction="none")
    terms["parent"] = (parent * ok.reshape(-1)).sum() / ok.sum().clamp(min=1)
    mask = torch.where(present > 0, 0.0, -1e4)
    log_prob = F.log_softmax(output["weights"].float() + mask[:, None, :], dim=-1)
    index = batch["weight_slot"]
    value = batch["weight_value"] * (index >= 0)
    terms["weights"] = -(value * torch.gather(log_prob, 2, index.clamp(min=0))).sum(-1).mean()
    return sum(terms.values()), terms


# ---------------------------------------------------------------- measurements

def behaviour_metrics(predicted: np.ndarray, truth: np.ndarray) -> dict:
    """Strict and loose weapon recall, cape recall, body points called rigid, overall accuracy (point counts kept)."""
    held, body, cloth = truth == HELD, truth == SKIN, truth == CLOTH
    return {"points": int(len(truth)), "held_points": int(held.sum()), "held_found": int((predicted[held] == HELD).sum()),
            "held_any_rigid": int((predicted[held] != SKIN).sum()), "body_points": int(body.sum()),
            "body_called_rigid": int((predicted[body] != SKIN).sum()), "cloth_points": int(cloth.sum()),
            "cloth_found": int((predicted[cloth] == CLOTH).sum()), "correct": int((predicted == truth).sum())}


def summarise(counts: dict) -> dict:
    def share(a, b):
        return round(counts[a] / counts[b], 4) if counts.get(b) else None
    return {"held_recall": share("held_found", "held_points"), "held_recall_any_rigid": share("held_any_rigid", "held_points"),
            "body_false_rigid": share("body_called_rigid", "body_points"), "cloth_recall": share("cloth_found", "cloth_points"),
            "accuracy": share("correct", "points")}


@torch.no_grad()
def evaluate(model: AnatomyModel, dataset: D4Dataset, device: str, *, batch_size: int = 16) -> dict:
    """Loss and behaviour measures on a split, on fixed subsets with no rotation; statues and other records apart."""
    model.eval()
    rng = np.random.default_rng(0)
    queries = model.queries.shape[0]
    totals = {"statues": {}, "others": {}}
    loss_sum, batches = 0.0, 0
    for start in range(0, len(dataset), batch_size):
        index = list(range(start, min(start + batch_size, len(dataset))))
        items = [dataset.item(i, rng, subset=0, rotate=False) for i in index]
        batch = {k: torch.as_tensor(v, device=device) for k, v in collate(items).items()}
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            output = model(batch["points"], batch["normals"], batch["centres"])
        loss, _ = batch_loss(output, batch, queries)
        loss_sum, batches = loss_sum + float(loss), batches + 1
        predicted = output["behaviour"].float().argmax(-1).cpu().numpy()
        for row, i in enumerate(index):
            group = "statues" if dataset.rows[i]["source"] == "B" else "others"
            for key, value in behaviour_metrics(predicted[row], items[row]["behaviour"]).items():
                totals[group][key] = totals[group].get(key, 0) + value
    model.train()
    return {"loss": round(loss_sum / max(batches, 1), 5), **{g: summarise(c) for g, c in totals.items() if c}}


@torch.no_grad()
def warrior_gate(model: AnatomyModel, device: str, *, statue_dir: Path = WARRIOR, points: int = 8192,
                 samples: int = 1) -> dict | None:
    """The welded warrior statue (never trained on): its sword and cape found, its body not called rigid.

    ``samples`` point samples of its surface are read and their points counted together. One sample moved the same
    checkpoint between 19% and 82% of the body called rigid (19 December); the limits are unchanged."""
    statue_path, truth_path = statue_dir / "warrior_statue.npz", statue_dir / "statue_truth_labels.json"
    if not statue_path.exists() or not truth_path.exists():
        return None
    with np.load(statue_path, allow_pickle=False) as statue:
        vertices, faces = statue["vertices"].astype(np.float64), statue["faces"].astype(np.int64)
    truth = np.asarray(json.loads(truth_path.read_text(encoding="utf-8")), dtype=np.int64)
    low, high = vertices.min(0), vertices.max(0)
    centre, scale = (low + high) / 2, float((high - low).max())
    model.eval()
    # The patch centres of this check start at random: a fixed seed makes the check repeatable, and the fork keeps it from
    # resetting the training run's own random state.
    cuda = [torch.cuda.current_device()] if device.startswith("cuda") else []
    totals: dict = {}
    readings = []
    with torch.random.fork_rng(devices=cuda), torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=bool(cuda)):
        for sample in range(samples):
            sampled, normals, corner = sample_surface(vertices, faces, points, np.random.default_rng(sample))
            torch.manual_seed(sample)
            output = model(torch.as_tensor(((sampled - centre) / scale)[None], device=device).float(),
                           torch.as_tensor(normals[None], device=device).float())
            counts = behaviour_metrics(output["behaviour"][0].float().argmax(-1).cpu().numpy(), truth[corner])
            one = summarise(counts)
            readings.append({"sword_recall": one["held_recall"], "body_false_rigid": one["body_false_rigid"]})
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
    model.train()
    result = summarise(totals)
    result["sword_recall"] = result.pop("held_recall")
    if samples > 1:
        result["samples"] = readings
    result["passes"] = bool(result["sword_recall"] is not None and result["sword_recall"] >= GATE["sword_recall"]
                            and result["body_false_rigid"] <= GATE["body_false_rigid"])
    return result


# ---------------------------------------------------------------- selection

def select_checkpoint(entries: list[dict]) -> dict | None:
    """The paired study's rule (plan P5.1): among validation checkpoints that call at most ``GATE["body_false_rigid"]`` of
    the fused statues' body points rigid and find at least ``GATE["held_out_recall"]`` of the held weapons' points, the
    most weapon points found, then the lower validation loss. None when no checkpoint qualifies; the warrior never
    takes part. Without the floor the rule took a step-500 model that found 7% of the weapons (19 December)."""
    allowed = []
    for entry in entries:
        statues = entry["val"].get("statues", {})
        body, held = statues.get("body_false_rigid"), statues.get("held_recall")
        if (body is not None and held is not None and body <= GATE["body_false_rigid"]
                and held >= GATE["held_out_recall"]):               # never a model that has not found the weapons yet
            allowed.append(entry)
    return max(allowed, key=lambda e: (e["val"]["statues"]["held_recall"], -e["val"]["loss"]), default=None)


# ---------------------------------------------------------------- training

def train(data: Path, run: Path, *, steps: int, batch_size: int = 8, lr: float = 2e-4, warmup_steps: int = 1000,
          schedule: str = "wsd", points: int = 4096, device: str = "cuda", resume: bool = False, seed: int = 0,
          log_every: int = 100, val_every: int = 2000, exam_every: int = 5000, pause_file: Path | None = None,
          power_target_w: float | None = None, min_free_gib: float = 8.0, memory_cap_gib: float = 20.0,
          limit: int | None = None, model_options: dict | None = None, statue_dir: Path = WARRIOR,
          compile_model: bool = False, class_power: float = 1.0, class_cap: float = 20.0, degrade: bool = False,
          merge_mounted: bool = False, warrior_samples: int = 1, augment: bool = False, reposed: bool = False,
          log=print) -> dict:
    """Train T1 on D4; returns the summary. A pause saves and returns ``{"paused": True}`` (the caller exits 75)."""
    from .train import PowerHold, _learning_rate, _wait_if_paused, cap_memory, gpu_power_mean, keep_awake

    run.mkdir(parents=True, exist_ok=True)
    (run / "exam").mkdir(exist_ok=True)
    cap_memory(memory_cap_gib, device)
    keep_awake(True)
    options = {"free_joints": 64, **(model_options or {})}
    torch.manual_seed(seed)
    model = AnatomyModel(len(VOCABULARY), **options).to(device)
    patches = model.encoder.patches
    started = time.monotonic()
    train_set = D4Dataset(data, "train", points=points, seed=seed, free=options["free_joints"], limit=limit, degrade=degrade,
                          merge_mounted=merge_mounted, augment=augment, reposed=reposed)
    val_set = D4Dataset(data, "val", points=points, seed=VALIDATION_SEED, free=options["free_joints"], subsets=1,
                        limit=limit, merge_mounted=merge_mounted)
    train_set.prepare_centres(patches, device, seed=seed)
    val_set.prepare_centres(patches, device, seed=0)
    torch.manual_seed(seed)
    log(f"T1: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters; {len(train_set)} train and "
        f"{len(val_set)} val records, patch centres ready in {time.monotonic() - started:.0f} s")
    fused = device.startswith("cuda") and torch.cuda.is_available()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=fused)
    # ``compile_model``: the training forward goes through torch.compile (fixed shapes: batch, points, patches, queries);
    # evaluation and the warrior gate keep the eager model, whose shapes differ and whose gate runs the 512-step
    # farthest-point loop. Parameters are shared, so checkpoints are the eager model's.
    forward = torch.compile(model) if compile_model else model
    queries = model.queries.shape[0]
    meta = {"kind": "t1-d4", "vocabulary": len(VOCABULARY), "model": options, "data": str(data), "points": points,
            "compiled": compile_model, "class_power": class_power, "class_cap": class_cap,
            "steps": steps, "batch_size": batch_size, "lr": lr, "schedule": schedule, "seed": seed, "degrade": degrade,
            "merge_mounted": merge_mounted, "warrior_samples": warrior_samples, "augment": augment, "reposed": reposed,
            "licence": {"use": "commercial", "note": "D4 v1: CC BY 4.0 meshes (attribution in the dataset's ATTRIBUTION.md), "
                        "CC0 weapons and Mesh2Motion art, first-party statues"}}
    (run / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    rng = np.random.default_rng(seed)
    step, best = 0, math.inf
    latest = run / "latest.pt"
    if resume and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best = state["step"], state["best"]
        rng.bit_generator.state = state["numpy_rng"]
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
        if "cuda_rng" in state and fused:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
        log(f"resumed at step {step}")
    rng_state = copy.deepcopy(rng.bit_generator.state)
    summary_path = run / "exam" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if resume and summary_path.exists() else []

    def save(reason: str = "") -> None:
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best,
                 "numpy_rng": rng_state, "torch_rng": torch.get_rng_state(), "meta": meta}
        if fused:
            state["cuda_rng"] = torch.cuda.get_rng_state(device=device)
        torch.save(state, run / "latest.tmp")
        (run / "latest.tmp").replace(latest)
        log(f"saved step {step}{' (' + reason + ')' if reason else ''}")

    def exam(label: str) -> dict:
        entry = {"label": label, "step": step, "val": evaluate(model, val_set, device),
                 "warrior": warrior_gate(model, device, statue_dir=statue_dir, samples=warrior_samples)}
        statues = entry["val"].get("statues", {})
        entry["passes"] = bool(entry["warrior"] and entry["warrior"]["passes"] and statues.get("held_recall") is not None
                               and statues["held_recall"] >= GATE["held_out_recall"])
        nonlocal summary
        summary = [s for s in summary if s["label"] != label] + [entry]
        summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        log(f"exam {label}: val loss {entry['val']['loss']}, held-out weapons {statues.get('held_recall')}, "
            f"warrior sword {entry['warrior'] and entry['warrior']['sword_recall']}, body called rigid "
            f"{entry['warrior'] and entry['warrior']['body_false_rigid']}; gate {'passes' if entry['passes'] else 'not yet'}")
        return entry

    selection_path = run / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8")) if resume and selection_path.exists() else []

    def keep_for_selection(result: dict) -> None:
        """Every validation step leaves its weights and both validation errors, so the rule can be applied afterwards."""
        nonlocal selection
        (run / "select").mkdir(exist_ok=True)
        name = f"step_{step:07d}.pt"
        torch.save({"model": model.state_dict(), "step": step, "meta": meta, "val": result}, run / "select" / name)
        selection = [e for e in selection if e["step"] != step] + [{"step": step, "file": f"select/{name}", "val": result}]
        selection_path.write_text(json.dumps(selection, indent=1), encoding="utf-8")
        chosen = select_checkpoint(selection)
        if chosen is not None:
            shutil.copyfile(run / chosen["file"], run / "selected.pt")
        statues = result.get("statues", {})
        log(f"step {step} held-out weapons {statues.get('held_recall')}, body called rigid {statues.get('body_false_rigid')}; "
            f"selected {chosen['step'] if chosen else 'none qualifies'}")

    pin = fused
    prefetcher = Prefetcher(train_set, batch_size, rng, pin=pin)
    hold = PowerHold(power_target_w) if power_target_w and fused else None
    pause_ms = 0.0
    window_started, window_step = time.monotonic(), step
    running = torch.zeros((), device=device)
    try:
        while step < steps:
            if pause_file is not None and Path(pause_file).exists():
                save("paused")
                keep_awake(False)
                log(f"paused at step {step} ({pause_file}); resume continues from here")
                return {"paused": True, "steps": step}
            if step % 50 == 0:
                _wait_if_paused(run, log, min_free_gib=min_free_gib if fused else 0.0, device=device)
            host, rng_state = prefetcher.next()
            batch = {k: v.to(device, non_blocking=True) for k, v in host.items()}
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(step, steps, lr, warmup_steps, schedule)
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=fused):
                output = forward(batch["points"], batch["normals"], batch["centres"])
            loss, terms = batch_loss(output, batch, queries, class_power=class_power, class_cap=class_cap)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.detach()
            step += 1
            if hold is not None and step % 10 == 0:
                pause_ms = hold.update(gpu_power_mean(60.0)) if step % 50 == 0 else hold.pause_ms
                if pause_ms:
                    torch.cuda.synchronize()
                    time.sleep(10 * pause_ms / 1000)
            if step % log_every == 0:
                seconds = (time.monotonic() - window_started) / max(step - window_step, 1)
                parts = " ".join(f"{k} {float(v.detach()):.3f}" for k, v in terms.items())
                log(f"step {step} loss {float(running) / log_every:.4f} ({parts}) {seconds:.3f} s/step"
                    + (f", hold {pause_ms:.0f} ms" if hold is not None else ""))
                running.zero_()
                window_started, window_step = time.monotonic(), step
            if step % val_every == 0 or step == steps:
                result = evaluate(model, val_set, device)
                if result["loss"] < best:
                    best = result["loss"]
                    torch.save({"model": model.state_dict(), "step": step, "meta": meta, "val": result}, run / "best.pt")
                log(f"step {step} validation loss {result['loss']}{' (best)' if best == result['loss'] else ''}")
                keep_for_selection(result)
                save()
            if step % exam_every == 0 or step == steps:
                exam(f"step_{step:07d}")
    finally:
        prefetcher.close()
    if (run / "best.pt").exists():
        final = copy.deepcopy(model.state_dict())
        model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
        best_exam = exam("best")
        model.load_state_dict(final)
    else:
        best_exam = None
    selected = select_checkpoint(selection)
    selected_exam = None
    if selected is not None:
        final = copy.deepcopy(model.state_dict())
        model.load_state_dict(torch.load(run / "selected.pt", map_location=device, weights_only=False)["model"])
        step, last = selected["step"], step
        selected_exam = exam("selected")
        step = last
        model.load_state_dict(final)
    keep_awake(False)
    return {"paused": False, "steps": step, "best_loss": best, "best_exam": best_exam, "summary": summary,
            "selected_step": selected["step"] if selected else None, "selected_exam": selected_exam}


def write_report(run: Path, result: dict, spec: dict) -> Path:
    lines = [f"# {spec['milestone']}: {spec['what']}", "", f"Finished {time.strftime('%Y-%m-%d %H:%M')}; {result['steps']} steps; "
             f"best validation loss {result['best_loss']:.4f}.", "",
             f"Gate: warrior sword recall ≥ {GATE['sword_recall']:.0%} with body called rigid ≤ {GATE['body_false_rigid']:.0%}; "
             f"held-out weapon recall ≥ {GATE['held_out_recall']:.0%} (val statues). Strict recall: called `rigid_held`.", "",
             "| Checkpoint | Val loss | Held-out weapons | Body rigid (statues) | Cape (statues) | Warrior sword | Warrior sword, any rigid | Warrior body rigid | Gate |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for entry in result["summary"]:
        statues, warrior = entry["val"].get("statues", {}), entry["warrior"] or {}
        lines.append(f"| {entry['label']} | {entry['val']['loss']} | {statues.get('held_recall')} | {statues.get('body_false_rigid')} | "
                     f"{statues.get('cloth_recall')} | {warrior.get('sword_recall')} | {warrior.get('held_recall_any_rigid')} | "
                     f"{warrior.get('body_false_rigid')} | {'pass' if entry['passes'] else 'no'} |")
    path = run / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_recipe(spec: dict, args, root: Path) -> int:
    """``go t1-d4``: checks D4 is ready for training, trains, writes REPORT.md; 75 when paused."""
    data = args.dataset or root / spec["dataset"]
    status = json.loads((data / "status.json").read_text(encoding="utf-8")).get("status") if (data / "status.json").exists() else None
    if status != "ready_for_training":
        raise SystemExit(f"{data} is {status!r}, not ready_for_training")
    run = args.run or root / (spec["run"] + ("-smoke" if args.smoke else ""))
    run.mkdir(parents=True, exist_ok=True)
    t = dict(spec["train"])
    if args.smoke:
        t.update(steps=60, val_every=30, exam_every=60, limit=32, warmup=10, log_every=10)
    if args.steps:
        t["steps"] = args.steps

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with (run / "train.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(f"{spec['milestone']} {args.recipe}: {spec['what']}; data {data}; run {run}")
    result = train(data, run, steps=t["steps"], batch_size=t["batch"], lr=t["lr"], warmup_steps=t["warmup"],
                   schedule=t["schedule"], points=t.get("points", 4096), device=args.device, resume=args.resume,
                   seed=getattr(args, "seed", 0), degrade=bool(getattr(args, "degrade", False)),
                   merge_mounted=bool(t.get("merge_mounted", False)), warrior_samples=int(t.get("warrior_samples", 1)),
                   augment=bool(t.get("augment", False)), reposed=bool(t.get("reposed", False)),
                   log_every=t.get("log_every", 100), val_every=t.get("val_every", 2000), exam_every=t.get("exam_every", 5000),
                   pause_file=args.pause_file, power_target_w=args.power_target, limit=t.get("limit"),
                   compile_model=bool(t.get("compile")) or bool(getattr(args, "compile", False)),
                   class_power=t.get("class_power", 1.0), class_cap=t.get("class_cap", 20.0), log=log)
    if result["paused"]:
        return 75
    log(f"done: {write_report(run, result, spec)}")
    return 0
