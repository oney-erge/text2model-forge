"""T1, the anatomy model: any mesh's surface points in; parts, behaviour, skeleton and skin weights out.

Architecture (plan §4 T1):

* Patch encoder: farthest-point sampling picks M centres, each groups its k nearest points; a small
  PointNet embeds every patch (relative xyz + normal).
* Transformer encoder over the patches.
* Per-point features: inverse-distance interpolation of patch features back to the points.
* Heads: behaviour class per point; a part embedding per point (discriminative loss: same part
  close, different parts apart); joint queries (one learnable query per vocabulary name plus K
  free queries) decoded by cross-attention into presence, position and a parent pointer; skin
  weights as a softmax over the decoded joints of point-to-joint attention.

Losses: cross-entropy (behaviour), discriminative (parts), presence BCE + L1 position for named
joints, greedy-matched L1 for the free set, parent cross-entropy, KL for weights. Training data:
``text2model_forge.learn.anatomy_data`` records. Licence of weights follows the data (research).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BEHAVIOURS = 9


def farthest_point_sample(points: torch.Tensor, count: int) -> torch.Tensor:
    """(B, N, 3) -> (B, count) indices."""
    b, n, _ = points.shape
    chosen = torch.zeros(b, count, dtype=torch.long, device=points.device)
    distance = torch.full((b, n), float("inf"), device=points.device)
    farthest = torch.randint(0, n, (b,), device=points.device)
    batch = torch.arange(b, device=points.device)
    for i in range(count):
        chosen[:, i] = farthest
        centre = points[batch, farthest][:, None, :]
        distance = torch.minimum(distance, ((points - centre) ** 2).sum(-1))
        farthest = distance.argmax(-1)
    return chosen


def gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """values (B, N, C), index (B, ...) -> (B, ..., C)."""
    b = values.shape[0]
    flat = index.reshape(b, -1)
    out = torch.gather(values, 1, flat[..., None].expand(-1, -1, values.shape[-1]))
    return out.reshape(*index.shape, values.shape[-1])


class PatchEncoder(nn.Module):
    def __init__(self, dim: int, patches: int = 512, k: int = 32):
        super().__init__()
        self.patches, self.k = patches, k
        self.mlp = nn.Sequential(nn.Linear(6, 128), nn.GELU(), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, dim))
        self.position = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, dim))

    def forward(self, points: torch.Tensor, normals: torch.Tensor, centres_index: torch.Tensor | None = None):
        if centres_index is None:                       # training passes them precomputed (t1_d4: a 512-step loop)
            centres_index = farthest_point_sample(points, self.patches)
        centres = gather(points, centres_index)                               # (B, M, 3)
        distance = torch.cdist(centres, points)                               # (B, M, N)
        knn = distance.topk(self.k, largest=False).indices                    # (B, M, k)
        local = gather(points, knn) - centres[:, :, None]
        feature = torch.cat([local, gather(normals, knn)], dim=-1)
        tokens = self.mlp(feature).max(dim=2).values + self.position(centres)
        return tokens, centres


class AnatomyModel(nn.Module):
    def __init__(self, vocabulary: int, *, dim: int = 384, depth: int = 8, heads: int = 6, free_joints: int = 64,
                 patches: int = 512):
        super().__init__()
        self.encoder = PatchEncoder(dim, patches)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.point_mlp = nn.Sequential(nn.Linear(dim + 6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.behaviour = nn.Linear(dim, BEHAVIOURS)
        self.part = nn.Linear(dim, 32)
        self.vocabulary = vocabulary
        self.queries = nn.Parameter(torch.randn(vocabulary + free_joints, dim) * 0.02)
        decoder = nn.TransformerDecoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder, 4)
        self.presence = nn.Linear(dim, 1)
        self.position = nn.Linear(dim, 3)
        self.parent_query = nn.Linear(dim, dim)
        self.parent_key = nn.Linear(dim, dim)
        self.root = nn.Parameter(torch.zeros(dim))
        self.weight_point = nn.Linear(dim, dim)
        self.weight_joint = nn.Linear(dim, dim)

    def forward(self, points: torch.Tensor, normals: torch.Tensor, centres_index: torch.Tensor | None = None) -> dict:
        tokens, centres = self.encoder(points, normals, centres_index)
        tokens = self.transformer(tokens)
        distance = torch.cdist(points, centres)                               # (B, N, M)
        near = distance.topk(3, largest=False)
        weight = 1.0 / (near.values + 1e-6)
        weight = weight / weight.sum(-1, keepdim=True)
        interpolated = (gather(tokens, near.indices) * weight[..., None]).sum(2)
        point_features = self.point_mlp(torch.cat([interpolated, points, normals], dim=-1))
        b = points.shape[0]
        queries = self.decoder(self.queries[None].expand(b, -1, -1), tokens)
        keys = torch.cat([self.root[None, None].expand(b, 1, -1), self.parent_key(queries)], dim=1)
        parent_logits = torch.einsum("bqd,bkd->bqk", self.parent_query(queries), keys) / math.sqrt(queries.shape[-1])
        weight_logits = torch.einsum("bnd,bjd->bnj", self.weight_point(point_features), self.weight_joint(queries)) / math.sqrt(queries.shape[-1])
        return {"behaviour": self.behaviour(point_features), "part": self.part(point_features),
                "presence": self.presence(queries).squeeze(-1), "position": self.position(queries),
                "parent": parent_logits, "weights": weight_logits}


def discriminative_loss(embedding: torch.Tensor, part: torch.Tensor, *, pull: float = 0.1, push: float = 1.0) -> torch.Tensor:
    losses = []
    for e, p in zip(embedding, part):
        ids = p.unique()
        if len(ids) < 2:
            continue
        means = torch.stack([e[p == i].mean(0) for i in ids])
        variance = torch.stack([F.relu((e[p == i] - means[k]).norm(dim=-1) - pull).pow(2).mean() for k, i in enumerate(ids)]).mean()
        gaps = torch.cdist(means, means) + torch.eye(len(ids), device=e.device) * 2 * push
        distance = F.relu(2 * push - gaps).pow(2).mean()
        losses.append(variance + distance)
    return torch.stack(losses).mean() if losses else embedding.sum() * 0


def assign_targets(record: dict, vocabulary: int, free: int) -> dict:
    """Map a record's joints onto query slots: named joints to their vocabulary slot, the rest greedily to free slots."""
    joints = record["joints"]
    vocab = record["joint_vocab"]
    slots = -np.ones(len(joints), dtype=np.int64)
    used = set()
    for j, v in enumerate(vocab):
        if v > 0 and v not in used:
            slots[j] = int(v)
            used.add(int(v))
    free_slot = vocabulary
    for j in range(len(joints)):
        if slots[j] < 0 and free_slot < vocabulary + free:
            slots[j] = free_slot
            free_slot += 1
    return {"slots": slots}


class AnatomyDataset:
    def __init__(self, root: Path, *, split: str = "train", holdout: float = 0.05, points: int = 4096, seed: int = 0):
        self.root = Path(root)
        index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        records = index["records"]
        rng = np.random.default_rng(seed)
        held = set(rng.choice(len(records), size=max(1, int(len(records) * holdout)), replace=False).tolist())
        self.records = [r for i, r in enumerate(records) if (i in held) == (split == "test")]
        self.vocabulary = len(index["vocabulary"])
        self.points = points

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int, rng: np.random.Generator) -> dict:
        with np.load(self.root / self.records[i]["file"], allow_pickle=False) as data:
            record = {k: data[k] for k in data.files}
        pick = rng.choice(len(record["points"]), size=self.points, replace=len(record["points"]) < self.points)
        angle = rng.uniform(0, 2 * np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]], np.float32)
        record.update(points=record["points"][pick] @ rotation.T, normals=record["normals"][pick].astype(np.float32) @ rotation.T,
                      part=record["part"][pick], behaviour=record["behaviour"][pick],
                      weight_index=record["weight_index"][pick], weight_value=record["weight_value"][pick],
                      joints=record["joints"] @ rotation.T)
        return record


def t1_loss(output: dict, batch: list[dict], vocabulary: int, free: int) -> tuple[torch.Tensor, dict]:
    device = output["behaviour"].device
    behaviour = torch.as_tensor(np.stack([r["behaviour"] for r in batch]), device=device).long()
    part = torch.as_tensor(np.stack([r["part"] for r in batch]), device=device).long()
    # Rigid and cloth points are a small minority; weight classes by inverse frequency in the batch
    # (capped), or the model learns "everything is skin" (held-out rigid recall was 0 at step 2000).
    counts = torch.bincount(behaviour.reshape(-1), minlength=BEHAVIOURS).float()
    class_weight = (counts.sum() / counts.clamp(min=1) / BEHAVIOURS).clamp(max=20.0)
    class_weight = torch.where(counts > 0, class_weight, torch.zeros_like(class_weight))
    terms = {"behaviour": F.cross_entropy(output["behaviour"].reshape(-1, BEHAVIOURS).float(), behaviour.reshape(-1),
                                          weight=class_weight),
             "part": discriminative_loss(output["part"].float(), part)}
    presence, position, parent, weights = [], [], [], []
    queries = vocabulary + free
    for b, record in enumerate(batch):
        slots = assign_targets(record, vocabulary, free)["slots"]
        target = torch.zeros(queries, device=device)
        valid = slots >= 0
        target[torch.as_tensor(slots[valid], device=device)] = 1.0
        presence.append(F.binary_cross_entropy_with_logits(output["presence"][b].float(), target))
        joints = torch.as_tensor(record["joints"], device=device).float()
        slot_t = torch.as_tensor(slots, device=device)
        position.append(F.l1_loss(output["position"][b][slot_t[valid]].float(), joints[torch.as_tensor(valid, device=device)]))
        parents = record["parents"].astype(np.int64)
        parent_slot = np.where(parents >= 0, slots[np.maximum(parents, 0)] + 1, 0)   # 0 = root key
        ok = valid & (parent_slot >= 0)
        parent.append(F.cross_entropy(output["parent"][b][slot_t[ok]].float(), torch.as_tensor(parent_slot[ok], device=device)))
        index = torch.as_tensor(slots[record["weight_index"].astype(np.int64)], device=device)
        value = torch.as_tensor(record["weight_value"], device=device).float() * (index >= 0)
        logits = output["weights"][b].float()
        mask = torch.full((queries,), -1e4, device=device)
        mask[torch.as_tensor(slots[valid], device=device)] = 0.0
        log_prob = F.log_softmax(logits + mask, dim=-1)
        weights.append(-(value * torch.gather(log_prob, 1, index.clamp(min=0))).sum(-1).mean())
    terms.update(presence=torch.stack(presence).mean(), position=torch.stack(position).mean() * 10,
                 parent=torch.stack(parent).mean(), weights=torch.stack(weights).mean())
    return sum(terms.values()), {k: float(v.detach()) for k, v in terms.items()}


def train_t1(root: Path, run: Path, *, steps: int = 60000, batch_size: int = 8, lr: float = 2e-4, device: str = "cuda",
             free: int = 64, save_every: int = 2000, min_free_gib: float = 12.0) -> None:
    from .train import _wait_if_paused

    run.mkdir(parents=True, exist_ok=True)
    dataset = AnatomyDataset(root)
    model = AnatomyModel(dataset.vocabulary, free_joints=free).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    log = (run / "train.log").open("a", encoding="utf-8")
    rng = np.random.default_rng(0)
    meta = {"kind": "t1", "vocabulary": dataset.vocabulary, "free": free, "parameters": sum(p.numel() for p in model.parameters()),
            "data": str(root), "licence": "research (Articulation-XL2.0 annotations CC-BY-4.0; meshes per Objaverse-XL object)"}
    (run / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    started = time.monotonic()
    for step in range(1, steps + 1):
        if step % 50 == 1:
            _wait_if_paused(run, lambda m: log.write(m + "\n"), min_free_gib=min_free_gib, device=device)
        batch = [dataset.__getitem__(int(i), rng) for i in rng.choice(len(dataset), batch_size)]
        points = torch.as_tensor(np.stack([r["points"] for r in batch]), device=device).float()
        normals = torch.as_tensor(np.stack([r["normals"] for r in batch]), device=device).float()
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            output = model(points, normals)
        loss, terms = t1_loss(output, batch, dataset.vocabulary, free)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            log.write(f"step {step} loss {loss.item():.4f} {json.dumps({k: round(v, 4) for k, v in terms.items()})} "
                      f"{(time.monotonic() - started) / step:.3f} s/step\n")
            log.flush()
        if step % save_every == 0 or step == steps:
            torch.save({"model": model.state_dict(), "step": step, "meta": meta}, run / f"t1_{step:07d}.pt")
