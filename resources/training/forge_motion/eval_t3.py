"""Held-out evaluation of T3 (the critic): clean vs corrupted clips on skeletons it never trained on.

    python -m forge_motion.eval_t3 --cache CACHE --run RUN [--device cuda] [--limit 600]

Reports clip-level ROC AUC (bad = positive) overall and per corruption kind, and frame-level AUC for
locating the bad frames. Only items whose skeleton is in the held-out split are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import WindowDataset
from .model import Critic
from .train import CorruptionDataset, _to_device, collate_corruptions


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives, negatives = scores[labels > 0.5], scores[labels <= 0.5]
    if not len(positives) or not len(negatives):
        return float("nan")
    negatives = np.sort(negatives)
    # A positive beats every lower negative and shares credit with each tied negative.
    lower = np.searchsorted(negatives, positives, side="left")
    lower_or_equal = np.searchsorted(negatives, positives, side="right")
    return float((lower + lower_or_equal).mean() / (2 * len(negatives)))


@torch.no_grad()
def evaluate(cache: Path, run: Path, device: str = "cuda", limit: int = 600) -> dict:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    checkpoint = sorted(run.glob("ema_*.pt"))[-1]
    model = Critic(dim=meta["dim"], depth=meta["depth"], heads=meta["heads"]).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["ema"])
    dataset = CorruptionDataset(cache, split=None)
    if any("split" in item for item in dataset.items):
        held = {item["skeleton"] for item in dataset.items if item.get("split") in ("val", "test")}
        picks = [i for i, item in enumerate(dataset.items) if item.get("split") in ("val", "test")][:limit]
    else:
        held = set(WindowDataset(cache, split="test").held_out)
        picks = [i for i, item in enumerate(dataset.items) if item["skeleton"] in held][:limit]
    clip_scores, clip_labels, kinds, frame_scores, frame_labels = [], [], [], [], []
    for start in range(0, len(picks), 16):
        items = [dataset.__getitem__(i, np.random.default_rng(i)) for i in picks[start:start + 16]]
        batch = _to_device(collate_corruptions(items), device)
        logits, pooled = model(batch)
        clip_scores += pooled.float().cpu().tolist()
        clip_labels += batch["clip_bad"].cpu().tolist()
        kinds += [dataset.items[i]["kind"] for i in picks[start:start + 16]]
        weight = (batch["joint_mask"][:, None, :] * batch["frame_mask"][:, :, None]).bool()
        frame_scores += logits.float().masked_fill(~weight, -1e9).amax(dim=2).cpu().numpy().ravel().tolist()
        frame_labels += batch["bad"].amax(dim=2).cpu().numpy().ravel().tolist()
    clip_scores, clip_labels = np.asarray(clip_scores), np.asarray(clip_labels)
    per_kind = {}
    for kind in sorted(set(kinds) - {"clean"}):
        mask = np.array([k in {kind, "clean"} for k in kinds])
        per_kind[kind] = round(auc(clip_scores[mask], clip_labels[mask]), 3)
    return {"checkpoint": checkpoint.name, "held_out_items": len(picks), "held_out_skeletons": len(held),
            "clip_auc": round(auc(clip_scores, clip_labels), 3), "clip_auc_by_kind": per_kind,
            "frame_auc": round(auc(np.asarray(frame_scores), np.asarray(frame_labels)), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=600)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.cache, args.run, args.device, args.limit), indent=1))


if __name__ == "__main__":
    main()
