"""Held-out evaluation of T1 (anatomy model) on records it never trained on.

    python -m forge_motion.eval_t1 --data RECORDS --checkpoint t1_XXXXXXX.pt [--device cuda]

Reports behaviour accuracy and rigid-part recall per point, named-joint presence precision and
recall, and named-joint position error (fraction of the asset's height), against two baselines:
"everything is skin" and "joints at the vocabulary's mean training position".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .t1 import AnatomyDataset, AnatomyModel


@torch.no_grad()
def evaluate(data: Path, checkpoint: Path, device: str = "cuda", limit: int = 200) -> dict:
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    meta = state["meta"]
    model = AnatomyModel(meta["vocabulary"], free_joints=meta["free"]).to(device).eval()
    model.load_state_dict(state["model"])
    test = AnatomyDataset(data, split="test")
    train = AnatomyDataset(data, split="train")
    rng = np.random.default_rng(1)
    # Baseline: mean position of each named joint over (a sample of) training records.
    sums, counts = np.zeros((meta["vocabulary"], 3)), np.zeros(meta["vocabulary"])
    for i in rng.choice(len(train), size=min(400, len(train)), replace=False):
        r = train.__getitem__(int(i), np.random.default_rng(0))
        named = r["joint_vocab"] > 0
        np.add.at(sums, r["joint_vocab"][named], r["joints"][named])
        np.add.at(counts, r["joint_vocab"][named], 1)
    mean_position = sums / np.maximum(counts, 1)[:, None]
    totals = {"points": 0, "correct": 0, "rigid": 0, "rigid_found": 0, "rigid_predicted": 0, "skin_baseline_correct": 0,
              "named": 0, "found": 0, "predicted": 0, "true_positive": 0, "error": [], "baseline_error": []}
    for i in range(min(limit, len(test))):
        r = test.__getitem__(i, np.random.default_rng(i))
        points = torch.as_tensor(r["points"][None], device=device).float()
        normals = torch.as_tensor(r["normals"][None], device=device).float()
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(points, normals)
        behaviour = out["behaviour"][0].float().argmax(-1).cpu().numpy()
        truth = r["behaviour"].astype(int)
        totals["points"] += len(truth)
        totals["correct"] += int((behaviour == truth).sum())
        totals["skin_baseline_correct"] += int((truth == 0).sum())
        rigid = truth > 0
        totals["rigid"] += int(rigid.sum())
        totals["rigid_found"] += int((rigid & (behaviour > 0)).sum())
        totals["rigid_predicted"] += int((behaviour > 0).sum())
        presence = torch.sigmoid(out["presence"][0].float()).cpu().numpy()[:meta["vocabulary"]]
        positions = out["position"][0].float().cpu().numpy()[:meta["vocabulary"]]
        named = {int(v): r["joints"][k] for k, v in enumerate(r["joint_vocab"]) if v > 0}
        predicted = {v for v in range(1, meta["vocabulary"]) if presence[v] > 0.5}
        totals["named"] += len(named)
        totals["predicted"] += len(predicted)
        totals["true_positive"] += len(predicted & set(named))
        for v, position in named.items():
            totals["error"].append(float(np.linalg.norm(positions[v] - position)))
            totals["baseline_error"].append(float(np.linalg.norm(mean_position[v] - position)))
    return {"assets": min(limit, len(test)), "step": int(state["step"]),
            "behaviour_accuracy": totals["correct"] / totals["points"],
            "behaviour_accuracy_all_skin_baseline": totals["skin_baseline_correct"] / totals["points"],
            "rigid_recall": totals["rigid_found"] / max(totals["rigid"], 1),
            "rigid_precision": totals["rigid_found"] / max(totals["rigid_predicted"], 1),
            "named_joint_recall": totals["true_positive"] / max(totals["named"], 1),
            "named_joint_precision": totals["true_positive"] / max(totals["predicted"], 1),
            "named_joint_error_heights": float(np.median(totals["error"])) if totals["error"] else None,
            "named_joint_error_mean_position_baseline": float(np.median(totals["baseline_error"])) if totals["baseline_error"] else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.checkpoint, args.device, args.limit), indent=1))


if __name__ == "__main__":
    main()
