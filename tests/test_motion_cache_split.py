"""The motion cache must not normalize against held-out skeletons."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.data import WindowDataset, _held_out_skeletons, compute_stats  # noqa: E402


def test_statistics_use_the_same_training_skeletons_as_dataset(tmp_path):
    keys = [f"skeleton-{i:02}" for i in range(20)]
    index = {"skeletons": {k: {"file": f"{k}.npz"} for k in keys}, "clips": []}
    held = _held_out_skeletons(index, 0.05, 0)
    for key in keys:
        value = 1000.0 if key in held else 2.0
        clip = f"{key}.npy"
        np.save(tmp_path / clip, np.full((60, 2, 12), value, dtype=np.float32))
        np.savez(tmp_path / f"{key}.npz", skeleton=np.zeros((2, 17)), graph=np.zeros((2, 2)), names=["a", "b"])
        index["clips"].append({"file": clip, "skeleton": key, "frames": 60, "caption": ""})
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    np.savez(tmp_path / "captions.npz", texts=[""], embeddings=np.zeros((1, 512)))
    np.savez(tmp_path / "joint_names.npz", texts=["a", "b"], embeddings=np.zeros((2, 512)))

    stats = compute_stats(tmp_path)
    train = WindowDataset(tmp_path, split="train")
    test = WindowDataset(tmp_path, split="test")

    assert np.allclose(stats["mean"], 2.0)
    assert stats["sample_count"] == 19
    with np.load(tmp_path / "stats.npz") as saved:
        assert int(saved["split_seed"]) == 0
        assert int(saved["sample_count"]) == 19
    assert set(test.held_out) == held
    assert all(clip["skeleton"] not in held for clip in train.clips)
    assert all(clip["skeleton"] in held for clip in test.clips)
