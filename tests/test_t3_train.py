"""T3's trainer on a tiny fabricated cache (needs torch; CPU, seconds): seed, pause, resume (plan P5.3, 19 December)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import t3_d3  # noqa: E402
from forge_motion.features import SKELETON_CHANNELS  # noqa: E402

JOINTS = 5


def _cache(root: Path) -> Path:
    rng = np.random.default_rng(0)
    skeleton = rng.random((JOINTS, len(SKELETON_CHANNELS) if not isinstance(SKELETON_CHANNELS, int) else SKELETON_CHANNELS))
    skeleton[:, 6] = np.arange(JOINTS)                                              # depth: the root is row 0
    graph = np.abs(np.subtract.outer(np.arange(JOINTS), np.arange(JOINTS)))
    np.savez(root / "skel_a.npz", skeleton=skeleton.astype(np.float32), graph=graph.astype(np.int16),
             names=np.array([f"joint {j}" for j in range(JOINTS)]), spec_json=np.array("{}"))
    np.savez(root / "captions.npz", texts=np.array(["a walk"]), embeddings=rng.random((1, 512)).astype(np.float32))
    np.savez(root / "joint_names.npz", texts=np.array([f"joint {j}" for j in range(JOINTS)]),
             embeddings=rng.random((JOINTS, 512)).astype(np.float32))
    np.savez(root / "stats.npz", mean=np.zeros(12), std=np.ones(12))
    items = []
    for split, count in (("train", 24), ("val", 8), ("test", 8)):
        for n in range(count):
            name = f"{split}_{n}"
            kind = "clean" if n % 2 else "pop"
            np.save(root / f"{name}.npy", rng.normal(size=(t3_d3.WINDOW, JOINTS, 12)).astype(np.float16))
            np.savez(root / f"{name}_bad.npz", frames=np.arange(t3_d3.WINDOW) < (10 if kind == "pop" else 0),
                     joints=np.ones(JOINTS, bool))
            items.append({"split": split, "kind": kind, "file": f"{name}.npy", "bad": f"{name}_bad.npz", "skeleton": "a",
                          "caption": "a walk", "row_id": name})
    (root / "index.json").write_text(json.dumps({"items": items, "skeletons": {"a": {"file": "skel_a.npz", "joints": JOINTS}}}),
                                     encoding="utf-8")
    return root


OPTIONS = dict(steps=8, batch_size=4, dim=32, depth=1, heads=2, eval_every=4, device="cpu", log=lambda _: None)


def _weights(run: Path):
    return torch.load(run / "state.pt", weights_only=False)


def test_a_paused_critic_run_ends_with_the_same_weights_as_one_that_never_stopped(tmp_path, monkeypatch) -> None:
    (tmp_path / "cache").mkdir()
    cache, pause = _cache(tmp_path / "cache"), tmp_path / "PAUSE"
    t3_d3.train(cache, tmp_path / "whole", seed=1, **OPTIONS)
    real, calls = t3_d3.Batches.next, []

    def next_then_pause(self):
        calls.append(1)
        if len(calls) == 3:
            pause.write_text("", encoding="utf-8")
        return real(self)

    monkeypatch.setattr(t3_d3.Batches, "next", next_then_pause)
    stopped = t3_d3.train(cache, tmp_path / "parts", seed=1, pause_file=pause, **OPTIONS)
    assert stopped == {"paused": True, "step": 3}
    pause.unlink()
    monkeypatch.setattr(t3_d3.Batches, "next", real)
    t3_d3.train(cache, tmp_path / "parts", seed=1, pause_file=pause, resume=True, **OPTIONS)
    whole, parts = _weights(tmp_path / "whole"), _weights(tmp_path / "parts")
    assert whole["step"] == parts["step"] == 8
    for group in ("model", "ema"):
        for key, value in whole[group].items():
            assert torch.equal(value, parts[group][key]), (group, key)
    saved = torch.load(tmp_path / "parts" / "latest.pt", weights_only=True)
    assert saved["step"] == 8 and saved["meta"]["seed"] == 1 and set(saved) == {"ema", "meta", "step"}


def test_the_critic_seed_changes_the_run_and_a_resume_refuses_other_settings(tmp_path) -> None:
    (tmp_path / "cache").mkdir()
    cache = _cache(tmp_path / "cache")
    t3_d3.train(cache, tmp_path / "zero", seed=0, **OPTIONS)
    t3_d3.train(cache, tmp_path / "one", seed=1, **OPTIONS)
    zero, one = _weights(tmp_path / "zero"), _weights(tmp_path / "one")
    assert any(not torch.equal(value, one["model"][key]) for key, value in zero["model"].items())
    with pytest.raises(ValueError, match="other settings"):
        t3_d3.train(cache, tmp_path / "zero", seed=1, resume=True, **OPTIONS)
