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


def _swap_cache(root: Path) -> Path:
    """The tiny cache with one caption swap in each split, as ``balance_captions`` writes them."""
    cache = _cache(root)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        clean = next(i for i in index["items"] if i["split"] == split and i["kind"] == "clean")
        index["items"].append({**clean, "kind": "text_mismatch", "row_id": clean["row_id"] + "__caption_swap",
                               "match_file": clean["file"]})
    (cache / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return cache


def test_a_wrong_caption_is_a_clean_motion_for_the_physical_output_and_damage_says_nothing_about_the_caption(tmp_path) -> None:
    data = t3_d3.D3Dataset(_swap_cache(tmp_path), "train")
    by_kind = {item["kind"]: data[n] for n, item in enumerate(data.items)}
    swap, pop, clean = by_kind["text_mismatch"], by_kind["pop"], by_kind["clean"]
    assert swap["bad"].all() and not swap["bad_physical"].any()                    # one output: bad everywhere; two: clean motion
    assert (swap["physical_bad"], swap["caption_bad"], swap["caption_known"]) == (0.0, 1.0, 1.0)
    assert (pop["physical_bad"], pop["caption_known"]) == (1.0, 0.0) and pop["bad_physical"].any()
    assert (clean["physical_bad"], clean["caption_bad"], clean["caption_known"]) == (0.0, 0.0, 1.0)
    batch = t3_d3.collate([swap, pop, clean])
    assert batch["bad_physical"].shape == batch["bad"].shape and batch["caption_known"].tolist() == [1.0, 0.0, 1.0]


def test_the_two_output_critic_scores_each_reason_apart_and_calls_a_clip_bad_for_either(tmp_path) -> None:
    from forge_motion.model import Critic
    from forge_motion.train import _to_device

    data = t3_d3.D3Dataset(_swap_cache(tmp_path), "train")
    batch = _to_device(t3_d3.collate([data[0], data[1]]), "cpu")
    torch.manual_seed(0)
    two = Critic(dim=32, depth=1, heads=2, use_text=True, two_outputs=True)
    torch.nn.init.normal_(two.net.output.weight, std=1.0)
    dense, physical, caption = two.parts(batch)
    assert dense.shape == batch["bad"].shape and not torch.allclose(physical, caption)
    _, clip = two(batch)
    either = 1 - (1 - torch.sigmoid(physical)) * (1 - torch.sigmoid(caption))
    assert torch.allclose(torch.sigmoid(clip), either, atol=1e-5)
    one = Critic(dim=32, depth=1, heads=2, use_text=True)
    _, physical, caption = one.parts(batch)
    assert torch.equal(physical, caption) and torch.equal(one(batch)[1], physical)       # one output: unchanged


def test_a_two_output_run_trains_resumes_exactly_and_is_scored_on_both_outputs(tmp_path, monkeypatch) -> None:
    (tmp_path / "cache").mkdir()
    cache, pause = _swap_cache(tmp_path / "cache"), tmp_path / "PAUSE"
    t3_d3.train(cache, tmp_path / "whole", seed=1, two_outputs=True, **OPTIONS)
    real, calls = t3_d3.Batches.next, []

    def next_then_pause(self):
        calls.append(1)
        if len(calls) == 3:
            pause.write_text("", encoding="utf-8")
        return real(self)

    monkeypatch.setattr(t3_d3.Batches, "next", next_then_pause)
    assert t3_d3.train(cache, tmp_path / "parts", seed=1, two_outputs=True, pause_file=pause, **OPTIONS)["paused"]
    pause.unlink()
    monkeypatch.setattr(t3_d3.Batches, "next", real)
    t3_d3.train(cache, tmp_path / "parts", seed=1, two_outputs=True, pause_file=pause, resume=True, **OPTIONS)
    whole, parts = _weights(tmp_path / "whole"), _weights(tmp_path / "parts")
    for key, value in whole["model"].items():                                # the caption dropout draws resume too
        assert torch.equal(value, parts["model"][key]), key
    assert whole["model"]["net.output.weight"].shape[0] == 2
    monkeypatch.setattr(t3_d3, "REAL_MOCAP", {None})                         # the tiny cache names no source
    result = t3_d3.evaluate(cache, tmp_path / "whole", device="cpu")
    assert result["outputs"] == 2 and result["caption_pairs"]["clips"] == 1
    assert 0.0 <= result["physical_auroc"] <= 1.0 and "physical_auroc_without_caption" in result
    with pytest.raises(ValueError, match="other settings"):                  # a one-output resume of this run is refused
        t3_d3.train(cache, tmp_path / "whole", seed=1, resume=True, **OPTIONS)


def test_two_output_training_reads_some_items_without_their_caption_and_skips_their_caption_loss(tmp_path, monkeypatch) -> None:
    from forge_motion.model import Critic

    (tmp_path / "cache").mkdir()
    cache = _swap_cache(tmp_path / "cache")
    seen, real = [], Critic.parts

    def spy(self, batch):
        if self.training:
            seen.append((batch["has_text"].clone(), batch["caption_known"].clone()))
        return real(self, batch)

    monkeypatch.setattr(Critic, "parts", spy)
    monkeypatch.setattr(t3_d3, "TEXT_DROPOUT", 1.0)
    t3_d3.train(cache, tmp_path / "blind", two_outputs=True, **{**OPTIONS, "steps": 2, "eval_every": 2})
    assert all(not text.any() and not known.any() for text, known in seen)
    seen.clear()
    monkeypatch.setattr(t3_d3, "TEXT_DROPOUT", 0.0)
    t3_d3.train(cache, tmp_path / "read", two_outputs=True, **{**OPTIONS, "steps": 2, "eval_every": 2})
    assert all(text.all() for text, _ in seen) and any(known.any() for _, known in seen)
