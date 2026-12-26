"""The performance pass of 15 December changes what training costs, never what it computes (needs torch; CPU only)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from motion_v2_support import TOKENS, spider, write_cache

torch = pytest.importorskip("torch")

from forge_motion import data as D  # noqa: E402
from forge_motion.model import FlowT2  # noqa: E402
from forge_motion.train import _to_device, validation_loss, validation_sample  # noqa: E402

CLIPS = [{"split": split, "caption": f"{family} moves {n}", "family": family} for split in ("train", "val")
         for n, family in enumerate(("humanoid", "bird", "bird", "bird", "serpent", "bird"))]


@pytest.fixture()
def cache(tmp_path):
    path = write_cache(tmp_path / "cache", parents=spider(4, 2, 1), clips=CLIPS)
    D.compute_stats(path, window=12)
    return path


def wake(model: FlowT2) -> FlowT2:
    for name, parameter in model.named_parameters():
        if any(w in name for w in ("modulation", "output", "final_mod", "loop_flag")):
            torch.nn.init.normal_(parameter, std=0.1)
    return model


def test_trimmed_batch_gives_the_same_loss_and_gradients(cache):
    dataset = D.WindowDataset(cache, split="train", v2=True, contacts=False)
    rng = np.random.default_rng(0)
    batch = D.collate([dataset.__getitem__(i, rng) for i in range(4)])
    # Prompts padded far past the longest one, as the real cache pads to its longest prompt of all.
    pad = 24
    batch["text_tokens"] = np.concatenate([batch["text_tokens"], np.ones((4, pad, 512), np.float32)], axis=1)
    batch["text_token_mask"] = np.concatenate([batch["text_token_mask"], np.zeros((4, pad), np.float32)], axis=1)
    lean = D.trim(batch)
    assert lean["whole"] is True and lean["text_tokens"].shape[1] == 8 < batch["text_tokens"].shape[1] == TOKENS + pad
    torch.manual_seed(0)
    model = wake(FlowT2(dim=32, depth=2, heads=2, v2=True))

    def measure(b):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(5)
        loss = model.loss(_to_device(b, "cpu"), root_loss_weight=0.35)
        loss.backward()
        return float(loss), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    full, full_gradient = measure(batch)
    small, small_gradient = measure(lean)
    assert small == pytest.approx(full, rel=1e-6)
    assert torch.allclose(small_gradient, full_gradient, rtol=1e-4, atol=1e-6)


def test_a_padded_window_keeps_its_mask():
    batch = {"frame_mask": np.array([[1.0, 1.0, 0.0]]), "x": np.zeros((1, 3, 1, 12))}
    assert D.trim(batch)["whole"] is False


def test_packed_windows_are_the_files_exactly(cache):
    before = D.WindowDataset(cache, split="train", v2=True)
    wanted = [before.__getitem__(i, np.random.default_rng(i))["x"] for i in range(len(before))]
    D.pack_windows(cache)
    after = D.WindowDataset(cache, split="train", v2=True)
    assert after._packed is not None
    for i, x in enumerate(wanted):
        assert np.array_equal(after.__getitem__(i, np.random.default_rng(i))["x"], x)


def test_a_pack_of_another_index_is_ignored(cache):
    D.pack_windows(cache)
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    index["clips"] = index["clips"][1:]
    (cache / "index.json").write_text(json.dumps(index), encoding="utf-8")
    assert D.WindowDataset(cache, split="train", v2=True)._packed is None


def test_validation_sample_spreads_over_families(cache):
    dataset = D.WindowDataset(cache, split="val", v2=True)
    picks = validation_sample(dataset, 3)
    assert sorted(dataset.clips[i]["family"] for i in picks) == ["bird", "humanoid", "serpent"]
    assert np.array_equal(picks, validation_sample(dataset, 3)) and validation_sample(dataset, 0) is None
    model = wake(FlowT2(dim=32, depth=1, heads=2, v2=True)).eval()
    assert validation_loss(model, dataset, "cpu", picks=picks) == validation_loss(model, dataset, "cpu", picks=picks)


def _cells():
    """Two performances of a fall, 100 of a walk, and 50 clips of one spider eating."""
    clip = lambda family, action, n: {"family": family, "action": action, "caption": "x", "performance_id": f"{action}{n}"}  # noqa: E731
    clips = [clip("humanoid", "fall", n) for n in range(2)] + [clip("humanoid", "walk_backward", n) for n in range(100)]
    clips += [{**clip("arthropod", "eat", 0)} for _ in range(50)]
    sizes = {"fall": 2, "walk_backward": 100, "eat": 50}
    return [{**c, "sampling_weight": 1 / sizes[c["action"]]} for c in clips]


def test_cells_are_drawn_by_their_variety_and_people_get_their_share():
    from forge_motion.train import balanced_probabilities

    clips = _cells()
    share = lambda p, action: sum(x for x, c in zip(p, clips) if c["action"] == action)  # noqa: E731
    equal = balanced_probabilities(clips)
    assert share(equal, "fall") == pytest.approx(1 / 3) and share(equal, "eat") == pytest.approx(1 / 3)
    varied = balanced_probabilities(clips, cell_power=0.5)
    assert share(varied, "walk_backward") / share(varied, "fall") == pytest.approx((100 / 2) ** 0.5)
    assert share(varied, "eat") / share(varied, "fall") == pytest.approx((1 / 2) ** 0.5)      # fifty clips, one performance
    people = balanced_probabilities(clips, cell_power=0.5, people_share=0.6)
    assert share(people, "eat") == pytest.approx(0.4) and people.sum() == pytest.approx(1.0)
    more = balanced_probabilities(clips, cell_power=0.5, people_share=0.6, show_more={"fall": 4})
    assert share(more, "fall") / share(more, "walk_backward") == pytest.approx(4 * share(people, "fall") / share(people, "walk_backward"))
    assert share(more, "eat") == pytest.approx(0.4) and more.sum() == pytest.approx(1.0)                    # the creatures lose nothing
    with pytest.raises(ValueError, match="swim"):
        balanced_probabilities(clips, cell_power=0.5, show_more={"swim": 2})
    with pytest.raises(ValueError):
        balanced_probabilities(clips, cell_power=2.0)


def test_the_power_note_survives_the_seconds_before_the_first_reading():
    """A resume logged 36 steps in, before any power sample existed, formatted None and ended the run (17 December)."""
    from forge_motion.train import power_note

    assert power_note(None, 0.0) == " power no reading yet, hold 0 ms"
    assert power_note(456.4, 30.0) == " power 456 W, hold 30 ms"
