"""T2 is told the action beside the sentence (21 December): what a window carries, that it reaches the motion, starts from nothing, is
taken away by the unconditional pass, and is kept with the run (needs torch; CPU only)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from motion_v2_support import spider, write_cache
from test_motion_t2_v2 import B, awake, make_batch, run

torch = pytest.importorskip("torch")

from forge_motion import actions as A  # noqa: E402
from forge_motion.data import WindowDataset, collate, compute_stats  # noqa: E402
from forge_motion.model import FlowT2  # noqa: E402
from forge_motion.portable import MODEL_FIELDS  # noqa: E402
from forge_motion.train import generate_batch, load_generator, train  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    clips = ([{"split": "train", "family": "quadruped", "caption": "a quadruped trots", "action": "trot"} for _ in range(6)]
             + [{"split": "train", "family": "quadruped", "caption": "a quadruped eats", "action": "eat"} for _ in range(6)]
             + [{"split": "val", "family": "quadruped", "caption": "a quadruped trots", "action": "trot"}])
    path = write_cache(tmp_path / "cache", parents=spider(legs=4, segments=2, toes=0), clips=clips)
    index = json.loads((path / "index.json").read_text(encoding="utf-8"))
    for entry, clip in zip(index["clips"], clips):
        entry["action"] = clip["action"]
    (path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr("forge_motion.data.MIN_FAMILY_WINDOWS", 5)
    compute_stats(path, family_root=True)
    return path


def test_a_window_carries_its_action_and_none_when_its_sentence_is_dropped(cache) -> None:
    vocab = A.vocabulary([{"action": "trot"}, {"action": "eat"}, {}])
    assert vocab == ["<none>", "eat", "trot"] and A.index_of(vocab, "eat") == 1 and A.index_of(vocab, "fly") == A.index_of(None, "eat") == 0
    options = dict(window=60, v2=True, actions=vocab)
    try:
        kept = WindowDataset(cache, split="train", text_dropout=0.0, action_dropout=0.0, **options)
    except ValueError:                                                        # the support cache has its own window length
        options["window"] = json.loads((cache / "index.json").read_text(encoding="utf-8"))["window"]
        kept = WindowDataset(cache, split="train", text_dropout=0.0, action_dropout=0.0, **options)
    want = [A.index_of(vocab, c["action"]) for c in kept.clips]
    assert [int(kept.__getitem__(i, np.random.default_rng(0))["action"]) for i in range(len(want))] == want and set(want) == {1, 2}
    assert collate([kept.__getitem__(i, np.random.default_rng(0)) for i in range(3)])["action"].tolist() == want[:3]
    silent = WindowDataset(cache, split="train", text_dropout=1.0, action_dropout=0.0, **options)
    assert {int(silent.__getitem__(i, np.random.default_rng(0))["action"]) for i in range(len(want))} == {0}
    dropped = WindowDataset(cache, split="train", text_dropout=0.0, action_dropout=1.0, **options)
    assert {int(dropped.__getitem__(i, np.random.default_rng(0))["action"]) for i in range(len(want))} == {0}
    assert int(WindowDataset(cache, split="val", text_dropout=0.0, action_dropout=1.0, **options).__getitem__(0, np.random.default_rng(0))["action"]) == 2


def test_the_action_starts_as_nothing_then_reaches_the_motion_and_zero_stays_nothing() -> None:
    torch.manual_seed(0)
    model, batch = awake(FlowT2(dim=32, depth=2, heads=2, v2=True, actions=4)), make_batch()
    def out(action):
        return model.net(batch["x"], torch.full((B,), 0.1), skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"], joint_mask=batch["joint_mask"],
                         frame_mask=batch["frame_mask"], text=batch["text"], has_text=batch["has_text"], action=torch.full((B,), action))
    assert torch.equal(out(0), out(3))                                       # the table starts at zero
    with torch.no_grad():
        model.net.action.weight[1:] = torch.randn(3, 32)
    assert not torch.allclose(out(0), out(3)) and not torch.allclose(out(1), out(3))
    torch.manual_seed(0)
    plain = awake(FlowT2(dim=32, depth=2, heads=2, v2=True))
    assert plain.net.action is None and torch.equal(run(plain, batch), run(model, batch))      # and a model without it is as before


def test_guidance_moves_away_from_no_action_too() -> None:
    model, batch = FlowT2(dim=32, depth=1, heads=2, v2=True, actions=4), {k: v for k, v in make_batch().items() if k not in ("x", "known")}
    seen = []
    model.net.forward = lambda x, t, action, has_text, **_: seen.append((action.tolist(), has_text.tolist())) or torch.zeros_like(x)
    model.sample({**batch, "action": torch.tensor([2, 3])}, steps=1, cfg=3.0, noise=torch.zeros(make_batch()["x"].shape))
    assert seen == [([2, 3], [1.0, 1.0]), ([0, 0], [0.0, 0.0])]


def test_a_run_tuned_from_a_model_without_the_input_begins_as_it_and_keeps_its_list(cache, tmp_path) -> None:
    options = dict(steps=2, batch_size=2, lr=1e-3, save_every=2, resume=False, dim=32, depth=1, heads=2, device="cpu", log_every=1, eval_every=2,
                   max_tokens=None, warmup_steps=1, v2=True, min_disk_gib=0.0)
    base, tuned = tmp_path / "base", tmp_path / "tuned"
    train("t2", cache, base, **options)
    start = next(base.glob("ema_*.pt"))
    train("t2", cache, tuned, **{**options, "action_tokens": True, "init_from": start, "lr": 1e-12})
    model, meta, stats, _ = load_generator(tuned, device="cpu")
    old = load_generator(base, device="cpu")[0].state_dict()
    assert meta["action_input"] == ["<none>", "eat", "trot"] and "action_input" in MODEL_FIELDS
    assert all(torch.allclose(old[k], v, atol=1e-6) for k, v in model.state_dict().items() if k in old)
    assert model.net.action.weight.shape == (3, 32) and float(model.net.action.weight.abs().max()) < 1e-6      # it adds nothing yet
    with pytest.raises(ValueError, match="action input"):
        train("t2", cache, tuned, **{**options, "resume": True, "steps": 4})
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(w in name for w in ("modulation", "output", "final_mod")):
                torch.nn.init.normal_(parameter, std=0.1)
        model.net.action.weight[1:] = 3 * torch.randn(2, 32)
    spec, text = make_rig("quadruped", seed=1), {}
    ask = lambda action: generate_batch(model, meta, stats, [dict(spec=spec, prompt="a quadruped trots", seed=1, action=action)], frames=meta["window"], steps=2, device="cpu", text_cache=text)[0]     # noqa: E731
    assert not np.allclose(ask("trot"), ask("eat")) and np.allclose(ask(None), ask("fly"))
