"""T2 v2's model and trainer on tiny synthetic data (needs torch; CPU only, a few seconds)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from motion_v2_support import TOKENS, WINDOW, spider, tree, write_cache

torch = pytest.importorskip("torch")

from forge_motion.data import WindowDataset, collate, compute_stats, trim  # noqa: E402
from forge_motion.features import CHANNELS, SKELETON_CHANNELS  # noqa: E402
from forge_motion.model import FlowT2, SwiGLU, count_parameters  # noqa: E402
from forge_motion.train import _to_device, generate, joint_texts, load_generator, train  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

B, T, J, L = 2, 8, 5, 4


def make_batch(*, tokens: bool = True) -> dict:
    """A random batch on a five-joint chain (the first joint is the root)."""
    generator = torch.Generator().manual_seed(0)
    graph, depth = tree([-1, 0, 1, 2, 3])
    skeleton = torch.randn(B, J, SKELETON_CHANNELS, generator=generator)
    skeleton[..., 6] = torch.as_tensor(depth, dtype=torch.float32) / 16.0      # as skeleton_features stores it
    batch = {"x": torch.randn(B, T, J, CHANNELS, generator=generator), "skeleton": skeleton,
             "names": torch.randn(B, J, 512, generator=generator), "graph": torch.as_tensor(graph)[None].repeat(B, 1, 1),
             "joint_mask": torch.ones(B, J), "frame_mask": torch.ones(B, T), "text": torch.randn(B, 512, generator=generator),
             "has_text": torch.ones(B)}
    if tokens:
        batch.update(text_tokens=torch.randn(B, L, 512, generator=generator), text_token_mask=torch.ones(B, L),
                     family=torch.tensor([1, 2]), loop=torch.tensor([0.0, 1.0]), known=torch.zeros(B, T))
    return batch


def awake(model: FlowT2) -> FlowT2:
    """Undo the zero initialisation, so every input can reach the output."""
    for name, parameter in model.named_parameters():
        if any(w in name for w in ("modulation", "output", "final_mod", "loop_flag")):
            torch.nn.init.normal_(parameter, std=0.1)
    return model.eval()


def run(model: FlowT2, batch: dict, **change) -> torch.Tensor:
    kw = {**batch, **change}
    t = torch.full((B,), 0.5)
    net_inputs = {k: kw[k] for k in ("skeleton", "names", "graph", "joint_mask", "frame_mask", "text", "has_text")}
    extras = {k: kw[k] for k in ("text_tokens", "text_token_mask", "family", "loop", "known", "known_x",
                                 "prop_category", "prop_hand") if k in kw}
    with torch.no_grad():
        return model.net(kw["x"], t, **net_inputs, **extras)


def small(v2: bool) -> FlowT2:
    torch.manual_seed(0)
    return FlowT2(dim=32, depth=2, heads=2, v2=v2)


def test_v1_has_no_v2_parameters_and_swiglu_costs_what_the_gelu_mlp_did() -> None:
    v1 = small(False)
    assert not [k for k in v1.state_dict() if any(w in k for w in ("cross", "family", "token", "q_norm", "loop_flag"))]
    assert run(v1, make_batch(tokens=False)).shape == (B, T, J, CHANNELS)
    dim = 96
    swiglu, gelu = count_parameters(SwiGLU(dim)), dim * dim * 4 * 2 + dim * 4 + dim
    assert abs(swiglu - gelu) / gelu < 0.03


def test_v2_runs_with_and_without_prompt_tokens() -> None:
    v2 = awake(small(True))
    batch = make_batch()
    out = run(v2, batch)
    assert out.shape == (B, T, J, CHANNELS) and torch.isfinite(out).all()
    plain = {k: v for k, v in batch.items() if k not in ("text_tokens", "text_token_mask", "family", "loop", "known")}
    assert torch.isfinite(run(v2, plain)).all()                       # a caller that gives only v1's inputs still works


def test_the_prompts_tokens_are_read_and_a_dropped_prompt_ignores_them() -> None:
    v2 = awake(small(True))
    batch = make_batch()
    other = torch.randn_like(batch["text_tokens"])
    assert not torch.allclose(run(v2, batch), run(v2, batch, text_tokens=other), atol=1e-5)
    dropped = torch.zeros(B)
    same = run(v2, batch, has_text=dropped, text_tokens=batch["text_tokens"])
    assert torch.isfinite(same).all()
    assert torch.allclose(same, run(v2, batch, has_text=dropped, text_tokens=other), atol=1e-6)
    masked = torch.zeros(B, L)                                        # no real tokens at all: only the null token to read
    assert torch.isfinite(run(v2, batch, text_token_mask=masked)).all()


def test_the_family_token_and_the_loop_flag_condition_the_output() -> None:
    v2 = awake(small(True))
    batch = make_batch()
    assert not torch.allclose(run(v2, batch), run(v2, batch, family=torch.tensor([3, 2])), atol=1e-5)
    assert not torch.allclose(run(v2, batch), run(v2, batch, loop=torch.tensor([1.0, 1.0])), atol=1e-5)


def test_known_frames_are_an_input_only_where_flagged() -> None:
    v2 = awake(small(True))
    batch = make_batch()
    values = torch.randn(B, T, J, CHANNELS)
    flagged = torch.zeros(B, T)
    flagged[:, :3] = 1
    assert not torch.allclose(run(v2, batch, known=flagged, known_x=values), run(v2, batch, known=flagged, known_x=2 * values), atol=1e-5)
    assert torch.allclose(run(v2, batch, known=torch.zeros(B, T), known_x=values),
                          run(v2, batch, known=torch.zeros(B, T), known_x=2 * values), atol=1e-6)


def test_the_flow_loss_leaves_known_frames_out_and_trains_the_rest() -> None:
    model = small(True)
    batch = make_batch()
    loss = model.loss(batch, loop_loss_weight=0.1)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    batch["known"] = torch.ones(B, T)                                  # nothing left to predict
    assert model.loss(batch).item() == 0.0
    batch["known"][:, 4:] = 0
    assert model.loss(batch).item() > 0                               # the unknown half still counts


def test_sampling_holds_the_known_frames_and_fills_the_rest() -> None:
    model = awake(small(True))
    batch = make_batch()
    batch.pop("x")
    known = torch.zeros(B, T)
    known[:, :3] = 1
    values = torch.randn(B, T, J, CHANNELS)
    batch.update(known=known, known_x=values)
    out = model.sample(batch, steps=4, cfg=2.0, generator=torch.Generator().manual_seed(1))
    assert out.shape == (B, T, J, CHANNELS) and torch.isfinite(out).all()
    assert torch.equal(out[:, :3], values[:, :3])
    assert not torch.allclose(out[:, 3:], values[:, 3:])


def _loop_batch(sequence: torch.Tensor, loop: float = 1.0) -> dict:
    batch = make_batch()
    batch.update(x=sequence, loop=torch.full((B,), loop))
    return batch


def test_the_loop_loss_asks_the_first_frame_to_follow_the_last() -> None:
    frames = torch.arange(WINDOW, dtype=torch.float32)
    cycle = torch.sin(2 * torch.pi * frames / WINDOW)[None, :, None, None].expand(B, WINDOW, J, CHANNELS).clone()
    ramp = (frames / WINDOW)[None, :, None, None].expand(B, WINDOW, J, CHANNELS).clone()
    ones, zeros = torch.ones(B), torch.zeros(B, WINDOW, J, CHANNELS)

    def seam(sequence: torch.Tensor, loop: float = 1.0) -> float:
        batch = _loop_batch(sequence, loop)
        return float(FlowT2.loop_loss(batch, sequence, ones, zeros))        # t = 1: the estimate is the sequence itself

    assert seam(cycle) < 0.1 * seam(ramp)                             # a closed cycle is cheap, a ramp that never returns is not
    assert seam(ramp, loop=0.0) == 0.0                                 # only windows flagged as loops are tied
    travelling = cycle.clone()
    travelling[:, :, 0, 6:9] += 100 * ramp[:, :, 0, 6:9]               # the root's own position is travel: not tied
    travelling[..., 9:12] += 100 * ramp[..., 9:12]                     # frame 0's velocity is zero by construction: not tied
    assert seam(travelling) == pytest.approx(seam(cycle), rel=1e-4)


def test_the_loop_loss_ignores_a_padded_window() -> None:
    sequence = torch.rand(B, WINDOW, J, CHANNELS)
    batch = _loop_batch(sequence)
    batch["frame_mask"] = torch.ones(B, WINDOW)
    batch["frame_mask"][:, -2:] = 0
    assert float(FlowT2.loop_loss(batch, sequence, torch.ones(B), torch.zeros_like(sequence))) == 0.0


def test_v2_options_are_refused_where_they_make_no_sense(tmp_path) -> None:
    for options, message in ((dict(kind="t3", v2=True), "T3 has no v2"), (dict(kind="t2", loop_loss_weight=0.1), "needs v2")):
        with pytest.raises(ValueError, match=message):
            train(options.pop("kind"), tmp_path, tmp_path / "run", steps=2, batch_size=1, lr=1e-3, save_every=1, resume=False,
                  dim=16, depth=1, heads=1, **options)


@pytest.mark.parametrize("paired_props", (False, True))
def test_a_tiny_v2_run_trains_validates_checkpoints_resumes_and_samples(tmp_path, monkeypatch, paired_props) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)    # keep the test off the GPU, whatever else is running
    clips = ([{"split": "train", "family": "quadruped", "caption": "a quadruped trots", "loop": n % 2 == 0} for n in range(6)]
             + [{"split": "train", "family": "bird", "caption": "a bird flaps", "root_offset": 2.0} for _ in range(6)]
             + [{"split": "val", "family": "quadruped", "caption": "a quadruped trots"}])
    cache = write_cache(tmp_path / "cache", parents=spider(legs=6, segments=3, toes=8), clips=clips)   # 69 joints: dropout on
    monkeypatch.setattr("forge_motion.data.MIN_FAMILY_WINDOWS", 5)       # six windows per family is enough for this test
    compute_stats(cache, family_root=True)
    run_dir = tmp_path / "run"
    options = dict(steps=6, batch_size=2, lr=1e-3, save_every=3, resume=False, dim=32, depth=2, heads=2, device="cpu",
                   log_every=2, eval_every=3, max_tokens=None, warmup_steps=1, v2=True, loop_loss_weight=0.1,
                   known_probability=0.5, min_disk_gib=0.0, paired_props=paired_props)
    summary = train("t2", cache, run_dir, **options)
    assert summary["steps"] == 6 and (run_dir / "latest.pt").exists() and (run_dir / "best.pt").exists()
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["v2"] is True and meta["training"]["loop_loss_weight"] == 0.1 and meta["training"]["joint_budget"] == 64
    log = (run_dir / "train.log").read_text(encoding="utf-8")
    losses = [float(line.split(" loss ")[1].split()[0]) for line in log.splitlines() if " loss " in line and " validation" not in line]
    assert len(losses) == 3 and all(np.isfinite(losses))

    with pytest.raises(ValueError, match="prop conditioning"):
        train("t2", cache, run_dir, **{**options, "resume": True, "paired_props": not paired_props})
    if not paired_props:
        with pytest.raises(ValueError, match="v2 setting"):
            train("t2", cache, run_dir, **{**options, "resume": True, "v2": False, "loop_loss_weight": 0.0})
    assert train("t2", cache, run_dir, **{**options, "resume": True, "steps": 8})["steps"] == 8   # same settings continue

    model, meta, stats, _ = load_generator(run_dir, device="cpu")
    assert model.net.v2 and "family_root" in stats
    assert meta["paired_props"] is paired_props and (model.net.prop_pair is not None) is paired_props
    item = WindowDataset(cache, split="val", v2=True)[0]
    batch = _to_device(collate([item]), "cpu")
    batch["known"][:, :4] = 1
    batch["known_x"] = batch["x"] * batch["known"][:, :, None, None]
    out = model.sample(batch, steps=3, cfg=2.0)
    assert out.shape == batch["x"].shape and torch.isfinite(out).all()
    assert torch.equal(out[:, :4], batch["x"][:, :4]) and TOKENS == batch["text_tokens"].shape[1]
    if not paired_props:
        paired_dir = tmp_path / "warm-paired"
        train("t2", cache, paired_dir, **{**options, "paired_props": True, "steps": 2, "save_every": 2,
                                          "init_from": run_dir / "best.pt"})
        paired, _, _, _ = load_generator(paired_dir, device="cpu")
        # The synthetic cache has no props to update the warm-started pair weights.
        assert not torch.count_nonzero(paired.net.prop_pair.weight)


def test_the_prefetched_batches_are_the_ones_the_loop_drew_inline(tmp_path, monkeypatch) -> None:
    # Performance pass, 9 December: batches are built on a background thread. Training must not change: the same
    # batches, in order, across an epoch boundary, with the generator state after each (what a checkpoint saves).
    from forge_motion.train import _bucketed_batches, _Prefetcher

    clips = [{"split": "train", "family": "quadruped", "caption": "a quadruped trots", "loop": n % 2 == 0} for n in range(7)]
    cache = write_cache(tmp_path / "cache", parents=spider(legs=6, segments=3, toes=8), clips=clips)
    monkeypatch.setattr("forge_motion.data.MIN_FAMILY_WINDOWS", 5)
    compute_stats(cache, family_root=True)
    dataset = WindowDataset(cache, split="train", v2=True, known_probability=0.5)
    inline_rng, expected = np.random.default_rng(3), []
    while len(expected) < 9:                                           # 4 batches an epoch: past two epoch boundaries
        for index in _bucketed_batches(dataset, 2, inline_rng, max_tokens=None):
            expected.append((trim(collate([dataset.__getitem__(int(i), inline_rng) for i in index])),
                             inline_rng.bit_generator.state))
    prefetcher = _Prefetcher(dataset, 2, np.random.default_rng(3), kind="t2", max_tokens=None, sampling=None, pin=False)
    try:
        for batch, state in expected[:9]:
            got, got_state = prefetcher.next()
            assert got_state == state
            assert set(got) == set(batch) and all(np.array_equal(np.asarray(got[k]), batch[k]) for k in batch)
    finally:
        prefetcher.close()


def test_no_batch_of_one_reaches_a_compiled_model(tmp_path, monkeypatch) -> None:
    # 10 December, M4 run 1: an epoch's leftover clip made a batch of one at step 3143; torch.compile specialises size-1
    # dimensions, so it recompiled and the GPU sat idle for about 100 s. Training and validation never batch one clip.
    from forge_motion.train import _bucketed_batches, validation_loss

    clips = [{"split": "train", "family": "quadruped", "caption": "a quadruped trots", "loop": n % 2 == 0} for n in range(7)]
    cache = write_cache(tmp_path / "cache", parents=spider(legs=6, segments=3, toes=8), clips=clips)
    monkeypatch.setattr("forge_motion.data.MIN_FAMILY_WINDOWS", 5)
    compute_stats(cache, family_root=True)
    dataset = WindowDataset(cache, split="train", v2=True, known_probability=0.5)
    rng = np.random.default_rng(3)
    for _ in range(5):
        batches = _bucketed_batches(dataset, 2, rng, max_tokens=None)
        assert min(len(b) for b in batches) >= 2
        assert sorted(int(i) for b in batches for i in b) == list(range(7))   # every clip once an epoch

    class Recorder:
        sizes: list[int] = []

        def loss(self, batch, **_):
            self.sizes.append(len(batch["x"]))
            return torch.tensor(1.0)

    recorder = Recorder()
    assert validation_loss(recorder, dataset, "cpu", batch_size=3) == 1.0
    assert sum(recorder.sizes) == 7 and min(recorder.sizes) >= 2


def test_batched_sampling_gives_each_request_the_motion_it_gets_alone(monkeypatch) -> None:
    # Performance pass, 9 December: the exam samples its cases together. Each request keeps its own seed's noise, so a
    # clip is the same (to float rounding) whether it is sampled alone or in a batch with other rigs and prompts.
    import forge_motion.train as T
    from text2model_forge.learn.synth.rigs import make_rig

    monkeypatch.setattr(T, "embed_texts", lambda texts, device="cpu": np.random.default_rng(len(texts)).random(
        (len(texts), 512)).astype(np.float32), raising=False)
    monkeypatch.setattr("forge_motion.data.embed_texts", lambda texts, device="cpu": np.stack(
        [np.random.default_rng(sum(map(ord, t))).random(512).astype(np.float32) for t in texts]))
    monkeypatch.setattr(T, "embed_text_tokens", lambda texts, device="cpu": (np.stack(
        [np.random.default_rng(len(t)).random((TOKENS, 512)).astype(np.float32) for t in texts]),
        np.array([5 + len(t) % 7 for t in texts])))
    torch.manual_seed(0)
    model = awake(small(True)).eval()
    meta = {"v2": True, "joint_text": "description", "training": {}}
    stats = {"mean": np.zeros(CHANNELS, np.float32), "std": np.ones(CHANNELS, np.float32)}
    rigs = [make_rig("quadruped", seed=1), make_rig("quadruped", seed=2), make_rig("bird", seed=1)]
    requests = [dict(spec=rig, prompt=prompt, seed=seed) for rig in rigs for prompt in ("a trot", "a bite") for seed in (1, 2)]
    together = T.generate_batch(model, meta, stats, requests, frames=8, steps=3, cfg=2.0, device="cpu")
    for request, joint in zip(requests, together):
        alone, = T.generate(model, meta, stats, request["spec"], [request["prompt"]], frames=8, steps=3, cfg=2.0,
                            seed=request["seed"], device="cpu")
        assert np.allclose(alone, joint, atol=1e-4)


def test_a_pause_file_saves_frees_and_a_resume_finishes_the_run(tmp_path, monkeypatch) -> None:
    # 10 December: the owner's GPU runs must pause and free the GPU; the queue resumes them.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    clips = ([{"split": "train", "family": "quadruped", "caption": "a quadruped trots"} for _ in range(6)]
             + [{"split": "val", "family": "quadruped", "caption": "a quadruped trots"}])
    cache = write_cache(tmp_path / "cache", parents=spider(legs=6, segments=3, toes=8), clips=clips)
    monkeypatch.setattr("forge_motion.data.MIN_FAMILY_WINDOWS", 5)
    compute_stats(cache, family_root=True)
    pause, run_dir = tmp_path / "PAUSE", tmp_path / "run"
    options = dict(steps=6, batch_size=2, lr=1e-3, save_every=3, resume=True, dim=32, depth=2, heads=2, device="cpu",
                   log_every=1, max_tokens=None, warmup_steps=1, v2=True, min_disk_gib=0.0, pause_file=pause)
    first = train("t2", cache, run_dir, **options, on_checkpoint=lambda step, path: pause.touch())
    assert first["paused"] and first["steps"] == 3 and (run_dir / "latest.pt").exists()
    assert train("t2", cache, run_dir, **options)["paused"]                          # still paused: no step taken
    pause.unlink()
    finished = train("t2", cache, run_dir, **options)
    assert not finished.get("paused") and finished["steps"] == 6


def test_the_temperature_guard_reads_the_gpu_once_and_then_in_the_background(monkeypatch) -> None:
    # Performance pass, 10 December: nvidia-smi ran in the training loop every 50 steps (0.1-0.2 s each on Windows).
    import forge_motion.train as T

    reads = []
    monkeypatch.setattr(T, "_read_temperature", lambda: reads.append(1) or 61.0)
    monkeypatch.setattr(T, "_TEMPERATURE", {})
    assert [T.gpu_temperature(refresh_s=3600) for _ in range(50)] == [61.0] * 50
    assert len(reads) == 1                                              # the loop never waits on nvidia-smi again


def test_the_power_hold_idles_the_gpu_briefly_while_over_target_and_lets_go_below_it() -> None:
    # 10 December: the M4 step drew about 460 W; the GPU safety guard pauses a run a minute at a 450 W 5-minute mean.
    from forge_motion.train import PowerHold

    hold = PowerHold(430.0, step_ms=2.0, most_ms=60.0)
    assert [hold.update(465.0) for _ in range(3)] == [2.0, 4.0, 6.0]
    assert hold.update(425.0) == 6.0                                       # inside the band: unchanged
    assert hold.update(415.0) == 4.0 and hold.update(None) == 4.0          # below it, it lets go; no reading, no change
    assert max(hold.update(500.0) for _ in range(100)) == 60.0             # never more than its most


def test_held_items_condition_the_output_and_no_item_adds_nothing() -> None:
    v2 = awake(small(True))
    batch = make_batch()
    none = {"prop_category": torch.zeros(B, 3, dtype=torch.long), "prop_hand": torch.zeros(B, 3, dtype=torch.long)}
    sword = {"prop_category": torch.tensor([[2, 0, 0], [2, 3, 0]]), "prop_hand": torch.tensor([[1, 0, 0], [1, 2, 0]])}
    assert torch.allclose(run(v2, batch), run(v2, batch, **none), atol=1e-6)            # padding is exactly nothing
    assert not torch.allclose(run(v2, batch, **none), run(v2, batch, **sword), atol=1e-5)
    left = {**sword, "prop_hand": torch.tensor([[2, 0, 0], [2, 2, 0]])}
    assert not torch.allclose(run(v2, batch, **sword), run(v2, batch, **left), atol=1e-5)


def test_paired_prop_tokens_distinguish_hand_swaps_and_ignore_item_order():
    legacy = awake(small(True))
    torch.manual_seed(0)
    paired = awake(FlowT2(dim=32, depth=2, heads=2, v2=True, paired_props=True))
    for name, value in legacy.state_dict().items():
        assert torch.equal(paired.state_dict()[name], value)
    batch = make_batch()
    items = torch.tensor([[2, 3, 0]]).repeat(B, 1)
    right = torch.tensor([[1, 2, 0]]).repeat(B, 1)
    swapped_hands = right[:, [1, 0, 2]]
    assert torch.allclose(run(legacy, batch, prop_category=items, prop_hand=right),
                          run(legacy, batch, prop_category=items, prop_hand=swapped_hands), atol=1e-6)
    original = run(paired, batch, prop_category=items, prop_hand=right)
    assert not torch.allclose(original, run(paired, batch, prop_category=items, prop_hand=swapped_hands), atol=1e-5)
    assert torch.allclose(original, run(paired, batch, prop_category=items[:, [1, 0, 2]], prop_hand=swapped_hands), atol=1e-6)
    assert torch.equal(run(paired, batch), run(paired, batch, prop_category=items*0, prop_hand=right*0))


def test_dataset_items_carry_held_items_and_hide_them_at_the_dropout_rate(tmp_path) -> None:
    parents = [-1, 0, 1, 2, 3]
    clips = [{"split": "train", "family": "humanoid", "caption": "a person walks",
              "props": [{"category": "sword", "hand": "r", "grip": "one_hand"}, {"category": "kite", "hand": "l"}]}]
    write_cache(tmp_path, parents=parents, clips=clips)
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    index["clips"][0]["props"] = clips[0]["props"]
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    compute_stats(tmp_path)
    shown = WindowDataset(tmp_path, split="train", v2=True, prop_dropout=0.0)[0]
    assert shown["prop_category"].tolist() == [2, 1, 0] and shown["prop_hand"].tolist() == [1, 2, 0]   # kite: other
    hidden = WindowDataset(tmp_path, split="train", v2=True, prop_dropout=1.0)[0]
    assert not hidden["prop_category"].any()
    batch = collate([shown, hidden])
    assert batch["prop_category"].shape == (2, 3)
    index["clips"].append({**index["clips"][0], "split": "val"})
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    assert WindowDataset(tmp_path, split="val", v2=True)[0]["prop_category"].any()
    assert not WindowDataset(tmp_path, split="val", v2=True, prop_dropout=1.0)[0]["prop_category"].any()


def test_no_props_run_masks_items_during_sampling() -> None:
    spec = make_rig("humanoid", seed=8)
    prompt = "A person carries a shield."
    cached = {name: np.zeros(512, np.float32) for name in [prompt, *joint_texts(spec, {})]}
    cached[("tokens", prompt)] = (np.zeros((4, 512), np.float32), 4)
    stats = {"mean": np.zeros(CHANNELS), "std": np.ones(CHANNELS)}
    held = []

    def sample(batch, **options):
        held.append(batch["prop_category"].tolist()[0])
        return torch.zeros((1, 8, len(spec.joints), CHANNELS))

    model = SimpleNamespace(net=SimpleNamespace(v2=True), sample=sample)
    props = [{"category": "shield", "hand": "l"}]
    generate(model, {}, stats, spec, [prompt], frames=8, device="cpu", props=props, text_cache=cached)
    generate(model, {"training": {"prop_dropout": 1.0}}, stats, spec, [prompt], frames=8, device="cpu", props=props,
             text_cache=cached)
    assert held[0][0] > 0
    assert held[1] == [0, 0, 0]


def test_contact_term_marks_planted_feet_and_weighs_their_error() -> None:
    # M4 results (10 December): generated walks slid their feet. The trainer can weigh the feet's position and velocity
    # error on the frames the real motion has them on the ground; with the weight at 0 the loss is unchanged.
    from forge_motion.data import contact_mask, foot_joints
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.motion_features import clip_features

    spec = make_rig("humanoid", seed=8)
    feet = foot_joints(spec.model_dump_json())
    assert len(feet) == 2
    frames = 30
    clip = MotionClip.rest(spec)
    clip = MotionClip(fps=30.0, joint_ids=clip.joint_ids, rotations=np.repeat(clip.rotations, frames, axis=0),
                      root_translation=np.zeros((frames, 3)))
    clip.root_translation[15:, 2] = np.linspace(0.0, 0.5, frames - 15)          # standing, then rising off the ground
    features = clip_features(spec, clip)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    mask = contact_mask(features, feet, root)
    assert mask[:14, feet].all() and not mask[20:, feet].any()
    assert not np.delete(mask, feet, axis=1).any()                              # only feet and paws

    batch = make_batch()
    model = awake(FlowT2(dim=32, depth=1, heads=2, v2=True))
    contact = torch.zeros(batch["x"].shape[:3])
    torch.manual_seed(0)
    plain = model.loss(batch)
    torch.manual_seed(0)
    assert torch.allclose(model.loss({**batch, "contact": contact}, contact_loss_weight=1.0), plain)   # no contacts
    contact[:, :, 1] = 1.0
    torch.manual_seed(0)
    assert model.loss({**batch, "contact": contact}, contact_loss_weight=1.0) > plain


def test_a_rig_with_a_control_bone_above_the_pelvis_is_sampled_without_it_and_gets_it_back() -> None:
    """Every human training clip has its pelvis on top; run 7 barely moved the UAL mannequin, whose top joint is a
    ground-level control bone (forward 0.02 h, 2.57 h with the pelvis on top; reviewer, 11 December)."""
    from text2model_forge.articulation.motion import clip_world, joint_positions
    from text2model_forge.articulation.synthetic import walk_clip
    from text2model_forge.learn.motion_features import (clip_features, control_root, features_to_clip,
                                                        without_control_root)
    from text2model_forge.learn.synth.rigs import make_rig

    body = make_rig("humanoid", "L1", seed=3)
    pelvis = next(j for j in body.joints if j.parent_id is None)
    bone = pelvis.model_copy(update={"joint_id": "root", "semantic": None, "description": "control bone",
                                     "translation": (pelvis.translation[0], pelvis.translation[1], 0.0)})
    joints = [bone] + [j.model_copy(update={"parent_id": "root", "translation": (0.0, 0.0, pelvis.translation[2])})
                       if j is pelvis else j for j in body.joints]
    rig = body.model_copy(update={"joints": joints})
    assert control_root(rig) == "root" and control_root(body) is None
    folded = without_control_root(rig)
    assert [j.joint_id for j in folded.joints] == [j.joint_id for j in body.joints]
    walk = walk_clip(folded, frames=40)
    features = clip_features(folded, walk)                       # what the model returns: the rig without the bone
    full = features_to_clip(rig, features)
    assert full.joint_ids == [j.joint_id for j in rig.joints]
    on_body = joint_positions(clip_world(folded, features_to_clip(folded, features)))
    on_rig = joint_positions(clip_world(rig, full))[:, 1:]
    assert np.allclose(on_body, on_rig, atol=1e-6)               # every body joint where the features put it


def test_a_heading_frame_run_with_styles_trains_and_samples_world_features(tmp_path, monkeypatch) -> None:
    """Plan R2 (11 December): ``root_mode="heading"`` trains on heading-frame features with their own statistics and
    hands world features back from sampling; ``style_tokens`` learns a style per row and reads one from the prompt."""
    import forge_motion.train as T

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    clips = ([{"split": "train", "family": "quadruped", "caption": "a quadruped trots", "style_token": "sneaky"}
              for _ in range(4)]
             + [{"split": "train", "family": "quadruped", "caption": "a quadruped trots",
                 "performance_id": "100style:100style-Heavyset_FW"} for _ in range(4)]
             + [{"split": "val", "family": "quadruped", "caption": "a quadruped trots"}])
    cache = write_cache(tmp_path / "cache", parents=spider(legs=4, segments=2, toes=0), clips=clips)
    compute_stats(cache)
    run_dir = tmp_path / "run"
    summary = train("t2", cache, run_dir, steps=4, batch_size=2, lr=1e-3, save_every=2, resume=False, dim=32, depth=1,
                    heads=2, device="cpu", log_every=2, eval_every=2, max_tokens=None, warmup_steps=1, v2=True,
                    min_disk_gib=0.0, root_mode="heading", style_tokens=True)
    assert summary["steps"] == 4 and (cache / "stats_heading.npz").exists() and (cache / "stats.npz").exists()
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["root_mode"] == "heading" and meta["styles"] == ["<none>", "100style:heavyset", "sneaky"]
    model, meta, stats, _ = load_generator(run_dir, device="cpu")
    assert model.net.style is not None and model.net.style.num_embeddings == 3
    monkeypatch.setattr("forge_motion.data.embed_texts", lambda texts, device="cpu": np.stack(
        [np.random.default_rng(len(t)).random(512).astype(np.float32) for t in texts]))
    monkeypatch.setattr(T, "embed_text_tokens", lambda texts, device="cpu": (np.stack(
        [np.random.default_rng(len(t)).random((TOKENS, 512)).astype(np.float32) for t in texts]),
        np.array([5 for _ in texts])))
    from text2model_forge.learn.synth.rigs import make_rig

    rig = make_rig("quadruped", seed=1)
    features, = T.generate_batch(model, meta, stats, [dict(spec=rig, prompt="an ogre walks", seed=1)], frames=8, steps=2,
                                 device="cpu")
    root = next(n for n, j in enumerate(rig.joints) if j.parent_id is None)
    assert np.isfinite(features).all() and np.allclose(features[0, root, 6:8], 0.0)   # the path is integrated from rest
