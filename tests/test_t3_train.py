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


def _generated_cache(root: Path) -> Path:
    """The swap cache plus two of the generator's tries stored elsewhere, as ``generated_samples`` writes them."""
    (root / "base").mkdir()
    cache = _swap_cache(root / "base")
    store = root / "tries"
    store.mkdir()
    rng = np.random.default_rng(5)
    width = SKELETON_CHANNELS if isinstance(SKELETON_CHANNELS, int) else len(SKELETON_CHANNELS)
    skeleton = rng.random((JOINTS, width)).astype(np.float32)
    skeleton[:, 6] = np.arange(JOINTS)
    np.savez(store / "gen_skel.npz", skeleton=skeleton, graph=np.zeros((JOINTS, JOINTS), np.int16),
             names=np.array([f"new joint {j}" for j in range(JOINTS)]), spec_json=np.array("{}"))
    np.savez(store / "extra_text.npz", captions=np.array(["a jump"]), caption_embeddings=rng.random((1, 512)).astype(np.float32),
             names=np.array([f"new joint {j}" for j in range(JOINTS)]), name_embeddings=rng.random((JOINTS, 512)).astype(np.float32))
    index = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    for name, kind in (("good", "generated_pass"), ("weak", "generated_fail")):
        np.save(store / f"{name}.npy", rng.normal(size=(t3_d3.WINDOW, JOINTS, 12)).astype(np.float16))
        index["items"].append({"split": "train", "kind": kind, "file": str(store / f"{name}.npy"), "skeleton": "gen",
                               "caption": "a jump", "row_id": name})
    index["skeletons"]["gen"] = {"file": str(store / "gen_skel.npz"), "joints": JOINTS}
    index["feature_cache"] = str(cache)
    (store / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return store


def test_a_try_of_the_generator_teaches_the_caption_output_and_never_the_physical_one(tmp_path) -> None:
    # 20 December: the critic could not tell T2's passing tries from its failing ones (its pick passed 53%, chance 50%).
    from forge_motion.train import _to_device

    data = t3_d3.D3Dataset(_generated_cache(tmp_path), "train")
    by_kind = {item["kind"]: data[n] for n, item in enumerate(data.items)}
    good, weak, pop = by_kind["generated_pass"], by_kind["generated_fail"], by_kind["pop"]
    assert (good["caption_bad"], weak["caption_bad"], good["caption_known"], weak["physical_known"]) == (0.0, 1.0, 1.0, 0.0)
    assert pop["physical_known"] == 1.0 and good["x"].shape == (t3_d3.WINDOW, JOINTS, 12)
    batch = _to_device(t3_d3.collate([weak, pop]), "cpu")
    shape = batch["bad"].shape
    torch.manual_seed(0)
    dense, physical, caption = torch.randn(shape), torch.randn(2), torch.randn(2)
    base = t3_d3.two_output_loss(dense, physical, caption, batch)
    moved_dense, moved_physical = dense.clone(), physical.clone()
    moved_dense[0] += 5.0                                                   # the try's physical outputs: no say
    moved_physical[0] += 5.0
    assert torch.allclose(t3_d3.two_output_loss(moved_dense, moved_physical, caption, batch), base)
    moved_caption = caption.clone()
    moved_caption[0] -= 5.0                                                 # its caption output: called fine, it failed
    assert t3_d3.two_output_loss(dense, physical, moved_caption, batch) > base
    moved_physical = physical.clone()
    moved_physical[1] -= 5.0                                                # the damaged real clip still teaches physics
    assert t3_d3.two_output_loss(dense, moved_physical, caption, batch) > base


def test_tries_train_a_two_output_critic_and_are_refused_by_a_one_output_one(tmp_path) -> None:
    cache = _generated_cache(tmp_path)
    t3_d3.train(cache, tmp_path / "two", two_outputs=True, **{**OPTIONS, "steps": 2, "eval_every": 2})
    with pytest.raises(ValueError, match="two outputs"):
        t3_d3.train(cache, tmp_path / "one", **{**OPTIONS, "steps": 2, "eval_every": 2})


def test_the_generators_tries_are_judged_by_the_rule_and_kept_apart_from_held_out_actions(tmp_path, monkeypatch) -> None:
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.synth.rigs import make_rig

    (tmp_path / "base").mkdir()
    base = _swap_cache(tmp_path / "base")
    spec = make_rig("humanoid", seed=2)
    rest = MotionClip.rest(spec)
    clip = MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations[:1], t3_d3.WINDOW, axis=0),
                      root_translation=np.repeat(rest.root_translation[:1], t3_d3.WINDOW, axis=0), name="try")
    rows = [{"spec": spec, "skeleton": "s", "prompt": f"A person does {action}.", "action": action, "family": "humanoid",
             "loop": False, "props": None} for action in ("jump", "wave", "turn", "dance", "sing")]
    sampled: list[str] = []
    monkeypatch.setattr("forge_motion.train.load_generator",
                        lambda run, checkpoint, device: (None, {"cache": str(tmp_path)}, None, Path("best.pt")))
    monkeypatch.setattr("forge_motion.dpo._prompts", lambda cache, split, n, rng: rows)
    monkeypatch.setattr("forge_motion.dpo._sample", lambda model, meta, stats, chunk, seeds, device, cache: (
        sampled.extend(r["action"] for r in chunk), [[(None, clip) for _ in seeds] for _ in chunk])[1])
    # No rule reads a song at all; a dance has a rule that could not judge this try.
    verdicts = {"jump": True, "wave": False, "turn": True, "dance": None, "sing": None}
    monkeypatch.setattr("forge_motion.exam_rules.score", lambda spec, family, action, clip: {
        "pass": (None if action == "sing" else True) if clip.name == "still" else verdicts[action]})
    monkeypatch.setattr("forge_motion.data.embed_texts", lambda texts, device="cpu", **kw: np.zeros((len(texts), 512), np.float32))
    out = tmp_path / "made"
    summary = t3_d3.generated_samples(tmp_path / "t2", base, out, tries=2, repeat=3, hold_out=("turn",), device="cpu",
                                      log=lambda _: None)
    assert summary["judged"] == 4 and summary["failed"] == 2 and "turn" not in summary["by_action"]
    assert sorted(sampled) == ["dance", "jump", "wave"]                     # no try is made for an action without a rule
    data = t3_d3.D3Dataset(out, "train")
    made = [item for item in data.items if item["kind"] in t3_d3.GENERATED]
    assert len(made) == 12 and {item["action"] for item in made} == {"jump", "wave"}        # each listed three times
    assert {item["kind"] for item in made if item["action"] == "wave"} == {"generated_fail"}
    assert all(item["split"] == "train" for item in made)
    index = next(n for n, item in enumerate(data.items) if item["kind"] == "generated_fail")
    assert data[index]["caption_bad"] == 1.0 and data[index]["x"].shape[0] == t3_d3.WINDOW
    assert len(t3_d3.D3Dataset(out, "val")) == len(t3_d3.D3Dataset(base, "val"))             # the exam sets are untouched
    with pytest.raises(ValueError, match="not empty"):
        t3_d3.generated_samples(tmp_path / "t2", base, out, device="cpu", log=lambda _: None)


def test_a_paused_build_of_tries_resumes_with_the_same_tries(tmp_path, monkeypatch) -> None:
    # 20 December: the sample maker could not stop at a safe point, so a pause had to wait for all of it.
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.synth.rigs import make_rig

    (tmp_path / "base").mkdir()
    base = _swap_cache(tmp_path / "base")
    spec = make_rig("humanoid", seed=2)
    rest = MotionClip.rest(spec)
    clip = MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations[:1], t3_d3.WINDOW, axis=0),
                      root_translation=np.repeat(rest.root_translation[:1], t3_d3.WINDOW, axis=0), name="try")
    rows = [{"spec": spec, "skeleton": "s", "prompt": f"A person does {action} {n}.", "action": action, "family": "humanoid",
             "loop": False, "props": None} for n in range(60) for action in ("jump", "wave")]
    pause = tmp_path / "PAUSE"
    calls: list[tuple[str, list[int]]] = []
    state = {"run": "whole", "pause_after": None}

    def sample(model, meta, stats, chunk, seeds, device, cache):
        calls.append((state["run"], list(seeds)))
        if state["pause_after"] == sum(run == state["run"] for run, _ in calls):
            pause.write_text("pause", encoding="utf-8")
        return [[(None, clip) for _ in seeds] for _ in chunk]

    monkeypatch.setattr("forge_motion.train.load_generator",
                        lambda run, checkpoint, device: (None, {"cache": str(tmp_path)}, None, Path("best.pt")))
    monkeypatch.setattr("forge_motion.dpo._prompts", lambda cache, split, n, rng: rows)
    monkeypatch.setattr("forge_motion.dpo._sample", sample)
    monkeypatch.setattr("forge_motion.exam_rules.score", lambda spec, family, action, clip: {"pass": action == "jump"})
    monkeypatch.setattr("forge_motion.data.embed_texts", lambda texts, device="cpu", **kw: np.zeros((len(texts), 512), np.float32))
    options = dict(prompts=120, tries=2, repeat=1, device="cpu", log=lambda _: None)
    whole = t3_d3.generated_samples(tmp_path / "t2", base, tmp_path / "whole", **options)
    assert whole["judged"] == 240 and len(calls) == 3

    state.update(run="parts", pause_after=1)
    with pytest.raises(SystemExit) as stopped:
        t3_d3.generated_samples(tmp_path / "t2", base, tmp_path / "parts", pause_file=pause, **options)
    assert stopped.value.code == 75 and not (tmp_path / "parts/index.json").exists()
    with pytest.raises(ValueError, match="not empty"):                       # a new build never lands on a paused one
        t3_d3.generated_samples(tmp_path / "t2", base, tmp_path / "parts", **options)
    with pytest.raises(ValueError, match="other settings"):
        t3_d3.generated_samples(tmp_path / "t2", base, tmp_path / "parts", resume=True, **{**options, "tries": 3})
    pause.unlink()
    state["pause_after"] = None
    parts = t3_d3.generated_samples(tmp_path / "t2", base, tmp_path / "parts", resume=True, pause_file=pause, **options)
    assert [seeds for run, seeds in calls if run == "parts"] == [seeds for run, seeds in calls if run == "whole"]
    assert {k: v for k, v in parts.items() if k != "t2_run"} == {k: v for k, v in whole.items() if k != "t2_run"}
    made = [i for i in t3_d3.D3Dataset(tmp_path / "parts", "train").items if i["kind"] in t3_d3.GENERATED]
    assert len(made) == 240 and len({i["file"] for i in made}) == 240 and all(Path(i["file"]).is_file() for i in made)
