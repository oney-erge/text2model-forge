"""M3's T1 trainer on D4 (``forge_motion.t1_d4``), on tiny synthetic records (needs torch; CPU, seconds)."""
from __future__ import annotations

import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from forge_motion import t1_d4 as T  # noqa: E402
from forge_motion.t1 import discriminative_loss as per_sample_discriminative  # noqa: E402
from text2model_forge.learn.anatomy_data import VOCAB_INDEX  # noqa: E402

SMALL = {"dim": 32, "depth": 1, "heads": 2, "free_joints": 4, "patches": 8}
NAMES = ["pelvis", "spine_01", "head", "hand_r", None]                    # one unnamed joint takes a free slot


def _record(rng: np.random.Generator, *, statue: bool, points: int = 96) -> dict:
    joints = rng.normal(size=(5, 3)).astype(np.float32) * 0.1
    behaviour = np.zeros(points, np.int8)
    if statue:
        behaviour[:20] = T.HELD
        behaviour[20:30] = T.CLOTH
    index = rng.integers(0, 5, size=(points, 4)).astype(np.int16)
    value = rng.random((points, 4)).astype(np.float32)
    return {"points": rng.normal(size=(points, 3)).astype(np.float32) * 0.3,
            "normals": rng.normal(size=(points, 3)).astype(np.float32), "part": rng.integers(0, 4, points).astype(np.int32),
            "behaviour": behaviour, "joints": joints, "parents": np.array([-1, 0, 1, 1, 2], np.int16),
            "joint_vocab": np.array([VOCAB_INDEX[n] if n else 0 for n in NAMES], np.int16),
            "weight_index": index, "weight_value": value / value.sum(1, keepdims=True)}


def _dataset(root, count: int = 6):
    rng = np.random.default_rng(0)
    rows = []
    for n in range(count):
        for split in ("train", "val"):
            statue = n % 2 == 0
            name = f"r_{split}_{n}.npz"
            np.savez(root / name, **_record(rng, statue=statue))
            rows.append({"file": name, "uuid": name, "split": split, "source": "B" if statue else "A"})
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (root / "status.json").write_text(json.dumps({"status": "ready_for_training"}), encoding="utf-8")
    return root


def _statue(root):
    rng = np.random.default_rng(1)
    vertices = rng.normal(size=(60, 3))
    faces = np.array([[i, i + 1, i + 2] for i in range(0, 57, 3)])
    np.savez(root / "warrior_statue.npz", vertices=vertices, faces=faces)
    truth = [T.HELD if i < 15 else 0 for i in range(60)]
    (root / "statue_truth_labels.json").write_text(json.dumps(truth), encoding="utf-8")
    return root


def test_batched_discriminative_loss_equals_the_per_sample_one() -> None:
    # Performance pass for M3 (10 December): the loss looped over every part of every sample in Python.
    generator = torch.Generator().manual_seed(0)
    embedding = torch.randn(3, 50, 8, generator=generator)
    part = torch.randint(0, 5, (3, 50), generator=generator)
    part[2] = 0                                                          # one sample with a single part is skipped
    remapped = torch.stack([torch.as_tensor(np.unique(p.numpy(), return_inverse=True)[1]) for p in part])
    assert torch.allclose(T.discriminative_loss(embedding, remapped), per_sample_discriminative(embedding, part), atol=1e-5)


def test_items_map_joints_parents_and_weights_onto_query_slots(tmp_path) -> None:
    data = _dataset(tmp_path)
    dataset = T.D4Dataset(data, "train", points=32, free=4)
    dataset.prepare_centres(8, "cpu")
    item = dataset.item(0, np.random.default_rng(0), subset=0, rotate=False)
    slots = item["slot"]
    assert slots[:4].tolist() == [VOCAB_INDEX[n] for n in NAMES[:4]] and slots[4] == dataset.vocabulary   # first free slot
    assert item["parent_slot"].tolist() == [0, slots[0] + 1, slots[1] + 1, slots[1] + 1, slots[2] + 1]
    record = dataset.records[0]
    pick = dataset.subsets[0][0]
    assert np.array_equal(item["weight_slot"], slots[record["weight_index"][pick].astype(int)])
    assert item["centres"].shape == (8,) and item["centres"].max() < 32


def test_a_run_pauses_resumes_and_reports_the_gate(tmp_path) -> None:
    (tmp_path / "d4").mkdir()
    (tmp_path / "statue").mkdir()
    data, statue = _dataset(tmp_path / "d4"), _statue(tmp_path / "statue")
    run, pause = tmp_path / "run", tmp_path / "PAUSE"
    options = dict(steps=4, batch_size=2, points=32, device="cpu", warmup_steps=1, log_every=2, val_every=2, exam_every=4,
                   model_options=SMALL, statue_dir=statue, log=lambda _: None)
    pause.write_text("", encoding="utf-8")
    assert T.train(data, run, pause_file=pause, **options)["paused"]
    pause.unlink()
    result = T.train(data, run, pause_file=pause, resume=True, **options)
    assert not result["paused"] and result["steps"] == 4
    labels = [entry["label"] for entry in result["summary"]]
    assert labels == ["step_0000004", "best"]
    best = result["summary"][-1]
    assert best["val"]["statues"]["held_recall"] is not None and best["warrior"]["sword_recall"] is not None
    assert torch.load(run / "latest.pt", weights_only=False)["step"] == 4
    report = T.write_report(run, result, {"milestone": "M3", "what": "test"})
    assert "warrior" in report.read_text(encoding="utf-8").lower()


def test_records_with_fewer_influences_batch_with_the_rest(tmp_path) -> None:
    # D4 (10 December): 47 rigs of three joints keep three skin influences a point, not four; a batch holding one
    # could not be stacked, which would have stopped T1's run at its first such draw.
    data = _dataset(tmp_path)
    record = tmp_path / "r_train_1.npz"
    with np.load(record) as d:
        fields = {k: d[k] for k in d.files}
    three = fields["weight_value"][:, :3]
    fields["weight_index"], fields["weight_value"] = fields["weight_index"][:, :3], three / three.sum(1, keepdims=True)
    np.savez(record, **fields)
    dataset = T.D4Dataset(data, "train", points=32, free=4)
    dataset.prepare_centres(8, "cpu")
    rng = np.random.default_rng(0)
    batch = T.collate([dataset.item(i, rng) for i in range(len(dataset))])
    assert batch["weight_slot"].shape[-1] == 4 and np.allclose(batch["weight_value"].sum(-1), 1.0, atol=1e-5)


def test_parts_are_capped_and_scraps_skipped_by_the_part_loss(tmp_path) -> None:
    # D4 (10 December): a mesh of strands gave 3,301 parts; the part loss compares every part with every other, so a
    # batch built tensors of 8 x 3,301 squared. Items keep the largest parts and mark scraps -1, which the loss skips.
    data = _dataset(tmp_path)
    record = tmp_path / "r_train_1.npz"
    with np.load(record) as d:
        fields = {k: d[k] for k in d.files}
    fields["part"] = np.arange(len(fields["part"]), dtype=np.int32)               # every point its own part
    fields["part"][:40] = 7
    np.savez(record, **fields)
    dataset = T.D4Dataset(data, "train", points=96, free=4)
    dataset.prepare_centres(8, "cpu")
    item = dataset.item(1, np.random.default_rng(0), subset=0)
    assert item["part"].max() < T.MAX_PARTS and (item["part"] == -1).sum() > 40
    generator = torch.Generator().manual_seed(0)
    embedding = torch.randn(2, 50, 8, generator=generator)
    part = torch.randint(0, 3, (2, 50), generator=generator)
    noisy = part.clone()
    noisy[:, :10] = -1
    kept = T.discriminative_loss(embedding[:, 10:], part[:, 10:])
    assert torch.allclose(T.discriminative_loss(embedding, noisy), kept, atol=1e-5)    # skipped points change nothing


def _setup(tmp_path):
    (tmp_path / "d4").mkdir()
    (tmp_path / "statue").mkdir()
    return _dataset(tmp_path / "d4"), _statue(tmp_path / "statue")


def test_a_paused_run_ends_with_the_same_weights_as_one_that_never_stopped(tmp_path) -> None:
    # Plan P5.1 (19 December): pause and resume are checked against an uninterrupted run before two seeds are compared.
    data, statue = _setup(tmp_path)
    pause = tmp_path / "PAUSE"
    options = dict(steps=8, batch_size=2, points=32, device="cpu", warmup_steps=2, log_every=2, val_every=4, exam_every=8,
                   model_options=SMALL, statue_dir=statue, seed=1)
    T.train(data, tmp_path / "whole", log=lambda _: None, **options)

    def stop_after_three(message: str) -> None:
        if message.startswith("step 2 loss"):
            pause.write_text("", encoding="utf-8")

    assert T.train(data, tmp_path / "parts", log=stop_after_three, pause_file=pause, **options)["paused"]
    pause.unlink()
    T.train(data, tmp_path / "parts", log=lambda _: None, pause_file=pause, resume=True, **options)
    whole, parts = (torch.load(tmp_path / n / "latest.pt", weights_only=False) for n in ("whole", "parts"))
    assert whole["step"] == parts["step"] == 8
    for key, value in whole["model"].items():
        assert torch.equal(value, parts["model"][key]), key
    assert json.loads((tmp_path / "whole/selection.json").read_text()) == json.loads((tmp_path / "parts/selection.json").read_text())


def test_every_selection_step_is_kept_and_validation_is_the_same_for_every_seed(tmp_path, monkeypatch) -> None:
    data, statue = _setup(tmp_path)
    seen = []
    real = T.evaluate
    monkeypatch.setattr(T, "evaluate", lambda model, dataset, device, **kw: (
        seen.append((dataset.subsets[0].tolist(), dataset.centres[0].tolist())), real(model, dataset, device, **kw))[1])
    options = dict(steps=4, batch_size=2, points=32, device="cpu", warmup_steps=1, log_every=2, val_every=2, exam_every=4,
                   model_options=SMALL, statue_dir=statue, log=lambda _: None)
    for seed in (0, 1):
        T.train(data, tmp_path / f"run{seed}", seed=seed, **options)
    assert all(entry == seen[0] for entry in seen)
    assert sorted(p.name for p in (tmp_path / "run1/select").iterdir()) == ["step_0000002.pt", "step_0000004.pt"]
    assert json.loads((tmp_path / "run1/meta.json").read_text())["seed"] == 1


def test_the_warrior_check_leaves_the_training_random_state_alone(tmp_path) -> None:
    _, statue = _setup(tmp_path)
    model = T.AnatomyModel(len(T.VOCABULARY), **SMALL)
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    assert T.warrior_gate(model, "cpu", statue_dir=statue, points=64) is not None
    assert torch.equal(torch.rand(3), expected)


def test_selection_takes_the_most_weapon_found_among_checkpoints_that_leave_the_body_alone() -> None:
    entry = lambda step, held, body, loss: {"step": step, "val": {"loss": loss, "statues": {"held_recall": held,
                                                                                          "body_false_rigid": body}}}
    frozen_body = entry(1, 0.99, 0.54, 0.1)                                  # finds the sword, freezes the wearer
    assert T.select_checkpoint([frozen_body]) is None
    assert T.select_checkpoint([frozen_body, entry(2, 0.6, 0.05, 0.2), entry(3, 0.8, 0.10, 0.4),
                                entry(4, 0.8, 0.02, 0.3)])["step"] == 4      # ties go to the lower validation loss


def test_the_recipe_passes_its_seed_to_the_trainer(tmp_path, monkeypatch) -> None:
    data, _ = _setup(tmp_path)
    got = {}
    monkeypatch.setattr(T, "train", lambda data, run, **kw: (got.update(kw), {"paused": True})[1])
    args = types.SimpleNamespace(dataset=data, run=tmp_path / "run", smoke=False, steps=None, device="cpu", resume=False,
                                 pause_file=None, power_target=None, recipe="t1-d4b", seed=1, compile=False)
    spec = {"milestone": "M3", "what": "test", "dataset": "d4", "run": "r",
            "train": {"steps": 4, "batch": 2, "lr": 1e-4, "warmup": 1, "schedule": "wsd"}}
    assert T.run_recipe(spec, args, tmp_path) == 75
    assert got["seed"] == 1


def test_mounted_parts_are_taught_as_body_only_when_asked(tmp_path) -> None:
    # T1 v3 (19 December): the mounted class could not be read from a fused shape and painted the warrior's body.
    data = _dataset(tmp_path)
    record = tmp_path / "r_train_1.npz"
    with np.load(record) as d:
        fields = {k: d[k] for k in d.files}
    fields["behaviour"][:] = 0
    fields["behaviour"][:30] = T.MOUNTED
    fields["behaviour"][30:40] = T.HELD
    np.savez(record, **fields)
    plain = T.D4Dataset(data, "train", points=96, free=4)
    merged = T.D4Dataset(data, "train", points=96, free=4, merge_mounted=True)
    assert (plain.records[1]["behaviour"] == T.MOUNTED).sum() == 30
    assert (merged.records[1]["behaviour"] == T.MOUNTED).sum() == 0
    assert (merged.records[1]["behaviour"] == T.HELD).sum() == 10 and (merged.records[1]["behaviour"] == T.SKIN).sum() == 86


def test_the_warrior_is_read_on_several_point_samples_counted_together(tmp_path) -> None:
    _, statue = _setup(tmp_path)
    torch.manual_seed(0)
    model = T.AnatomyModel(len(T.VOCABULARY), **SMALL)
    one = T.warrior_gate(model, "cpu", statue_dir=statue, points=64)
    three = T.warrior_gate(model, "cpu", statue_dir=statue, points=64, samples=3)
    assert "samples" not in one and len(three["samples"]) == 3
    assert three["samples"][0]["body_false_rigid"] == one["body_false_rigid"]            # the first sample is the old reading
    assert min(r["body_false_rigid"] for r in three["samples"]) <= three["body_false_rigid"] <= max(
        r["body_false_rigid"] for r in three["samples"])


def test_selection_never_takes_a_model_that_has_not_found_the_weapons() -> None:
    entry = lambda step, held, body: {"step": step, "val": {"loss": 1.0, "statues": {"held_recall": held, "body_false_rigid": body}}}
    assert T.select_checkpoint([entry(500, 0.067, 0.008)]) is None
    assert T.select_checkpoint([entry(500, 0.067, 0.008), entry(3000, 0.85, 0.09)])["step"] == 3000


def test_the_v3_recipe_merges_mounted_parts_and_reads_the_warrior_five_times(tmp_path, monkeypatch) -> None:
    from forge_motion.go import RECIPES

    data, _ = _setup(tmp_path)
    got = {}
    monkeypatch.setattr(T, "train", lambda data, run, **kw: (got.update(kw), {"paused": True})[1])
    args = types.SimpleNamespace(dataset=data, run=tmp_path / "run", smoke=False, steps=None, device="cpu", resume=False,
                                 pause_file=None, power_target=None, recipe="t1-d4c", seed=0, compile=False)
    assert T.run_recipe(RECIPES["t1-d4c"], args, tmp_path) == 75
    assert got["merge_mounted"] is True and got["warrior_samples"] == 5
    T.run_recipe(RECIPES["t1-d4b"], args, tmp_path)
    assert got["merge_mounted"] is False and got["warrior_samples"] == 1


def test_the_v4_recipe_trains_on_roughened_copies_and_v3_does_not(tmp_path, monkeypatch) -> None:
    from forge_motion.go import RECIPES

    data, _ = _setup(tmp_path)
    got = {}
    monkeypatch.setattr(T, "train", lambda data, run, **kw: (got.update(kw), {"paused": True})[1])
    args = types.SimpleNamespace(dataset=data, run=tmp_path / "run", smoke=False, steps=None, device="cpu", resume=False,
                                 pause_file=None, power_target=None, recipe="t1-d4d", seed=0, compile=False)
    T.run_recipe(RECIPES["t1-d4d"], args, tmp_path)
    assert got["augment"] is True and got["merge_mounted"] is True
    T.run_recipe(RECIPES["t1-d4c"], args, tmp_path)
    assert got["augment"] is False


def test_the_v5_recipe_reposes_its_training_copies_and_draws_the_same_records(tmp_path, monkeypatch) -> None:
    from forge_motion.go import RECIPES

    data, _ = _setup(tmp_path)
    seen = []
    real = T.repose
    monkeypatch.setattr(T, "repose", lambda *a, **k: (seen.append(1), real(*a, **k))[1])
    plain = T.D4Dataset(data, "train", points=32, free=4)
    posed = T.D4Dataset(data, "train", points=32, free=4, reposed=True)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    plain.item(0, a), posed.item(0, b)
    assert seen == [1] and a.bit_generator.state == b.bit_generator.state
    got = {}
    monkeypatch.setattr(T, "train", lambda data, run, **kw: (got.update(kw), {"paused": True})[1])
    args = types.SimpleNamespace(dataset=data, run=tmp_path / "run", smoke=False, steps=None, device="cpu", resume=False,
                                 pause_file=None, power_target=None, recipe="t1-d4e", seed=0, compile=False)
    T.run_recipe(RECIPES["t1-d4e"], args, tmp_path)
    assert got["reposed"] is True and got["augment"] is True
    T.run_recipe(RECIPES["t1-d4d"], args, tmp_path)
    assert got["reposed"] is False
