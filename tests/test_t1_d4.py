"""M3's T1 trainer on D4 (``forge_motion.t1_d4``), on tiny synthetic records (needs torch; CPU, seconds)."""
from __future__ import annotations

import json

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
