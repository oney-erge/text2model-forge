"""Training reads curated data only through its manifest: rights, the dataset's splits, exact windows."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.data import WindowDataset, compute_stats  # noqa: E402
from forge_motion.manifest import build_cache_from_manifest, fixture_rigs  # noqa: E402
from text2model_forge.articulation.synthetic import walk_clip  # noqa: E402


def _dataset(root: Path, source_id: str = "accad-open-motion") -> Path:
    spec = dict(fixture_rigs())["forge-l1-05"]
    clip = walk_clip(spec, frames=60)
    rows = []
    (root / "windows").mkdir(parents=True)
    for n, (split, action) in enumerate([("train", "walk_forward"), ("train", "idle"), ("val", "walk_forward"),
                                         ("test", "idle")]):
        path = root / "windows" / f"w{n}.npz"
        np.savez(path, spec_json=np.array(spec.model_dump_json()), fps=np.array(30.0),
                 joint_ids=np.array(clip.joint_ids), rotations=clip.rotations, root_translation=clip.root_translation)
        rows.append({"row_id": f"r{n}", "file": f"windows/w{n}.npz", "split": split, "group_id": f"g{n}",
                     "action": action, "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "text": {"caption_canonical": f"A person does {action}."}, "lineage": {},
                     "rights": {"source_id": source_id, "bucket": "commercial", "licence": "CC BY 3.0",
                                "terms_url": "https://creativecommons.org/licenses/by/3.0/"}})
    (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (root / "splits.json").write_text(json.dumps({"train": ["g0", "g1"], "val": ["g2"], "test": ["g3"]}), encoding="utf-8")
    (root / "status.json").write_text(json.dumps({"status": "ready_for_training"}), encoding="utf-8")
    return root


def test_manifest_cache_keeps_rights_splits_and_exact_windows(tmp_path):
    dataset = _dataset(tmp_path / "dataset")
    cache = tmp_path / "cache"
    index = build_cache_from_manifest(dataset, cache, retarget_per_window=1, log=lambda _: None)
    assert index["split_source"] == "manifest" and index["licence"]["use"] == "commercial"
    assert {c["split"] for c in index["clips"]} == {"train", "val", "test"}
    assert all(c["split"] == {"r0": "train", "r1": "train", "r2": "val", "r3": "test"}[c["row_id"]] for c in index["clips"])
    texts = sorted({c["caption"] for c in index["clips"]})
    names = sorted({str(n) for s in index["skeletons"].values() for n in np.load(cache / s["file"])["names"]})
    np.savez(cache / "captions.npz", texts=np.array(texts), embeddings=np.zeros((len(texts), 512)))
    np.savez(cache / "joint_names.npz", texts=np.array(names), embeddings=np.zeros((len(names), 512)))
    compute_stats(cache)
    train, val = WindowDataset(cache, split="train"), WindowDataset(cache, split="val")
    assert {c["row_id"] for c in train.clips} == {"r0", "r1"} and {c["row_id"] for c in val.clips} == {"r2"}
    item = train.__getitem__(0, np.random.default_rng(0))
    assert item["x"].shape[0] == 60 and item["frame_mask"].all()

    (dataset / "status.json").write_text(json.dumps({"status": "ready_for_owner_review"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not ready_for_training"):
        build_cache_from_manifest(dataset, tmp_path / "cache2", log=lambda _: None)


def test_manifest_cache_refuses_mixamo(tmp_path):
    dataset = _dataset(tmp_path / "dataset", source_id="mixamo")
    with pytest.raises(ValueError, match="excluded or unregistered"):
        build_cache_from_manifest(dataset, tmp_path / "cache", log=lambda _: None)
