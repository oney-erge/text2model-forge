"""T3 v2's balanced sample of D3 and R7's preference score (plan R6, R7; 11 December)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import dpo, t3_d3  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def test_critic_auc_gives_half_credit_to_tied_scores() -> None:
    import pytest

    pytest.importorskip("torch")
    from forge_motion.eval_t3 import auc

    labels = np.array([1, 0, 1, 0])
    assert auc(np.zeros(4), labels) == 0.5
    assert auc(np.array([1, 1, 2, 0]), labels) == 0.875
    assert auc(np.array([3, 1, 2, 0]), labels) == 1.0
    assert np.isnan(auc(np.zeros(4), np.ones(4)))


def test_the_t3_sample_keeps_a_clean_share_and_draws_damage_kinds_evenly(monkeypatch) -> None:
    monkeypatch.setattr(t3_d3, "LIMITS", {"train": 100, "val": 10, "test": 10})
    rows = [{"split": "train", "kind": "clean", "row_id": f"c{n}"} for n in range(200)]
    rows += [{"split": "train", "kind": kind, "row_id": f"{kind}{n}"} for kind in ("pop", "jitter") for n in range(500)]
    rows += [{"split": "val", "kind": "pop", "row_id": f"v{n}"} for n in range(50)]
    picked = t3_d3._pick(rows, "train", np.random.default_rng(0))
    kinds = [r["kind"] for r in picked]
    assert kinds.count("clean") == 35 and kinds.count("pop") == kinds.count("jitter") == 32
    assert all(r["split"] == "train" for r in picked)


def test_a_sample_that_passes_its_rule_beats_one_that_fails_and_a_crab_walk_loses_to_a_straight_one(monkeypatch) -> None:
    spec = make_rig("humanoid", seed=2)
    clip = MotionClip.rest(spec)
    monkeypatch.setattr("forge_motion.exam_rules.score", lambda spec, family, action, clip: {"pass": clip.name == "good"})
    good = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=clip.root_translation,
                      name="good")
    assert dpo.quality(spec, "humanoid", "jump", good, 0.0)[0] > dpo.quality(spec, "humanoid", "jump", clip, -3.0)[0]
    monkeypatch.setattr("forge_motion.exam_rules.score", lambda spec, family, action, clip: {"pass": True})   # both pass
    monkeypatch.setattr("forge_motion.deliver.align_travel", lambda spec, clip: (clip, 20.0 if clip.name == "crab" else 0.0))
    crab = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations, root_translation=clip.root_translation,
                      name="crab")
    assert dpo.quality(spec, "humanoid", "walk_forward", crab, 0.0)[0] < dpo.quality(spec, "humanoid", "walk_forward", good, 0.0)[0]


def test_critic_batches_stay_within_the_token_budget_and_cover_every_item() -> None:
    joints = [24] * 50 + [65] * 10 + [150] * 3
    chunks = t3_d3.budget_chunks(joints)
    assert sorted(i for c in chunks for i in c) == list(range(len(joints)))
    assert all(len(c) * t3_d3.WINDOW * max(joints[i] for i in c) <= t3_d3.MAX_TOKENS or len(c) == 1 for c in chunks)


def test_caption_swaps_share_motion_and_caption_frequencies_in_each_split(tmp_path) -> None:
    from collections import Counter

    base, out = tmp_path / "base", tmp_path / "swapped"
    base.mkdir()
    rows = [{"split": split, "kind": "clean", "row_id": f"{split}-{action}", "file": f"{split}-{action}.npy",
             "caption": action, "action": action, "family": "humanoid", "source_id": "reference", "skeleton": "rig"}
            for split in ("train", "val", "test") for action in ("idle", "dance")]
    (base / "index.json").write_text(json.dumps({"items": rows, "skeletons": {"rig": {"joints": 8}}}), encoding="utf-8")
    assert t3_d3.balance_captions(base, out) == {"train": 2, "val": 2, "test": 2}
    items = json.loads((out / "index.json").read_text(encoding="utf-8"))["items"]
    for split in ("train", "val", "test"):
        good = [r for r in items if r["split"] == split and r["kind"] == "clean"]
        bad = [r for r in items if r["split"] == split and r["kind"] == "text_mismatch"]
        for key in ("caption", "file"):
            assert Counter(r[key] for r in good) == Counter(r[key] for r in bad)
        assert all(r["file"] == r["match_file"] and r["action"] != r["caption"] for r in bad)
        assert t3_d3.caption_pair_metrics(good + bad, np.array([0, 2, 1, 2]))["accuracy"] == 0.75


def test_caption_swaps_control_source_and_rig_without_reusing_clips(tmp_path):
    base, out = tmp_path / "base", tmp_path / "result"
    base.mkdir()
    # The single-action rigs allow extra training pairs at the same joint count. Their
    # motion cannot establish a within-rig preference on validation or test.
    samples = [("a", "shared", "idle"), ("a", "shared", "dance"), ("a", "left", "jump"),
               ("a", "right", "turn"), ("b", "unpaired", "run")]
    rows = [{"split": s, "kind": "clean", "source_id": source, "skeleton": rig, "action": act,
             "row_id": s+act, "file": s+act, "caption": act, "family": "humanoid"}
            for s in ("train", "val", "test") for source, rig, act in samples]
    skeletons = {rig: {"joints": 12} for _, rig, _ in samples}
    (base / "index.json").write_text(json.dumps({"items": rows, "skeletons": skeletons}), encoding="utf-8")
    assert t3_d3.balance_captions(base, out) == {"train": 4, "val": 2, "test": 2}
    swaps = [r for r in json.loads((out / "index.json").read_text())["items"] if r["kind"] == "text_mismatch"]
    assert len({r["file"] for r in swaps}) == len(swaps)
    originals = {r["file"]: r for r in rows}
    for row in swaps:
        donor = originals[row["caption_file"]]
        assert donor["source_id"] == row["source_id"] and donor["split"] == row["split"]
        if row["split"] != "train":
            assert donor["skeleton"] == row["skeleton"]
