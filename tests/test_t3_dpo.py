"""T3 v2's balanced sample of D3 and R7's preference score (plan R6, R7; 11 December)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import dpo, t3_d3  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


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
