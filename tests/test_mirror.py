"""Mirrored copies of thin actions, checked joint by joint (plan of 20 December, 4.2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import mirror as M  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, rest_world  # noqa: E402
from text2model_forge.learn.motion_features import clip_features  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _index(spec, name: str) -> int:
    return next(n for n, j in enumerate(spec.joints) if name in (j.semantic, j.joint_id))


def _raise_left_arm(spec, frames: int = 40, seed: int = 0) -> MotionClip:
    """Every joint turns a little at random, the left upper arm a lot, and the body drifts to +x."""
    rng = np.random.default_rng(seed)
    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations[:1], frames, axis=0).copy()
    rotations[..., :3] += rng.normal(scale=0.03, size=(1, rotations.shape[1], 3))
    rotations /= np.linalg.norm(rotations, axis=-1, keepdims=True)
    rotations[:, _index(spec, "upper_arm_l")] = axis_angle_to_quat(np.array([0.0, 1.0, 0.0]), -1.2)
    root = np.repeat(rest.root_translation[:1], frames, axis=0).copy()
    root[:, 0] += np.linspace(0.0, 0.4, frames)
    root[:, 1] -= np.linspace(0.0, 0.2, frames)
    return MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=root, name="raise")


def test_names_and_sentences_change_sides() -> None:
    assert [M.mirrored_name(n) for n in ("upper_arm_l", "front_foot_r", "left_hand", "head", "wing_L_1")] == [
        "upper_arm_r", "front_foot_l", "right_hand", "head", "wing_R_1"]
    assert M.mirrored_text("Left hand up, then the right one; a leftover stays.") == "Right hand up, then the left one; a leftover stays."


def test_a_mirrored_clip_raises_the_other_arm_and_goes_the_other_way() -> None:
    spec = make_rig("humanoid", seed=2)
    pair = M.partners(spec)
    assert pair is not None and pair[_index(spec, "hand_l")] == _index(spec, "hand_r")
    clip = _raise_left_arm(spec)
    flipped = M.mirror_clip(spec, clip, pair)
    before, after = clip_world(spec, clip)[..., :3, 3], clip_world(spec, flipped)[..., :3, 3]
    centre = rest_world(spec)[_index(spec, "pelvis"), 0, 3]
    for left, right in (("hand_l", "hand_r"), ("foot_l", "foot_r")):
        assert after[:, _index(spec, right), 2] == pytest.approx(before[:, _index(spec, left), 2], abs=1e-6)
        assert after[:, _index(spec, right), 0] - centre == pytest.approx(centre - before[:, _index(spec, left), 0], abs=1e-6)
        assert after[:, _index(spec, right), 1] == pytest.approx(before[:, _index(spec, left), 1], abs=1e-6)
    assert flipped.root_translation[-1, 0] - flipped.root_translation[0, 0] == pytest.approx(-0.4)
    again = M.mirror_clip(spec, flipped, pair)
    assert clip_world(spec, again)[..., :3, 3] == pytest.approx(before, abs=1e-6)          # a mirror twice is the clip
    moved = MotionClip(fps=30, joint_ids=list(clip.joint_ids), rotations=clip.rotations, root_translation=clip.root_translation,
                       translations=np.full(clip.rotations.shape[:2] + (3,), 0.01), name="stretch")
    assert M.mirror_clip(spec, moved, pair) is None                                          # a joint that slides: left out


def test_a_rig_that_is_not_symmetric_is_left_out(monkeypatch) -> None:
    spec = make_rig("humanoid", seed=2)
    lopsided = spec.model_copy(deep=True)
    lopsided.joints[_index(spec, "hand_l")].translation = tuple(
        v + 0.2 for v in lopsided.joints[_index(spec, "hand_l")].translation)
    assert M.partners(spec) is not None and M.partners(lopsided) is None
    wrong = list(M.partners(spec))
    a, b = _index(spec, "hand_l"), _index(spec, "hand_r")
    wrong[a], wrong[b] = a, b                                             # a wrong pairing fails the joint-by-joint check
    assert M.mirror_clip(spec, _raise_left_arm(spec), wrong) is None


def _cache(root: Path) -> tuple[Path, object]:
    spec = make_rig("humanoid", seed=2)
    root.mkdir()
    np.savez(root / "skel.npz", spec_json=np.array(spec.model_dump_json()))
    clip = _raise_left_arm(spec)
    np.save(root / "a.npy", clip_features(spec, clip).astype(np.float32))
    row = {"row_id": "r1", "clip": "r1|native", "split": "train", "family": "humanoid", "action": "block", "skeleton": "s",
           "file": "a.npy", "caption": "A person blocks on the left.", "paraphrases": ["A person parries."],
           "persona_captions": [], "props": [{"category": "shield", "hand": "l", "grip": "strap"},
                                             {"category": "sword", "hand": "r", "grip": "one_hand"}],
           "performance_id": "p1", "sampling_weight": 1.0}
    clips = [row, {**row, "row_id": "r2", "action": "walk_forward"}, {**row, "row_id": "r3", "split": "val"}]
    (root / "index.json").write_text(json.dumps({"window": 40, "clips": clips, "skeletons": {"s": {"file": "skel.npz", "joints": 1}}}),
                                     encoding="utf-8")
    texts = ["A person blocks on the left.", "A person parries."]
    np.savez(root / "captions.npz", texts=np.array(texts), embeddings=np.eye(2, 512, dtype=np.float32))
    np.save(root / "caption_tokens.npy", np.ones((2, 3, 512), np.float16))
    np.save(root / "caption_token_lengths.npy", np.array([3, 3], np.int64))
    np.savez(root / "stats.npz", mean=np.zeros(12), std=np.ones(12))
    return root, spec


def test_the_new_cache_holds_every_clip_and_the_mirrored_windows_of_the_named_actions(tmp_path, monkeypatch) -> None:
    cache, spec = _cache(tmp_path / "cache")
    monkeypatch.setattr("forge_motion.data.embed_texts", lambda texts, device="cpu", **kw: np.full((len(texts), 512), 0.5, np.float32))
    monkeypatch.setattr("forge_motion.data.embed_text_tokens",
                        lambda texts, device="cpu", **kw: (np.full((len(texts), 4, 512), 2.0, np.float16), np.full(len(texts), 4)))
    census = M.build(cache, tmp_path / "out", {"block"}, log=lambda _: None)
    assert (census["mirrored"], census["new_sentences"], census["by_action"]) == (1, 1, {"block": 1})
    index = json.loads((tmp_path / "out/index.json").read_text(encoding="utf-8"))
    assert [c["row_id"] for c in index["clips"]] == ["r1", "r2", "r3", "r1|mirror"]     # walk and validation are not mirrored
    row = index["clips"][-1]
    assert row["caption"] == "A person blocks on the right." and row["performance_id"] == "p1|mirror" and row["mirrored"]
    assert [(p["category"], p["hand"]) for p in row["props"]] == [("shield", "r"), ("sword", "l")]
    assert all(Path(c["file"]).is_absolute() and Path(c["file"]).is_file() for c in index["clips"])
    assert Path(index["skeletons"]["s"]["file"]).is_file()
    with np.load(tmp_path / "out/captions.npz") as data:
        assert list(data["texts"])[-1] == "A person blocks on the right." and float(data["embeddings"][-1][0]) == 0.5
    tokens = np.load(tmp_path / "out/caption_tokens.npy")
    assert tokens.shape == (3, 4, 512) and tokens[2].mean() == 2.0 and tokens[0, 3].sum() == 0 and tokens[0, 0, 0] == 1.0
    assert np.load(tmp_path / "out/caption_token_lengths.npy").tolist() == [3, 3, 4]
    features = np.load(row["file"])
    original = np.load(tmp_path / "cache/a.npy")
    hand_l, hand_r = _index(spec, "hand_l"), _index(spec, "hand_r")
    assert features[:, hand_r, 8] == pytest.approx(original[:, hand_l, 8], abs=1e-5)     # the other hand is now the one up
    with pytest.raises(ValueError, match="not empty"):
        M.build(cache, tmp_path / "out", {"block"}, log=lambda _: None)
