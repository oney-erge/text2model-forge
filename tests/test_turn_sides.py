"""The side a caption names is the side the clip turns to (21 December): past 180 degrees it was the other one."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import turn_sides as S  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions  # noqa: E402
from text2model_forge.learn.curation import profile_d21  # noqa: E402
from text2model_forge.learn.motion_features import clip_features  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402

PERSON = make_rig("humanoid", "L2", seed=1)


def about(axis: str, degrees) -> np.ndarray:
    """Quaternions (x, y, z, w) of turns about one axis."""
    half = np.radians(np.asarray(degrees, dtype=float)) / 2
    out = np.zeros((*half.shape, 4))
    out[..., "xyz".index(axis)], out[..., 3] = np.sin(half), np.cos(half)
    return out


def turning(degrees: float, frames: int = 60) -> MotionClip:
    rest = MotionClip.rest(PERSON)
    rotations = np.repeat(rest.rotations[:1], frames, axis=0).copy()
    root = next(n for n, joint in enumerate(PERSON.joints) if joint.parent_id is None)
    rotations[:, root] = about("z", np.linspace(0, degrees, frames))
    return MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=np.repeat(rest.root_translation[:1], frames, axis=0), name="t")


@pytest.mark.parametrize("degrees", [60.0, 170.0, 200.0, 330.0, 400.0, -60.0, -200.0, -330.0])
def test_a_turn_is_followed_through_every_frame_past_half_a_circle(degrees) -> None:
    clip = turning(degrees)
    assert S.net_turn(PERSON, clip) == pytest.approx(degrees, abs=0.5)
    measured = profile_d21.measure(PERSON, joint_positions(clip_world(PERSON, clip)), body_scale(PERSON), clip.fps)
    assert measured["turn_deg"] == pytest.approx(degrees, abs=2.0)          # from the poses' ends alone, 200 read as -160


def test_only_the_word_after_turning_changes_and_a_right_caption_is_left_alone() -> None:
    row = {"caption": "A person steps sideways to the left, turning right.",
           "paraphrases": ["A person sidesteps to the left while turning right.", "A person moves sideways to the left."], "persona_captions": []}
    fixed = S.corrected(row, 200.0)
    assert fixed["caption"] == "A person steps sideways to the left, turning left."
    assert fixed["paraphrases"] == ["A person sidesteps to the left while turning left.", "A person moves sideways to the left."]
    assert fixed["turn_side_corrected"] == 200.0 and row["caption"].endswith("turning right.")
    assert S.corrected(row, -90.0) is None                                   # already right
    assert S.corrected(row, 5.0) is None                                     # hardly turns: no side to name
    assert S.corrected({"caption": "A person steps to the left."}, -200.0) is None


def test_the_new_cache_has_the_measured_side_its_embeddings_and_every_clip(tmp_path, monkeypatch) -> None:
    cache, out = tmp_path / "cache", tmp_path / "new"
    cache.mkdir()
    np.savez(cache / "skel.npz", spec_json=np.array(PERSON.model_dump_json()))
    clips = []
    for n, (degrees, caption) in enumerate(((200.0, "A person turns around, turning right."), (150.0, "A person turns around, turning left."),
                                            (0.0, "A person waves."))):
        np.save(cache / f"{n}.npy", clip_features(PERSON, turning(degrees)).astype(np.float32))
        clips.append({"row_id": f"r{n}", "split": "val" if n == 1 else "train", "family": "humanoid", "action": "turn", "caption": caption,
                      "paraphrases": [caption.replace("turns around, ", "spins, ")], "persona_captions": [], "file": f"{n}.npy", "skeleton": "s"})
    old = [c["caption"] for c in clips]
    np.savez(cache / "captions.npz", texts=np.array(old), embeddings=np.arange(6, dtype=np.float32).reshape(3, 2))
    np.save(cache / "caption_tokens.npy", np.ones((3, 4, 2), np.float16))
    np.save(cache / "caption_token_lengths.npy", np.array([4, 4, 4]))
    np.savez(cache / "stats.npz", mean=np.zeros(2))
    (cache / "index.json").write_text(json.dumps({"window": 60, "clips": clips, "skeletons": {"s": {"file": "skel.npz"}}}), encoding="utf-8")
    monkeypatch.setattr("forge_motion.data.embed_texts", lambda texts, device: np.full((len(texts), 2), 9.0))
    monkeypatch.setattr("forge_motion.data.embed_text_tokens", lambda texts, device: (np.full((len(texts), 5, 2), 9.0), np.full(len(texts), 5)))
    census = S.build(cache, out, log=lambda _: None)
    assert (census["captions_with_a_turn"], census["corrected"], census["by_cell"], census["new_sentences"]) == (2, 1, {"humanoid turn": 1}, 1)
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert [c["caption"] for c in index["clips"]] == ["A person turns around, turning left.", *old[1:]]
    assert index["clips"][0]["paraphrases"] == ["A person spins, turning left."] and index["turn_sides"]["corrected"] == 1
    assert [Path(c["file"]) for c in index["clips"]] == [(cache / f"{n}.npy").resolve() for n in range(3)]        # the motion is the same file
    with np.load(out / "captions.npz") as known:
        have = dict(zip(known["texts"].tolist(), known["embeddings"].tolist()))
    assert all(text in have for c in index["clips"] for text in (c["caption"],)) and have["A person spins, turning left."] == [9.0, 9.0]
    assert np.load(out / "caption_tokens.npy").shape == (4, 5, 2) and (out / "stats.npz").exists()
    with pytest.raises(ValueError, match="already"):
        S.build(cache, out, log=lambda _: None)
