"""A limb's turn about its own length is continuous, and its joints stay where they were (23 December)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_motion.steady_cache import build, thrown_joints  # noqa: E402
from forge_motion.untwist import without_flips  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, quat_multiply  # noqa: E402
from text2model_forge.learn.motion_features import clip_features, features_to_clip, graph_distances, skeleton_features  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _swinging(spec, frames: int = 40) -> MotionClip:
    clip = MotionClip.rest(spec, frames)
    for n, joint in enumerate(spec.joints):
        if (joint.semantic or "").startswith(("thigh", "calf", "upper_arm", "lower_arm")):
            half = np.radians(35.0) * np.sin(np.linspace(0, 3.0, frames) + n) / 2
            clip.rotations[:, n, 0], clip.rotations[:, n, 3] = np.sin(half), np.cos(half)
    return clip


def _flipped(spec, clip: MotionClip, first: int, last: int, limb: str = "thigh_l", degrees: float = 170.0) -> MotionClip:
    """``clip`` with one limb turned about its own bone from ``first`` to ``last``, its child kept where it was."""
    names = [j.semantic for j in spec.joints]
    n = names.index(limb)
    child = next(k for k, j in enumerate(spec.joints) if j.parent_id == spec.joints[n].joint_id)
    bone = np.array(spec.joints[child].translation)
    half = np.radians(degrees) / 2
    turn = np.concatenate([bone / np.linalg.norm(bone) * np.sin(half), [np.cos(half)]])
    q = clip.rotations.copy()
    q[first:last, n] = quat_multiply(q[first:last, n], np.broadcast_to(turn, q[first:last, n].shape))
    q[first:last, child] = quat_multiply(np.broadcast_to(turn * [-1, -1, -1, 1], q[first:last, child].shape), q[first:last, child])
    return MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=q, root_translation=clip.root_translation)


def test_a_flip_is_taken_out_exactly_and_no_joint_moves() -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _swinging(spec)
    for limb in ("thigh_l", "upper_arm_r"):
        broken = _flipped(spec, clip, 12, 25, limb)
        assert thrown_joints(spec, broken)
        assert np.allclose(joint_positions(clip_world(spec, broken)), joint_positions(clip_world(spec, clip)), atol=1e-9)     # nobody saw it
        mended, jumps = without_flips(spec, broken)
        assert jumps == 2 and not thrown_joints(spec, mended)
        assert np.abs(clip_world(spec, mended) - clip_world(spec, clip)).max() < 5e-3                 # to a tenth of a degree; the longer stretch was right


def test_a_sound_clip_a_real_twist_and_a_creature_are_returned_as_they_are() -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _swinging(spec)
    assert without_flips(spec, clip) == (clip, 0)
    slow = clip
    for frame in range(10, 30):                                                                  # a forearm turned over within 20 frames is a movement
        slow = _flipped(spec, slow, frame, 40, "lower_arm_l", 8.5)
    assert without_flips(spec, slow)[1] == 0
    beast = make_rig("quadruped", seed=4)
    moving = MotionClip.rest(beast, 10)
    assert without_flips(beast, moving)[0] is moving


def test_the_cache_gets_the_mended_window_and_loses_the_one_that_cannot_be_mended(tmp_path) -> None:
    spec = make_rig("humanoid", seed=4)
    old = tmp_path / "old"
    old.mkdir()
    np.savez(old / "skel.npz", skeleton=skeleton_features(spec), graph=graph_distances(spec).astype(np.int16),
             names=np.array([j.semantic or j.joint_id for j in spec.joints]), spec_json=np.array(spec.model_dump_json()))
    sound = _swinging(spec)
    thrown = _swinging(spec)
    names = [j.semantic for j in spec.joints]
    thrown.rotations[20, names.index("upper_arm_l")] = [np.sin(1.2), 0.0, 0.0, np.cos(1.2)]       # the arm itself is elsewhere for a frame
    clips = []
    for n, (clip, split) in enumerate(((sound, "train"), (_flipped(spec, sound, 12, 25), "train"), (thrown, "train"), (thrown, "val"))):
        np.save(old / f"clip_{n}.npy", clip_features(spec, clip))
        clips.append({"clip": str(n), "file": f"clip_{n}.npy", "skeleton": "a", "family": "humanoid", "split": split, "frames": 40, "caption": "x", "action": "dance"})
    (old / "index.json").write_text(json.dumps({"window": 40, "clips": clips, "skeletons": {"a": {"file": "skel.npz", "joints": len(names), "root": 0}}}), encoding="utf-8")
    np.savez(old / "captions.npz", texts=np.array(["x"]), embeddings=np.zeros((1, 4), np.float32))
    np.savez(old / "stats.npz", mean=np.zeros(12), std=np.ones(12))
    census = build(old, tmp_path / "new", workers=1, log=lambda _: None)
    index = json.loads((tmp_path / "new/index.json").read_text(encoding="utf-8"))
    assert [c["clip"] for c in index["clips"]] == ["0", "1", "3"] and census["left_out"] == 1
    mended = features_to_clip(spec, np.load(index["clips"][1]["file"]))
    assert not thrown_joints(spec, mended) and thrown_joints(spec, features_to_clip(spec, np.load(old / "clip_1.npy")))
    assert (tmp_path / "new/stats.npz").exists()                                                 # the old statistics: a model goes on from where it is


def test_a_training_window_with_a_thrown_joint_or_a_leap_is_left_out_and_the_others_stay(tmp_path) -> None:
    """23 December: the checker found a joint thrown in one frame in 756 of the people's training windows and a leap in 104."""
    from forge_motion import clean_cache

    spec = make_rig("humanoid", seed=4)
    old = tmp_path / "old"
    old.mkdir()
    np.savez(old / "skel.npz", skeleton=skeleton_features(spec), graph=graph_distances(spec).astype(np.int16),
             names=np.array([j.semantic or j.joint_id for j in spec.joints]), spec_json=np.array(spec.model_dump_json()))
    names = [j.semantic for j in spec.joints]
    sound, thrown, cut = _swinging(spec), _swinging(spec), _swinging(spec)
    thrown.rotations[20, names.index("hand_l")] = [np.sin(1.2), 0.0, 0.0, np.cos(1.2)]           # a hand, which the steady cache keeps
    half = np.radians(40.0) / 2
    x, y, z, w = cut.rotations[20:, names.index("thigh_l")].T                                       # the leg is 40 degrees further round from here on
    cut.rotations[20:, names.index("thigh_l")] = np.stack([w * np.sin(half) + x * np.cos(half), y * np.cos(half) + z * np.sin(half),
                                                           z * np.cos(half) - y * np.sin(half), w * np.cos(half) - x * np.sin(half)], axis=1)
    clips = []
    for n, (clip, split) in enumerate(((sound, "train"), (thrown, "train"), (cut, "train"), (thrown, "val"))):
        np.save(old / f"clip_{n}.npy", clip_features(spec, clip))
        clips.append({"clip": str(n), "file": f"clip_{n}.npy", "skeleton": "a", "family": "humanoid", "split": split, "frames": 40, "caption": "x",
                      "action": "dance", "source_id": "test"})
    (old / "index.json").write_text(json.dumps({"window": 40, "clips": clips, "skeletons": {"a": {"file": "skel.npz", "joints": len(names), "root": 0}}}), encoding="utf-8")
    np.savez(old / "captions.npz", texts=np.array(["x"]), embeddings=np.zeros((1, 4), np.float32))
    np.savez(old / "stats.npz", mean=np.zeros(12), std=np.ones(12))
    census = clean_cache.build(old, tmp_path / "new", workers=1, log=lambda _: None)
    index = json.loads((tmp_path / "new/index.json").read_text(encoding="utf-8"))
    assert [c["clip"] for c in index["clips"]] == ["0", "3"]                                         # a validation window stays as it is
    assert census["left_out"] == 2 and census["by_fault"] == {"jumps": 1, "leaps": 1} and (tmp_path / "new/stats.npz").exists()


def test_a_joint_thrown_in_one_frame_is_carried_there_over_a_few_and_a_fast_limb_is_left_alone() -> None:
    """23 December: 118 of T2's 1,320 people's clips held a cut, an arm raised in one frame and hanging in the next."""
    from forge_motion.untwist import without_cuts

    spec = make_rig("humanoid", seed=4)
    names = [j.semantic for j in spec.joints]
    arm = names.index("lower_arm_l")
    clip = _swinging(spec, 60)
    cut = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    half = np.radians(150.0) / 2
    cut.rotations[30:, arm] = quat_multiply(cut.rotations[30:, arm], np.broadcast_to([0.0, np.sin(half), 0.0, np.cos(half)], (30, 4)))
    turn = lambda c: np.degrees(2 * np.arccos(np.abs((c.rotations[1:, arm] * c.rotations[:-1, arm]).sum(-1)).clip(0, 1)))   # noqa: E731
    assert turn(cut).max() > 140.0
    eased, count = without_cuts(cut)
    assert count == 1 and turn(eased).max() < 45.0
    assert np.allclose(eased.rotations[:27], cut.rotations[:27]) and np.allclose(eased.rotations[34:], cut.rotations[34:])   # only the frames beside it
    assert np.allclose(np.delete(eased.rotations, arm, axis=1), np.delete(cut.rotations, arm, axis=1))                           # and only that joint
    same, none = without_cuts(clip)
    assert none == 0 and same is clip
    fast = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    for t in range(30, 60):                                                                # the same turn over five frames: a strike
        part = np.radians(150.0) * min(1.0, (t - 29) / 5.0) / 2
        fast.rotations[t, arm] = quat_multiply(fast.rotations[t, arm], np.array([0.0, np.sin(part), 0.0, np.cos(part)]))
    assert without_cuts(fast)[1] == 0
