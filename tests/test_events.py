"""Windows cut around their movement, hit reactions laid over standing people, and limbs stored half a turn round (23 December)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import event_cache, events as E  # noqa: E402
from forge_motion.check import check  # noqa: E402
from forge_motion.exam_rules import hit_rule  # noqa: E402
from forge_motion.flinch import SIDES, flinch  # noqa: E402
from forge_motion.untwist import limbs_turned_back  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions, quat_multiply  # noqa: E402
from text2model_forge.learn.curation import profile_d21  # noqa: E402
from text2model_forge.learn.motion_features import clip_features, features_to_clip, graph_distances, skeleton_features  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402

FPS = 30


def _joint(spec, semantic: str) -> int:
    return next(n for n, joint in enumerate(spec.joints) if joint.semantic == semantic)


def _bend(clip: MotionClip, spec, semantic: str, degrees: np.ndarray, axis=(1.0, 0.0, 0.0)) -> None:
    half = np.radians(degrees) / 2
    clip.rotations[:, _joint(spec, semantic)] = np.concatenate([np.outer(np.sin(half), axis), np.cos(half)[:, None]], axis=1)


def _kicks(spec, frames: int, at: dict[int, str]) -> MotionClip:
    """A standing take in which a leg is thrown forward around each frame of ``at``."""
    clip = MotionClip.rest(spec, frames)
    clip.fps = FPS
    t = np.arange(frames)
    for side in ("l", "r"):
        swing = sum((80.0 * np.exp(-((t - frame) / np.where(t < frame, 4.0, 9.0)) ** 2) for frame, leg in at.items() if leg == side),
                    np.zeros(frames))                                                                  # out fast, back slowly
        _bend(clip, spec, f"thigh_{side}", -swing)
    return clip


def _take(spec, clip: MotionClip, name: str = "take-1") -> profile_d21.Take:
    return profile_d21.Take(path=Path(name), source_id="robomocap", take_id=name, performer_id="p1", rig_id="r", caption="", provenance={}, spec=spec,
                            clip=clip, positions=joint_positions(clip_world(spec, clip)), h=body_scale(spec))


def test_every_kick_of_a_take_is_found_with_its_foot() -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _kicks(spec, 420, {90: "r", 200: "l", 320: "r"})
    found = E.events(spec, joint_positions(clip_world(spec, clip)), body_scale(spec), FPS, "kick")
    assert [event.side for event in found] == ["right", "left", "right"]
    assert all(abs(event.frame - frame) <= 8 for event, frame in zip(found, (90, 200, 320)))
    assert E.events(spec, joint_positions(clip_world(spec, MotionClip.rest(spec, 200))), body_scale(spec), FPS, "kick") == []


def test_going_down_and_coming_up_are_told_apart() -> None:
    spec = make_rig("humanoid", seed=4)
    clip, h = MotionClip.rest(spec, 300), body_scale(spec)
    t = np.arange(300)
    clip.root_translation[:, 2] -= 0.3 * h * (np.clip((t - 80) / 20, 0, 1) - np.clip((t - 200) / 20, 0, 1))
    where = joint_positions(clip_world(spec, clip))
    down, up = E.events(spec, where, h, FPS, "crouch"), E.events(spec, where, h, FPS, "stand_up")
    assert len(down) == len(up) == 1
    assert abs(down[0].frame - 90) <= 3 and abs(up[0].frame - 210) <= 3


def test_the_movement_is_at_its_place_in_the_window_and_a_short_take_gives_none() -> None:
    spec = make_rig("humanoid", seed=4)
    take = _take(spec, _kicks(spec, 300, {150: "l"}))
    event = E.events(spec, take.positions, take.h, FPS, "kick")[0]
    window = E.cut(take, event, "kick")
    again = E.events(spec, joint_positions(clip_world(spec, window)), take.h, FPS, "kick")
    assert window.frames == E.WINDOW and len(again) == 1
    assert abs(again[0].frame - E.MOVEMENTS["kick"].at) <= 2
    assert E.cut(take, E.Event(20, 2.0), "kick") is None and E.cut(take, E.Event(290, 2.0), "kick") is None


@pytest.mark.parametrize(("plain", "action", "event", "turn", "said"), [
    ("A person kicks.", "kick", E.Event(0, 2.0, "right"), 0.0, "A person kicks with the right foot."),
    ("A person kicks, turning left.", "kick", E.Event(0, 2.0, "left"), 10.0, "A person kicks with the left foot."),
    ("A person throws.", "throw", E.Event(0, 2.0, "left"), -80.0, "A person throws with the left hand, turning right."),
    ("A person swings a heavy weapon with both hands.", "attack_strike", E.Event(0, 2.0, "left"), 0.0, "A person swings a heavy weapon with both hands."),
    ("A person dodges.", "dodge", E.Event(0, 0.2, "left", 0.15), 90.0, "A person dodges to the left, ducking."),
])
def test_the_sentence_names_what_this_window_shows(plain, action, event, turn, said) -> None:
    assert E.sentence(plain, action, event, turn) == said


@pytest.mark.parametrize("way", list(SIDES))
def test_a_hit_pushes_the_chest_its_way_and_the_feet_stay(way) -> None:
    spec = make_rig("humanoid", seed=4)
    clip = MotionClip.rest(spec, 120)
    clip.fps = FPS
    hit = flinch(spec, clip, way=way, strength=0.8, at=45, rng=np.random.default_rng(3))
    before, after, h = joint_positions(clip_world(spec, clip)), joint_positions(clip_world(spec, hit)), body_scale(spec)
    facing = profile_d21._facing(spec, before)[45]
    angle = np.radians(SIDES[way])
    toward = np.array([facing[0] * np.cos(angle) - facing[1] * np.sin(angle), facing[0] * np.sin(angle) + facing[1] * np.cos(angle)])
    moved = (after - before)[:, _joint(spec, "neck"), :2] @ toward / h
    assert np.abs(moved[:44]).max() < 1e-3 and moved.max() > 0.05 and abs(moved[-1]) < 0.02          # nothing before it, pushed its way, settled
    assert hit_rule(spec, "humanoid", "hit_react", hit)["pass"] and not check(spec, hit, "hit_react")["faults"]
    feet = [_joint(spec, "foot_l"), _joint(spec, "foot_r")]
    assert np.linalg.norm((after - before)[:, feet], axis=-1).max() < 0.02 * h


def test_a_hit_does_not_keep_what_was_said_of_the_stand_it_is_laid_over(tmp_path) -> None:
    """24 December: 15 of 600 hits kept a persona's sentence of the standing clip ("An old man stands..."), one draw in several."""
    spec = make_rig("humanoid", seed=4)
    clip = MotionClip.rest(spec, 120)
    clip.fps = FPS
    np.savez(tmp_path / "skeleton.npz", spec_json=spec.model_dump_json())
    np.save(tmp_path / "stand.npy", clip_features(spec, clip).astype(np.float32))
    base = {"row_id": "take-1", "clip": "take-1|native", "action": "idle", "caption": "A person stands.", "paraphrases": ["Someone stands."],
            "persona_captions": ["An old man stands with bent knees."], "style_token": "100style:old", "props": [], "performance_id": "take-1"}
    hit = event_cache._flinch((str(tmp_path / "skeleton.npz"), str(tmp_path / "stand.npy"), base, str(tmp_path), 1))
    assert hit["action"] == "hit_react" and "flinches" in hit["caption"]
    assert hit["persona_captions"] == [] and hit["style_token"] is None


def _bent_leg(spec, frames: int = 60) -> MotionClip:
    clip = MotionClip.rest(spec, frames)
    joint = spec.joints[_joint(spec, "calf_l")]
    middle = np.degrees((joint.lower + joint.upper) / 2)
    _bend(clip, spec, "calf_l", np.sign(middle) * (40.0 + 15.0 * np.sin(np.linspace(0, 6, frames))), joint.axis)
    _bend(clip, spec, "thigh_l", 20.0 * np.sin(np.linspace(0, 6, frames)))
    return clip


def _turned_round(spec, clip: MotionClip) -> MotionClip:
    """The left leg stored half a turn round: thigh and shin each turned about their own bone, every joint where it was."""
    names = ("thigh_l", "calf_l", "foot_l")
    where = [_joint(spec, name) for name in names]
    q = clip.rotations.copy()

    def half(joint) -> np.ndarray:
        axis = np.asarray(joint.translation, float)
        return np.concatenate([axis / np.linalg.norm(axis), [0.0]])

    back = np.array([-1.0, -1.0, -1.0, 1.0])
    thigh, shin, foot = (spec.joints[n] for n in where)
    about = [half(shin), half(foot)]
    q[:, where[0]] = quat_multiply(q[:, where[0]], about[0])
    for n, child, turn in ((where[1], shin, about[0]), (where[2], foot, about[1])):
        bind = np.asarray(child.rotation_xyzw, float)
        q[:, n] = quat_multiply(quat_multiply(quat_multiply(bind * back, turn * back), bind), q[:, n])
    q[:, where[1]] = quat_multiply(q[:, where[1]], about[1])
    return MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=q, root_translation=clip.root_translation)


def test_a_leg_stored_half_a_turn_round_is_turned_back_and_no_joint_moves() -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _bent_leg(spec)
    wrung = _turned_round(spec, clip)
    where = joint_positions(clip_world(spec, clip))
    assert np.allclose(joint_positions(clip_world(spec, wrung)), where, atol=1e-9)                    # nobody sees it in a skeleton
    assert np.abs(clip_world(spec, wrung) - clip_world(spec, clip)).max() > 1.0
    right, turned = limbs_turned_back(spec, wrung)
    assert turned == 1 and np.allclose(joint_positions(clip_world(spec, right)), where, atol=1e-9)
    assert np.abs(clip_world(spec, right) - clip_world(spec, clip)).max() < 1e-6
    assert limbs_turned_back(spec, clip) == (clip, 0)


def test_a_foot_that_points_backwards_is_turned_round_with_its_leg_or_alone() -> None:
    """The dance source has no ankles: the foot goes with the shin. Turned back without it, its toes pointed backwards (24 December)."""
    spec = make_rig("humanoid", seed=4)
    clip = _bent_leg(spec)
    foot = _joint(spec, "foot_l")
    turned_foot = _turned_round(spec, clip).rotations[:, foot]
    wrung = _turned_round(spec, clip)
    wrung.rotations[:, foot] = clip.rotations[:, foot]
    alone = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations.copy(), root_translation=clip.root_translation)
    alone.rotations[:, foot] = turned_foot
    for wrong in (wrung, alone):
        assert np.abs(clip_world(spec, wrong) - clip_world(spec, clip)).max() > 1.0
        right, turned = limbs_turned_back(spec, wrong)
        assert turned == 1 and np.abs(clip_world(spec, right) - clip_world(spec, clip)).max() < 1e-6


def _cache(tmp_path: Path, spec, clips: list[tuple[dict, MotionClip]]) -> Path:
    old = tmp_path / "old"
    old.mkdir()
    np.savez(old / "skel.npz", skeleton=skeleton_features(spec), graph=graph_distances(spec).astype(np.int16),
             names=np.array([j.semantic or j.joint_id for j in spec.joints]), spec_json=np.array(spec.model_dump_json()))
    rows = []
    for n, (row, clip) in enumerate(clips):
        np.save(old / f"clip_{n}.npy", clip_features(spec, clip).astype(np.float32))
        rows.append({"clip": str(n), "row_id": str(n), "file": f"clip_{n}.npy", "skeleton": "a", "family": "humanoid", "split": "train", "frames": 120,
                     "holdout": None, "paraphrases": [], "props": [], "sampling_weight": 0.25, "performance_id": f"perf-{n}", "group_id": f"src:p{n}", **row})
    (old / "index.json").write_text(json.dumps({"window": 120, "clips": rows, "skeletons": {"a": {"file": "skel.npz", "joints": len(spec.joints), "root": 0}}}),
                                    encoding="utf-8")
    return old


def test_dance_windows_lose_their_flips_first_and_a_thrown_joint_is_named(tmp_path) -> None:
    spec = make_rig("humanoid", seed=4)
    clip = _bent_leg(spec, 120)
    wrung = _turned_round(spec, clip)
    flipping = MotionClip(fps=FPS, joint_ids=clip.joint_ids, rotations=wrung.rotations.copy(), root_translation=clip.root_translation)
    flipping.rotations[50:58] = clip.rotations[50:58]                                                  # right for a moment, then round again
    thrown = _bent_leg(spec, 120)
    thrown.rotations[60, _joint(spec, "upper_arm_l")] = [np.sin(1.2), 0.0, 0.0, np.cos(1.2)]
    files = []
    np.savez(tmp_path / "skel.npz", spec_json=np.array(spec.model_dump_json()))
    for n, each in enumerate((clip, wrung, flipping, thrown)):
        files.append((n, str(tmp_path / f"{n}.npy")))
        np.save(files[-1][1], clip_features(spec, each).astype(np.float32))
    got = {position: (file, turned) for position, file, turned in event_cache._dancer((str(tmp_path / "skel.npz"), files, str(tmp_path)))}
    assert 0 not in got and got[3][0] == ""
    for n in (1, 2):
        mended = features_to_clip(spec, np.load(got[n][0]).astype(np.float64))
        assert np.abs(clip_world(spec, mended) - clip_world(spec, clip)).max() < 5e-3


def test_new_windows_replace_the_old_ones_keep_the_split_and_can_be_drawn(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from forge_motion import data, manifest, mirror
    from forge_motion.train import balanced_probabilities

    spec = make_rig("humanoid", seed=4)
    standing = MotionClip.rest(spec, 120)
    standing.fps = FPS
    kick = _kicks(spec, 120, {20: "l"})
    old = _cache(tmp_path, spec, [
        ({"row_id": "take-1-s0000", "action": "kick", "caption": "A person kicks.", "source_id": "robomocap", "group_id": "robomocap:p1"}, kick),
        ({"row_id": "take-9-s0000", "action": "kick", "caption": "A person kicks.", "source_id": "robomocap", "group_id": "robomocap:p9", "split": "val",
          "sampling_weight": None}, kick),
        ({"row_id": "stand", "action": "idle", "caption": "A person stands.", "source_id": "sam", "group_id": "sam:q"}, standing)])
    takes = tmp_path / "takes"
    takes.mkdir()
    (takes / "take-1.npz").write_bytes(b"")
    (tmp_path / "tasks.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(profile_d21, "load_take", lambda path: _take(spec, _kicks(spec, 420, {90: "r", 200: "l", 320: "r"})))
    monkeypatch.setattr(event_cache, "ProcessPoolExecutor", _Here)
    monkeypatch.setattr(manifest, "data_root", lambda: tmp_path)
    monkeypatch.setattr(data, "compute_stats", lambda *_, **__: None)
    written = {}

    def keep(cache, out, index, clips, sentences, note):
        written.update(clips=clips, index=index, note=note)

    monkeypatch.setattr(mirror, "copy_with_sentences", keep)
    census = event_cache.build(old, tmp_path / "new", [takes], [tmp_path / "tasks.json"], workers=1, log=lambda _: None)
    kicks = [clip for clip in written["clips"] if clip["action"] == "kick" and clip["split"] == "train"]
    assert census["replaced"] == 1 and "take-1-s0000" not in {clip["row_id"] for clip in written["clips"]}
    assert {clip["caption"] for clip in kicks} == {"A person kicks with the left foot.", "A person kicks with the right foot."}
    assert len(kicks) == 6 and all(clip["split"] == "train" and "A person kicks." in clip["paraphrases"] for clip in kicks)
    assert sum(clip["mirrored"] for clip in kicks) == 3
    train = [clip for clip in written["clips"] if clip["split"] == "train"]
    assert balanced_probabilities(train, cell_power=0.5).min() > 0                                    # every old kick was replaced: the cell still has a weight
    assert any(clip["action"] == "hit_react" and clip["source_id"] == "sam" for clip in train)


class _Here:
    """A process pool that works in this process, where the test's stand-ins are."""

    def __init__(self, *_, **__) -> None: ...

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None: ...

    def map(self, work, jobs, chunksize: int = 1):
        return map(work, list(jobs))


def test_no_wording_of_a_new_window_is_a_question_of_the_exam(tmp_path) -> None:
    said = event_cache._wordings("A person kicks with the left foot.", "A person kicks.", "kick", set())
    asked = next(text for text in said if text != "A person kicks.")
    folder = tmp_path / "exam-wording-v2"
    folder.mkdir()
    (folder / "confirm.json").write_text(json.dumps({"confirm": {"humanoid": {"kick": [asked.upper()]}}}), encoding="utf-8")
    left = event_cache._wordings("A person kicks with the left foot.", "A person kicks.", "kick", event_cache._exam_wordings(tmp_path))
    assert asked not in left and "A person kicks." in left and len(left) == len(said) - said.count(asked)


def test_a_new_source_enters_the_rights_record_that_a_model_is_released_with() -> None:
    """23 December: the karate windows went into a cache whose record, copied from the old one, did not name them."""
    from forge_motion.mirror import with_rights

    old = {"sources": ["100style"], "licence": {"use": "commercial", "sources": {"100style": "as it was read then"}}, "window": 120}
    clips = [{"source_id": "100style"}, {"source_id": "kyokushin-karate"}]
    new = with_rights(old, clips)
    assert new["sources"] == ["100style", "kyokushin-karate"] and new["licence"]["use"] == "commercial" and new["window"] == 120
    assert new["licence"]["sources"]["kyokushin-karate"].startswith("CC0") and new["licence"]["sources"]["100style"] == "as it was read then"
    assert with_rights(old, clips[:1]) is old
    with pytest.raises(ValueError, match="unregistered"):                                   # nothing enters without a licence that was read
        with_rights(old, [{"source_id": "found-somewhere"}])
