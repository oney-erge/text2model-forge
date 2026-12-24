"""Windows that their source describes itself: sword guards, pushes, and how they enter a cache (24 December)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_motion import guards, karate, pushes, told  # noqa: E402
from forge_motion.told import Told, swapped  # noqa: E402
from test_events import _cache, _Here, _joint, _take  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, clip_world, joint_positions  # noqa: E402
from text2model_forge.learn.synth.rigs import body_scale, make_rig  # noqa: E402
from text2model_forge.learn.curation import profile_d21  # noqa: E402
from text2model_forge.learn.motion_features import features_to_clip  # noqa: E402

FPS = 30.0


def _hands(spec, frames: int, raised: tuple[int, ...]) -> MotionClip:
    """A standing person whose arms go up at the ``raised`` frames, stay for half a second and come back."""
    clip = MotionClip.rest(spec, frames)
    clip.fps = FPS
    t = np.arange(frames)
    share = sum((np.clip((t - at) / 5 + 0.5, 0, 1) * np.clip((at + 20 - t) / 8 + 0.5, 0, 1) for at in raised), np.zeros(frames))
    for side in "lr":
        half = np.radians(-150 * share) / 2
        clip.rotations[:, _joint(spec, f"upper_arm_{side}")] = np.stack([np.sin(half), 0 * half, 0 * half, np.cos(half)], axis=1)
    return clip


def test_left_and_right_change_places_in_the_mirrored_sentence() -> None:
    assert swapped("parries on the left with the right hand") == "parries on the right with the left hand"


@pytest.mark.parametrize("high, across, words", [(1.2, 0.0, "high"), (1.2, 0.1, "high on the left"), (0.5, -0.1, "on the right"), (0.5, 0.0, ""), (0.0, 0.0, "low")])
def test_a_guard_is_named_by_where_the_hands_arrive(high, across, words) -> None:
    assert guards.place(high, across) == words
    assert all("  " not in text and "{" not in text for text in guards.said("one", words))


def test_a_parry_and_its_way_back_are_one_and_two_are_several() -> None:
    spec = make_rig("humanoid", seed=4)
    one = guards.told(_take(spec, _hands(spec, 400, (150,))))
    blocks = [window for window in one if window.action == "block"]
    assert len(blocks) == 1 and "parries a blow high" in blocks[0].said[0]
    assert abs(blocks[0].start + guards.AT - 150) <= 8                                                # the parry is at its place in the window
    assert any(window.action == "idle" and "stands on guard" in window.said[0] for window in one)
    assert not [window for window in guards.told(_take(spec, _hands(spec, 130, (30,)))) if window.action == "block"]      # its window would start before the take
    several = [window for window in guards.told(_take(spec, _hands(spec, 400, (150, 195)))) if window.action == "block"]
    assert len(several) == 2 and all("several blows" in window.said[0] for window in several)


def test_a_told_window_is_cut_where_it_was_said_with_its_mirror_image(tmp_path, monkeypatch) -> None:
    spec = make_rig("humanoid", seed=4)
    take = _take(spec, _hands(spec, 400, (150,)))
    window = Told(100, "block", ("A person blocks on the left.", "Blocks."), ("A person blocks on the right.", "Blocks."), "p-guard")
    take.provenance["told"] = [vars(window) | {"said": list(window.said), "mirrored": list(window.mirrored)}, vars(window) | {"start": 350}]
    monkeypatch.setattr(profile_d21, "load_take", lambda _: take)
    rows = told.windows(("take", str(tmp_path)))
    assert [row["caption"] for row in rows] == ["A person blocks on the left.", "A person blocks on the right."]        # the second one is too late to be cut
    assert [row["mirrored"] for row in rows] == [False, True] and rows[0]["said"] == ["Blocks."]
    spec_of = type(spec).model_validate_json(rows[0]["spec"])
    hand = joint_positions(clip_world(spec_of, features_to_clip(spec_of, np.load(rows[0]["file"]).astype(float))))[:, _joint(spec_of, "hand_l"), 2]
    assert len(hand) == 120 and 48 <= int(np.argmax(hand > (hand.min() + hand.max()) / 2)) <= 54


def test_told_windows_enter_a_cache_and_nothing_else_changes(tmp_path, monkeypatch) -> None:
    from forge_motion import manifest, mirror

    spec = make_rig("humanoid", seed=4)
    standing = MotionClip.rest(spec, 120)
    standing.fps = FPS
    old = _cache(tmp_path, spec, [({"action": "block", "caption": "A person blocks.", "source_id": "sam"}, standing)])
    takes = {}
    for n in range(12):
        take = _take(spec, _hands(spec, 400, (150,)), f"take-{n:02d}")
        take.source_id, take.performer_id = "inria-push-recovery", f"person-{n:02d}"
        take.provenance["told"] = [{"start": 100, "action": "block", "said": ["A person blocks high."], "mirrored": ["A person blocks high."], "part": f"p{n}"}]
        path = tmp_path / "run/converted/x" / f"take-{n:02d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        takes[path.stem] = take
    monkeypatch.setattr(profile_d21, "load_take", lambda path: takes[Path(path).stem])
    monkeypatch.setattr(told, "ProcessPoolExecutor", _Here)
    monkeypatch.setattr(manifest, "data_root", lambda: tmp_path)
    written = {}
    monkeypatch.setattr(mirror, "copy_with_sentences", lambda cache, out, index, clips, sentences, note: written.update(clips=clips, sentences=sentences))
    census = told.add(old, tmp_path / "new", [tmp_path / "run"], log=lambda _: None)
    before = json.loads((old / "index.json").read_text(encoding="utf-8"))["clips"]
    new = written["clips"][len(before):]
    assert written["clips"][:len(before)] == before and written["sentences"] == {"A person blocks high."}
    assert len(new) == 24 and {clip["group_id"].rsplit(":", 1)[1] for clip in new if clip["split"] == "val"} == {"person-00"}  # one person in twelve
    assert all(clip["sampling_weight"] == pytest.approx(0.25) for clip in new)                          # what the old performance weighs
    assert census["performances"] == {"block": 22}


def _markers(frames: int = 1500, push: int = 700, lean: float = 0.12, step: float = 0.0, leave: int = 0) -> dict[str, np.ndarray]:
    """A standing person's markers at 200 a second, Z up, facing -Y, who from ``push`` on leans to the left (+X) for a second."""
    t = np.arange(frames)
    away = lean * np.exp(-((t - push - 100) / 60.0) ** 2) + (np.clip((t - leave) / 300, 0, 1) if leave else 0)
    moved = step * np.clip((t - push - 40) / 60, 0, 1)
    out = {}

    def put(name: str, x: float, y: float, z: float) -> None:
        out[name] = np.stack([x + moved + away * z / 1.6, np.full(frames, y), np.full(frames, z)], axis=1)

    for s, w in (("L", 1.0), ("R", -1.0)):
        for name, at in {"FHD": (0.07, -0.09, 1.66), "BHD": (0.07, 0.08, 1.66), "SHO": (0.18, 0, 1.45), "HUM": (0.24, 0.02, 1.12), "RAD": (0.30, 0.02, 1.12),
                         "WRA": (0.25, -0.12, 0.90), "WRB": (0.31, -0.10, 0.90), "CAR": (0.29, -0.16, 0.82), "FWT": (0.12, -0.10, 1.0), "BWT": (0.05, 0.10, 1.0),
                         "KNE": (0.14, 0, 0.50), "KNI": (0.05, 0, 0.50), "ANE": (0.13, 0.03, 0.09), "ANI": (0.06, 0.03, 0.09), "TOE": (0.10, -0.15, 0.04),
                         "HEE": (0.09, 0.08, 0.05)}.items():
            put(s + name, w * at[0], at[1], at[2])
    return out


def _trial(tmp_path: Path, name: str, **how) -> tuple[Path, Path]:
    markers = _markers(**how)
    np.savez(tmp_path / f"{name}.npz", rate=200.0, names=np.array(list(markers)), points=np.stack(list(markers.values()), axis=1).astype(np.float32))
    t = np.arange(1500)
    np.savez(tmp_path / "force.npz", **{name: (80 * np.exp(-((t - 760) / 30.0) ** 2)).astype(np.float32)})
    return tmp_path / f"{name}.npz", tmp_path / "force.npz"


def test_joints_are_the_middles_of_their_markers_and_the_hips_lie_under_the_pelvis() -> None:
    markers = _markers()
    names, points = [*pushes.keypoint_fit.COCO17, *karate.EXTRA], pushes.keypoints(markers)
    assert np.isfinite(points).all() and points.shape == (1500, 23, 3)
    assert np.allclose(points[0, names.index("l_knee")], [0.095, 0, 0.50]) and np.allclose(points[0, names.index("r_wrist")], [-0.28, -0.11, 0.90])
    left, right = points[0, names.index("l_hip")], points[0, names.index("r_hip")]
    assert left[0] == pytest.approx(0.36 * 0.24) and right[0] == pytest.approx(-0.36 * 0.24) and 0.85 < left[2] < 0.97 and -0.1 < left[1] < 0.1
    assert points[0, names.index("nose"), 1] < points[0, names.index("l_ear"), 1]                      # the face looks where the toes point


@pytest.mark.parametrize("how, words", [({"step": 0.25}, "A person is pushed hard from the right and staggers to the left."),
                                        ({}, "A person is pushed from the right and sways to the left."),
                                        ({"lean": 0.02}, None), ({"leave": 1150}, None)])
def test_a_push_is_told_with_its_side_and_whether_a_step_follows(tmp_path, how, words) -> None:
    file, force = _trial(tmp_path, "S1_NI-PH0_1", **how)
    _, found = pushes.convert_file((str(file), str(force), str(tmp_path / "run")))
    assert found == (words is not None)                                                                # too small to be seen, or walking off: none
    if words:
        take = profile_d21.load_take(next((tmp_path / "run/converted" / pushes.SOURCE).glob("*.npz")))
        (window,) = take.provenance["told"]
        assert window["said"][0] == words and window["mirrored"][0] == swapped(words) and take.provenance["licence"] == "CC BY 4.0"
        assert abs(window["start"] + pushes.AT - 715 / 200 * 30) <= 3                                   # the force rises at its place in the window
        rows = told.windows((str(take.path), str(tmp_path)))
        spec = type(take.spec).model_validate_json(rows[0]["spec"])
        head = joint_positions(clip_world(spec, features_to_clip(spec, np.load(rows[0]["file"]).astype(float))))[:, _joint(spec, "head"), 0]
        assert head[45:].max() - head[0] > 0.08                                                        # to the person's left, who faces -Y


def test_no_push_is_called_a_flinch() -> None:
    texts = [text for angle in pushes.WAYS for strength in "LMH" for steps in (True, False) for text in pushes.said(angle, strength, steps)]
    assert not any("flinch" in text for text in texts) and not any("  " in text for text in texts)
