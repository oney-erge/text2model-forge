"""Karate capture as takes: joints from segment origins, blows, blocks, and what is said of them (23 December)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import event_cache, karate as K  # noqa: E402
from text2model_forge.articulation.contracts import ArticulationSpec  # noqa: E402
from text2model_forge.articulation.motion import clip_world, joint_positions  # noqa: E402
from text2model_forge.learn.curation import profile_d21  # noqa: E402
from text2model_forge.learn.motion_features import features_to_clip  # noqa: E402

RATE = 200.0


def _body(frames: int = 1000, kicks: tuple[int, ...] = (), arms_up: tuple[int, ...] = (), at=(0.0, 0.0), calibration: int = 0) -> dict[str, np.ndarray]:
    """One standing person's points in metres, Z up, facing -Y: thigh 0.45, shin 0.42. ``kicks``: frames at which the right leg swings up."""
    t = np.arange(frames)
    out: dict[str, np.ndarray] = {}

    def still(x, y, z):
        return np.tile(np.array([x + at[0], y + at[1], z], float), (frames, 1))

    pelvis = still(0, 0, 0.95)
    out |= {"PELO": pelvis, "PELA": pelvis + [0, -0.1, 0], "PELL": pelvis + [0.1, 0, 0], "PELP": pelvis + [0, 0, 0.1], "HEDA": still(0, -0.1, 1.65)}
    swing = sum((np.radians(95) * np.exp(-((t - k) / np.where(t < k, 25.0, 60.0)) ** 2) for k in kicks), np.zeros(frames))
    raised = sum((np.exp(-((t - k) / 40.0) ** 2) for k in arms_up), np.zeros(frames))[:, None]
    for side, x in (("L", 1.0), ("R", -1.0)):
        hip, turn = pelvis + [0.09 * x, 0, -0.05], swing if side == "R" else np.zeros(frames)
        thigh = np.stack([np.zeros(frames), -np.sin(turn), -np.cos(turn)], 1)
        shin_turn = turn - np.radians(8)
        shin = np.stack([np.zeros(frames), -np.sin(shin_turn), -np.cos(shin_turn)], 1)
        knee = hip + 0.45 * thigh
        ankle = knee + 0.42 * shin
        forward = np.stack([np.zeros(frames), -np.cos(shin_turn), np.sin(shin_turn)], 1)
        out |= {side + "FEO": knee, side + "FEP": knee - 0.1 * thigh, side + "TIO": ankle,
                side + "TOE": ankle + 0.14 * forward + 0.05 * shin, side + "HEE": ankle - 0.05 * forward + 0.05 * shin}
        shoulder = still(0.18 * x, 0, 1.4)
        down, up = np.array([0.02 * x, -0.1, -0.25]), np.array([-0.02 * x, -0.2, 0.1])
        elbow = shoulder + down * (1 - raised) + up * raised
        wrist = elbow + np.array([-0.05 * x, -0.2, 0.05]) * (1 - raised) + np.array([-0.08 * x, -0.05, 0.22]) * raised
        wide = np.clip((calibration - t) / 60 + 1, 0, 1)[:, None] * bool(calibration)                 # lowered within 0.3 s
        elbow, wrist = elbow + (shoulder + [0.27 * x, 0, 0] - elbow) * wide, wrist + (shoulder + [0.5 * x, 0, 0] - wrist) * wide
        out |= {side + "CLO": shoulder, side + "HUO": elbow, side + "RAO": wrist, side + "HNO": wrist + 0.08 * K._unit(wrist - elbow),
                side + "FHD": still(0.07 * x, -0.08, 1.62), side + "BHD": still(0.07 * x, 0.08, 1.62)}
    return out


def _save(folder: Path, name: str, bodies: dict[str, dict[str, np.ndarray]]) -> Path:
    path = folder / f"{name}.npz"
    np.savez(path, rate=RATE, who=np.array(list(bodies)), **{f"{who}:{key}": value for who, points in bodies.items() for key, value in points.items()})
    return path


def test_a_hip_is_found_from_the_pelvis_and_the_thighs_line() -> None:
    points = _body(kicks=(300, 700))
    joints = K.keypoints(points)
    names = [*K.keypoint_fit.COCO17, *K.EXTRA]
    for side, x in (("l", 1.0), ("r", -1.0)):
        found = joints[:, names.index(f"{side}_hip")]
        assert side == "l" or np.abs(found - (points["PELO"] + [0.09 * x, 0, -0.05])).max() < 1e-6       # the leg that swings fixes the point
        assert np.abs(np.cross(found - points[side.upper() + "FEO"], points[side.upper() + "FEP"] - points[side.upper() + "FEO"])).max() < 1e-6


def test_short_gaps_are_bridged_and_long_ones_end_the_take() -> None:
    track = np.tile(np.linspace(0, 1, 1000)[:, None, None], (1, 2, 3))
    track[300:320, 0] = np.nan                                                                       # 0.1 s
    track[600:700, 1] = np.nan                                                                       # 0.5 s
    out, real = K.at_30(track, RATE)
    assert len(out) == len(real) and np.isfinite(out).all()
    assert real[int(310 / RATE * 30)] and not real[int(650 / RATE * 30)]
    assert np.abs(out[:, 0, 0] - np.arange(len(out)) / 30 * RATE / 999).max() < 5e-3
    assert K._longest(real)[0] == 0


def test_a_kick_keeps_its_joints_and_its_foot_turns_with_its_markers(tmp_path) -> None:
    K.pc.configure(K.RunPaths.of(tmp_path))
    points = _body(kicks=(400,))
    done, start = K.take_of(points, RATE, "t", "p")
    spec, clip = done["spec"], done["clip"]
    where, h = joint_positions(clip_world(spec, clip)), done["measurements"]["rest_height"]
    index = {joint.semantic: n for n, joint in enumerate(spec.joints) if joint.semantic}
    peak = int(400 / RATE * 30)
    assert start == 0 and K.blows(points, RATE, "S02")[0] == pytest.approx(peak, abs=6)
    assert where[peak, index["foot_r"], 2] - where[0, index["foot_r"], 2] > 0.4 * h                   # the right leg is up
    assert abs(where[peak, index["foot_l"], 2] - where[0, index["foot_l"], 2]) < 0.01 * h
    turned = clip_world(spec, clip)[:, index["foot_r"], :3, :3]
    lifted = np.degrees(np.arccos(np.clip((np.trace(turned[0].T @ turned[peak]) - 1) / 2, -1, 1)))
    assert 80 < lifted < 110                                                                          # the foot goes with the shin, 95 degrees


def test_two_people_give_an_attack_and_an_answer_at_its_time(tmp_path) -> None:
    file = _save(tmp_path, "2017-02-20-B0001-S04-E04-T01", {"B0001": _body(arms_up=(420,)), "B0002": _body(kicks=(400,), at=(0, -1.5))})
    rows = dict(K.convert_file((str(file), str(tmp_path / "run"))))
    assert set(rows) == {"karate-S04-attack", "karate-S04-defend"}                                    # E04: the named one is attacked
    assert rows["karate-S04-defend"].endswith("B0001") and rows["karate-S04-attack"].endswith("B0002")
    take = profile_d21.load_take(next((tmp_path / "run/converted" / K.SOURCE).glob("*-B0001.npz")))
    assert take.provenance["licence"] == "CC0 1.0" and take.provenance["at"][0] == pytest.approx(60, abs=6)
    swapped = _save(tmp_path, "2017-02-20-B0001-S04-E03-T01", {"B0001": _body(kicks=(400,)), "B0002": _body(at=(0, -1.5))})
    assert dict(K.convert_file((str(swapped), str(tmp_path / "run"))))["karate-S04-attack"].endswith("B0001")
    assert K.convert_file((str(_save(tmp_path, "2017-02-20-B0001-S06-E01-T01", {"B0001": _body()})), str(tmp_path / "run"))) == []


def test_windows_name_the_foot_count_the_blows_and_leave_the_calibration_pose_out(tmp_path) -> None:
    def windows(name: str, body: dict, task: str) -> list[dict]:
        K.convert_file((str(_save(tmp_path, name, {"B0001": body})), str(tmp_path / "run")))
        file = next((tmp_path / "run/converted" / K.SOURCE).glob(f"*{name}*"))
        return event_cache._cut_blows((str(file), file.stem, task, str(tmp_path)))

    one = windows("2017-02-20-B0001-S02-E01-T01", _body(frames=1100, kicks=(420,)), "karate-S02-attack")
    assert [row["caption"] for row in one] == ["A person throws a front kick with the right foot.", "A person throws a front kick with the left foot."]
    assert "A person kicks." in one[0]["said"] and one[0]["performance"].endswith("B0001-S02-attack") and one[1]["mirrored"]
    two = windows("2017-02-20-B0001-S02-E01-T02", _body(frames=1300, kicks=(420, 720)), "karate-S02-attack")
    assert two[0]["caption"] == "A person throws two front kicks in a row with the right foot." and "A person kicks." not in two[0]["said"]
    assert windows("2017-02-20-B0001-S03-E01-T01", _body(frames=1100, kicks=(420,), calibration=280), "karate-S03-attack") == []


def test_no_window_shows_the_arms_on_their_way_out_of_the_calibration_pose(tmp_path) -> None:
    """The pose alone is not enough: its last frames and the arms coming down were left in one window of ten."""
    kept = 0
    for calibration in range(20, 62, 4):
        folder = tmp_path / str(calibration)
        folder.mkdir()
        file = _save(folder, "2017-02-20-B0001-S03-E01-T01", {"B0001": _body(frames=1100, kicks=(420,), calibration=calibration)})
        (_, take_id), = K.convert_file((str(file), str(folder / "run")))
        file = next((folder / "run/converted" / K.SOURCE).glob(f"*{take_id}*"))
        for row in event_cache._cut_blows((str(file), take_id, "karate-S03-attack", str(folder))):
            spec = ArticulationSpec.model_validate_json(row["spec"])
            points = clip_world(spec, features_to_clip(spec, np.load(row["file"]).astype(float)))[..., :3, 3]
            hand = [next(n for n, joint in enumerate(spec.joints) if joint.semantic == name) for name in ("hand_l", "hand_r")]
            apart = np.linalg.norm(points[:, hand[0]] - points[:, hand[1]], axis=1) / 1.75
            assert apart.max() < 0.52, calibration
            kept += 1
    assert kept >= 4


def test_arms_thrown_wide_by_a_blow_are_not_the_calibration_pose() -> None:
    class Spec:
        joints = [type("J", (), {"semantic": name})() for name in ("hand_l", "hand_r", "upper_arm_l", "upper_arm_r")]

    positions = np.tile(np.array([[0.15, 0, 1.0], [-0.15, 0, 1.0], [0.15, 0, 1.4], [-0.15, 0, 1.4]]), (60, 1, 1))
    wide = np.array([[0.75, 0, 1.4], [-0.75, 0, 1.4]])
    positions[20:24, :2] = wide
    assert not K.arms_out(Spec, positions, 1.75).any()
    positions[40:, :2] = wide
    assert np.flatnonzero(K.arms_out(Spec, positions, 1.75)).tolist() == list(range(40, 60))


def test_every_task_that_is_said_is_an_action_with_its_place_in_the_window() -> None:
    from forge_motion.events import MOVEMENTS

    assert all(action in MOVEMENTS for action, *_ in K.SAID.values()) and "karate-S01-defend" not in K.SAID
    assert json.dumps([K.said(task, 1, "") for task in K.SAID]).count("  ") == 0
