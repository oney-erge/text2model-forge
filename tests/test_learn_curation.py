"""The shared curation package (``text2model_forge.learn.curation``, plan 4.5 v2, 1.10 v2, 6A)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation import skeletons
from text2model_forge.articulation.contracts import ArticulationSpec
from text2model_forge.learn import curation
from text2model_forge.learn.curation import gate, review, window


def _joint(joint_id, parent, translation, semantic=None):
    return {"joint_id": joint_id, "parent_id": parent, "kind": "ball" if parent else "fixed",
            "translation": translation, "rotation_xyzw": (0.0, 0.0, 0.0, 1.0), "semantic": semantic,
            "confidence": 1.0}


def _humanoid() -> ArticulationSpec:
    joints = [_joint("pelvis", None, (0.0, 0.0, 1.0), "pelvis"),
              _joint("head", "pelvis", (0.0, 0.0, 0.7), "head")]
    for side, x in (("l", 0.1), ("r", -0.1)):
        joints += [
            _joint(f"thigh_{side}", "pelvis", (x, 0.0, -0.05), f"thigh_{side}"),
            _joint(f"calf_{side}", f"thigh_{side}", (0.0, 0.0, -0.45), f"calf_{side}"),
            _joint(f"foot_{side}", f"calf_{side}", (0.0, 0.0, -0.45), f"foot_{side}"),
            _joint(f"upper_arm_{side}", "pelvis", (2 * x, 0.0, 0.5), f"upper_arm_{side}"),
            _joint(f"lower_arm_{side}", f"upper_arm_{side}", (0.0, 0.0, -0.3), f"lower_arm_{side}"),
        ]
    return ArticulationSpec(source_sha256="0" * 64, family="humanoid", coordinate_system="z-up", joints=joints)


def _turning_walk(spec: ArticulationSpec, *, swing_deg: float, turn_deg: float, frames: int = 120,
                  upside_down: bool = False) -> np.ndarray:
    """World positions of a figure whose thighs swing ±swing/2 in its own sagittal plane while it turns."""
    index = {joint.semantic: i for i, joint in enumerate(spec.joints)}
    positions = np.zeros((frames, len(spec.joints), 3))
    for f in range(frames):
        yaw = math.radians(turn_deg) * f / (frames - 1)
        forward = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        lateral = np.array([math.cos(yaw), math.sin(yaw), 0.0])  # toward the figure's left
        phase = math.sin(2 * math.pi * f / 30)
        sign = -1.0 if upside_down else 1.0
        pelvis = np.array([0.0, 0.0, 1.0])
        positions[f, index["pelvis"]] = pelvis
        positions[f, index["head"]] = pelvis + sign * np.array([0.0, 0.0, 0.7])
        for side, offset, phase_sign in (("l", 0.1, 1.0), ("r", -0.1, -1.0)):
            hip = pelvis + offset * lateral - np.array([0.0, 0.0, 0.05]) * sign
            angle = math.radians(swing_deg / 2) * phase * phase_sign
            thigh = 0.45 * (math.sin(angle) * forward - sign * math.cos(angle) * np.array([0.0, 0.0, 1.0]))
            positions[f, index[f"thigh_{side}"]] = hip
            positions[f, index[f"calf_{side}"]] = hip + thigh
            positions[f, index[f"foot_{side}"]] = hip + 2 * thigh
            shoulder = pelvis + 2 * offset * lateral + sign * np.array([0.0, 0.0, 0.5])
            positions[f, index[f"upper_arm_{side}"]] = shoulder
            positions[f, index[f"lower_arm_{side}"]] = shoulder - sign * np.array([0.0, 0.0, 0.3])
    return positions


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    curation.configure(tmp_path)
    return tmp_path


def test_configure_points_every_step_at_one_run(tmp_path: Path) -> None:
    from text2model_forge.learn.curation import convert, verify

    paths = curation.configure(tmp_path / "run", tmp_path / "downloads")
    assert paths.sources == (tmp_path / "downloads").resolve() / "sources"
    assert convert.RUN_ROOT == gate.RUN_ROOT == window.RUN_ROOT == verify.RUN_ROOT == review.RUN_ROOT
    assert convert.SOURCE_ROOT == (tmp_path / "downloads").resolve()
    assert window.MANIFEST_PATH == (tmp_path / "run").resolve() / "manifest.jsonl"
    assert curation.configure(tmp_path / "run").source_root == (tmp_path / "run").resolve()


def test_thigh_swing_is_read_in_the_pelvis_frame_whatever_the_turn() -> None:
    # Gate v1 took max - min of an angle signed by the larger world axis: any turning walk read 180°.
    spec = _humanoid()
    for turn in (0.0, 90.0, 180.0):
        swing = gate._thigh_swing_degrees(_turning_walk(spec, swing_deg=40.0, turn_deg=turn), spec)
        assert 34.0 < swing < 41.0, (turn, swing)


def test_an_upside_down_body_is_a_reader_failure() -> None:
    spec = _humanoid()
    upright = gate._inversion(_turning_walk(spec, swing_deg=40.0, turn_deg=0.0), spec, 1.7)
    inverted = gate._inversion(_turning_walk(spec, swing_deg=40.0, turn_deg=0.0, upside_down=True), spec, 1.7)
    assert upright == {"knee_above_hip_fraction": 0.0, "head_below_hips_fraction": 0.0}
    assert inverted["head_below_hips_fraction"] == 1.0
    assert inverted["knee_above_hip_fraction"] == 1.0


@pytest.mark.parametrize(("action", "source_label", "text", "agrees"), [
    ("walk_forward", "walk_forward", "walk", True),
    ("walk_forward", "walk_forward", "Chicken Walk", False),           # imitation (rule 1.10 v2)
    ("walk_forward", "walk_forward", "walking, stretching, punching", False),  # mixed activity
    ("walk_forward", "walk_forward", "Mickey sneaky walk", False),      # style
    ("walk_forward", "walk_forward", "stair walk", False),              # 7A.3 must-not list
    ("idle", "idle", "Standing still", True),
    ("idle", "walk_forward", "B1 Stand To Walk", True),                 # a standing lead-in
    ("idle", "walk_forward", "careful walk and search", False),         # a pause in a walk is not idle
    ("idle", "walk_forward", "Dinosaur Walk", False),
])
def test_label_agreement(action: str, source_label: str, text: str, agrees: bool) -> None:
    assert window._source_agreement(action, source_label, text) is agrees


def _gate_file(run: Path, by_source: dict, results: list[dict]) -> None:
    (run / "gate.json").write_text(json.dumps({"gate_version": window.GATE_VERSION, "by_source": by_source,
                                                "thresholds": gate.THRESHOLDS, "results": results}), "utf-8")


def test_gate_policy_stops_a_source_only_for_reader_failures(run_dir: Path) -> None:
    counts = {"evaluated": 20, "passed": 19, "failed": 1, "reader_failed": 0, "content_failed": 1,
              "sample_evaluated": 20, "sample_reader_failed": 0}
    reader = dict(counts, reader_failed=1, content_failed=0, sample_reader_failed=1)
    _gate_file(run_dir, {"cmu-mocap": counts, "accad-open-motion": reader}, [
        {"source_id": "cmu-mocap", "take_id": "limp", "ok": False, "failures": ["thigh_swing"]},
        {"source_id": "accad-open-motion", "take_id": "tumbles", "ok": False, "failures": ["body_inverted"]},
    ])
    allowed, stopped, rejected = window._require_pre_window_gate()
    assert allowed == ["cmu-mocap"]
    assert [(entry["source_id"], entry["reason"]) for entry in stopped] == [
        ("accad-open-motion", "reader_failure_in_sample")]
    assert rejected["cmu-mocap/limp"] == ["thigh_swing"]


@pytest.mark.parametrize(("family", "expected"), [
    ("humanoid", "humanoid"), ("quadruped", "quadruped"), ("bird", "bird"), ("serpent", "serpent"),
    ("arthropod", "arthropod"), ("dragon", "dragon"),   # four legs and wings (reviewer ruling, 5 December)
])
def test_anatomy_family_reads_the_skeleton(family: str, expected: str) -> None:
    joints = [_joint(d.name, d.parent, (0.0, 0.0, 0.1) if d.parent else (0.0, 0.0, 1.0), d.name)
              for d in skeletons.template(family, "L1")]
    spec = ArticulationSpec(source_sha256="0" * 64, family=family, coordinate_system="z-up", joints=joints)
    assert review.anatomy_family(spec) == expected


def test_review_splits_and_shrinkage(tmp_path: Path) -> None:
    rows = [{"split": "train", "group_id": "g1", "action": "walk_forward", "source_id": "s"},
            {"split": "val", "group_id": "g1", "action": "walk_forward", "source_id": "s"},
            {"split": "test", "group_id": "g2", "action": "idle", "source_id": "s"}]
    checks = {item["check"]: item for item in review.check_splits(tmp_path, rows)}
    assert not checks["6A.6 groups stay in one split"]["ok"]
    assert checks["6A.6 test has every action"]["detail"] == "missing ['walk_forward']"
    previous = tmp_path / "previous"
    previous.mkdir()
    (previous / "manifest.jsonl").write_text(
        "\n".join(json.dumps({"source_id": "s", "action": "walk_forward"}) for _ in range(10)), "utf-8")
    [shrink] = review.check_shrinkage(rows, previous)
    assert not shrink["ok"] and "10 → 3 rows" in shrink["detail"]


D11 = Path(os.environ.get("T2MF_D11_RUN", "C:/Users/oneye/t2mf-native/train/t2-loco-data-v1.1"))


@pytest.mark.parametrize("take", sorted(review.REFERENCE_TAKES))
def test_reference_takes_read_inside_the_expected_ranges(take: str) -> None:
    # Rule 1.11: a check that has never been compared with a known-good take can measure nonsense.
    path = D11 / "converted" / "accad-open-motion" / f"{take}.npz"
    if not path.is_file():
        pytest.skip("D1.1 converted reference takes are not available")
    curation.configure(D11)
    result = gate.evaluate(gate._load_take(path))
    assert result["ok"], result["failures"]
    for metric, (low, high) in review.REFERENCE_TAKES[take].items():
        assert low <= result[metric] <= high, (metric, result[metric])


def test_the_exam_set_hashes_are_read_for_the_verifier(tmp_path: Path, monkeypatch) -> None:
    from text2model_forge.learn.curation.verify import exam_excluded_hashes

    exam = tmp_path / "train" / "exam-set-v1" / "exam_set.json"
    exam.parent.mkdir(parents=True)
    exam.write_text(json.dumps({"version": "exam-set-v1", "excluded_hashes": ["a" * 64, "b" * 64]}), encoding="utf-8")
    monkeypatch.setenv("FORGE_TRAIN_ROOT", str(tmp_path))
    assert exam_excluded_hashes() == {"a" * 64, "b" * 64}
    assert exam_excluded_hashes(tmp_path / "missing.json") == set()


def test_v1_1r1_keeps_styled_and_mixed_walks_out_of_the_neutral_label() -> None:
    # Reviewer pass 6A (5 December): texts from D1.1's rows that named a style or another activity.
    for text in ("sad walk forward", "confident walk forward", "fwd ball walk", "fix hair and walk forward",
                 "link arms, walk (2 subjects - subject b)"):
        assert not window._source_agreement("walk_forward", "walk_forward", text), text
    assert window._source_agreement("walk_forward", "walk_forward", "normal walk forward")
    styled = window._take_transition_text({"take_id": "cmu-131-10", "caption_original": "Start Walk Left"})
    assert "styled" in styled and not window._source_agreement("walk_forward", "walk_forward", styled)
    plain = window._take_transition_text({"take_id": "cmu-07-01", "caption_original": "walk"})
    assert window._source_agreement("walk_forward", "walk_forward", plain)


def _walk_signals(stand_frames: int) -> dict:
    """A straight 2 s walk at 1 m/s along -Y that stands still for its first ``stand_frames`` frames."""
    frames, fps = 60, 30.0
    y = np.array([-max(0.0, (f - stand_frames) / fps) for f in range(frames)])
    events = [(f, f + 8, 0.08) for f in range(stand_frames, frames - 8, 16)]
    return {"frames": frames, "fps": fps, "rest_height": 1.7, "glitch": np.zeros(frames, bool),
            "forward_vectors": np.tile([0.0, -1.0], (frames, 1)), "heading": np.zeros(frames),
            "root_xy": np.stack([np.zeros(frames), y], axis=1), "smoothed_speed": np.full(frames, 0.9),
            "left_events": events[::2], "right_events": events[1::2],
            "left_contact": np.ones(frames, bool), "right_contact": np.ones(frames, bool),
            "head_height_h": np.full(frames, 0.97), "penetration_fraction": 0.0, "near_floor_speed_p95_h_s": 0.2}


def test_v1_1r1_a_walk_window_walks_from_its_first_half_second() -> None:
    thresholds = window._thresholds()
    assert thresholds["version"] == "v1.1r1"
    walking = window._measure_window(_walk_signals(0), thresholds, 0)
    assert walking["action"] == "walk_forward" and walking["edge_motion_share_start"] > 0.9
    start_up = window._measure_window(_walk_signals(20), thresholds, 0)
    assert start_up.get("action") != "walk_forward" and start_up["edge_motion_share_start"] < 0.25
