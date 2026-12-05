from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import MotionClip
from text2model_forge.learn import previews


def _identity_quaternion() -> tuple[float, float, float, float]:
    return (0.0, 0.0, 0.0, 1.0)


def _spec() -> ArticulationSpec:
    return ArticulationSpec(
        source_sha256="0" * 64,
        family="humanoid",
        coordinate_system="right-handed y-up (BVH)",
        joints=[
            Joint(
                joint_id="hips",
                parent_id=None,
                kind="ball",
                translation=(0.0, 0.0, 0.0),
                rotation_xyzw=_identity_quaternion(),
                semantic="hips",
                group="root",
                side="c",
                confidence=1.0,
            ),
            Joint(
                joint_id="hand_l",
                parent_id="hips",
                kind="ball",
                translation=(-0.3, 0.0, 1.0),
                rotation_xyzw=_identity_quaternion(),
                semantic="hand_l",
                group="arm",
                side="l",
                confidence=1.0,
            ),
            Joint(
                joint_id="hand_r",
                parent_id="hips",
                kind="ball",
                translation=(0.3, 0.0, 1.0),
                rotation_xyzw=_identity_quaternion(),
                semantic="hand_r",
                group="arm",
                side="r",
                confidence=1.0,
            ),
        ],
    )


def _clip(spec: ArticulationSpec, frames: int = 3, fps: float = 30.0) -> MotionClip:
    rotations = np.zeros((frames, len(spec.joints), 4))
    rotations[..., 3] = 1.0
    root_translation = np.column_stack((np.linspace(0.0, 0.2, frames), np.zeros(frames), np.zeros(frames)))
    contacts = np.zeros((frames, 1), dtype=bool)
    if frames > 1:
        contacts[1, 0] = True
    return MotionClip(
        fps=fps,
        joint_ids=[joint.joint_id for joint in spec.joints],
        rotations=rotations,
        root_translation=root_translation,
        contacts=contacts,
        contact_ids=["hand_l"],
        name="loco-test",
        source="test",
        licence="test",
    )


def _flag_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_motion_strip_writes_six_frame_preview(tmp_path) -> None:
    spec = _spec()
    out = tmp_path / "preview" / "motion.png"

    result = previews.motion_strip((spec, _clip(spec)), out, frame_count=3, dpi=50)

    assert result == out
    assert out.exists()
    assert out.stat().st_size > 1000


def test_motion_gif_writes_animated_preview(tmp_path) -> None:
    spec = _spec()
    out = tmp_path / "motion.gif"

    result = previews.motion_gif((spec, _clip(spec, frames=2)), out, target_fps=30.0, size_px=80)

    assert result == out
    assert out.exists()
    assert out.stat().st_size > 1000


def test_skeleton_overlay_draws_semantic_joint_labels(tmp_path, monkeypatch) -> None:
    labels: list[str] = []

    def record_text(self, x, y, text, *args, **kwargs) -> None:
        labels.append(str(text))

    monkeypatch.setattr("matplotlib.axes.Axes.text", record_text)
    spec = _spec()
    out = tmp_path / "overlay.png"

    result = previews.skeleton_overlay({"spec": spec, "clip": _clip(spec, frames=1)}, out, dpi=50)

    assert result == out
    assert out.exists()
    assert "hand_l" in labels
    assert "hand_r" in labels


def test_pair_strip_labels_corrupted_frames(tmp_path, monkeypatch) -> None:
    titles: list[str] = []

    def record_title(self, label, *args, **kwargs) -> None:
        titles.append(str(label))

    monkeypatch.setattr("matplotlib.axes.Axes.set_title", record_title)
    spec = _spec()
    clean = (spec, _clip(spec))
    corrupted = (spec, _clip(spec))
    out = tmp_path / "pair.png"

    result = previews.pair_strip(clean, corrupted, [1], out, frame_count=3, dpi=50)

    assert result == out
    assert out.exists()
    assert "frame 1 BAD" in titles


def test_write_mesh_render_npz_maps_behaviour_to_render_labels(tmp_path) -> None:
    out = tmp_path / "mesh_frames.npz"
    record = {
        "coordinate_system": "right-handed z-up",
        "vertices": [[0.0, 0.0, 0.0], [0.3, 0.0, 1.0], [-0.3, 0.0, 1.0], [0.0, 0.5, 0.0]],
        "faces": [[0, 1, 2], [0, 1, 3]],
        "behaviour": ["skin", "rigid_held", "cloth", "deformable_other"],
    }

    result = previews.write_mesh_render_npz(record, out)

    assert result == out
    with np.load(out) as data:
        assert data["rest"].shape == (4, 3)
        assert data["faces"].shape == (2, 3)
        assert data["frames"].shape == (1, 4, 3)
        assert np.array_equal(data["labels"], np.array([0, 1, 2, 3], dtype=np.int64))


def test_mesh_render_writes_npz_and_invokes_blender_adapter(tmp_path, monkeypatch) -> None:
    class FakeResult:
        returncode = 0
        stdout = "ok"
        stderr = ""

    calls: list[list[str]] = []

    def fake_run(command, *args, **kwargs):
        calls.append(list(command))
        return FakeResult()

    monkeypatch.setattr(previews.subprocess, "run", fake_run)
    out_dir = tmp_path / "render"
    record = {
        "vertices": [[0.0, 0.0, 0.0], [0.3, 0.0, 1.0], [-0.3, 0.0, 1.0]],
        "faces": [[0, 1, 2]],
        "labels": [0, 1, 3],
    }

    result = previews.mesh_render(record, out_dir, blender="fake-blender", size=64, select=[0, 2])

    command = calls[0]
    assert result == out_dir / "render.json"
    assert (tmp_path / "render_frames.npz").exists()
    assert command[0] == "fake-blender"
    assert _flag_value(command, "--frames") == str(tmp_path / "render_frames.npz")
    assert _flag_value(command, "--out") == str(out_dir)
    assert _flag_value(command, "--size") == "64"
    assert _flag_value(command, "--views") == "front,left,back,three_quarter"
    assert _flag_value(command, "--select") == "0,2"
