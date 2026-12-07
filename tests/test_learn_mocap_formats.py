from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import clip_world, rest_world
from text2model_forge.learn.mocap_formats import CMU_SCALE, read_amc, read_asf, read_bvh


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "clip.bvh"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_bvh_parses_hierarchy_and_motion(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
HIERARCHY
ROOT Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Chest
  {
    OFFSET 100 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 200 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.1
0 0 0 0 0 0 0 0 0
100 0 0 0 0 0 90 0 0
""",
    )

    result = read_bvh(path, scale=0.01)
    root = result.spec.joint("Root")
    chest = result.spec.joint("Chest")

    assert root.parent_id is None
    assert chest.parent_id == "Root"
    assert chest.translation == pytest.approx((1.0, 0.0, 0.0))
    assert result.clip.frames == 2
    assert result.clip.fps == pytest.approx(10.0)
    assert result.clip.root_translation[1] == pytest.approx((1.0, 0.0, 0.0))

    expected = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    assert result.clip.rotations[0, 1] == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert np.allclose(np.abs(result.clip.rotations[1, 1]), expected, atol=1e-12)


def test_read_bvh_rejects_child_position_channels(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
HIERARCHY
ROOT Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Chest
  {
    OFFSET 1 0 0
    CHANNELS 1 Xposition
  }
}
MOTION
Frames: 1
Frame Time: 0.1
0 0 0 0 0 0 0
""",
    )

    with pytest.raises(ValueError, match="child position channels"):
        read_bvh(path, scale=1.0)


def test_read_bvh_accepts_d1_accad_sample_when_available() -> None:
    sample = Path(os.environ.get("T2MF_D1_ACCAD_SAMPLE", ""))
    if not sample.is_file():
        pytest.skip("D1 ACCAD sample is not available")

    result = read_bvh(sample)
    assert result.clip.frames > 100
    assert len(result.spec.joints) > 20
    assert np.isfinite(result.clip.root_translation).all()
    assert np.isfinite(result.clip.rotations).all()


def _write_asf(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "rig.asf"
    path.write_text(text, encoding="utf-8")
    return path


def _write_amc(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "motion.amc"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_asf_amc_parses_hierarchy_and_motion(tmp_path: Path) -> None:
    asf_path = _write_asf(
        tmp_path,
        """
:root
end
:units
length 1
end
:bonedata
begin
name hip
id 1
direction 0 1 0
length 2
axis 0 0 0 XYZ
dof rx ry rz
end
begin
name knee
id 2
direction 0 -1 0
length 1
axis 0 0 0 XYZ
dof rx ry rz
end
end
:hierarchy
root hip
hip knee
end
""",
    )
    amc_path = _write_amc(
        tmp_path,
        """
1
root 1 0 0 0 0 0
hip 90 0 0
knee 0 0 0
2
root 1 0 0 0 90 0
hip 0 0 0
knee 0 0 0
""",
    )

    rig = read_asf(asf_path, scale=1.0)
    result = read_amc(amc_path, rig, fps=10.0, source="test", clip_name="minimal")

    root = result.spec.joint("root")
    hip = result.spec.joint("hip")
    knee = result.spec.joint("knee")
    assert root.parent_id is None
    assert hip.parent_id == "root"
    assert knee.parent_id == "hip"
    # Each joint sits where its segment starts; the leaf segment gets a tip joint at its end.
    assert hip.translation == pytest.approx((0.0, 0.0, 0.0))
    assert knee.translation == pytest.approx((0.0, 2.0, 0.0))
    assert result.spec.joint("knee_end").translation == pytest.approx((0.0, -1.0, 0.0))
    # Rotating the hip segment 90 degrees about X turns the hip segment itself: its end (the knee)
    # leaves (0, 2, 0) for (0, 0, +-2) instead of staying put while the shin swings.
    knee_world = clip_world(result.spec, result.clip)[0, [j.joint_id for j in result.spec.joints].index("knee"), :3, 3]
    assert knee_world == pytest.approx((1.0, 0.0, 2.0 if knee_world[2] > 0 else -2.0), abs=1e-9)
    assert result.clip.frames == 2
    assert result.clip.fps == pytest.approx(10.0)
    assert result.clip.root_translation[0] == pytest.approx((1.0, 0.0, 0.0))
    assert result.clip.root_translation[1] == pytest.approx((1.0, 0.0, 0.0))
    assert result.clip.rotations[1, 1] == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-12)
    assert np.allclose(np.abs(result.clip.rotations[0, 1]), (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)), atol=1e-12)
    assert np.allclose(np.abs(result.clip.rotations[1, 0]), (0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)), atol=1e-12)


def test_read_asf_amc_accepts_d1_cmu_sample_when_available() -> None:
    asf_path = Path(
        os.environ.get(
            "T2MF_D1_CMU_ASF",
            "C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/sources/cmu-mocap/_inspect/all_asfamc/subjects/07/07.asf",
        )
    )
    amc_path = Path(
        os.environ.get(
            "T2MF_D1_CMU_AMC",
            "C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/sources/cmu-mocap/_inspect/all_asfamc/subjects/07/07_01.amc",
        )
    )
    if not asf_path.is_file() or not amc_path.is_file():
        pytest.skip("D1 CMU sample is not available")

    rig = read_asf(asf_path)
    result = read_amc(
        amc_path,
        rig,
        fps=float(os.environ.get("T2MF_D1_CMU_FPS", "120")),
        source="cmu-mocap",
        clip_name="07_01",
    )
    joint_index = {joint.joint_id: index for index, joint in enumerate(result.spec.joints)}
    world = clip_world(result.spec, result.clip)
    pos = world[..., :3, 3]
    rest_pos = rest_world(result.spec)[..., :3, 3]

    assert result.clip.frames > 100
    assert rig.scale == pytest.approx(CMU_SCALE)
    for joint in result.spec.joints:
        if not joint.parent_id:
            continue
        child = joint_index[joint.joint_id]
        parent = joint_index[joint.parent_id]
        lengths = np.linalg.norm(pos[:, child] - pos[:, parent], axis=1)
        assert float(lengths.max() - lengths.min()) < 1e-6

    left_leg = [index for joint_id, index in joint_index.items() if joint_id.startswith("l") and any(part in joint_id for part in ("femur", "tibia", "foot", "toes"))]
    right_leg = [index for joint_id, index in joint_index.items() if joint_id.startswith("r") and any(part in joint_id for part in ("femur", "tibia", "foot", "toes"))]
    assert left_leg and right_leg
    assert np.mean([pos[:, index, 0].mean() for index in left_leg]) > np.mean([pos[:, index, 0].mean() for index in right_leg])

    left_foot = [index for joint_id, index in joint_index.items() if joint_id in {"lfoot", "ltoes"}]
    right_foot = [index for joint_id, index in joint_index.items() if joint_id in {"rfoot", "rtoes"}]
    foot = left_foot + right_foot
    lowest_foot = pos[:, foot, 1].min(axis=1)
    ground = float(np.percentile(lowest_foot, 5))
    left_min = float(pos[:, left_foot, 1].min() - ground)
    right_min = float(pos[:, right_foot, 1].min() - ground)
    assert abs(left_min) <= 0.03
    assert abs(right_min) <= 0.03

    def lift_starts(height: np.ndarray) -> list[int]:
        starts, armed = [], True
        for frame, value in enumerate(height - ground):
            if armed and value > 0.04:
                starts.append(frame)
                armed = False
            elif not armed and value < 0.015:
                armed = True
        return starts

    events = sorted([(f, "l") for f in lift_starts(pos[:, left_foot, 1].min(axis=1))]
                    + [(f, "r") for f in lift_starts(pos[:, right_foot, 1].min(axis=1))])
    assert any(a[1] != b[1] for a, b in zip(events, events[1:])), events

    # The femur's rotation pivots at the hip (just below the root), not at the knee: a reader that
    # places each joint at its segment's end applies every rotation one segment too far down, which
    # locks the thighs to the pelvis and leaves the upper arms in the T-pose.
    assert abs(rest_pos[joint_index["lfemur"], 1] - rest_pos[joint_index["root"], 1]) < 0.2
    assert rest_pos[joint_index["root"], 1] - rest_pos[joint_index["ltibia"], 1] > 0.3
    # And the thigh (hip to knee) swings as in walking (about 40-60 degrees).
    thigh = pos[:, joint_index["ltibia"]] - pos[:, joint_index["lfemur"]]
    thigh /= np.linalg.norm(thigh, axis=1, keepdims=True)
    swing = np.degrees(np.ptp(np.arctan2(thigh[:, 2], -thigh[:, 1])))
    assert swing > 30, swing


_TWO_BONE_ASF = """
:root
end
:units
length 1
end
:bonedata
begin
name hip
id 1
direction 0 1 0
length 2
axis 0 0 0 XYZ
dof rx ry rz
end
begin
name knee
id 2
direction 0 -1 0
length 1
axis 0 0 0 XYZ
dof rx ry rz
end
end
:hierarchy
root hip
hip knee
end
"""


def test_read_amc_composes_euler_angles_in_acclaim_order(tmp_path: Path) -> None:
    # Acclaim "rx ry rz" turns about X first, then Z, about fixed axes: R = Rz @ Ry @ Rx. With two
    # axes at 90 degrees the orders disagree. Rz(90) @ Rx(90) sends the hip segment (0, 2, 0) to
    # (0, 0, 2), so the knee sits at the root (1, 0, 0) plus (0, 0, 2). The BVH order Rx @ Rz would
    # send it to (-2, 0, 0).
    asf_path = _write_asf(tmp_path, _TWO_BONE_ASF)
    amc_path = _write_amc(tmp_path, "\n1\nroot 1 0 0 0 0 0\nhip 90 0 90\nknee 0 0 0\n")
    result = read_amc(amc_path, read_asf(asf_path, scale=1.0), fps=10.0)
    names = [joint.joint_id for joint in result.spec.joints]
    knee_world = clip_world(result.spec, result.clip)[0, names.index("knee"), :3, 3]
    assert knee_world == pytest.approx((1.0, 0.0, 2.0), abs=1e-9)


def test_read_amc_keeps_cmu_walk_upright_at_large_root_angles(tmp_path: Path) -> None:
    # CMU 81_02 ("walk forward") starts with the root at (-10, 87, -31) degrees. Under the wrong
    # Euler order the body tumbles: knees above hips and the head below the ankles in 154 of 544
    # frames.
    import zipfile

    archive = Path(
        os.environ.get(
            "T2MF_CMU_ZIP",
            "C:/Users/oneye/t2mf-native/train/t2-loco-data-v1/sources/cmu-mocap/allasfamc.zip",
        )
    )
    if not archive.is_file():
        pytest.skip("CMU archive is not available")
    with zipfile.ZipFile(archive) as bundle:
        for member in ("81.asf", "81_02.amc"):
            (tmp_path / member).write_bytes(bundle.read(f"all_asfamc/subjects/81/{member}"))
    result = read_amc(tmp_path / "81_02.amc", read_asf(tmp_path / "81.asf"), fps=120.0)
    index = {joint.semantic: i for i, joint in enumerate(result.spec.joints) if joint.semantic}
    pos = clip_world(result.spec, result.clip)[..., :3, 3]
    up = 1  # CMU is Y-up
    thigh = pos[:, index["calf_l"]] - pos[:, index["thigh_l"]]
    assert (thigh[:, up] < 0).all(), "a knee rose above its hip"
    assert (pos[:, index["head"], up] > pos[:, index["foot_l"], up] + 0.5).all(), "the body turned over"
    elevation = np.degrees(np.arccos(np.clip(-thigh[:, up] / np.linalg.norm(thigh, axis=1), -1.0, 1.0)))
    assert 20.0 < float(np.percentile(elevation, 95)) < 50.0
    arm = pos[:, index["lower_arm_l"]] - pos[:, index["upper_arm_l"]]
    arm_elevation = np.degrees(np.arccos(np.clip(-arm[:, up] / np.linalg.norm(arm, axis=1), -1.0, 1.0)))
    assert float(np.median(arm_elevation)) < 30.0


def test_read_bvh_accepts_child_positions_that_repeat_the_offset(tmp_path: Path) -> None:
    """Vicon-style exports write each bone's offset into its position channels every frame (Adult2Child): accepted,
    and they never move the root (reviewer, 6 December)."""
    path = _write(
        tmp_path,
        """
HIERARCHY
ROOT Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Chest
  {
    OFFSET 0 10 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 5 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.1
1 2 3 0 0 0 0 10.00004 0 0 0 0
4 5 6 0 0 0 0 9.99996 0 0 0 0
""",
    )
    result = read_bvh(path, scale=1.0)
    assert result.clip.root_translation[0] == pytest.approx((1.0, 2.0, 3.0))
    assert result.clip.root_translation[1] == pytest.approx((4.0, 5.0, 6.0))
