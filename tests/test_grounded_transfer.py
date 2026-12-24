"""Independent articulated paws on a grounded animal with long shoulders and hocks."""

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.articulation.motion import clip_world, rest_world
from text2model_forge.asset_language.flight_motion import pose
from text2model_forge.asset_language.syntax import parse
from text2model_forge.asset_language.transfer import SolePatch, solve


def grounded_animal(scale, *, weighted_hock=False):
    joints = []
    contacts = {}

    def joint(name, parent, offset, semantic, group=None, side="c"):
        joints.append(
            Joint(
                joint_id=name,
                parent_id=parent,
                kind="ball",
                translation=tuple(np.array(offset) * scale),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                semantic=semantic,
                group=group,
                side=side,
                confidence=1.0,
            )
        )

    joint("pelvis", None, (0, 0, 0), "pelvis")
    for side, sign in (("l", 1), ("r", -1)):
        for limb in ("front", "back"):
            group = f"{limb}_leg_{side}"
            parent = "pelvis"
            if limb == "front":
                chain = [
                    ("shoulder", (0.10 * sign, -0.15, 1.15)),
                    ("upper", (0.06 * sign, -0.38, -0.30)),
                    ("lower", (0, 0.14, -0.38)),
                    ("ankle", (0, -0.01, -0.34)),
                    ("foot", (0, -0.035, -0.1)),
                ]
            else:
                chain = [
                    ("pelvis", (0.10 * sign, 0.22, 1.15)),
                    ("upper", (0.06 * sign, 0.4, -0.16)),
                    ("lower", (0, -0.12, -0.3)),
                    ("ankle", (0, 0.26, -0.34)),
                    ("foot", (0, -0.045, -0.24)),
                ]
            for role, offset in chain:
                name = f"animal_{len(joints)}"
                semantic = (
                    f"{limb}_foot_{side}"
                    if role == "foot"
                    else f"{limb}_leg_{role}_{side}"
                )
                joint(name, parent, offset, semantic, group, side)
                parent = name
            contacts[joints[-2].joint_id] = len(joints) - 1
    rig = ArticulationSpec(
        source_sha256="0" * 64,
        family="quadruped",
        coordinate_system="right-handed z-up metres, front -y",
        joints=joints,
    )
    bind = rest_world(rig)
    patches = {}
    for ankle, foot in contacts.items():
        x, y = bind[foot, :2, 3]
        points = [x, y, 0] + scale * np.array(
            [[0, 0.03, 0], [-0.03, -0.04, 0], [0.03, -0.04, 0]]
        )
        weight = 0.2 if weighted_hock else 0.0
        patches[ankle] = SolePatch(
            points,
            np.tile([foot, foot - 1], (3, 1)),
            np.tile([1.0 - weight, weight], (3, 1)),
        )
    return rig, patches


@pytest.mark.parametrize("scale,weighted_hock", [(1.0, False), (0.5, True)])
def test_shorter_steps_keep_duration_distance_and_actual_paws_planted(
    scale, weighted_hock
):
    rig, patches = grounded_animal(scale, weighted_hock=weighted_hock)
    program = parse(
        'asset 1 animal "A walking animal."\npart body skin - - animal reference\n'
        'phase crossing walk body 2 1 "Walk forward"\n'
    )
    clip, times, report = solve(program, rig, patches)
    profile = report["grounded_walk"]
    assert profile["cycles"] == 3 and times[-1] == 2
    assert profile["forward_m"] == pytest.approx(2.079 * report["rest_scale"])
    assert -clip.root_translation[-1, 1] == pytest.approx(profile["forward_m"])
    assert np.min(clip.root_translation[:, 2]) > -0.08 * scale
    assists = profile["assisted_joints_max_rad"]
    assert len(assists) == (2 if weighted_hock else 4)
    assert all(0 < value <= 0.55 for value in assists.values())
    skin = clip_world(rig, clip) @ np.linalg.inv(rest_world(rig))
    support = np.zeros(len(times), int)
    for name, patch in patches.items():
        centers = patch.evaluate(skin)
        assert np.max(centers[:, 2]) > 0.02 * scale
        role = report["role_map"][name]
        start = 0.225 + 0.25 * role.startswith("wrist") + 0.5 * role.endswith("_l")
        phase = 3.2 * times / 2
        stance = np.all(abs(phase[:, None] - start - np.arange(3)) >= 0.21, axis=1)
        expected = np.flatnonzero(np.diff(np.r_[False, stance, False])).reshape(-1, 2)
        assert profile["stance_frames_inclusive"][name] == (expected - [0, 1]).tolist()
        assert profile["keyframe_stance"][name]["max_slip_m"] < 0.001
        assert profile["keyframe_stance"][name]["max_sole_center_height_error_m"] < 0.001
        support += stance
        for first, stop in expected:
            assert (
                np.linalg.norm(centers[first:stop] - centers[first], axis=1).max()
                < 0.001
            )
            assert abs(centers[first:stop, 2]).max() < 0.001
    assert support.min() >= 2


def test_explicit_cadence_only_applies_to_standalone_walks():
    with pytest.raises(ValueError, match="positive cycle"):
        pose(0.0, [("walk", 2.0, 1.0)], walk_cycles=0)
    with pytest.raises(ValueError, match="one walk"):
        pose(
            0.0,
            [("takeoff", 2.0, 1.0), ("fly", 2.0, 1.0), ("land", 2.0, 1.0)],
            walk_cycles=3,
        )
