"""Body roles drive transfer independently of joint names."""

from pathlib import Path

import pytest

from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.rig_import import _roles
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.asset_language.transfer import _source_spec, role_map, solve


def target_spec():
    source = _source_spec()
    for joint in source.joints:
        name = joint.joint_id
        side = name[-1] if name.endswith(("_l", "_r")) else "c"
        joint.side = side
        joint.semantic = name
        if name.startswith(("front", "elbow", "wrist")):
            joint.group = f"front_leg_{side}"
        elif name.startswith(("rear", "knee", "ankle")):
            joint.group = f"back_leg_{side}"
        elif name.startswith("wing"):
            joint.group = f"wing_{side}"
        elif name.startswith("neck"):
            joint.group = "neck"
        elif name.startswith("tail"):
            joint.group = "tail"
        joint.joint_id = "renamed_" + name
        if joint.parent_id:
            joint.parent_id = "renamed_" + joint.parent_id
    return source


def test_role_mapping_and_walk_on_renamed_skeleton():
    target = target_spec()
    mapping, feet = role_map(target)
    assert mapping["renamed_wrist_l"] == "wrist_l"
    assert len(feet) == 4
    folder = (
        Path(__file__).resolve().parents[1] / "examples" / "asset-language" / "flight"
    )
    program = apply(
        read(folder / "dragon.forge"),
        parse_patch((folder / "walk-only.edit").read_text()),
    )
    clip, times, report = solve(program, target)
    assert times[-1] == pytest.approx(2)
    assert clip.root_translation[-1, 1] == pytest.approx(-2.079)
    assert max(report["foot_target_error_m"].values()) < 0.001


def test_missing_wing_roles_are_rejected():
    target = target_spec()
    for joint in target.joints:
        if joint.group == "wing_l":
            joint.group = None
    with pytest.raises(ValueError, match="wing_l"):
        role_map(target)
    assert len(role_map(target, require_wings=False)[1]) == 4


def test_extended_leg_uses_ankle_and_preserves_weighted_foot_chain():
    target = target_spec()
    for side in ("l", "r"):
        for limb, stem in (
            ("front", ("front", "elbow", "wrist")),
            ("back", ("rear", "knee", "ankle")),
        ):
            names = [f"renamed_{name}_{side}" for name in stem]
            for name, role in zip(names, ("upper", "lower", "ankle")):
                target.joint(name).semantic = f"{limb}_leg_{role}_{side}"
            previous = names[-1]
            for role in ("foot", "toe", "tip"):
                name = f"{limb}_leg_{role}_{side}"
                semantic, group, joint_side = _roles(name)
                target.joints.append(
                    target.joint(previous).model_copy(
                        update={
                            "joint_id": name,
                            "parent_id": previous,
                            "semantic": semantic,
                            "group": group,
                            "side": joint_side,
                        }
                    )
                )
                previous = name
    mapping, feet = role_map(target, require_wings=False)
    assert set(feet) == {
        "renamed_wrist_l",
        "renamed_wrist_r",
        "renamed_ankle_l",
        "renamed_ankle_r",
    }
    assert not any("_leg_foot_" in joint or "_leg_tip_" in joint for joint in mapping)
