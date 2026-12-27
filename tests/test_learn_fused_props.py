"""D4 Source B: synthetic fused props (``learn.fused_props``, plan 10.2–10.4)."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.learn import fused_props as fp
from text2model_forge.learn.anatomy_data import is_mixamo_rig, joints_inside, joints_inside_fraction
from text2model_forge.learn.autolabel import BEHAVIOUR_CLASSES

# A box figure, Z up, facing -Y, left on +X: name, parent, position.
SKELETON = [
    ("Hips", None, (0.0, 0.0, 1.0)), ("Spine", "Hips", (0.0, 0.0, 1.25)), ("Neck", "Spine", (0.0, 0.0, 1.5)),
    ("Head", "Neck", (0.0, 0.0, 1.62)),
    ("LeftArm", "Spine", (0.2, 0.0, 1.45)), ("LeftForeArm", "LeftArm", (0.45, 0.0, 1.45)),
    ("LeftHand", "LeftForeArm", (0.68, 0.0, 1.45)),
    ("RightArm", "Spine", (-0.2, 0.0, 1.45)), ("RightForeArm", "RightArm", (-0.45, 0.0, 1.45)),
    ("RightHand", "RightForeArm", (-0.68, 0.0, 1.45)),
    ("LeftUpLeg", "Hips", (0.1, 0.0, 0.95)), ("LeftLeg", "LeftUpLeg", (0.1, 0.0, 0.5)),
    ("LeftFoot", "LeftLeg", (0.1, 0.0, 0.08)),
    ("RightUpLeg", "Hips", (-0.1, 0.0, 0.95)), ("RightLeg", "RightUpLeg", (-0.1, 0.0, 0.5)),
    ("RightFoot", "RightLeg", (-0.1, 0.0, 0.08)),
]
BOXES = [  # (joint the box is weighted to, low corner, high corner)
    ("Hips", (-0.18, -0.1, 0.9), (0.18, 0.1, 1.15)), ("Spine", (-0.2, -0.11, 1.15), (0.2, 0.11, 1.5)),
    ("Head", (-0.09, -0.1, 1.5), (0.09, 0.1, 1.75)),
    ("LeftArm", (0.2, -0.05, 1.4), (0.45, 0.05, 1.5)), ("LeftForeArm", (0.45, -0.04, 1.41), (0.68, 0.04, 1.49)),
    ("LeftHand", (0.68, -0.03, 1.42), (0.78, 0.03, 1.48)),
    ("RightArm", (-0.45, -0.05, 1.4), (-0.2, 0.05, 1.5)), ("RightForeArm", (-0.68, -0.04, 1.41), (-0.45, 0.04, 1.49)),
    ("RightHand", (-0.78, -0.03, 1.42), (-0.68, 0.03, 1.48)),
    ("LeftUpLeg", (0.03, -0.07, 0.5), (0.17, 0.07, 0.95)), ("LeftLeg", (0.04, -0.06, 0.08), (0.16, 0.06, 0.5)),
    ("LeftFoot", (0.04, -0.15, 0.0), (0.16, 0.05, 0.08)),
    ("RightUpLeg", (-0.17, -0.07, 0.5), (-0.03, 0.07, 0.95)), ("RightLeg", (-0.16, -0.06, 0.08), (-0.04, 0.06, 0.5)),
    ("RightFoot", (-0.16, -0.15, 0.0), (-0.04, 0.05, 0.08)),
]


def _subdivided_box(lo, hi, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """A closed box with an n x n grid per face, so nearest-vertex transfer has vertices to work with."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    vertices, faces = [], []
    for axis in range(3):
        for sign in (0, 1):
            u, v = [a for a in range(3) if a != axis]
            base = len(vertices)
            for i in range(n + 1):
                for j in range(n + 1):
                    point = np.empty(3)
                    point[axis] = hi[axis] if sign else lo[axis]
                    point[u] = lo[u] + (hi[u] - lo[u]) * i / n
                    point[v] = lo[v] + (hi[v] - lo[v]) * j / n
                    vertices.append(point)
            for i in range(n):
                for j in range(n):
                    a, b = base + i * (n + 1) + j, base + (i + 1) * (n + 1) + j
                    quad = [[a, b, b + 1], [a, b + 1, a + 1]]
                    faces += quad if sign else [face[::-1] for face in quad]
    return np.asarray(vertices), np.asarray(faces, np.int64)


def _character(rotation: np.ndarray | None = None, names: list[str] | None = None) -> fp.Character:
    names = names or [name for name, _, _ in SKELETON]
    index = {name: i for i, (name, _, _) in enumerate(SKELETON)}
    joints = np.array([position for _, _, position in SKELETON], float)
    parents = np.array([index[parent] if parent else -1 for _, parent, _ in SKELETON])
    vertices, faces, weights = [], [], []
    for joint, lo, hi in BOXES:
        v, f = _subdivided_box(lo, hi)
        faces.append(f + sum(len(x) for x in vertices))
        vertices.append(v)
        w = np.zeros((len(v), len(joints)))
        w[:, index[joint]] = 1.0
        weights.append(w)
    rotation = np.eye(3) if rotation is None else rotation
    return fp.Character(uuid="synthetic", vertices=np.vstack(vertices) @ rotation.T, faces=np.vstack(faces),
                        joints=joints @ rotation.T, joint_names=names, parents=parents, weights=np.vstack(weights),
                        licence="test")


def test_body_frame_is_read_from_the_joints_whatever_the_up_axis() -> None:
    # Articulation-XL rigs come Y-up or Z-up; the frame must not assume either.
    z_up = fp.body_frame(_character())
    assert np.allclose(z_up[0], (0, 0, 1)) and np.allclose(z_up[1], (1, 0, 0)) and np.allclose(z_up[2], (0, 1, 0))
    y_up_rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # z -> y
    up, left, back = fp.body_frame(_character(y_up_rotation))
    assert np.allclose(up, (0, 1, 0)) and np.allclose(left, (1, 0, 0)) and np.allclose(back, y_up_rotation @ (0, 1, 0))


@pytest.mark.parametrize("seed", range(10))
def test_procedural_props_hold_their_grip_and_survive_the_remesh(seed: int) -> None:
    prop = fp.procedural_prop(random.Random(seed), 1.75)
    assert np.allclose(prop.grip_point, 0) and np.allclose(prop.grip_axis, (0, 0, 1))
    low, high = prop.vertices.min(axis=0), prop.vertices.max(axis=0)
    assert np.all(low <= 0) and np.all(high >= 0), "the grip is inside the prop"
    assert np.ptp(prop.vertices[:, :2], axis=0).min() >= 0.016 * 1.75 - 1e-9, "at least two voxels thick"
    assert prop.source == fp.PROCEDURAL_SOURCE


def test_grip_from_shape_finds_the_handle_of_an_axe() -> None:
    shaft = fp._prism(0.02, 0.0, 0.8)
    head = fp._box((-0.12, -0.02, 0.65), (0.12, 0.02, 0.8))
    point, axis = fp.grip_from_shape(*fp._join(shaft, head)[:1])
    assert point[2] < 0.2 and axis[2] > 0.9, (point, axis)


def test_load_obj_triangulates_polygons_and_reads_negative_indices(tmp_path: Path) -> None:
    path = tmp_path / "quad.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\nf -4 -3 -2\n", "utf-8")
    vertices, faces = fp.load_obj(path)
    assert vertices.shape == (4, 3)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 1, 2]]


def test_held_out_props_are_fixed_by_the_seed() -> None:
    names = [f"weapon_{i:02d}" for i in range(22)]
    assert fp.held_out_props(names) == fp.held_out_props(list(reversed(names)))
    assert len(fp.held_out_props(names)) == 5


def test_mixamo_rigs_are_refused() -> None:
    assert is_mixamo_rig({"joint_names": ["mixamorig:Hips", "mixamorig:Spine"]})
    assert fp.is_mixamo_rig(["mixamorig_Hips"]) and not fp.is_mixamo_rig(["Hips"])


@pytest.mark.parametrize("cape", [None, 0.5])
def test_fused_record_carries_the_truth(cape: float | None) -> None:
    character = _character()
    prop = fp.procedural_prop(random.Random(3), fp.body_height(character))
    variant = fp.assemble(character, prop, side="r", roll=0.7, cape_length_h=cape)
    record = fp.statue_record(variant, variant.vertices, variant.faces, variant_index=4,
                              rng=np.random.default_rng(0), points=4096)
    held, cloth = BEHAVIOUR_CLASSES.index("rigid_held"), BEHAVIOUR_CLASSES.index("cloth")
    behaviour = record["behaviour"]
    # The box figure's own hands are separate pieces weighted to one hand bone, so the body labels them
    # rigid_held too; the prop is the part right after the body's parts.
    on_prop = record["part"] == variant.part[len(character.vertices)]
    assert on_prop.sum() > 50 and np.all(behaviour[on_prop] == held)
    assert bool((behaviour == cloth).sum() > 50) is (cape is not None)
    right_hand = character.semantic["hand_r"]
    assert np.all(record["weight_index"][on_prop, 0] == right_hand), "the prop follows its hand"
    assert np.allclose(record["weight_value"].sum(axis=1), 1.0, atol=1e-5)
    assert record["weight_index"].max() < len(record["joints"])
    assert np.ptp(record["points"], axis=0).max() == pytest.approx(1.0, abs=0.02), "unit-size box"
    assert str(record["parent_uuid"]) == "synthetic" and int(record["variant"]) == 4 and bool(record["fused"])
    assert float(record["joints_inside_fraction"]) >= 0.9


def test_the_cape_hangs_behind_the_back() -> None:
    character = _character()
    vertices, _, pins = fp.cape_for(character, 0.5)
    assert vertices[:, 1].min() > 0.1, "behind the back surface (+Y is back)"
    assert vertices[pins][:, 2].min() > 1.4 and vertices[:, 2].min() < 1.0


def test_joints_inside_rejects_a_skeleton_in_front_of_the_body() -> None:
    character = _character()
    points = character.vertices / 1.75
    joints = character.joints / 1.75
    assert joints_inside_fraction(points, joints, radius=0.15) >= 0.9
    shifted = joints + np.array([0.0, -0.15, 0.0])  # the 1 December warrior: joints in front of the body
    assert joints_inside(points, shifted, radius=0.15).mean() < 0.5


def test_build_records_writes_ten_variants_half_with_capes(tmp_path: Path) -> None:
    entries = fp.build_records(_character(), [], tmp_path, seed=1, fuse=None, count=10, points=2048, split="train")
    assert len(entries) == 10 and sum(entry["cape"] for entry in entries) == 5
    assert all(entry["prop_source"] == fp.PROCEDURAL_SOURCE for entry in entries)  # no weapons given
    assert all((tmp_path / entry["file"]).is_file() for entry in entries)


def test_each_pack_folder_gives_its_props_their_source(tmp_path: Path) -> None:
    # D4 (10 December): two packs each have a dagger; on Windows Dagger.obj and dagger.obj are one file, so each pack has
    # its own folder, which also names the prop's source for the licence record.
    cube = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 5\nf 1 2 3\nf 1 2 4\nf 2 3 4\nf 1 3 4\n"
    for pack in ("quaternius", "kaykit-adventurers"):
        (tmp_path / pack).mkdir()
        (tmp_path / pack / "dagger.obj").write_text(cube, encoding="utf-8")
    props = {p.name: p for p in fp.load_props(tmp_path)}
    assert props["quaternius/dagger"].source == fp.QUATERNIUS_SOURCE
    assert props["kaykit-adventurers/dagger"].source == fp.KAYKIT_SOURCE
    (tmp_path / "unknown-pack").mkdir()
    (tmp_path / "unknown-pack" / "club.obj").write_text(cube, encoding="utf-8")
    with pytest.raises(ValueError, match="not a registered pack"):
        fp.load_props(tmp_path)


def test_props_take_the_size_of_their_kind() -> None:
    # D4 smoke run (10 December): one 0.3-1.2 h range for every prop made a dagger longer than its character and a
    # shield three-quarters of the statue. Each kind now keeps its own range of body heights.
    character = _character()
    height = fp.body_height(character)
    rod = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]])
    tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    props = [fp.prop_from_mesh(f"pack/{kind}", rod, tris, kind=kind) for kind in ("dagger", "shield", "spear")]
    rng = random.Random(4)
    for _ in range(20):
        for plan in fp.plan_variants(character, props, rng, procedural_fraction=0.0):
            length = float(np.ptp(plan.prop.vertices @ plan.prop.grip_axis)) / height
            low, high = fp.SIZE_H[plan.prop.kind]
            assert low - 1e-9 <= length <= high + 1e-9, (plan.prop.kind, length)
    for seed in range(40):
        prop = fp.procedural_prop(random.Random(seed), height)
        if prop.kind == "blade":
            assert float(np.ptp(prop.vertices[:, 2])) / height <= 1.15 * fp.SIZE_H["blade"][1] + 0.05


def test_most_props_are_held_across_the_forearm() -> None:
    # D4 review (10 December): every prop continued the forearm's line. A fist grips across a shaft, so 70% of statues
    # tip the prop 60-90° from the hand's bone; the grip stays in the palm whatever the tilt.
    character = _character()
    rod = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]])
    tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    prop = fp.prop_from_mesh("pack/sword", rod, tris, kind="sword", grip={"grip_point": [0, 0, 0], "grip_axis": [0, 0, 1]})
    hand = character.semantic["hand_r"]
    child = [i for i, p in enumerate(character.parents) if p == hand]
    bone = character.joints[child[0]] - character.joints[hand] if child else character.joints[hand] - character.joint("lower_arm_r")
    bone /= np.linalg.norm(bone)
    for tilt, expected in ((0.0, 0.0), (math.pi / 2, 90.0), (math.radians(60), 60.0)):
        moved = fp.place_in_hand(character, prop, "r", tilt=tilt, swing=1.0)
        axis = moved[3] - moved[0]
        angle = math.degrees(math.acos(np.clip(axis @ bone / np.linalg.norm(axis), -1, 1)))
        assert abs(angle - expected) < 1e-6
        assert np.linalg.norm(moved[0] - fp.place_in_hand(character, prop, "r")[0]) < 1e-9   # same palm point
    plans = [p for seed in range(30) for p in fp.plan_variants(character, [prop], random.Random(seed), procedural_fraction=0.0)]
    across = np.mean([math.degrees(p.tilt) >= 60 for p in plans])
    assert 0.6 <= across <= 0.8 and all(0 <= math.degrees(p.tilt) <= 90 for p in plans)


def test_mixamo_rigs_with_stripped_names_are_refused() -> None:
    # D4 review (10 December): Articulation-XL rigs keep Mixamo's bone names without the "mixamorig" prefix and with an
    # export suffix. The substring check let them through; rule 1.1 refuses them. CMU and Rigify rigs stay allowed.
    from text2model_forge.learn.anatomy_data import is_mixamo_rig as item_is_mixamo

    stripped = ["Hips_01", "Spine_02", "Spine1_03", "Spine2_04", "Neck_05", "Head_06", "LeftEye_08", "LeftShoulder_010",
                "LeftArm_011", "LeftForeArm_012", "LeftHand_013", "LeftHandThumb1_014", "LeftUpLeg_016"]
    cmu = ["Hips_01", "LHipJoint_02", "LeftUpLeg_03", "LeftLeg_04", "LowerBack_07", "Spine_08", "Spine1_09",
           "LeftArm_011", "LeftForeArm_012", "LeftHand_00", "LThumb_013", "LeftFingerBase_014", "Neck1_017", "Head_018"]
    rigify = ["hips_00", "thigh_R_01", "shin_R_02", "upper_arm_R_010", "forearm_R_011", "hand_R_012"]
    assert fp.is_mixamo_rig(stripped) and item_is_mixamo({"joint_names": stripped})
    assert fp.is_mixamo_rig(["mixamorig:Hips", "mixamorig:LeftArm"])
    assert not fp.is_mixamo_rig(cmu) and not fp.is_mixamo_rig(rigify)


def test_suffixed_rigify_and_neckless_rigs_can_hold_a_prop() -> None:
    # D4 Source B (10 December): 569 characters were skipped because names such as "upper_arm_L_5" or Rigify's
    # "spine.006" did not resolve, or the rig had no neck bone. Placement now reads them; record labels do not change.
    rigify = ["pelvis_00", "spine_001_1", "spine.004", "spine.006", "upper_arm_L_5", "forearm_L_4", "hand_L_3",
              "upper_arm_R_9", "forearm_R_8", "hand_R_7", "thigh_L_22", "shin_L_21", "foot_L_20", "thigh_R_27",
              "shin_R_26", "foot_R_25"]
    character = _character(names=rigify)
    assert all(name in character.semantic for name in fp.REQUIRED_JOINTS)
    assert character.semantic["head"] == 3 and character.semantic["neck"] == 2
    assert character.vocab.tolist() == [fp.joint_vocab_index(n) for n in rigify]        # labels as Source A has them
    neckless = [n if n != "Neck" else "Collar_Ornament" for n, _, _ in SKELETON]
    assert _character(names=neckless).semantic["neck"] == 2                             # the head's parent


def test_generated_weapons_keep_their_own_source_and_licence(tmp_path) -> None:
    (tmp_path / "forge-generated").mkdir()
    (tmp_path / "quaternius").mkdir()
    for folder in ("forge-generated", "quaternius"):
        (tmp_path / folder / "staff.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 3\nf 1 2 3\nf 1 2 4\n", encoding="utf-8")
    props = {p.name: p for p in fp.load_props(tmp_path)}
    made, pack = props["forge-generated/staff"], props["quaternius/staff"]
    assert made.source == fp.GENERATED_SOURCE and "project-generated" in made.licence
    assert pack.source == fp.QUATERNIUS_SOURCE and pack.licence == "CC0-1.0"
