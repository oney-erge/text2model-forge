"""T1 records from rigged meshes (learn/rigged_records): marker pruning, naming, sampling, licences and the record."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from text2model_forge.learn import rigged_records as RR
from text2model_forge.learn.anatomy_data import VOCAB_INDEX, convert_record, joints_inside_fraction


def test_tip_and_unweighted_end_bones_are_pruned_and_their_weight_goes_up() -> None:
    names = ["hips", "leg", "leg_tip", "finger_1", "finger_2", "finger_3", "head"]
    parents = np.array([-1, 0, 1, 0, 3, 4, 0])
    weights = np.zeros((4, 7))
    weights[0, 0] = 1.0
    weights[1, 1] = 0.6
    weights[1, 2] = 0.4                                    # the tip's own skin goes to the leg
    weights[2, 3] = 1.0                                    # finger_2 and finger_3 drive nothing
    weights[3, 6] = 1.0                                    # a head that drives skin is a joint, not a marker
    keep, kept_parents, kept = RR.prune_markers(names, parents, weights)
    assert [names[k] for k in keep] == ["hips", "leg", "finger_1", "head"]
    assert kept_parents.tolist() == [-1, 0, 0, 0]
    assert np.allclose(kept.sum(axis=1), 1.0) and kept[1, 1] == 1.0


def test_joints_are_named_by_their_roles_and_tail_chains_by_position() -> None:
    names = RR.semantic_names("mesh2motion/fox", ["hips", "spine_3", "front_leg_upper_l", "tail_1", "tail_2", "mystery"])
    assert names == ["pelvis", "chest", "front_upper_leg_l", "tail_01", "tail_02", "mystery"]
    indices = RR.vocab_indices(["tail_01", "front_upper_leg_l", "LeftHand", "mystery"])
    assert indices[0] == VOCAB_INDEX["tail_01"] and indices[1] == VOCAB_INDEX["front_upper_leg_l"]
    assert indices[2] == VOCAB_INDEX["hand_l"] and indices[3] == 0


def test_surface_samples_lie_on_the_mesh_with_unit_normals() -> None:
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 0, 3]])                   # the second face has no area
    cloud = RR.sample_surface(vertices, faces, 500, np.random.default_rng(0))
    assert cloud.shape == (500, 6)
    assert np.allclose(cloud[:, 2], 0.0) and (cloud[:, 0] + cloud[:, 1] <= 1.0 + 1e-9).all()
    assert np.allclose(np.linalg.norm(cloud[:, 3:], axis=1), 1.0)


def test_share_alike_variants_are_never_taken(tmp_path: Path) -> None:
    folder = tmp_path / "app" / "static" / "assets" / "human" / "variations"
    folder.mkdir(parents=True)
    for name in ("base", "sophia", "jay", "bunny", "sintel", "psx-05"):
        (folder / f"{name}.glb").write_bytes(b"x")
    found = [a["uuid"] for a in RR.assets(tmp_path) if a["family"] == "humanoid"]
    assert found == ["m2m-human-base", "m2m-human-psx-05"]


def _export(tmp_path: Path) -> Path:
    """A thick post with a two-bone rig inside it, as a deform-only export."""
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.stack([0.1 * np.cos(t), 0.1 * np.sin(t)], axis=1)
    vertices = np.concatenate([np.c_[ring, np.full(24, z)] for z in (0.0, 0.5, 1.0)])
    faces = []
    for level in (0, 1):
        for k in range(24):
            a, b = level * 24 + k, level * 24 + (k + 1) % 24
            faces += [[a, b, a + 24], [b, b + 24, a + 24]]
    weights = np.zeros((len(vertices), 3), np.float32)
    weights[:24, 0] = 1.0
    weights[24:, 1] = 1.0
    path = tmp_path / "post.deform.npz"
    np.savez(path, vertices=vertices, faces=np.array(faces), weights=weights,
             bone_names=np.array(["hips", "spine_1", "spine_tip"]), bone_parents=np.array([-1, 0, 1]),
             bone_heads=np.array([[0, 0, 0.25], [0, 0, 0.6], [0, 0, 1.0]]))
    return path


def test_a_record_has_normalised_points_named_joints_and_weights_that_sum_to_one(tmp_path: Path) -> None:
    item = RR.item_from_export(_export(tmp_path), rig="mesh2motion/fox", uuid="m2m-test-post", samples=2048)
    assert item["joint_names"] == ["pelvis", "spine_01"]                # the tip was pruned, the rest named
    record = convert_record(item)
    assert record["points"].shape == (2048, 3) and np.abs(record["points"]).max() <= 0.5 + 1e-6
    assert np.allclose(record["weight_value"].sum(axis=1), 1.0, atol=1e-5)
    assert record["parents"].tolist() == [-1, 0]
    assert joints_inside_fraction(record["points"], record["joints"]) == 1.0


def test_the_split_is_stable_for_a_mesh() -> None:
    assert RR.split_of("m2m-human-base") == RR.split_of("m2m-human-base")
    assert {RR.split_of(f"m2m-{k}") for k in range(200)} == {"train", "val", "test"}
