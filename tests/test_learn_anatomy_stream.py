"""Articulation-XL files read batch by batch (data plan 10.1: the 31 GB train file does not fit in RAM at once)."""
from __future__ import annotations

import gc
import weakref

import numpy as np

from text2model_forge.learn.anatomy_data import convert_articulation_xl, iter_articulation_xl


def _item(rng: np.random.Generator, uuid: str) -> dict:
    vertices = rng.normal(size=(300, 3))
    weights = np.zeros((300, 3))
    weights[:150, 0] = 1.0
    weights[150:, 1:] = 0.5
    rows, cols = np.nonzero(weights)
    return {"vertices": vertices, "faces": np.array([[i, i + 1, i + 2] for i in range(0, 297, 3)]),
            "joints": rng.normal(size=(3, 3)), "bones": np.array([[0, 1], [1, 2]]), "root_index": 0,
            "pc_w_norm": np.concatenate([vertices[:256], rng.normal(size=(256, 3))], axis=1).astype(np.float16),
            "joint_names": ["Hips", "LeftArm", "Bone_7"], "skinning_weights_value": weights[rows, cols],
            "skinning_weights_row": rows, "skinning_weights_col": cols, "skinning_weights_shape": (300, 3),
            "normals": np.zeros((0, 3)), "uuid": uuid}


def _write(path, count: int) -> None:
    rng = np.random.default_rng(0)
    array = np.empty(count, dtype=object)
    for n in range(count):
        array[n] = _item(rng, f"u{n}")
    np.savez(path, array)


def test_streamed_records_match_the_whole_file_and_are_let_go(tmp_path) -> None:
    path = tmp_path / "axl.npz"
    _write(path, 2500)                                                  # three pickle batches of at most 1,000
    whole: list[dict] = []
    iter_articulation_xl(path, whole.append)
    streamed, first = [], []

    def take(item: dict) -> None:
        if len(streamed) < 3:
            first.append(weakref.ref(item["vertices"]))
        if len(streamed) == 2100:                                        # in the third batch
            gc.collect()
            assert all(ref() is None for ref in first), "a finished batch is still held in memory"
        streamed.append({"uuid": item["uuid"], "vertices": item["vertices"].copy(), "faces": item["faces"].copy()})

    iter_articulation_xl(path, take, stream=True)
    assert [s["uuid"] for s in streamed] == [w["uuid"] for w in whole]
    for s, w in zip(streamed, whole):
        assert np.array_equal(s["vertices"], w["vertices"]) and np.array_equal(s["faces"], w["faces"])


def test_conversion_keeps_only_allowed_uuids(tmp_path) -> None:
    path = tmp_path / "axl.npz"
    _write(path, 12)
    result = convert_articulation_xl(path, tmp_path / "out", allow={"u1", "u7"}, stream=True, prefix="part",
                                     log=lambda _: None)
    assert result["kept"] == 2 and result["not_allowed"] == 10 and result["seen"] == 12
    assert sorted(p.name for p in (tmp_path / "out").glob("part_*.npz")) == ["part_00001.npz", "part_00007.npz"]


def test_records_sample_the_mesh_in_its_own_frame() -> None:
    # D4 Source A (10 December): Articulation-XL's pc_w_norm is twice the vertex coordinates. Read as given, every
    # skeleton sat at half size inside its points and 79% of records failed the joints-inside check. A thin limb with
    # joints along its middle must keep them inside, and every point must lie on the mesh's own box.
    from text2model_forge.learn.anatomy_data import convert_record, joints_inside_fraction, sample_surface

    w, h = 0.08, 0.5
    vertices = np.array([[x, y, z] for x in (-w, w) for y in (-w, w) for z in (-h, h)], dtype=float)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    joints = np.array([[0.0, 0.0, z] for z in (-0.4, -0.2, 0.0, 0.2, 0.4)])
    rows = np.arange(8)
    points, normals, _ = sample_surface(vertices, faces, 2048, np.random.default_rng(1))
    item = {"vertices": vertices, "faces": faces, "joints": joints, "bones": np.array([[k, k + 1] for k in range(4)]),
            "root_index": 0, "pc_w_norm": np.concatenate([2 * points, normals], axis=1).astype(np.float16),
            "joint_names": ["Hips", "Spine", "Chest", "Neck", "Head"], "skinning_weights_value": np.ones(8),
            "skinning_weights_row": rows, "skinning_weights_col": np.zeros(8, dtype=int), "skinning_weights_shape": (8, 5),
            "uuid": "limb"}
    record = convert_record(item)
    assert record["points"].shape == (2048, 3)
    assert np.abs(record["points"]).max() <= 0.5 + 1e-6
    assert joints_inside_fraction(record["points"], record["joints"]) >= 0.9
