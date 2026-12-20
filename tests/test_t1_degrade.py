"""T1's damaged training copies (plan P5.1, 19 December): what each damages, and that the control draws the same."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import t1_d4 as T  # noqa: E402
from forge_motion import t1_degrade as D  # noqa: E402

KW = dict(held=T.HELD, skin=T.SKIN, cloth=T.CLOTH)


def _item(n: int = 2000) -> dict:
    """A body (a 1-high column) holding a bar that leaves it at hand height."""
    rng = np.random.default_rng(0)
    body = np.column_stack([rng.uniform(-0.05, 0.05, n), rng.uniform(-0.05, 0.05, n), rng.uniform(0.0, 1.0, n)])
    bar = np.column_stack([rng.uniform(0.07, 0.5, n // 2), rng.uniform(-0.01, 0.01, n // 2), rng.uniform(0.49, 0.51, n // 2)])
    points = np.concatenate([body, bar]).astype(np.float32)
    normals = rng.normal(size=points.shape).astype(np.float32)
    behaviour = np.r_[np.full(n, T.SKIN), np.full(n // 2, T.HELD)].astype(np.int64)
    return {"points": points, "normals": normals / np.linalg.norm(normals, axis=1, keepdims=True), "behaviour": behaviour,
            "part": behaviour.copy(), "weight_slot": np.tile(np.arange(len(points))[:, None] % 3, (1, 4)),
            "weight_value": np.full((len(points), 4), 0.25, np.float32), "other": "kept"}


def _gap(item: dict) -> float:
    held, body = item["points"][item["behaviour"] == T.HELD], item["points"][item["behaviour"] == T.SKIN]
    return float(np.sqrt(((held[:, None, :] - body[None, :, :]) ** 2).sum(-1).min()))


def _damage(kind: str, item: dict, seed: int = 1) -> dict:
    return D.damaged(item, kind, np.random.default_rng(seed), **KW)


def test_a_fused_handle_closes_the_gap_and_keeps_every_label() -> None:
    item = _item()
    out = _damage("fused", item)
    assert _gap(out) < _gap(item) / 2
    assert np.array_equal(out["behaviour"], item["behaviour"]) and out["other"] == "kept"
    moved = np.linalg.norm(out["points"] - item["points"], axis=1) > 1e-6
    assert moved.any() and item["points"][moved][:, 0].max() < 0.07 + 2 * D.WELD_RADIUS       # the far blade stays


def test_missing_edges_cut_the_weapon_but_not_the_grip_and_keep_the_count() -> None:
    item = _item()
    out = _damage("missing", item)
    assert out["points"].shape == item["points"].shape
    before = {tuple(p) for p in item["points"][item["behaviour"] == T.HELD]}
    after = {tuple(p) for p in out["points"][out["behaviour"] == T.HELD]}
    lost = np.array(sorted(before - after))
    assert len(lost) > 0 and after <= before
    assert lost[:, 0].min() > 0.07 + D.WELD_RADIUS - D.HOLE_RADIUS[1]


def test_clothing_reaches_the_weapon_and_takes_the_shoulder_weights() -> None:
    item = _item()
    out = _damage("clothed", item)
    cloth = out["behaviour"] == T.CLOTH
    assert cloth.sum() == D.STRIP_POINTS and (out["behaviour"][item["behaviour"] == T.HELD] == T.HELD).all()
    held = out["points"][out["behaviour"] == T.HELD]
    assert np.sqrt(((out["points"][cloth][:, None] - held[None]) ** 2).sum(-1).min()) < 0.03
    assert len(np.unique(out["weight_slot"][cloth], axis=0)) == 1
    assert set(out["part"][cloth]) == {item["part"].max() + 1}


def test_a_record_without_a_weapon_and_the_clean_copy_are_left_alone_and_inputs_are_never_changed() -> None:
    item = _item()
    kept = {key: item[key].copy() for key in D.ARRAYS}
    assert D.damaged(item, "clean", np.random.default_rng(0), **KW) is item
    for kind in D.KINDS[1:]:
        _damage(kind, item)
    assert all(np.array_equal(item[key], kept[key]) for key in D.ARRAYS)
    bare = {**item, "behaviour": np.zeros(len(item["behaviour"]), np.int64)}
    assert _damage("fused", bare) is bare


def test_both_arms_draw_the_same_records_subsets_and_rotations(tmp_path) -> None:
    from test_t1_d4 import _dataset

    data = _dataset(tmp_path, count=8)
    plain = T.D4Dataset(data, "train", points=64, free=4)
    damaged = T.D4Dataset(data, "train", points=64, free=4, degrade=True)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    same, changed = 0, 0
    for n in range(40):
        i = n % len(plain)
        x, y = plain.item(i, a), damaged.item(i, b)
        assert a.bit_generator.state == b.bit_generator.state
        assert x["joints"].tolist() == y["joints"].tolist()                       # same rotation
        equal = np.array_equal(x["points"], y["points"]) and np.array_equal(x["behaviour"], y["behaviour"])
        same, changed = same + equal, changed + (not equal)
    assert same and changed                                                        # the clean copy is one of the four
    again = T.D4Dataset(data, "train", points=64, free=4, degrade=True)
    one, two = np.random.default_rng(5), np.random.default_rng(5)
    assert np.array_equal(damaged.item(0, one)["points"], again.item(0, two)["points"])


def test_roughened_copies_move_points_and_joints_together_and_keep_every_label(monkeypatch) -> None:
    item = _item()
    item["joints"] = item["points"][[0, 10, 2500]].copy()                        # joints that sit on known points
    monkeypatch.setattr(D, "ROUGH", 0.0)
    out = D.roughen(item, np.random.default_rng(3))
    assert np.allclose(out["joints"], out["points"][[0, 10, 2500]], atol=1e-5)     # one stretch and lean for both
    assert not np.allclose(out["points"], item["points"], atol=1e-3)
    assert np.array_equal(out["behaviour"], item["behaviour"]) and out["other"] == "kept"
    assert np.allclose(np.linalg.norm(out["normals"], axis=1), 1.0, atol=1e-5)
    monkeypatch.setattr(D, "ROUGH", 0.006)
    rough = D.roughen(item, np.random.default_rng(3))
    assert 0.0 < np.abs(rough["points"] - out["points"]).max() < 0.05
    assert np.array_equal(item["points"], _item()["points"])                        # the record is not changed


def test_augmented_draws_keep_records_subsets_and_rotations(tmp_path) -> None:
    from test_t1_d4 import _dataset

    data = _dataset(tmp_path, count=4)
    plain = T.D4Dataset(data, "train", points=64, free=4)
    rough = T.D4Dataset(data, "train", points=64, free=4, augment=True)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for i in range(len(plain)):
        x, y = plain.item(i, a), rough.item(i, b)
        assert a.bit_generator.state == b.bit_generator.state
        assert np.array_equal(x["behaviour"], y["behaviour"]) and np.array_equal(x["slot"], y["slot"])
        assert not np.allclose(x["points"], y["points"]) and not np.allclose(x["joints"], y["joints"])
    one, two = np.random.default_rng(5), np.random.default_rng(5)
    assert np.array_equal(rough.item(0, one)["points"], rough.item(0, two)["points"])
