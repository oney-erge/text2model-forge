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


def _armed() -> tuple[dict, np.ndarray, np.ndarray, list[str]]:
    """A torso, two arms held out sideways and a bar standing on the left hand, each point carried by one joint."""
    rng = np.random.default_rng(0)
    names = ["pelvis", "upper_arm_l", "hand_l", "upper_arm_r", "hand_r"]
    joints = np.array([[0, 0, 0.5], [0.15, 0, 0.8], [0.5, 0, 0.8], [-0.15, 0, 0.8], [-0.5, 0, 0.8]], np.float32)
    parents = np.array([-1, 0, 1, 0, 3])
    torso = np.column_stack([rng.uniform(-0.1, 0.1, 300), rng.uniform(-0.1, 0.1, 300), rng.uniform(0.2, 0.9, 300)])
    arm_l = np.column_stack([rng.uniform(0.2, 0.5, 200), rng.uniform(-0.03, 0.03, 200), rng.uniform(0.77, 0.83, 200)])
    bar = np.column_stack([rng.uniform(0.48, 0.52, 200), rng.uniform(-0.02, 0.02, 200), rng.uniform(0.6, 1.2, 200)])
    points = np.concatenate([torso, arm_l, bar]).astype(np.float32)
    which = np.r_[np.zeros(300, int), np.full(200, 1), np.full(200, 2)]
    index = np.tile(which[:, None], (1, 4))
    weights = np.tile(np.array([1, 0, 0, 0], np.float32), (len(points), 1))
    behaviour = np.r_[np.zeros(500, np.int64), np.full(200, T.HELD)]
    normals = np.tile(np.array([1.0, 0, 0], np.float32), (len(points), 1))
    return ({"points": points, "normals": normals, "behaviour": behaviour, "joints": joints, "weight_value": weights},
            index, parents, names)


def _repose(monkeypatch, *, thin=0.0, turn=0.0, arms=0.0, seed=4) -> tuple[dict, dict]:
    monkeypatch.setattr(D, "THIN_CHANCE", thin)
    monkeypatch.setattr(D, "REGRIP_CHANCE", turn)
    monkeypatch.setattr(D, "ARMS_CHANCE", arms)
    item, index, parents, names = _armed()
    return item, D.repose(item, index, parents, names, np.random.default_rng(seed), held=T.HELD)


def test_lowered_arms_carry_the_weapon_rigidly_and_leave_the_torso(monkeypatch) -> None:
    item, out = _repose(monkeypatch, arms=1.0)
    assert out["joints"][2][2] < item["joints"][2][2] - 0.02                       # the left hand went down
    assert np.allclose(out["points"][:300], item["points"][:300])                  # the torso did not move
    before = np.linalg.norm(item["points"][500:] - item["joints"][2], axis=1)
    after = np.linalg.norm(out["points"][500:] - out["joints"][2], axis=1)
    assert np.allclose(before, after, atol=1e-5) and np.array_equal(out["behaviour"], item["behaviour"])


def test_a_thinned_weapon_keeps_its_length_and_nothing_else_changes(monkeypatch) -> None:
    item, out = _repose(monkeypatch, thin=1.0)
    old, new = item["points"][500:], out["points"][500:]
    assert np.ptp(new[:, 0]) < 0.9 * np.ptp(old[:, 0]) and abs(np.ptp(new[:, 2]) - np.ptp(old[:, 2])) < 0.01
    assert np.allclose(out["points"][:500], item["points"][:500])


def test_a_turned_weapon_stays_in_the_hand(monkeypatch) -> None:
    item, out = _repose(monkeypatch, turn=1.0)
    hand = item["joints"][2]
    assert np.allclose(np.linalg.norm(item["points"][500:] - hand, axis=1), np.linalg.norm(out["points"][500:] - hand, axis=1), atol=1e-5)
    assert np.abs(out["points"][500:] - item["points"][500:]).max() > 0.05 and np.allclose(out["points"][:500], item["points"][:500])


def test_a_skeleton_without_named_arms_keeps_its_pose(monkeypatch) -> None:
    for name in ("THIN_CHANCE", "REGRIP_CHANCE"):
        monkeypatch.setattr(D, name, 0.0)
    monkeypatch.setattr(D, "ARMS_CHANCE", 1.0)
    item, index, parents, _ = _armed()
    out = D.repose(item, index, parents, ["root"] * 5, np.random.default_rng(1), held=T.HELD)
    assert np.allclose(out["points"], item["points"])


def test_a_hanging_arm_is_not_swung_out_and_no_arm_is_turned_past_hanging(monkeypatch) -> None:
    for name in ("THIN_CHANCE", "REGRIP_CHANCE"):
        monkeypatch.setattr(D, name, 0.0)
    monkeypatch.setattr(D, "ARMS_CHANCE", 1.0)
    item, index, parents, names = _armed()
    for hand, shoulder in ((2, 1), (4, 3)):                                       # both arms straight down
        item["joints"][hand] = item["joints"][shoulder] - np.array([0.0, 0.0, 0.35], np.float32)
    for seed in range(6):
        out = D.repose(item, index, parents, names, np.random.default_rng(seed), held=T.HELD)
        assert np.allclose(out["joints"], item["joints"], atol=1e-5)
    level, index, parents, names = _armed()
    for seed in range(12):                                                        # arms held out: down, never past
        out = D.repose(level, index, parents, names, np.random.default_rng(seed), held=T.HELD)
        for hand, shoulder, outward in ((2, 1, 1.0), (4, 3, -1.0)):
            reach = out["joints"][hand] - out["joints"][shoulder]
            assert reach[2] <= 1e-5 and reach[0] * outward > 0.0
