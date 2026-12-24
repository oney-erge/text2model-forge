"""Check world-space contact and kinematics independently of GLB packing."""

import numpy as np
import pytest

from text2model_forge.asset_language.flight_motion import pose, validate
from text2model_forge.asset_language.flight_rig import parents, rest

FLIGHT = [("takeoff", 1.4, 1.0), ("fly", 3.0, 1.0), ("land", 1.6, 1.0)]
WALK = ("walk", 2.0, 1.0)
DEFAULT = [WALK, *FLIGHT, WALK]
EDITED = [
    ("walk", 0.8, 1.5),
    ("takeoff", 1.1, 0.5),
    ("fly", 4.6, 1.5),
    ("land", 2.9, 0.8),
]
FEET = ("wrist_l", "wrist_r", "ankle_l", "ankle_r")


def _path(samples, joint, offset=(0, 0, 0)):
    return (np.array([sample[joint] for sample in samples]) @ np.r_[offset, 1])[:, :3]


@pytest.mark.parametrize("phases", [DEFAULT, EDITED, FLIGHT])
def test_absolute_poses_preserve_the_rig_and_match_velocity_at_phase_boundaries(phases):
    ends = np.cumsum([seconds / rate for _, seconds, rate in phases])
    samples = [pose(t, phases) for t in np.linspace(0, ends[-1], 75)]
    frames = {name: np.stack([sample[name] for sample in samples]) for name in rest()}
    bind = rest()
    for name, parent in parents().items():
        matrices = frames[name]
        np.testing.assert_allclose(np.linalg.det(matrices), 1, atol=1e-12)
        rotation = matrices[:, :3, :3]
        assert (
            np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))) < 1e-12
        )
        if parent:
            expected = frames[parent] @ np.r_[np.subtract(bind[name], bind[parent]), 1]
            np.testing.assert_allclose(matrices[:, :, 3], expected, atol=1e-12)
    assert np.all(np.diff(frames["body"][:, 2, 3]) >= -1e-12)
    for t in np.r_[0, ends]:
        h = 1e-5
        before, now, after = [pose(t + dt, phases) for dt in (-h, 0, h)]
        for name in bind:
            left = (now[name] - before[name]) / h
            right = (after[name] - now[name]) / h
            np.testing.assert_allclose(
                left, right, atol=0.006, err_msg=f"{name} at {t}"
            )


@pytest.mark.parametrize("start", [0, 8])
def test_walk_uses_four_distinct_beats_without_sliding(start):
    samples = [pose(t, DEFAULT) for t in np.linspace(start, start + 2, 121)]
    planted = []
    liftoffs = []
    for name in FEET:
        path = _path(samples, name, (0, -rest()[name][1], 0))
        support = path[:, 1] < 1e-9
        assert path[:, 1].min() > -1e-10
        assert path[:, 1].max() > 0.18
        starts = np.flatnonzero(support[:-1] & ~support[1:])
        assert len(starts) == 2
        liftoffs.append(starts[0])
        displacement = np.diff(path, axis=0)[support[1:] & support[:-1]]
        np.testing.assert_allclose(displacement, 0, atol=1e-9)
        planted.append(support)
    assert len(set(liftoffs)) == 4
    assert np.min(np.sum(planted, axis=0)) >= 2
    assert np.max(_path(samples, "wing_hand_l")[:, 1]) < 4.6


def test_planted_pads_stay_within_a_millimeter_between_fast_walk_keys():
    phases = [("walk", 2.0, 1.5), *FLIGHT]
    frames = [pose(i / 60, phases) for i in range(81)]
    positions, rotations = {}, {}
    bind = rest()
    for name, parent in parents().items():
        keys = np.stack([f[name][:3, :3] for f in frames])
        if parent:
            base = np.stack([f[parent][:3, :3] for f in frames])
            keys = base.transpose(0, 2, 1) @ keys
            positions[name] = positions[parent] + rotations[parent] @ np.subtract(
                bind[name], bind[parent]
            )
        else:
            path = _path(frames, name)
            positions[name] = (path[1:] + path[:-1]) / 2
        # For two nearby rotations the polar factor of their mean is their SLERP midpoint.
        u, _, vt = np.linalg.svd(keys[:-1] + keys[1:])
        rotations[name] = rotations[parent] @ (u @ vt) if parent else u @ vt
    for name in FEET:
        pad = (0, -bind[name][1], 0)
        path = _path(frames, name, pad)
        stance = (path[1:, 1] < 1e-9) & (path[:-1, 1] < 1e-9)
        mid = positions[name] + rotations[name] @ pad
        assert np.linalg.norm(mid[stance] - path[:-1][stance], axis=1).max() < 0.001


def test_weight_transfer_wing_extension_and_tail_follow_through():
    samples = [pose(t, FLIGHT) for t in np.linspace(0, 6, 361)]
    soles = np.stack(
        [_path(samples, name, (0, -rest()[name][1], 0))[:, 1] for name in FEET]
    )
    assert soles.min() > -1e-10
    assert soles[0, 25] > 0.01 and abs(soles[2, 25]) < 1e-10
    assert soles[0, -30] > 0.01 and abs(soles[2, -30]) < 1e-10
    cruise = slice(84, 265)
    assert soles[:, cruise].min() > 3.0
    root = _path(samples, "body")
    assert root[12, 1] < root[0, 1] - 0.20
    assert root[-15, 1] < root[-1, 1] - 0.20
    np.testing.assert_allclose(np.diff(root[cruise, 2]), 5.8 / 60, atol=1e-10)
    # Outer digit endpoint, measured relative to the last wing joint in the bind pose.
    left = _path(samples, "wing_tip_l", (1.61, -0.26, -1.05))
    right = _path(samples, "wing_tip_r", (-1.61, -0.26, -1.05))
    np.testing.assert_allclose(left, right * [-1, 1, 1], atol=1e-12)
    assert left[:, 1].min() > 0.5
    assert left[cruise, 0].max() > 1.8 * left[0, 0]
    assert np.ptp(left[cruise, 1]) > 7
    assert np.ptp(_path(samples, "tail8")[cruise, 0]) > 0.4


def test_same_motion_retimed_as_a_whole():
    fast = [(name, seconds, 1.5) for name, seconds, _ in DEFAULT]
    for t in (0.8, 2.35, 3.5, 5.2, 6.8, 9.4):
        normal, retimed = pose(t, DEFAULT), pose(t / 1.5, fast)
        for name in normal:
            np.testing.assert_allclose(normal[name], retimed[name], atol=1e-12)


@pytest.mark.parametrize(
    "phases",
    [
        [],
        FLIGHT[::-1],
        FLIGHT[:-1],
        [WALK, WALK, *FLIGHT],
        [("jump", 1, 1), *FLIGHT],
        [("walk", 0.5, 1), *FLIGHT],
        [*FLIGHT, ("walk", 2, 0)],
        [*FLIGHT, ("walk", np.nan, 1)],
    ],
)
def test_invalid_performance_rejected(phases):
    with pytest.raises(ValueError):
        validate(phases)


def test_walk_without_flight_matches_original_approach():
    for time in np.linspace(0, 2, 121):
        for joint, matrix in pose(time, [WALK]).items():
            np.testing.assert_allclose(matrix, pose(time, DEFAULT)[joint], atol=1e-10)
