"""Recover measured axes in the rest frame without guessing missing dimensions."""
import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.joint_observations import (
    HAND_POINTS,
    fit_hinge,
    image_observations,
    load_observations,
    measured_curve,
)


def _example():
    path = Path(__file__).parents[1]/"examples/asset-language/anatomy/calibration.json"
    return load_observations(json.loads(path.read_text()))


def _fit(frames, hint=None):
    return fit_hinge(frames, anchors=["base", "side", "top"], pivot="knuckle", tip="pad", axis_hint=hint)


def test_synthetic_calibration_predicts_unseen_poses():
    result = _fit(_example())
    np.testing.assert_allclose(result["axis"], [0, 0, 1], atol=1.e-9)
    np.testing.assert_allclose(result["pivot"], [.03, .02, .04], atol=1.e-9)
    np.testing.assert_allclose(result["angles_deg"], np.arange(7)*15., atol=1.e-6)
    assert result["observed_range_deg"] == pytest.approx([0., 90.])
    ev = result["evidence"]
    assert ev["held_out_frames"] == [2, 6]
    assert ev["held_out_max_error_m"] < 1.e-10
    assert ev["orbit_radius_m"] == pytest.approx(.04)
    assert not ev["visual_approval"]
    assert "limits" not in result
    json.dumps(result, allow_nan=False)


def test_rigid_registration_of_a_translating_and_rotating_three_digit_palm():
    frames = _example()
    for i, frame in enumerate(frames):
        # Rotate the complete parent assembly about X, offset it in space and
        # place the measured pad marker 5 mm away from the transverse plane.
        a = .27*i + np.pi/2
        c, s = np.cos(a), np.sin(a)
        r = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
        frame["pad"][2] += .005
        frame["second_digit"] = [0., .02, .02]
        frame["third_digit"] = [.01, .015, .05]
        for k, v in frame.items():
            frame[k] = (r @ v + np.array([.22+i, -.4*i, -.11])).tolist()
    frames[1]["pad"] = None
    result = _fit(frames, [0., 1., 0.])
    np.testing.assert_allclose(result["axis"], [0., 1., 0.], atol=1.e-9)
    np.testing.assert_allclose(result["pivot"], [.25, -.04, -.09], atol=1.e-9)
    assert result["evidence"]["missing_frames"] == [1]
    assert result["angles_deg"][1] is None
    assert result["observed_range_deg"] == pytest.approx([-90., 0.])
    assert _fit(frames)["observed_range_deg"] == pytest.approx([0., 90.])


def test_held_out_excursion_off_the_hinge_is_rejected():
    frames = _example()
    frames[2]["pad"][2] += .01
    with pytest.raises(ValueError, match="orbit"):
        _fit(frames)


@pytest.mark.parametrize("defect,expected", [
    ("static", "unobservable"),
    ("line", "unobservable"),
    ("moving pivot", "pivot"),
    ("stretch", "anchors"),
    ("lost reference", "rest pose"),
    ("single view", "rest pose"),
    ("foreshortened", "noncollinear"),
    ("hint in plane", "sign"),
])
def test_insufficient_or_inconsistent_evidence(defect, expected):
    frames = _example()
    hint = None
    if defect == "static":
        frames = [frames[0]]*6
    elif defect == "line":
        for i, f in enumerate(frames):
            f["pad"] = [.03+i*.001, 0., .04]
    elif defect == "moving pivot":
        frames[2]["knuckle"][0] += .018
    elif defect == "stretch":
        frames[2]["top"][1] *= 1.5
    elif defect == "lost reference":
        del frames[0]["side"]
    elif defect == "single view":
        frames = frames[:1]
    elif defect == "foreshortened":
        frames[0]["top"] = [.02, 0., 0.]
    elif defect == "hint in plane":
        hint = [1., 0., 0.]
    with pytest.raises(ValueError, match=expected):
        _fit(frames, hint)


def _openpose():
    hand = np.zeros((21, 4))
    hand[0] = [2., 3., 4., 1.]
    hand[20] = [1., 2., 3., 1.]
    return dict(format="openpose", side="left", meters_per_unit=.001,
                frames=[dict(people=[dict(hand_left_keypoints_3d=hand.ravel().tolist())])])


def test_openpose_reconstruction_flags_metres_and_actor_selection():
    capture = _openpose()
    pose, = load_observations(capture)
    assert pose["wrist"] == pytest.approx([.002, .003, .004])
    assert pose["thumb_tip"] is None
    assert pose["little_tip"] == pytest.approx([.001, .002, .003])
    capture["frames"][0]["people"].insert(0, {})
    with pytest.raises(ValueError, match="tracked"):
        load_observations(capture)
    capture["person"] = 1
    assert load_observations(capture) == [pose]
    capture["frames"][0]["people"][1]["hand_left_keypoints_3d"][3] = .8
    with pytest.raises(ValueError, match="reconstruction flag"):
        load_observations(capture)
    del capture["meters_per_unit"]
    with pytest.raises(ValueError, match="meters_per_unit"):
        load_observations(capture)


def test_detector_xy_is_evidence_only():
    capture = _openpose()
    capture["frames"][0]["people"][0] = {"hand_left_keypoints_2d": [20., 70., .9]*21}
    assert image_observations(capture)[0]["index_mcp"] == [20., 70.]
    with pytest.raises(ValueError, match="3D landmarks"):
        load_observations(capture)
    capture = dict(format="mediapipe", side="right", frames=[dict(
        hand_landmarks=[[dict(x=.2, y=.8, z=-.1)]*21],
        handedness=[[dict(category_name="Right", score=.8)]])
    ])
    assert image_observations(capture)[0]["index_tip"] == [.2, .8]
    with pytest.raises(ValueError, match="3D landmarks"):
        load_observations(capture)


def test_mediapipe_measured_human_knuckle_under_reordered_hand_detections():
    frames = []
    for i, frame in enumerate(_example()):
        # The index MCP moves as a simple hinge during this isolated sweep.
        # Wrist, middle and little MCPs form the proximal reference.
        hand = [dict(x=0., y=0., z=0., visibility=0.) for _ in range(21)]
        for marker, k in (("base", 0), ("side", 9), ("top", 17), ("knuckle", 5), ("pad", 6)):
            hand[k] = dict(zip("xyz", frame[marker]))
        hands = [hand, [dict(x=1., y=2., z=3.)]*21]
        labels = [[dict(category_name=name, score=.95)] for name in ("Right", "Left")]
        if i % 2:
            hands.reverse()
            labels.reverse()
        frames.append(dict(hand_world_landmarks=hands, handedness=labels))
    rows = load_observations(dict(format="mediapipe", side="right", frames=frames))
    assert len(rows[0]) == len(HAND_POINTS) == 21
    assert rows[0]["thumb_ip"] is None
    result = fit_hinge(rows, anchors=["wrist", "middle_mcp", "little_mcp"], pivot="index_mcp", tip="index_pip")
    assert result["observed_range_deg"] == pytest.approx([0., 90.])
    frames[0]["handedness"][1][0]["category_name"] = "Right"
    with pytest.raises(ValueError, match="ambiguous"):
        load_observations(dict(format="mediapipe", side="right", frames=frames))


@pytest.mark.parametrize("bad", [[1., 2.], [1., np.nan, 2.], [True, 2., 3.], [1., 2., "3"]])
def test_reject_bad_coordinates(bad):
    with pytest.raises(ValueError):
        load_observations(dict(format="named3d", frames=[{"tip": bad}]))


def test_measured_flexion_preserves_timing_holds_and_sign():
    first = _fit(_example())["angles_deg"]
    first.extend([first[-1]]*2)
    second = [-v*.5 for v in first]
    second[3] += .2
    command, check = measured_curve([first, second], [90., -45.])
    assert len(command) == 9
    assert command[0] == 0.
    assert np.all(command[-3:] == 1.)
    assert command[3] == pytest.approx((90*45+45*22.3)/(90**2+45**2))
    assert check["samples"] == 9 and check["coordinates"] == 2
    assert check["max_error_deg"] == pytest.approx(.16)
    assert check["max_relative_error"] == pytest.approx(.16/45)
    json.dumps(check, allow_nan=False)


@pytest.mark.parametrize("trace,gain,reason", [
    ([0., 1., None, 2.], 2., "gaps"),
    ([0., 2., 2.], 2., "synchronized"),
    ([0., 1., 1.5, 2.], -2., "direction"),
    ([0., 1.5, 1., 2.], 2., "reversal"),
    ([0., 0., 1.5, 2.], 2., "shared control"),
    ([0., 1., 1.5, 2.], 0., "nonzero"),
    ([0., 1., np.nan, 2.], 2., "finite"),
    ([0., .5, 1., 1.5], 2., "shared control"),
])
def test_coupling_cannot_hide_small_incompatible_axis(trace, gain, reason):
    with pytest.raises(ValueError, match=reason):
        measured_curve([[0., 32., 64., 96.], trace], [96., gain])
