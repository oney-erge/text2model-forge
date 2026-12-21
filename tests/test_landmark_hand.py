"""Check authored hand motion in world coordinates, including reflection."""
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import clip_world
from text2model_forge.asset_language.anatomy_motion import solve
from text2model_forge.asset_language.joint_observations import HAND_POINTS
from text2model_forge.asset_language.landmark_hand import hand_source
from text2model_forge.asset_language.syntax import parse, read


def _hand():
    # Synthetic open hand from the existing authored skeleton, with an
    # asymmetric index ray so a single global flexion axis would be wrong.
    model = read(Path(__file__).parents[1]/"examples/asset-language/anatomy/hand.forge")
    positions = {p.id: np.asarray(p.rest) / 1000. for p in model.anatomy.points}
    frame = {"wrist": positions["wrist"].tolist()}
    for digit in ("thumb", "index", "middle", "ring", "little"):
        markers = [name for name in HAND_POINTS if name.startswith(digit + "_")]
        for part, marker in zip(("1", "2", "3", "tip"), markers):
            frame[marker] = positions[f"{digit}.{part}"].tolist()
    frame["index_pip"][0] -= .006
    return dict(format="named3d", side="left", frames=[frame])


def _play(data):
    source = hand_source(data)
    assert "author priors" in source
    model = parse(source)
    spec, clip, report = solve(model, data, fps=30)
    assert not report["calibration"] and not report["visual_approval"]
    assert report["max_limit_violation"] == 0.
    assert all(entry["axis_source"] == "authored" for entry in report["axes"])
    assert report["channel_count"] == 24
    world = clip_world(spec, clip)[:, :, :3, 3]
    return model.anatomy, {name: world[:, i] for i, name in enumerate(clip.joint_ids)}, report


def test_stale_neutral_pose_cannot_reuse_unrelated_axes():
    data = _hand()
    model = parse(hand_source(data))
    data["frames"][0]["index_pip"][0] += .002
    with pytest.raises(ValueError, match="neutral landmarks"):
        solve(model, data)
    solve(parse(hand_source(data)), data)


def test_preserves_neutral_spreads_folds_opposes_and_releases():
    data = _hand()
    skeleton, xyz, report = _play(data)
    bound = {p.rest[1:]: p.id for p in skeleton.points if isinstance(p.rest, str)}
    assert set(bound) == set(HAND_POINTS)
    for key, name in bound.items():
        np.testing.assert_allclose(xyz[name][0], data["frames"][0][key], atol=1.e-10)
        np.testing.assert_allclose(xyz[name][-1], xyz[name][0], atol=1.e-10)
    end = {p["phase"]: p["end"] for p in report["phases"]}
    width = np.linalg.norm(xyz["index.tip"] - xyz["little.tip"], axis=1)
    assert width[end["spread"]] > width[0]
    for finger in ("index", "middle", "ring", "little"):
        assert xyz[finger + ".tip"][end["fold"], 2] > .01
    thumb = xyz["thumb.tip"]
    assert thumb[end["lock"], 2] > thumb[0, 2]
    assert thumb[end["lock"], 0] > thumb[0, 0]

    # The preview has no skin. Check the centerlines over the complete
    # transition to catch the thumb sweeping through the folded tips.
    def samples(name):
        p = [xyz[name + "." + part] for part in ("1", "2", "3", "tip")]
        return np.concatenate([np.linspace(a, b, 12, axis=1) for a, b in zip(p, p[1:])], axis=1)

    for digit in ("index", "middle", "ring", "little"):
        delta = samples("thumb")[:, :, None] - samples(digit)[:, None]
        assert np.linalg.norm(delta, axis=-1).min() > .01
    joints = skeleton.grouped()
    for j, (a, b) in enumerate(zip(("index.1", "index.2", "index.3"),
                                   ("index.2", "index.3", "index.tip")), 1):
        ray = xyz[b][0] - xyz[a][0]
        axis = joints[f"index.{j}"][-1].direction()
        assert abs(ray @ axis) < 1.e-10
        assert np.cross(axis, ray)[2] > 0.


@pytest.mark.parametrize("mirror", [False, True])
def test_every_joint_tracks_rotated_translated_scaled_and_mirrored_input(mirror):
    data = _hand()
    _, base, _ = _play(data)
    rotation, _ = np.linalg.qr(np.random.default_rng(47).normal(size=(3, 3)))
    if mirror:
        rotation[:, 0] *= -1.
        data["side"] = "right"
    transform = 1.27 * rotation.T
    offset = np.array([.13, .27, -.31])
    data["frames"][0] = {k: (p @ transform + offset).tolist() for k, p in data["frames"][0].items()}
    _, aligned, _ = _play(data)
    for name in base:
        np.testing.assert_allclose(aligned[name], base[name] @ transform + offset, atol=1.e-10)


@pytest.mark.parametrize("fmt", ["openpose", "mediapipe"])
def test_detector_to_joint_preview_matches_named_markers(fmt):
    data = _hand()
    points = [data["frames"][0][k] for k in HAND_POINTS]
    if fmt == "openpose":
        raw = [v for p in points for v in [*(1000*np.array(p)), 1.]]
        detector = dict(format=fmt, side="left", meters_per_unit=.001, frames=[
            dict(people=[dict(hand_left_keypoints_3d=raw)])])
    else:
        detector = dict(format=fmt, side="left", frames=[dict(
            hand_world_landmarks=[[dict(zip("xyz", p)) for p in points]],
            handedness=[[dict(category_name="Left", score=.97)]])])
    _, base, _ = _play(data)
    _, detected, _ = _play(detector)
    for name in base:
        np.testing.assert_allclose(detected[name], base[name], atol=1.e-10)


@pytest.mark.parametrize("defect,reason", [
    ("side", "hand side"), ("missing", "ring_pip"), ("palm", "palm width"),
    ("zero", "thumb"), ("bent", "extended"), ("swapped", "ordered"),
])
def test_refuses_unobservable_neutral_frames(defect, reason):
    data = _hand()
    frame = data["frames"][0]
    if defect == "side":
        del data["side"]
    elif defect == "missing":
        frame["ring_pip"] = None
    elif defect == "palm":
        frame["little_mcp"] = frame["index_mcp"]
    elif defect == "zero":
        frame["thumb_ip"] = frame["thumb_tip"]
    elif defect == "bent":
        frame["little_tip"] = frame["little_pip"]
    elif defect == "swapped":
        frame["middle_mcp"], frame["ring_mcp"] = frame["ring_mcp"], frame["middle_mcp"]
    with pytest.raises(ValueError, match=reason):
        hand_source(data)
