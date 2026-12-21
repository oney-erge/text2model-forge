"""CPU-only regression tests for the packaged preference and hard ownership."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.motion import MotionClip
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language.locomotion import coordinate_body, schedule
from text2model_forge.asset_language.motion_prior import _angles, _jump_clock, apply_prior, basis
from text2model_forge.asset_language.syntax import parse

ARMED = Path(__file__).resolve().parents[1]/"examples/asset-language/locomotion/armed.forge"
WALK = "asset 1 go walking\npart body skin - - walker blue\n"
CONTACT = dict(phase="leap", takeoff_s=3.92, landing_s=4.38)


def coordinated(source, fps=120):
    rig = toy_warrior()["spec"]
    program = parse(source)
    frames = round(program.motion_phases()[1]*fps)+1
    clip = coordinate_body(program, rig, MotionClip.rest(rig, frames=frames, fps=fps), whole_body=True)
    t = np.arange(frames)/fps
    for _, mask, _, (_, _, wave, sway, _) in schedule(program, t):
        clip.root_translation[mask, 0] = .05*sway
        clip.root_translation[mask, 2] = -.04*wave**2
    return program, rig, clip, t


def pitch(c, name):
    return np.degrees(_angles(c.rotations[:, c.joint_ids.index(name)])[:, 0])


@pytest.mark.parametrize("loaded,free", [("l", "r"), ("r", "l")])
def test_priority_over_capture(loaded, free):
    source = ARMED.read_text(encoding="utf-8").replace("hand_r", "hand_"+loaded)
    p, r, c, t = coordinated(source)
    original = c.rotations.copy()
    root = c.root_translation.copy()
    y, info = apply_prior(p, r, c, .8, jumps=[CONTACT])
    assert np.array_equal(c.rotations, original)
    assert np.array_equal(c.root_translation, root)
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    assert info["split"] == "train" and info["window_count"] > 0 and len(info["sha256"]) == 64
    assert info["license"] == "CC BY 4.0"
    assert "arm" in info["walk"]["enabled"] and "pelvis_yaw" in info["walk"]["analytic"]
    assert set(info["phases"]) == {"approach", "leap"}
    assert info["phases"]["leap"]["contact_clock"]
    assert 0 < info["max_shift_mm"] and 0 < info["peak_joint_change_deg"]
    # Neither the weapon nor a foot or hand joint belongs to this preference.
    allowed = {"pelvis", "spine_01", "spine_02", "chest", "upper_arm_"+free, "lower_arm_"+free}
    for j, name in enumerate(c.joint_ids):
        if name not in allowed:
            assert np.array_equal(y.rotations[:, j], c.rotations[:, j]), name
    locked = (t == 0) | ((t >= 2) & (t <= 3.35)) | (t >= 4.95)
    assert np.array_equal(y.rotations[locked], c.rotations[locked])
    assert np.array_equal(y.root_translation[t >= 2], c.root_translation[t >= 2])
    assert np.array_equal(y.root_translation[:, 1], c.root_translation[:, 1])
    assert np.all(y.root_translation.min(0) >= c.root_translation.min(0))
    assert np.all(y.root_translation.max(0) <= c.root_translation.max(0))
    leap = (t >= 3.35) & (t <= 4.95)
    assert not np.allclose(pitch(c, "chest")[leap], pitch(y, "chest")[leap])
    # The capture must not invert a forward drive or introduce contact spikes.
    arm = "upper_arm_"+free
    a, b = (pitch(z, arm)[leap] for z in (c, y))
    assert np.dot(a-a[0], b-b[0]) > 0
    assert np.ptp(b) >= .9*np.ptp(a)
    assert info["phases"]["leap"]["timing"] == {"torso": "torso", "arm": "authored", "elbow": "authored"}
    assert np.abs(np.diff(b, 2)).max() <= 1.15*np.abs(np.diff(a, 2)).max()


@pytest.mark.parametrize("duration", [1, 1.37, 3])
def test_cadence_and_swing_budget(duration):
    p, r, c, _ = coordinated(WALK+f"walk go body {duration} steps 4 swing 19")
    y, _ = apply_prior(p, r, c, .8)
    for side in ("l", "r"):
        a, b = (pitch(z, "upper_arm_"+side) for z in (c, y))
        assert not np.allclose(a, b)
        assert .8*np.ptp(a) < np.ptp(b) <= np.ptp(a) + .01
        assert np.abs(np.diff(b, 2)).max() <= 1.15*np.abs(np.diff(a, 2)).max()


def test_zero_is_explicit_and_zero_swing_is_respected():
    p, r, c, _ = coordinated(WALK+"walk go body 2 steps 4 swing 0")
    z, info = apply_prior(p, r, c, 0.)
    assert z is c and info["strength"] == 0.
    y, _ = apply_prior(p, r, c, 1.)
    for side in ("l", "r"):
        assert np.allclose(pitch(y, "upper_arm_"+side), pitch(c, "upper_arm_"+side))


@pytest.mark.parametrize("lead", ["left", "right"])
def test_asymmetric_transfer_range_has_no_clipping_kinks(lead):
    p, r, c, _ = coordinated(WALK+f"walk go body .75 steps 3 lead {lead}")
    y, _ = apply_prior(p, r, c, .8)
    a, b = c.root_translation[:, 0], y.root_translation[:, 0]
    assert a.min() <= b.min() < b.max() <= a.max()
    assert not np.allclose(a, b)
    assert abs(np.diff(b, 2)).max() <= 1.5*abs(np.diff(a, 2)).max()


def test_fail_closed():
    p, r, c, _ = coordinated(ARMED.read_text(encoding="utf-8"))
    for invalid in (True, "high", None, -1., 1.1, float("nan")):
        with pytest.raises(ValueError, match="preference"):
            apply_prior(p, r, c, invalid)
    with pytest.raises(ValueError, match="humanoid"):
        apply_prior(p, r.model_copy(update={"family": "dragon"}), c, 1.)
    with pytest.raises(ValueError, match="takeoff"):
        apply_prior(p, r, c, .8, jumps=[dict(CONTACT, takeoff_s=4.8)])
    for records in ([CONTACT, CONTACT], [dict(CONTACT, phase="strike")], [dict(CONTACT, landing_s=np.nan)]):
        with pytest.raises(ValueError, match="takeoff"):
            apply_prior(p, r, c, .8, jumps=records)


def test_contact_clock_is_monotone_c1_and_basis_closes():
    t = np.linspace(0., 1., 10001)
    u = _jump_clock(t, .37, .65)
    assert (np.diff(u) > 0).all()
    assert np.allclose(u[[0, 3700, 6500, -1]], [0., 1/3, 2/3, 1.])
    for i in (3700, 6500):
        assert abs(2*u[i]-u[i-1]-u[i+1]) < 1.e-7
    for action in ("walk", "jump"):
        x = basis(action, t)
        assert np.allclose(x[0], x[-1])
        if action == "jump":
            assert np.allclose(x[0], 0.)
            assert np.max(abs(np.diff(x, axis=0)[[0, -1]])) < 1.e-5


def test_refit_checks_original_split_rights_and_hash_before_decode(tmp_path):
    from scripts.fit_motion_prior import selected

    status = dict(dataset_version="t2-robomocap-v1", status="ready_for_training")
    (tmp_path/"status.json").write_text(json.dumps(status))
    manifest = tmp_path/"manifest.jsonl"
    # No payload exists. Both held-out and later reassigned windows are ignored.
    manifest.write_text('{"split":"test"}\n{"split":"train","file":"windows/val/ex.npz"}\n')
    assert list(selected(tmp_path)) == []
    rights = dict(licence="CC BY 4.0", item_id="take", source_id="robomocap", bucket="blocked")
    row = dict(split="train", file="windows/train/ex.npz", tier="A", subset="standard",
               action="jump", flags=dict(derived=False, review=False), props=[], style="neutral",
               text=dict(caption_ai={}), measurements=dict(turn_deg=0), in_place=False, rights=rights,
               source_id="robomocap", take_id="take", row_id="example", file_sha256="0"*64)
    manifest.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="provenance"):
        list(selected(tmp_path))
    rights["bucket"] = "commercial"
    manifest.write_text(json.dumps(row))
    (tmp_path/"windows/train").mkdir(parents=True)
    (tmp_path/row["file"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        list(selected(tmp_path))


def test_fitting_weights_people_equally_even_with_unequal_capture_lengths():
    from scripts.fit_motion_prior import fit

    u = np.arange(64)/64
    channels = np.arange(8)*.1
    examples = [(str(i), np.cos(2*np.pi*u[:, None]+channels+i*.3)) for i in range(3)]
    a = fit("walk", examples)
    b = fit("walk", examples+[examples[0]]*20)
    for x, y in zip(a, b):
        assert np.allclose(x, y)
    with pytest.raises(ValueError, match="performers"):
        fit("walk", examples[:2])
