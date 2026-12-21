"""The movement band: foot slide, jerk and jitter against what real clips do (plan of 20 December, section 4.1)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import movement as M  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _clip(spec, frames: int = 60, glide: float = 0.0, shake: float = 0.0, seed: int = 0) -> MotionClip:
    """The rest pose for ``frames`` frames; the body glides ``glide`` body heights a second along y with its feet in the
    pose it stands in (a skating clip), and every joint's rotation shakes by ``shake`` radians from frame to frame."""
    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations[:1], frames, axis=0)
    root = np.repeat(rest.root_translation[:1], frames, axis=0).copy()
    from text2model_forge.articulation.motion import standing_height

    root[:, 1] += np.arange(frames) / 30.0 * glide * standing_height(spec)
    if shake:
        noise = np.random.default_rng(seed).normal(size=rotations.shape[:2] + (3,)) * shake
        rotations = rotations.copy()
        rotations[..., :3] += noise
        rotations /= np.linalg.norm(rotations, axis=-1, keepdims=True)
    return MotionClip(fps=30, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=root, name="t")


def test_a_still_body_has_no_slide_and_a_gliding_one_slides_at_its_speed() -> None:
    spec = make_rig("humanoid", seed=2)
    still, gliding = M.movement_numbers(spec, _clip(spec)), M.movement_numbers(spec, _clip(spec, glide=1.0))
    assert still["foot_slide"] == pytest.approx(0.0, abs=1e-9) and still["jitter"] == pytest.approx(0.0, abs=1e-9)
    assert gliding["foot_slide"] == pytest.approx(1.0, rel=0.05)         # its feet are down and cover one height a second
    assert gliding["jerk"] < 1.0                                          # steady speed: nothing jerks
    # The same glide with the body climbing three heights away from the floor is flight, not slide: only a foot near the
    # ground counts.
    from text2model_forge.articulation.motion import standing_height

    rising = _clip(spec, glide=1.0)
    rising.root_translation[:, 2] += np.linspace(0.0, 3.0 * standing_height(spec), rising.frames)
    assert M.movement_numbers(spec, rising)["foot_slide"] < 0.2


def test_shaking_raises_the_jitter_share_and_the_jerk() -> None:
    spec = make_rig("humanoid", seed=2)
    calm = M.movement_numbers(spec, _clip(spec, shake=0.0))
    shaky = M.movement_numbers(spec, _clip(spec, shake=0.05))
    assert shaky["jitter"] > 0.3 > 0.01 > calm["jitter"]                    # white noise puts 7 of 15 Hz above the cut-off
    assert shaky["jerk"] > 1000 and calm["jerk"] < 1e-6 and shaky["foot_slide"] > calm["foot_slide"] + 1.0


def test_a_family_band_is_the_highest_limit_of_any_source_so_a_source_that_captures_roughly_is_not_flagged() -> None:
    # 20 December: 26 of 31 clean validation clips of one source were above a band pooled over all of them.
    smooth = [{"family": "humanoid", "action": "walk", "source_id": "a", "basis": "real", "foot_slide": 0.1, "jerk": float(n),
               "jitter": 0.01} for n in range(400)]
    rough = [{"family": "humanoid", "action": "walk", "source_id": "b", "basis": "real", "foot_slide": 0.1, "jerk": 500.0 + n,
              "jitter": 0.01} for n in range(20)]
    few = [{"family": "humanoid", "action": "walk", "source_id": "c", "basis": "real", "foot_slide": 0.1, "jerk": 9000.0,
            "jitter": 0.01} for _ in range(5)]                                    # too few to set a limit
    band = M.make_band(smooth + rough + few)
    assert band["humanoid"]["jerk"] == pytest.approx(500.0 + 18.05)                  # source b's 95th percentile
    assert M.inside_band({"foot_slide": 0.1, "jerk": 700.0, "jitter": 0.01}, band, "humanoid", "walk") is True
    assert M.inside_band({"foot_slide": 0.1, "jerk": 5000.0, "jitter": 0.01}, band, "humanoid", "walk") is False
    pooled = M.make_band([{**r, "source_id": "x"} for r in smooth + rough])         # one source: the pooled percentile
    assert pooled["humanoid"]["jerk"] == pytest.approx(398.05) and band["humanoid"]["jerk"] - pooled["humanoid"]["jerk"] > 100


def test_a_body_with_no_feet_has_no_slide_number_and_a_short_clip_has_few_numbers() -> None:
    spec = make_rig("serpent", seed=1)
    assert M.movement_numbers(spec, _clip(spec, glide=1.0))["foot_slide"] is None
    short = M.movement_numbers(make_rig("humanoid", seed=2), _clip(make_rig("humanoid", seed=2), frames=5))
    assert short["jerk"] is None and short["jitter"] is None


def test_the_band_is_the_95th_percentile_of_its_family_and_of_an_action_with_enough_clips() -> None:
    rows = [{"family": "humanoid", "action": "walk", "basis": "real", "foot_slide": n / 100, "jerk": 10.0, "jitter": 0.01}
            for n in range(100)]
    rows += [{"family": "humanoid", "action": "kick", "basis": "real", "foot_slide": 2.0 + n / 100, "jerk": 10.0, "jitter": 0.01}
             for n in range(40)]
    rows += [{"family": "humanoid", "action": "wave", "basis": "real", "foot_slide": 9.0, "jerk": 10.0, "jitter": 0.01}] * 5
    rows += [{"family": "serpent", "action": "slither", "basis": "training", "foot_slide": None, "jerk": 3.0, "jitter": 0.0}
             for _ in range(25)]
    band = M.make_band(rows)
    assert set(band["humanoid"]["actions"]) == {"walk", "kick"}              # five waves are too few for a band
    assert band["humanoid"]["actions"]["walk"]["foot_slide"] == pytest.approx(0.9405)
    assert band["serpent"]["foot_slide"] is None and band["serpent"]["basis"] == "training"
    slide = {"foot_slide": 1.5, "jerk": 10.0, "jitter": 0.01}
    assert M.inside_band(slide, band, "humanoid", "walk") is False           # a walk that slides this much (1.5 against
    assert M.inside_band({**slide, "foot_slide": 1.3}, band, "humanoid", "walk") is True    # 0.94 x 1.5 = 1.41) is outside
    assert M.inside_band(slide, band, "humanoid", "kick") is True            # a kick may
    assert M.inside_band(slide, band, "humanoid", "wave") is True            # no action band: the family's 95th percentile (2.37)
    assert M.inside_band({**slide, "foot_slide": 3.4}, band, "humanoid", "wave") is True      # the margin: 2.37 x 1.5 = 3.55
    assert M.inside_band({**slide, "foot_slide": 3.6}, band, "humanoid", "wave") is False
    assert M.inside_band({"foot_slide": None, "jerk": 3.0, "jitter": 0.0}, band, "serpent") is True
    assert M.inside_band(slide, band, "dragon") is None                      # no band for a family nothing was measured on


def test_settle_smooths_a_shaking_clip_no_more_than_it_needs_and_leaves_a_quiet_one_alone() -> None:
    spec = make_rig("humanoid", seed=2)
    quiet, shaky = _clip(spec), _clip(spec, shake=0.004)
    limits = M.movement_numbers(spec, M.smooth_clip(shaky, 0.7))                  # inside needs at least 0.7 frames
    band = {"humanoid": {"foot_slide": None, "jitter": None, "jerk": limits["jerk"] / M.MARGIN * 1.02, "actions": {}}}
    anything = lambda *a: {"pass": None}                                          # no rule reads this action
    same, used = M.settle(spec, "walk", quiet, band=band, rule=anything)
    assert used == 0.0 and same is quiet
    smoothed, used = M.settle(spec, "walk", shaky, band=band, rule=anything)
    assert used == 0.7 and M.inside_band(M.movement_numbers(spec, smoothed), band, "humanoid") is True
    assert M.movement_numbers(spec, shaky)["jerk"] > 3 * M.movement_numbers(spec, smoothed)["jerk"]
    hard = {"humanoid": {"foot_slide": None, "jitter": None, "jerk": 1e-6, "actions": {}}}
    most, used = M.settle(spec, "walk", shaky, band=hard, rule=anything)
    assert used == M.SETTLE_SIGMAS[-1]                                            # never inside: the strongest is taken
    assert M.settle(spec, "walk", shaky, band={}, rule=anything) == (shaky, 0.0)        # no band for the body: untouched


def test_settle_never_smooths_away_the_action(monkeypatch) -> None:
    spec = make_rig("humanoid", seed=2)
    shaky = _clip(spec, shake=0.004)
    band = {"humanoid": {"foot_slide": None, "jitter": None, "jerk": 1e-6, "actions": {}}}
    # The rule passes the sample and anything smoothed with a light filter, not a heavy one.
    strength = {id(shaky): 0.0}
    real = M.smooth_clip

    def smoothing(clip, sigma):
        out = real(clip, sigma)
        strength[id(out)] = sigma
        return out

    monkeypatch.setattr(M, "smooth_clip", smoothing)
    rule = lambda spec, family, action, clip: {"pass": strength[id(clip)] <= 1.0}
    _, used = M.settle(spec, "attack_strike", shaky, band=band, rule=rule)
    assert used == 1.0
    never = lambda spec, family, action, clip: {"pass": clip is shaky}
    kept, used = M.settle(spec, "attack_strike", shaky, band=band, rule=never)
    assert used == 0.0 and kept is shaky                                           # every filter would lose it
    failing = lambda spec, family, action, clip: {"pass": False}
    assert M.settle(spec, "attack_strike", shaky, band=band, rule=failing)[1] == M.SETTLE_SIGMAS[-1]


def test_the_shipped_band_covers_every_family_and_delivery_uses_it(monkeypatch) -> None:
    band = M.load_band()
    assert band is not None and {"humanoid", "quadruped", "bird", "dragon", "serpent", "arthropod"} <= set(band)
    from forge_motion import deliver

    calls: list = []
    monkeypatch.setattr(M, "settle", lambda spec, action, clip, **k: (calls.append((action, clip)), (clip, 0.0))[1])
    spec = make_rig("humanoid", seed=2)
    deliver.finish_for_delivery(spec, "idle", _clip(spec))
    assert [action for action, _ in calls] == ["idle"]


def test_smoothing_reads_a_quaternion_and_its_negative_as_one_turn() -> None:
    from text2model_forge.articulation.motion import axis_angle_to_quat

    spec = make_rig("humanoid", seed=2)
    still = _clip(spec, frames=20)
    turning = still.rotations.copy()
    turning[:, 3] = axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (20, 1)), np.linspace(0.0, 1.5, 20))      # one joint turns
    expected = turning.copy()
    turning[10:] *= -1                                                 # the same poses; the sign changes half way
    clip = MotionClip(fps=30, joint_ids=list(still.joint_ids), rotations=turning, root_translation=still.root_translation, name="f")
    out = M.smooth_clip(clip, 1.0).rotations
    agreement = np.abs(np.sum(out[2:-2, 3] * expected[2:-2, 3], axis=-1))
    assert agreement.min() > 0.999                                     # the same turn all the way, no jolt at the change
