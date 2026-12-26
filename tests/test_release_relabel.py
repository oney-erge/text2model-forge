"""Humanoid walk, turn and wave labels read from the motion (``forge_motion.release.measured_relabel``, 10 December).

M4's first runs learnt the data's words: most "walk forward" windows curve, half the turns are quarter turns and most
waves never raise a hand. The release can relabel them by the exam's own measurements."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.release import measured_relabel  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

FRAMES = 120


def _save(tmp_path, spec, clip, name):
    path = tmp_path / f"{name}.npz"
    np.savez(path, spec_json=spec.model_dump_json(), joint_ids=np.array(clip.joint_ids), rotations=clip.rotations,
             root_translation=clip.root_translation, fps=np.float32(clip.fps))
    return path


def _clip(spec, *, travel=(0.0, 0.0), yaw_deg=0.0):
    """The rest pose carried along ``travel`` (metres, x and y over the clip) while the body yaws by ``yaw_deg``."""
    rest = MotionClip.rest(spec)
    t = np.linspace(0.0, 1.0, FRAMES)
    rotations = np.repeat(rest.rotations, FRAMES, axis=0)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    yaw = axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (FRAMES, 1)), np.radians(yaw_deg) * t)
    rotations[:, root] = quat_multiply(yaw, rotations[:, root])
    translation = np.zeros((FRAMES, 3))
    translation[:, 0], translation[:, 1] = travel[0] * t, travel[1] * t
    return MotionClip(fps=30.0, joint_ids=rest.joint_ids, rotations=rotations, root_translation=translation)


def _row(action):
    return {"row_id": action, "family": "humanoid", "action": action,
            "text": {"caption_canonical": "x", "persona_captions": ["An ogre does x."]}}


def test_walks_turns_and_waves_get_the_labels_their_motion_shows(tmp_path) -> None:
    spec = make_rig("humanoid", seed=8)
    straight = _save(tmp_path, spec, _clip(spec, travel=(0.0, -1.5)), "straight")       # the rest faces -Y
    curved = _save(tmp_path, spec, _clip(spec, travel=(0.6, -1.2), yaw_deg=70.0), "curved")
    row, record = measured_relabel(_row("walk_forward"), straight)
    assert record is None and row["action"] == "walk_forward"
    row, record = measured_relabel(_row("walk_forward"), curved)
    assert row["action"] == "walk_curve" and "curve" in row["text"]["caption_canonical"]
    assert row["text"]["persona_captions"] == [] and record["from"] == "walk_forward"

    around = _save(tmp_path, spec, _clip(spec, yaw_deg=180.0), "around")
    quarter = _save(tmp_path, spec, _clip(spec, yaw_deg=90.0), "quarter")
    small = _save(tmp_path, spec, _clip(spec, yaw_deg=20.0), "small")
    assert measured_relabel(_row("turn"), around) == (_row("turn"), None)
    assert measured_relabel(_row("turn"), quarter)[0]["action"] == "turn_side"
    assert measured_relabel(_row("turn"), small)[0] is None                          # not a turn: leaves the selection

    still = _save(tmp_path, spec, _clip(spec), "still")
    assert measured_relabel(_row("wave"), still)[0]["action"] == "gesture"          # no hand raised: not a wave
    other = {"row_id": "r", "family": "quadruped", "action": "walk_forward"}
    assert measured_relabel(other, curved) == (other, None)                          # other families are untouched


def test_a_walk_that_stays_put_is_a_walk_in_place_not_a_curve(tmp_path, monkeypatch) -> None:
    """All 28 in-place walks were captioned "walks along a curve" and run 7 failed "walks in place" on every rig
    (reviewer, 11 December)."""
    from forge_motion import exam

    spec = make_rig("humanoid", seed=8)
    path = _save(tmp_path, spec, _clip(spec), "in_place")
    stepping = {"forward_h": 0.02, "heading_max_deg": 4.0, "lateral_h": 0.03, "horizontal_range_h": 0.05,
                "alternating_lifts": 4, "max_lift_h": [0.06, 0.06], "mean_speed_h_s": 0.0}
    monkeypatch.setattr(exam, "measure", lambda spec, clip: stepping)
    row, record = measured_relabel(_row("walk_forward"), path)
    assert row["action"] == "walk_forward" and row["compat_action"] == "walk_in_place" and row["in_place"] is True
    assert row["text"]["caption_canonical"] == "A person walks in place." and record["to"] == "walk_in_place"
    monkeypatch.setattr(exam, "measure", lambda spec, clip: {**stepping, "alternating_lifts": 0})
    assert measured_relabel(_row("walk_forward"), path)[0] is None            # stands still: not a walk


def test_in_place_walks_get_their_own_cell_and_existing_caches_keep_working() -> None:
    from forge_motion.manifest import _action
    from forge_motion.release import _cell

    row = {"family": "humanoid", "action": "walk_forward", "compat_action": "walk_in_place"}
    assert _cell(row) == "humanoid/walk_in_place"
    old_cache = {"family": "humanoid", "action": "walk_forward", "caption": "A person walks in place."}
    assert _action(old_cache) == "walk_in_place"
    assert _action({**old_cache, "caption": "A person walks forward."}) == "walk_forward"


def test_the_frozen_exam_is_the_same_when_only_its_training_exclusions_grew(tmp_path) -> None:
    """The D5 baseline appends its clips' hashes to exam_set.json (11 December) and run 7's cache refused its exam."""
    import hashlib
    import json

    from forge_motion.release import exam_matches

    exam = {"version": "exam-set-v1", "seeds": [1, 2, 3], "rigs": [{"id": "warrior"}], "prompts": {"humanoid": {}},
            "excluded_hashes": ["a"]}
    backup = tmp_path / "_scratch" / "baseline" / "exam_set.json"
    backup.parent.mkdir(parents=True)
    backup.write_text(json.dumps(exam), encoding="utf-8")
    recorded = hashlib.sha256(backup.read_bytes()).hexdigest()
    current = tmp_path / "exam_set.json"
    current.write_text(json.dumps({**exam, "excluded_hashes": ["a", "b"]}), encoding="utf-8")
    assert exam_matches(tmp_path, "exam_set.json", recorded)
    current.write_text(json.dumps({**exam, "seeds": [1, 2]}), encoding="utf-8")
    assert not exam_matches(tmp_path, "exam_set.json", recorded)                    # a case changed: not the same


def test_a_caption_gets_other_wordings_of_its_own_verb_only() -> None:
    """M4's selection had one wording per motion; run 7 idled for "stands idle" but not "stands still" (11 December)."""
    from forge_motion.release import with_paraphrases

    row = {"family": "humanoid", "action": "idle", "text": {"caption_canonical": "A person stands idle angrily."}}
    assert "A person stands still angrily." in with_paraphrases(row)["text"]["paraphrases"]
    walk = {"family": "humanoid", "action": "walk_forward", "compat_action": "walk_in_place",
            "text": {"caption_canonical": "A person walks in place."}}
    assert "A person steps in place." in with_paraphrases(walk)["text"]["paraphrases"]
    for family, caption in (("floating", "A floating spirit drifts forward."), ("humanoid", "An ogre lumbers forward.")):
        row = {"family": family, "action": "walk_forward", "text": {"caption_canonical": caption}}
        assert with_paraphrases(row)["text"]["paraphrases"] == []            # not the action's own verb: none


def test_a_trot_is_made_from_the_foxs_trot_and_the_horses_leaves_the_selection() -> None:
    """The horse's "Trot" is not a trot; the release had held the fox's out, so training saw only the horse's."""
    from forge_motion.release import RETIRED_REFERENCES
    from text2model_forge.learn.synth import v3

    assert v3.RECIPES["quadruped"]["trot"].sources() == ("fox:Trot",)
    assert RETIRED_REFERENCES["mesh2motion/horse:Trot"][0] == "trot"


def test_a_straight_walk_whose_hips_swing_reads_straight_and_a_curve_still_curves() -> None:
    """Forward was the hips' facing at frame 0; a walk's hips swing each step, so a straight 2 h walk read as 0.2 h of
    drift (reviewer, 11 December: 14 of 60 synthetic walks passed the rule, 53 of 60 with the facing averaged)."""
    from forge_motion.exam import measure

    spec = make_rig("humanoid", seed=8)
    rest = MotionClip.rest(spec)
    t = np.linspace(0.0, 4.0, FRAMES)                                       # 4 s, a step cycle a second
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)

    def walk(yaw_deg: np.ndarray, path: np.ndarray) -> MotionClip:
        rotations = np.repeat(rest.rotations, FRAMES, axis=0)
        yaw = axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (FRAMES, 1)), np.radians(yaw_deg))
        rotations[:, root] = quat_multiply(yaw, rotations[:, root])
        return MotionClip(fps=30.0, joint_ids=rest.joint_ids, rotations=rotations, root_translation=path)

    straight = np.zeros((FRAMES, 3))
    straight[:, 1] = -np.linspace(0.0, 3.0, FRAMES)                         # 3 m: about 2 body heights
    swing = 8.0 * np.cos(2 * np.pi * t)                                     # frame 0 at the swing's end
    m = measure(spec, walk(swing, straight))
    assert m["lateral_h"] <= 0.15 and m["heading_max_deg"] <= 30 and m["forward_h"] >= 1.5, m
    turn = 70.0 * t / 4.0
    curve = np.zeros((FRAMES, 3))
    ang = np.radians(turn)
    curve[:, 0] = np.cumsum(np.sin(ang)) * 3.0 / FRAMES
    curve[:, 1] = -np.cumsum(np.cos(ang)) * 3.0 / FRAMES
    m = measure(spec, walk(swing + turn, curve))
    assert m["heading_max_deg"] > 30 or m["lateral_h"] > 0.15, m
