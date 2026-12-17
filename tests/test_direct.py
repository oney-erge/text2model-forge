"""From a request to one animation (``forge_motion.direct``): the reading, the joins, and no silent gaps."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, quat_multiply  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _clip(spec, frames=60, *, ahead=0.0, turn_deg=0.0, arm=None):
    """The rest pose carried ``ahead`` metres the way it faces (-y), turning ``turn_deg``, an arm moving in ``arm`` (from, to)."""
    rest = MotionClip.rest(spec)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    t = np.linspace(0, 1, frames)
    root = next(i for i, j in enumerate(spec.joints) if j.parent_id is None)
    rotations[:, root] = quat_multiply(axis_angle_to_quat(np.tile([0.0, 0.0, 1.0], (frames, 1)), np.radians(turn_deg) * t), rotations[:, root])
    if arm:
        column = next(i for i, j in enumerate(spec.joints) if j.semantic == "upper_arm_r")
        swing = 1.5 * np.clip((np.arange(frames) - arm[0]) / (arm[1] - arm[0]), 0, 1)
        rotations[:, column] = quat_multiply(axis_angle_to_quat(np.tile([1.0, 0.0, 0.0], (frames, 1)), swing), rotations[:, column])
    path = np.zeros((frames, 3))
    path[:, 1] = -ahead * t
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=path)


def test_a_request_is_read_in_order_with_its_counts_and_items():
    seen = {}

    def ask(system, user, schema):
        seen.update(system=system, enum=schema["properties"]["steps"]["items"]["properties"]["action"]["enum"])
        return {"holding": ["shield"], "steps": [{"action": "attack_strike", "times": 2}, {"action": "block", "times": 1}]}

    steps = D.read_request("Swing the sword twice, then block.", "humanoid", holding=("sword",), ask=ask)
    assert [(s.action, s.times) for s in steps] == [("attack_strike", 2), ("block", 1)] and steps[0].holding == ("sword", "shield")
    assert all(f"- {name}: " in seen["system"] for name in seen["enum"])       # the reader sees the list it must choose from
    assert "trot" not in seen["enum"] and "trot" in D.actions_for("quadruped")
    with pytest.raises(ValueError, match="no action"):
        D.read_request("xyz", "humanoid", ask=lambda *a: {"holding": [], "steps": []})


def test_the_next_step_faces_where_the_last_one_ended_and_starts_there():
    spec = make_rig("humanoid", "L2", seed=1)
    whole = D.join(spec, [_clip(spec, turn_deg=90.0), _clip(spec, ahead=2.0)])
    assert np.degrees(D.facing(spec, whole, -1)) == pytest.approx(90.0, abs=1.0)
    moved = whole.root_translation[-1] - whole.root_translation[0]
    assert moved[0] == pytest.approx(2.0, abs=0.1) and abs(moved[1]) < 0.1     # ahead is now +x
    assert np.linalg.norm(np.diff(whole.root_translation, axis=0), axis=1).max() < 0.1      # no jump at the seam


def test_the_standing_around_an_action_is_cut_away():
    spec = make_rig("humanoid", "L2", seed=1)
    part = D.active_part(spec, _clip(spec, frames=120, arm=(50, 70)))
    assert 20 <= part.frames <= 40
    still = _clip(spec, frames=30)
    assert D.active_part(spec, still).frames == 30


def test_a_step_no_source_can_make_is_reported(monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    monkeypatch.setattr(D, "recipes_holding", lambda *a: [])
    got = D.direct(spec, [D.Step("climb")], references={})
    assert got["clip"] is None and got["steps"] == [{"action": "climb", "times": 1, "made": False}] and got["complete"] is False
