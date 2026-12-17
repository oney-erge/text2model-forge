"""The Studio's motion stage makes each request in everyday words (``studio_motion.directed``) and records what it read."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from forge_motion import studio_motion as S  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def test_each_request_is_read_made_and_saved_and_a_bad_one_does_not_stop_the_rest(tmp_path, monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    character = {"equipment": [{"category": "weapon", "description": "a short iron sword", "side": "right"},
                               {"category": "armour", "description": "a round wooden shield on the left forearm"}]}
    assert S.held_items(character) == ("sword", "shield")
    seen = {}

    def read(text, family, *, holding, ask):
        if "gibberish" in text:
            raise ValueError("no action found")
        seen["holding"] = holding
        return [D.Step("attack_strike", 2, holding), D.Step("block", 1, holding)]

    rest = MotionClip.rest(spec)
    still = MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=np.repeat(rest.rotations, 40, axis=0), root_translation=np.zeros((40, 3)))
    monkeypatch.setattr(D, "library_references", lambda family: {})
    monkeypatch.setattr(D, "read_request", read)
    monkeypatch.setattr(D, "direct", lambda spec_, steps, **_: {"clip": still, "steps": [{"action": s.action, "made": True} for s in steps],
                                                                "complete": True, "checks": {"no_glitch": True}, "credits": ["Mesh2Motion (CC0)"]})
    done = S.directed(spec, character, [{"name": "request_1", "text": "Swing the sword twice, then block."},
                                        {"name": "request_2", "text": "gibberish"}], tmp_path, reader="http://x", reader_model="m")
    assert seen["holding"] == ("sword", "shield")
    assert done[0]["read"] == [{"action": "attack_strike", "times": 2, "style": "neutral"}, {"action": "block", "times": 1, "style": "neutral"}]
    assert done[0]["file"] == "request_1.npz" and (tmp_path / "request_1.npz").is_file() and done[0]["credits"] == ["Mesh2Motion (CC0)"]
    with np.load(tmp_path / "request_1.npz") as data:
        assert data["world"].shape == (40, len(spec.joints), 4, 4)
    assert "error" in done[1] and "file" not in done[1]
