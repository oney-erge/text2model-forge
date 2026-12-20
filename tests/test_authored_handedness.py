"""Choose the declared weapon side before synthesis and keep every acceptance check."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import animate, authored  # noqa: E402
from forge_motion.studio_motion import swings_with  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat  # noqa: E402
from text2model_forge.asset_language.syntax import parse  # noqa: E402
from text2model_forge.learn.synth import v3  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


@pytest.mark.parametrize("hand", ["left", "right"])
def test_handed_swing_is_generated_before_validation(monkeypatch, hand):
    rig = make_rig("humanoid", "L1")
    program = parse(f"""asset 1 subject "One strike"
part actor skin - - humanoid blue
part blade rigid_held actor hand_{hand[0]} sword steel
phase cut swing blade 1 1 "Cut down"
motion blade auto""")
    character = {"equipment": [dict(equipment_id="blade", category="weapon", side=hand, rigid=True)]}
    recipe = v3.Recipe("attack_strike", "human:cut", idle="human:guard", props=(v3.SWORD,))
    original = MotionClip.rest(rig, 61, 60)
    shoulder = original.joint_ids.index("upper_arm_r")
    angle = 1.8 * np.clip((np.arange(61) - 15.) / 14., 0., 1.)
    original.rotations[:, shoulder] = axis_angle_to_quat([1., 0., 0.], angle)
    refs = {"human": {"spec": rig, "clips": {"cut": original, "guard": original}}}
    monkeypatch.setattr(animate, "library_recipes", lambda *args: [recipe])
    monkeypatch.setattr(animate, "library_references", lambda family: refs)
    observed = []

    def variant(recipe, references, *args, allow_mirror):
        clips = references["human"]["clips"]
        observed.append((recipe.props[0][1], allow_mirror, swings_with(hand[0])(rig, clips["guard"])))
        return clips["cut"], {"reference": "human:cut"}

    monkeypatch.setattr(v3, "make_variant", variant)
    monkeypatch.setattr(v3, "accept", lambda *args: (True, [], {}))

    def compile_source():
        return authored.compile_performance(
            rig, character, program.model_dump(), program.performance("0"*64).model_dump(), rig_sha256="0"*64,
        )

    compiled = compile_source()
    assert compiled["complete"], compiled["phases"]
    assert observed == [(hand[0], False, None)]
    producer = compiled["phases"][0]["producer"]
    if hand == "left":
        assert (producer["strike_hand"], producer["reference_hand"]) == ("l", "r")
    else:
        assert "strike_hand" not in producer
    assert compiled["phases"][0]["playback_pass"] and swings_with(hand[0])(rig, compiled["clip"]) is None
    assert swings_with("r")(rig, refs["human"]["clips"]["cut"]) is None
    # A failed reference envelope cannot be repaired by switching the hand after rejection.
    monkeypatch.setattr(v3, "accept", lambda *args: (False, ["bad envelope"], {}))
    assert compile_source()["clip"] is None
