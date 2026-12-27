"""The hundred walking styles from a request's words to T2's sentence and token and to the stored clips (``forge_motion.ways``)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import direct as D  # noqa: E402
from forge_motion import ways as W  # noqa: E402
from forge_motion.styles import prompt_style  # noqa: E402
from text2model_forge.articulation.motion import MotionClip  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


@pytest.mark.parametrize(("text", "way"), [
    ("march forward", "march"), ("walk with your hands on your hips", "akimbo"), ("walk, dragging the left leg", "dragleftleg"),
    ("drag your right foot behind you", "dragrightleg"), ("tiptoe forward quietly", "tiptoe"), ("walk on tiptoe, bent forward", "ontoesbentforward"),
    ("hop on the left foot", "lefthop"), ("stroll with hands in pockets", "handsinpockets"), ("walk like a penguin", "penguin"),
    ("limp on the right leg", "limpright"), ("walk while on the phone", "onphoneright"),
    ("walk slowly", ""), ("limp forward", ""), ("turn left", ""), ("skip rope", ""), ("raise the left hand", ""), ("walk like a zombie", ""), ("", "")])
def test_everyday_words_name_the_way_and_plain_requests_name_none(text, way):
    assert W.way_in(text) == way


def test_every_way_has_a_taught_phrase_that_leads_back_to_it():
    for name, _ in W.WAYS:
        assert W.PHRASES[name]
        sentence = D.known_sentence("humanoid", "walk_forward", way=name)
        assert W.PHRASES[name] in sentence and W.way_of_caption(sentence) == name
        assert prompt_style(sentence) == f"100style:{name}"                          # the sentence carries the token it was taught with
    assert W.way_of_caption("A person walks forward.") == "" and prompt_style("A person walks forward.") is None
    assert prompt_style("A person walks sneakily forward.") == "sneaky"               # the moods are read as before


def test_a_request_keeps_its_way_and_a_creature_has_none():
    ask = lambda *steps: lambda system, user, schema: {"holding": [], "steps": [{"action": a, "times": 1} for a in steps]}  # noqa: E731
    step, = D.read_request("march slowly forward", "humanoid", ask=ask("walk_forward"))
    assert (step.way, step.speed) == ("march", "slow")
    walk, sit = D.read_request("walk with hands on hips, then sit", "humanoid", ask=ask("walk_forward", "sit"))
    assert (walk.way, sit.way) == ("akimbo", "")
    assert D.read_request("the dog tiptoes ahead", "quadruped", ask=ask("walk_forward"))[0].way == ""


def test_a_clip_that_shows_the_way_is_taken_and_one_that_misses_it_says_so(monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    rows = [{"file": name, "action": "walk_forward", "caption": f"A person walks forward{phrase}.", "credit": "c", "licence": "l"}
            for name, phrase in (("plain", ""), ("march", ", " + W.PHRASES["march"]), ("hips", " " + W.PHRASES["akimbo"]))]
    still = MotionClip.rest(spec, frames=60)
    monkeypatch.setattr(D, "recipes_holding", lambda *a: [])
    monkeypatch.setattr(D, "captured_rows", lambda: rows)
    monkeypatch.setattr(D, "score", lambda *a: {"rule": "x", "pass": True})
    from forge_motion import manifest
    monkeypatch.setattr(manifest, "_load_window", lambda path: (spec, still))
    monkeypatch.setattr(manifest, "retarget_window", lambda source, clip, target, by_leg: (still, None))
    offer = lambda **k: D.candidates(spec, D.Step("walk_forward", **k), references={}, rng=np.random.default_rng(0), on_rig={})  # noqa: E731
    march, = offer(way="march")
    assert "marching" in march.how["caption"] and march.how["way_shown"] is True and march.penalty == 0.0
    plain = {c.how["caption"]: c.penalty for c in offer()}
    assert plain["A person walks forward."] == 0.0 and sorted(plain.values()) == [0.0, 0.15, 0.15]     # a manner nobody asked for, comma or not
    seen = []
    monkeypatch.setattr(D, "animate", lambda *a, **k: seen.append(a[3]) or {"clip": still, "checked": True, "seed": 1})
    asked = D.candidates(spec, D.Step("walk_forward", way="skip"), references={}, rng=np.random.default_rng(0), on_rig={}, sample=lambda *a: still)
    assert seen == ["A person walks forward, skipping like a child."] and [c.how["way_shown"] for c in asked] == ["asked"]
    monkeypatch.setattr(D, "candidates", lambda *a, **k: [D.Candidate(still, {"source": "library", "way_shown": False}, D.WAY_MISSED_PENALTY)])
    got = D.direct(spec, [D.Step("walk_forward", way="skip")], references={})["steps"][0]
    assert got["way_asked"] == "skip" and got["way_shown"] is False


def test_a_library_walk_is_held_back_where_a_way_is_asked(monkeypatch):
    spec = make_rig("humanoid", "L2", seed=1)
    still = MotionClip.rest(spec, frames=60)
    recipe = type("Recipe", (), {"key": "walk"})()
    monkeypatch.setattr(D, "recipes_holding", lambda *a: [(recipe, 0.0)])
    monkeypatch.setattr(D, "captured_rows", lambda: [])
    monkeypatch.setattr(D, "score", lambda *a: {"rule": "x", "pass": True})
    monkeypatch.setattr(D, "rough", lambda *a, **k: False)
    monkeypatch.setattr(D.v3, "make_variant", lambda *a, **k: (still, {}))
    monkeypatch.setattr(D.v3, "accept", lambda *a: (True, None, None))
    offer = lambda **k: D.candidates(spec, D.Step("walk_forward", **k), references={}, rng=np.random.default_rng(0), on_rig={})[0]  # noqa: E731
    assert offer().penalty == 0.0 and "way_shown" not in offer().how
    assert offer(way="march").penalty == D.WAY_MISSED_PENALTY and offer(way="march").how["way_shown"] is False
