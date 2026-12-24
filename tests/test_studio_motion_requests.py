"""The Studio's motion stage makes each request in everyday words (``studio_motion.directed``) and records what it read."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_a_walk_whose_loop_fails_is_handed_over_as_made_and_said_so(tmp_path, monkeypatch):
    """A barbarian's punch and kick were made, and his whole delivery stopped because the seamless loop cut from his walk
    failed its check (5.7 degrees at the join, 18 December). The walk had passed its own rule: it is handed over as made,
    the motion step passes, and the report names what is not looped."""
    spec = make_rig("humanoid", seed=4)
    clip = MotionClip.rest(spec)
    clip = MotionClip(fps=30.0, joint_ids=clip.joint_ids, rotations=np.repeat(clip.rotations, 30, axis=0),
                      root_translation=np.repeat(clip.root_translation, 30, axis=0))
    character = tmp_path / "character.json"
    character.write_text('{"display_name": "barbarian", "equipment": []}', encoding="utf-8")
    monkeypatch.setattr(S, "rig_from_blend", lambda target, out, blender=None: spec)
    monkeypatch.setattr(S, "animate", lambda spec_, family, action, prompt, **_: {
        "clip": clip, "source": "library", "checked": action != "die", "tried": [{}], "rule": "m1"})
    monkeypatch.setattr(S, "finish_for_delivery", lambda spec_, action, made: made)
    monkeypatch.setattr(S, "delivered_loop", lambda spec_, name, action, made: (
        made, {"action": "walk_in_place" if name == "walk" else action, "rule": "m1", "pass": name != "walk"}))

    report = S.studio_motion(tmp_path / "rig.blend", character, tmp_path / "out")

    assert report["passed"] is True and report["not_looped"] == ["walk"] and report["unchecked"] == ["death"]
    assert "not looped" in report["clips"]["walk"]["not_looped"] and not report["clips"]["walk"].get("refused")
    assert sorted(p.name for p in (tmp_path / "out").glob("*.npz")) == ["attack.npz", "death.npz", "idle.npz", "walk.npz"]


def _asked(tmp_path, monkeypatch, phrase):
    """One request through ``studio_motion`` with a bundle that holds its taught sentences: the steps that reach the director."""
    spec, steps = make_rig("humanoid", "L2", seed=1), []
    rest = MotionClip.rest(spec)
    clip = MotionClip(fps=30.0, joint_ids=rest.joint_ids, rotations=np.repeat(rest.rotations, 30, axis=0), root_translation=np.zeros((30, 3)))
    bundle, judged = tmp_path / "bundle", []
    bundle.mkdir()
    (bundle / "taught.json").write_text('{"humanoid": {"kick": {"A person throws a front kick.": 1.0}}}', encoding="utf-8")
    (tmp_path / "asked.json").write_text('[{"name": "request_1", "text": "He front-kicks the door."}]', encoding="utf-8")
    (tmp_path / "character.json").write_text('{"display_name": "guard", "equipment": []}', encoding="utf-8")
    (tmp_path / "rig.blend").write_bytes(b"a rig")            # its fingerprint goes with the requests
    from forge_motion import make_motion as M

    def animate(spec_, family, action, prompt, **how):
        judged.append(how.get("judge"))
        return {"clip": clip, "source": "model", "checked": True, "tried": [{}], "rule": "m1"}

    monkeypatch.setattr(S, "rig_from_blend", lambda target, out, blender=None: spec)
    monkeypatch.setattr(S, "animate", animate)
    monkeypatch.setattr(S, "delivered_loop", lambda spec_, name, action, made: (made, {"action": action, "rule": "m1", "pass": True}))
    monkeypatch.setattr(M, "model_sampler", lambda run, device: lambda *_: clip)
    monkeypatch.setattr(S, "phrase", phrase)
    monkeypatch.setattr(D, "library_references", lambda family: {})
    monkeypatch.setattr(D, "read_request", lambda text, family, **_: [D.Step("kick", 1, words=text)])
    monkeypatch.setattr(D, "direct", lambda spec_, got, **_: steps.extend(got) or {"clip": clip, "steps": [], "complete": True})
    report = S.studio_motion(tmp_path / "rig.blend", tmp_path / "character.json", tmp_path / "out", run=bundle, requests=tmp_path / "asked.json")
    return report["requests"][0], steps, judged


def test_a_request_in_the_app_is_asked_in_the_closest_taught_sentence_and_the_cleanest_try_is_taken(tmp_path, monkeypatch):
    def phrase(steps, family, taught, recorded=None):
        steps[0].sentence = next(iter(taught[family][steps[0].action]))

    record, steps, judged = _asked(tmp_path, monkeypatch, phrase)
    assert steps[0].sentence == "A person throws a front kick." == record["read"][0]["sentence"]
    assert len(judged) == 4 and all(judge is S.soundest for judge in judged)


def test_without_the_encoder_the_app_asks_the_plain_sentence_and_says_so(tmp_path, monkeypatch):
    def phrase(steps, family, taught, recorded=None):
        raise OSError("no such model on this machine")

    record, steps, _ = _asked(tmp_path, monkeypatch, phrase)
    assert steps and steps[0].sentence == "" and "no such model" in record["plain_sentences"] and "error" not in record


def test_typed_request_reaches_worker_without_language_reinterpretation(tmp_path,monkeypatch):
    from forge_motion import authored
    from text2model_forge.asset_language.program import Program, Piece, Phase

    rig=make_rig("humanoid","L1",seed=6)
    program=Program(version=1,asset="person",brief="A person pauses for two seconds",parts=[Piece(id="body",kind="skin",shape="person",paint="neutral")],
                    phases=[Phase(id="crossing",action="wait",target="body",seconds=2.,rate=1.25,words="take a pause")])
    motion=program.performance("0"*64)
    monkeypatch.setattr(D,"read_request",lambda *args,**kwargs: pytest.fail("typed intent was sent to the text reader"))
    result=authored.compile_performance(rig,{"equipment":[]},program.model_dump(),motion.model_dump(),rig_sha256="0"*64)
    assert result["complete"] and result["seconds"]==pytest.approx(1.6)
    assert result["phases"][0]["phase"]=="crossing" and result["phases"][0]["action"]=="wait"
    with pytest.raises(ValueError,match="stale"):
        authored.compile_performance(rig,{"equipment":[]},program.model_dump(),motion.model_dump(),rig_sha256="1"*64)
    done=S.directed(rig,{"equipment":[]},[{"name":"performance","text":"walk", "program":program.model_dump(),"motion":motion.model_dump()}],
                    tmp_path,reader="http://invalid",reader_model="fixture",rig_sha256="0"*64)
    assert done[0]["complete"] and done[0]["seconds"]==pytest.approx(1.6)
    assert (tmp_path/"performance.npz").exists()
