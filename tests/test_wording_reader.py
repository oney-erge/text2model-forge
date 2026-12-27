"""The new-sentence exam can send a sentence through the product's reader first (19 December)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import exam_wording as W  # noqa: E402
from forge_motion.direct import known_sentence  # noqa: E402


def _answer(action: str) -> dict:
    return {"holding": [], "steps": [{"action": action, "times": 1, "manner": ""}]}


def test_the_reader_names_the_action_and_the_model_gets_the_sentence_it_learned() -> None:
    cases = [{"family": "humanoid", "action": "turn", "prompt": "A person pivots.", "kind": "fresh"},
             {"family": "humanoid", "action": "jump", "prompt": "Leave the ground.", "kind": "fresh"}]
    seen = []

    def ask(system: str, user: str, schema: dict) -> dict:
        seen.append(user)
        if "pivots" in user:
            return _answer("turn")
        return _answer("not an action")

    got = W.read_sentences(cases, ask)
    assert got[("humanoid", "A person pivots.")] == {"read_as": "turn", "sentence": known_sentence("humanoid", "turn"),
                                                    "steps": ["turn"]}
    failed = got[("humanoid", "Leave the ground.")]
    assert failed["read_as"] is None and failed["sentence"] == "Leave the ground."       # unreadable: sent as it is
    assert all("jump" not in user.lower() for user in seen)                              # the reader is never told the case


def test_with_the_reader_the_exam_sends_its_sentence_and_keeps_its_own_file(tmp_path, monkeypatch) -> None:
    root = tmp_path / "train"
    (root / "exam-wording-v1").mkdir(parents=True)
    (root / "exam-wording-v1/wording.json").write_text(json.dumps(
        {"version": "v1", "dev": {"humanoid": {"turn": ["A person pivots."]}}}), encoding="utf-8")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/index.json").write_text(json.dumps({"window": 4, "clips": []}), encoding="utf-8")
    (tmp_path / "rig.json").write_text("{}", encoding="utf-8")
    exam = {"rigs": [{"id": "warrior", "family": "humanoid"}], "prompts": {"humanoid": {"turn": "A person turns around."}}}
    sent: list[str] = []
    monkeypatch.setattr(W, "data_root", lambda: tmp_path)
    monkeypatch.setattr(W, "load_exam_set", lambda _: (exam, {"warrior": tmp_path / "rig.json"}, []))
    monkeypatch.setattr(W, "ArticulationSpec", SimpleNamespace(model_validate_json=lambda _: SimpleNamespace(family="stand-in")))
    monkeypatch.setattr("forge_motion.train.load_generator", lambda run, checkpoint, device: (
        None, {"cache": str(tmp_path / "cache"), "licence": {"use": "test"}}, None, Path("latest.pt")))
    guidance: list[float] = []
    monkeypatch.setattr("forge_motion.train.generate_batch", lambda model, meta, stats, requests, **kw: (
        sent.extend(r["prompt"] for r in requests), guidance.append(kw["cfg"]), np.zeros((len(requests), 4, 1, 12)))[2])
    monkeypatch.setattr("forge_motion.train.features_to_clip", lambda *a, **k: None, raising=False)
    monkeypatch.setattr("forge_motion.features.features_to_clip", lambda *a, **k: None)
    monkeypatch.setattr("forge_motion.deliver.finish_for_delivery", lambda spec, action, clip: clip)
    monkeypatch.setattr(W, "score", lambda spec, family, action, clip: {"pass": True})
    result = W.run_wording_exam(tmp_path / "run", seeds=(1,), reader=True, ask=lambda *a: _answer("turn"), log=lambda _: None)
    assert set(sent) == {known_sentence("humanoid", "turn")}
    assert (tmp_path / "run/exam/wording-dev-all-seeds1-reader2.json").is_file()
    assert [row["read_as"] for row in result["rows"]] == ["turn", "turn"]
    assert set(guidance) == {3.0}
    W.run_wording_exam(tmp_path / "run", seeds=(1,), reader=True, ask=lambda *a: _answer("turn"), cfg=4.5, log=lambda _: None)
    assert guidance[-1] == 4.5 and (tmp_path / "run/exam/wording-dev-all-seeds1-reader2-cfg4.5.json").is_file()


def test_when_the_asked_action_is_one_of_the_steps_read_that_step_is_examined() -> None:
    # The product animates every step: "crouches a little and then leaps" read as a crouch and a jump makes a jump.
    two = {"holding": [], "steps": [{"action": "crouch", "times": 1, "manner": ""}, {"action": "jump", "times": 1, "manner": ""}]}
    leap = {"family": "humanoid", "action": "jump", "prompt": "Somebody crouches a little and then leaps straight up.", "kind": "fresh"}
    wave = {"family": "humanoid", "action": "wave", "prompt": "Somebody greets a friend.", "kind": "fresh"}
    got = W.read_sentences([leap, wave], lambda *a: two)
    assert got[("humanoid", leap["prompt"])]["read_as"] == "jump" and got[("humanoid", leap["prompt"])]["steps"] == ["crouch", "jump"]
    assert got[("humanoid", wave["prompt"])]["read_as"] == "crouch"          # not among the steps: the first is examined


def test_the_stand_alone_reader_stands_in_for_the_9b_and_keeps_its_own_file(tmp_path, monkeypatch) -> None:
    from forge_motion import reader_small

    root = tmp_path / "train"
    (root / "exam-wording-v1").mkdir(parents=True)
    (root / "exam-wording-v1/wording.json").write_text(json.dumps(
        {"version": "v1", "dev": {"humanoid": {"turn": ["A person pivots."]}}}), encoding="utf-8")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/index.json").write_text(json.dumps({"window": 4, "clips": []}), encoding="utf-8")
    (tmp_path / "rig.json").write_text("{}", encoding="utf-8")
    exam = {"rigs": [{"id": "warrior", "family": "humanoid"}], "prompts": {"humanoid": {"turn": "A person turns around."}}}
    sent: list[str] = []
    monkeypatch.setattr(W, "data_root", lambda: tmp_path)
    monkeypatch.setattr(W, "load_exam_set", lambda _: (exam, {"warrior": tmp_path / "rig.json"}, []))
    monkeypatch.setattr(W, "ArticulationSpec", SimpleNamespace(model_validate_json=lambda _: SimpleNamespace(family="stand-in")))
    monkeypatch.setattr("forge_motion.train.load_generator", lambda run, checkpoint, device: (
        None, {"cache": str(tmp_path / "cache"), "licence": {"use": "test"}}, None, Path("latest.pt")))
    monkeypatch.setattr("forge_motion.train.generate_batch", lambda model, meta, stats, requests, **kw: (
        sent.extend(r["prompt"] for r in requests), np.zeros((len(requests), 4, 1, 12)))[1])
    monkeypatch.setattr("forge_motion.features.features_to_clip", lambda *a, **k: None)
    monkeypatch.setattr("forge_motion.deliver.finish_for_delivery", lambda spec, action, clip: clip)
    monkeypatch.setattr(W, "score", lambda spec, family, action, clip: {"pass": True})
    asked: list[str] = []
    monkeypatch.setattr(reader_small.SmallReader, "load", classmethod(lambda cls, folder: SimpleNamespace(
        ask=lambda system, user, schema: (asked.append(user), _answer("turn"))[1])))
    monkeypatch.setattr(W, "unload_reader", lambda *a, **k: pytest.fail("there was no 9B to unload"))
    result = W.run_wording_exam(tmp_path / "run", seeds=(1,), reader_model=tmp_path / "reader", log=lambda _: None)
    assert set(sent) == {known_sentence("humanoid", "turn")} and all(user.startswith("Body: humanoid. Request: ") for user in asked)
    assert (tmp_path / "run/exam/wording-dev-all-seeds1-small.json").is_file()
    assert result["reader"] == "small:reader" and [row["read_as"] for row in result["rows"]] == ["turn", "turn"]
