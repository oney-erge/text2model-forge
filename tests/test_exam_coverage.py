"""The coverage exam asks a T2 run for every action the reader offers (plan of 20 December)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import exam_coverage as C  # noqa: E402

CLIPS = [
    {"split": "train", "family": "humanoid", "action": "jump", "caption": "A person jumps.", "performance_id": "p1"},
    {"split": "train", "family": "humanoid", "action": "jump", "caption": "A person jumps.", "performance_id": "p1"},
    {"split": "train", "family": "humanoid", "action": "jump", "caption": "A person hops on the spot.", "performance_id": "p2"},
    {"split": "train", "family": "humanoid", "action": "jump", "caption": "A person does a jump.", "performance_id": "p2"},
    {"split": "train", "family": "humanoid", "action": "block", "caption": "A person raises a shield.", "performance_id": "p3"},
    {"split": "val", "family": "humanoid", "action": "block", "caption": "A person blocks high.", "performance_id": "p4"},
]


def test_a_cell_counts_distinct_performances_and_orders_its_captions() -> None:
    cells = C.training_cells({"clips": CLIPS})
    assert cells[("humanoid", "jump")] == {"windows": 4, "performances": 2, "captions": [
        "A person jumps.", "A person hops on the spot.", "A person does a jump."]}
    assert cells[("humanoid", "block")]["performances"] == 1                # the validation split is not training


def test_every_offered_action_is_asked_in_the_products_sentence_first(monkeypatch) -> None:
    monkeypatch.setattr(C, "actions_for", lambda family: ["jump", "block", "dodge"])
    monkeypatch.setattr(C, "known_sentence", lambda family, action: f"A person does a {action}.")
    exam = {"rigs": [{"id": "warrior", "family": "humanoid"}]}
    cases = C.coverage_cases(exam, C.training_cells({"clips": CLIPS}), sentences=3)
    asked = {action: [c["prompt"] for c in cases if c["action"] == action] for action in ("jump", "block", "dodge")}
    # The product's sentence, then training captions that differ from it (here one is the same sentence).
    assert asked["jump"] == ["A person does a jump.", "A person jumps.", "A person hops on the spot."]
    assert asked["block"] == ["A person does a block.", "A person raises a shield."]
    assert asked["dodge"] == ["A person does a dodge."]                     # nothing in training: still asked
    assert [c["kind"] for c in cases if c["action"] == "jump"] == ["product", "training", "training"]


def test_the_exam_judges_by_rule_keeps_unruled_tries_and_continues_a_stopped_run(tmp_path, monkeypatch) -> None:
    # 20 December: block, dodge, cast and die were sampled without a rule, so nobody had judged them.
    root = tmp_path / "train"
    root.mkdir()
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/index.json").write_text(json.dumps({"window": 4, "clips": CLIPS}), encoding="utf-8")
    (tmp_path / "rig.json").write_text("{}", encoding="utf-8")
    exam = {"rigs": [{"id": "warrior", "family": "humanoid"}]}
    monkeypatch.setattr(C, "actions_for", lambda family: ["jump", "block", "wave"])
    monkeypatch.setattr(C, "known_sentence", lambda family, action: f"A person does a {action}.")
    monkeypatch.setattr(C, "data_root", lambda: tmp_path)
    monkeypatch.setattr(C, "load_exam_set", lambda _: (exam, {"warrior": tmp_path / "rig.json"}, []))
    monkeypatch.setattr(C, "ArticulationSpec", SimpleNamespace(model_validate_json=lambda _: SimpleNamespace(family="stand-in")))
    monkeypatch.setattr("forge_motion.train.load_generator", lambda run, checkpoint, device: (
        None, {"cache": str(tmp_path / "cache"), "licence": {"use": "test"}}, None, Path("latest.pt")))
    batches: list[list[tuple[str, int]]] = []
    steps_asked: list[int] = []
    monkeypatch.setattr("forge_motion.train.generate_batch", lambda model, meta, stats, requests, **kw: (
        batches.append([(r["prompt"], r["seed"]) for r in requests]), steps_asked.append(kw["steps"]),
        np.zeros((len(requests), 4, 1, 12)))[2])
    made: list[str] = []

    def clip_of(spec, features, name, **kw):
        made.append(name)
        return SimpleNamespace(name=name, order=len(made), save=lambda path: Path(path).write_bytes(b"clip"))

    monkeypatch.setattr("forge_motion.features.features_to_clip", clip_of)
    # A jump passes on its first try of each sentence; no rule reads a block; a wave never passes.
    monkeypatch.setattr(C, "score", lambda spec, family, action, clip: {
        "rule": None if action == "block" else "m1",
        "pass": None if action == "block" else (action == "jump" and clip.order % 2 == 1)})
    stop_after = {"groups": 1}
    real_dump = json.dumps

    def log(line: str) -> None:
        stop_after["groups"] -= 1
        if stop_after["groups"] == 0:
            raise KeyboardInterrupt                                         # the run is stopped after its first group

    with pytest.raises(KeyboardInterrupt):
        C.run_coverage_exam(tmp_path / "run", seeds=(1, 2), sentences=2, log=log)
    assert len(batches) == 1 and real_dump is json.dumps
    result = C.run_coverage_exam(tmp_path / "run", seeds=(1, 2), sentences=2, log=lambda _: None)
    assert len(batches) == 3                                                # the finished group is not sampled again
    assert batches[0] == [("A person does a jump.", 1), ("A person does a jump.", 2), ("A person jumps.", 1), ("A person jumps.", 2)]
    summary = result["summary"]
    jump, block, wave = (summary["cells"][f"humanoid {a}"] for a in ("jump", "block", "wave"))
    assert (jump["tries"], jump["judged"], jump["passed"], jump["delivered_rate"], jump["performances"]) == (4, 4, 2, 1.0, 2)
    assert (block["judged"], block["delivered_rate"], block["performances"]) == (0, None, 1)
    assert (wave["judged"], wave["passed"], wave["delivered_rate"], wave["performances"]) == (2, 0, 0.0, 0)
    assert summary["unjudged_cells"] == ["humanoid block"] and summary["cells_under_70"] == ["humanoid wave"]
    assert (summary["sentences_delivered"], summary["sentences_judged"], summary["judged_cells"]) == (2, 3, 2)
    rows = {(row["action"], row["sentence"]): row for row in result["rows"]}
    assert rows[("block", 0)]["by_seed"] == [None, None] and rows[("jump", 0)]["by_seed"] == [True, False]
    folder = tmp_path / f"run/exam/{C.EXAM}-all-seeds12"
    assert all((folder / name).is_file() for row in result["rows"] for name in row["files"])       # every clip is kept
    assert rows[("block", 1)]["files"] == ["warrior/block_1_1.npz", "warrior/block_1_2.npz"]
    assert set(steps_asked) == {None}                                        # the model's own sampler
    C.run_coverage_exam(tmp_path / "run", seeds=(1, 2), sentences=2, steps=80, only=["warrior"], log=lambda _: None)
    assert steps_asked[-1] == 80 and (tmp_path / f"run/exam/{C.EXAM}-warrior-seeds12-steps80.json").is_file()
    # A run with other captions is asked the sentences of the run it is compared with (23 December).
    (tmp_path / "other").mkdir()
    (tmp_path / "other/index.json").write_text(json.dumps({"window": 4, "clips": [
        {**clip, "caption": "A person leaps."} if clip["action"] == "jump" else clip for clip in CLIPS]}), encoding="utf-8")
    C.run_coverage_exam(tmp_path / "run2", seeds=(1, 2), sentences=2, asked_of=tmp_path / "other", log=lambda _: None)
    assert {prompt for batch in batches[-3:] for prompt, _ in batch if "leaps" in prompt or "jumps" in prompt} == {"A person leaps."}


def test_the_creatures_exam_adds_two_bodies_a_family_and_refuses_one_training_holds(tmp_path, monkeypatch) -> None:
    from text2model_forge.learn.synth.rigs import make_rig

    exam = {"rigs": [{"id": "warrior", "family": "humanoid"}, {"id": "bird-0", "family": "bird"}, {"id": "snake-0", "family": "serpent"}]}
    specs = {"warrior": make_rig("humanoid", seed=1), "bird-0": make_rig("bird", seed=1), "snake-0": make_rig("serpent", seed=1)}

    def index(body) -> dict:
        np.savez(tmp_path / "s.npz", spec_json=np.array(body.model_dump_json()))
        return {"clips": [{"family": "bird", "skeleton": "a"}, {"family": "humanoid", "skeleton": "gone"}],
                "skeletons": {"a": {"file": str(tmp_path / "s.npz")}, "gone": {"file": str(tmp_path / "missing.npz")}}}

    wide, bodies = C.creature_set(exam, specs, index(make_rig("bird", seed=5)))
    assert [(rig["id"], rig["family"]) for rig in wide["rigs"]] == [
        ("bird-0", "bird"), ("snake-0", "serpent"), ("new-bird-90001", "bird"), ("new-bird-90002", "bird"),
        ("new-serpent-90001", "serpent"), ("new-serpent-90002", "serpent")]
    assert set(bodies) == {rig["id"] for rig in wide["rigs"]} and "warrior" not in bodies
    with pytest.raises(ValueError, match="new-bird-90002 is a training skeleton"):
        C.creature_set(exam, specs, index(make_rig("bird", seed=90002)))


def test_a_question_training_never_put_that_way_is_named(monkeypatch) -> None:
    # "A bird turns around." was asked for weeks; every turn in training names its side (21 December).
    monkeypatch.setattr(C, "actions_for", lambda family: ["jump", "block", "dodge"])
    monkeypatch.setattr(C, "known_sentence", lambda family, action: {"jump": "A person jumps.", "block": "A person parries.", "dodge": "A person dodges."}[action])
    cells = C.training_cells({"clips": CLIPS})
    cases = C.coverage_cases({"rigs": [{"id": "warrior", "family": "humanoid"}]}, cells, sentences=2)
    assert {(c["action"], c["prompt"]) for c in cases if c["untaught"]} == {("block", "A person parries.")}      # a dodge has no training at all: not the words' fault
    rows = [{**c, "rule": None, "by_seed": [None], "files": []} for c in cases]
    assert C.summarise(rows, cells)["asked_in_untaught_words"] == ["humanoid block: A person parries."]
