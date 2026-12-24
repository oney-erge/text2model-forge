"""A reader that needs no language model names a request's actions (plan of 20 December, 4.4)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import reader_small as R  # noqa: E402
from forge_motion.direct import read_request  # noqa: E402

DIM = 96


def fake_embed(texts, encoder=None) -> np.ndarray:
    """A bag of words hashed into 96 places: sentences that share a word are near, as a sentence encoder's would be."""
    out = np.zeros((len(texts), DIM), np.float32)
    for n, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[n, int(hashlib.sha1(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


ROWS = ([("humanoid", t, "attack_strike") for t in ("swing the sword", "slash at the foe", "swing an axe down", "he swings hard")]
        + [("humanoid", t, "block") for t in ("block the blow", "raise the shield", "parry the attack", "she blocks")]
        + [("humanoid", t, "walk_forward") for t in ("walk ahead", "he walks slowly", "stroll ahead", "she walks")]
        + [("quadruped", t, "trot") for t in ("trot along", "the horse trots", "trot ahead", "it trots")])


def _reader(tmp_path, written=()) -> R.SmallReader:
    R.train(ROWS, list(written), tmp_path, steps=400, embedder=fake_embed, log=lambda _: None)
    return R.SmallReader.load(tmp_path, encoder="unused")


def test_a_request_is_cut_at_the_words_that_order_it_and_its_times_and_items_are_read(monkeypatch) -> None:
    assert R.split_request("Swing the sword twice, then raise the shield and block.") == ["Swing the sword twice", "raise the shield and block"]
    assert R.split_request("walk ahead and then wave after that jump") == ["walk ahead", "wave", "jump"]
    assert R.split_request("just walk") == ["just walk"]
    assert [R.times_in(t) for t in ("punch twice", "kick 3 times", "jump three times", "wave", "hit it 9 times")] == [2, 3, 3, 1, 5]
    assert R.items_in("Swing the Sword and raise a shield; the axes stay") == ["sword", "shield", "axe"]


def test_the_head_names_unseen_sentences_and_only_among_the_actions_offered(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(R, "embed", fake_embed)
    reader = _reader(tmp_path)
    got = reader.classify("humanoid", ["swing it at him", "block with the shield", "walk ahead"])
    assert [a for a, _ in got] == ["attack_strike", "block", "walk_forward"] and all(p > 0.5 for _, p in got)
    only = reader.classify("humanoid", ["swing it at him"], allowed=["block", "walk_forward"])
    assert only[0][0] in ("block", "walk_forward")                              # a named action it is not offered is never chosen
    assert reader.classify("quadruped", ["trot ahead"])[0][0] == "trot"


def test_it_answers_where_the_language_model_does_so_read_request_runs_on_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(R, "embed", fake_embed)
    R.train(ROWS + [("humanoid", "block", "block")] * 4, [], tmp_path, steps=400, embedder=fake_embed, log=lambda _: None)
    reader = R.SmallReader.load(tmp_path, encoder="unused")                      # "block" alone is a sentence it knows
    steps = read_request("Swing the sword twice, then raise the shield and block.", "humanoid", ask=reader.ask)
    assert [(s.action, s.times) for s in steps] == [("attack_strike", 2), ("block", 1)]
    assert set(steps[0].holding) == {"sword", "shield"}
    walking = read_request("walk ahead", "humanoid", ask=reader.ask)
    assert [s.action for s in walking] == ["walk_forward"]
    offered = reader.ask("", "Body: humanoid. Request: swing the sword", {"properties": {"steps": {"items": {"properties": {
        "action": {"enum": ["walk_forward", "block"]}}}}}})
    assert [s["action"] for s in offered["steps"]] in (["walk_forward"], ["block"])      # the caller's list is the only choice


def test_a_part_no_action_fits_is_dropped_and_a_request_of_nothing_still_gets_its_best(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(R, "embed", fake_embed)
    reader = _reader(tmp_path)
    monkeypatch.setattr(R, "LEAST_SURE", 0.99)
    schema = {"properties": {"steps": {"items": {"properties": {"action": {"enum": ["walk_forward", "block"]}}}}}}
    out = reader.ask("", "Body: humanoid. Request: zzz qqq, then www", schema)
    assert len(out["steps"]) == 1                                               # nothing is sure: one answer from the whole request
    monkeypatch.setattr(R, "LEAST_SURE", 0.30)
    mixed = reader.ask("", "Body: humanoid. Request: walk ahead, then zzz qqq www vvv", schema)
    assert [s["action"] for s in mixed["steps"]][0] == "walk_forward"


def test_sentences_written_by_the_model_teach_what_the_captions_do_not(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(R, "embed", fake_embed)
    plain = _reader(tmp_path / "plain")
    written = R.written_rows({"humanoid|block": ["hold your ground against the strike", "defend yourself from the blow"],
                              "humanoid|walk_forward": ["amble over there"]})
    taught = _reader(tmp_path / "taught", written)
    ask = "Body: humanoid. Request: "
    schema = {"properties": {"steps": {"items": {"properties": {"action": {"enum": ["block", "walk_forward", "attack_strike"]}}}}}}
    assert taught.ask("", ask + "defend yourself", schema)["steps"][0]["action"] == "block"
    assert taught.ask("", ask + "amble", schema)["steps"][0]["action"] == "walk_forward"
    assert R.written_rows({"humanoid|block": ["Defend Yourself", "other"]}, {"defend yourself"}) == [("humanoid", "other", "block")]
    saved = tmp_path / "taught" / "reader.pt"
    assert saved.is_file() and (tmp_path / "taught" / "reader.json").is_file()
    assert plain.head is not taught.head


def test_caption_rows_keep_only_sentences_that_name_one_action_and_use_training_clips() -> None:
    index = {"clips": [
        {"split": "train", "family": "humanoid", "action": "walk_forward", "caption": "A person walks.", "paraphrases": ["Someone strolls."]},
        {"split": "train", "family": "humanoid", "action": "walk_forward", "caption": "A person walks in place.", "paraphrases": []},
        {"split": "train", "family": "humanoid", "action": "jump", "caption": "A person does a thing.", "paraphrases": []},
        {"split": "train", "family": "humanoid", "action": "run", "caption": "A person does a thing.", "paraphrases": []},
        {"split": "val", "family": "humanoid", "action": "kick", "caption": "A person kicks.", "paraphrases": []}]}
    rows = R.caption_rows(index)
    assert ("humanoid", "Someone strolls.", "walk_forward") in rows
    assert ("humanoid", "A person walks in place.", "walk_in_place") in rows        # the form the reader offers
    assert not any(text == "A person does a thing." for _, text, _ in rows)       # two actions share it: left out
    assert not any(action == "kick" for _, _, action in rows)                      # validation is never read


def test_the_exams_sentences_are_held_out_of_what_the_reader_learns(tmp_path) -> None:
    wording = tmp_path / "wording.json"
    wording.write_text(json.dumps({"version": "v1", "dev": {"humanoid": {"jump": ["Leave The Ground."]}},
                                   "confirm": {"humanoid": {"turn": ["Pivot on one heel."]}}}), encoding="utf-8")
    held = R.exam_sentences(wording)
    assert held == {"leave the ground.", "pivot on one heel."}
    rows = R.written_rows({"humanoid|jump": ["leave the ground.", "hop up"], "humanoid|turn": ["Pivot on one heel."]}, held)
    assert rows == [("humanoid", "hop up", "jump")]
    assert R.exam_sentences(tmp_path / "missing.json") == set()


def test_and_cuts_a_request_only_where_its_two_sides_name_different_actions(tmp_path, monkeypatch) -> None:
    # 21 December: on the forty everyday requests the reader read 27 (the 9B 38-40), mostly missing "do this and that".
    monkeypatch.setattr(R, "embed", fake_embed)
    turns = [("humanoid", t, "turn") for t in ("turn around", "he turns around", "spin around", "turn on the spot")]
    backs = [("humanoid", t, "walk_backward") for t in ("walk back", "step back", "go back", "walks back")]
    R.train(ROWS + turns + backs, [], tmp_path, steps=600, embedder=fake_embed, log=lambda _: None)
    reader = R.SmallReader.load(tmp_path, encoder="unused")
    offered = ["attack_strike", "block", "walk_forward", "turn", "walk_backward"]
    schema = {"properties": {"steps": {"items": {"properties": {"action": {"enum": offered}}}}}}
    two = reader.ask("", "Body: humanoid. Request: swing the sword and walk ahead", schema)["steps"]
    assert [s["action"] for s in two] == ["attack_strike", "walk_forward"]
    one = reader.ask("", "Body: humanoid. Request: swing the sword and slash at the foe", schema)["steps"]
    assert [s["action"] for s in one] == ["attack_strike"]                        # one action said twice is one step
    sure = R.PIECE_SURE
    monkeypatch.setattr(R, "PIECE_SURE", 1.01)                                      # a side that is not sure never cuts
    assert reader.pieces("humanoid", "swing the sword and walk ahead", offered) == ["swing the sword and walk ahead"]
    monkeypatch.setattr(R, "PIECE_SURE", sure)
    back = reader.ask("", "Body: humanoid. Request: turn around, then walk back", schema)["steps"]
    assert [s["action"] for s in back] == ["turn", "walk_forward"]
    plain = reader.ask("", "Body: humanoid. Request: walk back", schema)["steps"]
    assert [s["action"] for s in plain] == ["walk_backward"]                      # without a turn it is backward
    away = reader.ask("", "Body: humanoid. Request: walk back away", schema)["steps"]
    assert [s["action"] for s in away] == ["walk_backward"]                       # "back" decides, not the word "away"
    gone = R.AWAY.search("then walk away"), R.AWAY.search("walks away slowly"), R.AWAY.search("walk back")
    assert gone[0] and gone[1] and not gone[2]


def test_two_things_at_once_are_one_step_with_a_second_action_where_both_sides_name_one(tmp_path, monkeypatch) -> None:
    # 21 December: of ten open requests of this kind ("wave while walking") the reader returned one action or made them follow each other.
    monkeypatch.setattr(R, "embed", fake_embed)
    waves = [("humanoid", t, "wave") for t in ("wave", "waves a hand", "wave hello", "he waves")]
    R.train(ROWS + waves, [], tmp_path, steps=600, embedder=fake_embed, log=lambda _: None)
    reader = R.SmallReader.load(tmp_path, encoder="unused")
    offered = ["attack_strike", "block", "walk_forward", "wave"]
    schema = {"properties": {"steps": {"items": {"properties": {"action": {"enum": offered}}}}}}
    both = reader.ask("", "Body: humanoid. Request: wave while walking ahead", schema)["steps"]
    assert [(s["action"], s.get("meanwhile")) for s in both] == [("wave", "walk_forward")]
    one = reader.ask("", "Body: humanoid. Request: walk ahead while it rains", schema)["steps"]
    assert [(s["action"], s.get("meanwhile")) for s in one] == [("walk_forward", None)]               # a side that names no action adds none


def test_a_comma_cuts_only_between_two_actions_that_are_surely_named() -> None:
    """24 December: "With a sudden burst of fury, he drove his dagger ..." came back as a swing and a stab, wings "open and still" as a glide
    and a stand. Every comma was a cut, so 91 of 642 requests for one action got a second one."""
    says = {"with a sudden burst of fury": ("attack_strike", 0.6), "he stabs with his dagger": ("attack_thrust", 0.95), "glide through the sky with the wings open": ("glide", 0.9),
            "still": ("idle", 0.95), "jump up": ("jump", 0.95), "land": ("land", 0.4), "slash with the sword": ("attack_strike", 0.95), "slash again": ("attack_strike", 0.9)}

    class Known(R.SmallReader):
        def __init__(self) -> None:
            pass

        def classify(self, family, texts, allowed=None):
            return [says[text.strip(" ,.").lower()] for text in texts]

    reader = Known()
    for request, parts in (("With a sudden burst of fury, he stabs with his dagger.", ["With a sudden burst of fury, he stabs with his dagger"]),
                           ("Glide through the sky with the wings open and still", ["Glide through the sky with the wings open and still"]),
                           ("Jump up, land, and slash with the sword.", ["Jump up, land", "slash with the sword"]),
                           ("Jump up. Slash with the sword, slash again", ["Jump up", "Slash with the sword, slash again"]), ("Jump up", ["Jump up"])):
        assert reader.pieces("humanoid", request) == parts
    assert R.split_request("This is for the next take") == ["This is for the next take"]            # "next" alone puts nothing after anything
    assert R.split_request("Jump up. Next, slash") == ["Jump up", "slash"] and R.split_request("jump, land") == ["jump, land"]


def test_an_encoder_that_was_trained_along_comes_with_the_reader_and_goes_into_the_bundle(tmp_path, monkeypatch) -> None:
    """23 December: the encoder is trained together with the head. The public encoder's vectors mean nothing to such a head."""
    import torch
    from forge_motion import portable

    run, reader, plain = tmp_path / "run", tmp_path / "reader", tmp_path / "plain"
    R.train(ROWS, [], reader, steps=5, embedder=fake_embed, log=lambda _: None)
    R.train(ROWS, [], plain, steps=5, embedder=fake_embed, log=lambda _: None)
    (reader / "encoder").mkdir()
    (reader / "encoder/config.json").write_text("{}", encoding="utf-8")
    (run / "cache").mkdir(parents=True)
    (run / "cache" / portable_stats()).write_bytes(b"stats")
    (run / "meta.json").write_text(json.dumps({"kind": "t2", "cache": str(run / "cache")}), encoding="utf-8")
    torch.save({"step": 1, "ema": {"weight": torch.zeros(2)}}, run / "best.pt")
    portable.export_bundle(run, tmp_path / "bundle", reader, plain)

    asked: list[str] = []
    monkeypatch.setattr(R, "embed", lambda texts, where=None: asked.append(str(where)) or fake_embed(texts))
    for folder in (reader, tmp_path / "bundle/reader", tmp_path / "bundle/reader/not-taught"):
        R.SmallReader.load(folder).classify("humanoid", ["swing"])
    assert asked == [str(reader / "encoder"), str(tmp_path / "bundle/reader/encoder"), portable.SENTENCES]
    assert (tmp_path / "bundle/reader/encoder/config.json").is_file() and not (tmp_path / "bundle/reader/not-taught/encoder").exists()


def portable_stats() -> str:
    from forge_motion.data import stats_file

    return stats_file("world")


def test_a_half_precision_encoder_is_read_in_full(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    import torch

    config = transformers.BertConfig(vocab_size=30, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    transformers.BertModel(config).half().save_pretrained(tmp_path)
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "swing", "it"]), encoding="utf-8")
    transformers.BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    assert next(R._encoder(str(tmp_path))[1].parameters()).dtype == torch.float32
    assert R.embed(["swing it", "it"], tmp_path).dtype == np.float32


@pytest.mark.parametrize(("theirs", "then"), [(None, "NO"), ("YES", "YES")])
def test_no_routine_is_fetched_from_the_internet_unless_a_person_wants_it(theirs, then) -> None:
    """23 December: transformers 5 asked its server for replacement routines at every change between training and use, and its limit ended a run."""
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"} | ({"USE_HUB_KERNELS": theirs} if theirs else {})
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "resources" / "training"), env.get("PYTHONPATH", "")])
    said = subprocess.run([sys.executable, "-c", "import forge_motion, os; print(os.environ['USE_HUB_KERNELS'])"], env=env, capture_output=True, text=True, timeout=60)
    assert said.stdout.strip() == then, said.stderr
