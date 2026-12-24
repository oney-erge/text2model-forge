"""How the bundle's small reader is made: sentences written and read back, and the encoder trained with its head."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import reader_fit as F  # noqa: E402
from forge_motion.direct import actions_for  # noqa: E402
from forge_motion.reader_small import SmallReader  # noqa: E402


def test_only_sentences_that_are_read_back_as_written_and_as_one_action_are_learned() -> None:
    written = {"humanoid|jump": [["Hop up!", "jump"], ["Leap to your feet.", "get_up"], ["Up you go", "jump"], ["Leave the ground", "jump"]],
               "humanoid|get_up": [["Up you go", "get_up"], ["Rise", None]], "quadruped|jump": [["Hop up!", "jump"]]}
    assert F.agreed(written) == [("humanoid", "Hop up!", "jump"), ("humanoid", "Leave the ground", "jump"), ("quadruped", "Hop up!", "jump")]


def test_the_exams_sentences_are_held_out_whatever_their_case_and_punctuation(tmp_path) -> None:
    one, two = tmp_path / "wording.json", tmp_path / "confirm.json"
    one.write_text(json.dumps({"version": "v1", "dev": {"humanoid": {"jump": ["Leave The Ground."]}}}), encoding="utf-8")
    two.write_text(json.dumps({"confirm": {"humanoid": {"turn": ["Pivot, on one heel."]}}}), encoding="utf-8")
    written = {"humanoid|jump": [["leave the ground", "jump"], ["hop up", "jump"]], "humanoid|turn": [["Pivot on one heel!", "turn"]]}
    assert F.agreed(written, F.exam_sentences(one, two)) == [("humanoid", "hop up", "jump")]


def test_the_writer_sees_the_other_actions_and_the_reader_back_is_not_told_which_was_asked(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(F, "WHO", {"serpent": "a snake"})
    known, asked = actions_for("serpent"), []

    def ask(system, user, schema, temperature):
        asked.append((system, user))
        if "requests" in schema["properties"]:
            action = user.split("'")[1]
            return {"requests": [f"{action} {len(asked)}-{n}" for n in range(F.EACH)]}
        lines = user.splitlines()
        return {"actions": [known[0]] * len(lines)} if len(asked) % 2 else {"actions": []}         # half of the answers do not come

    done = F.write_sentences(tmp_path / "written.json", ask, log=lambda _: None)
    assert set(done) == {f"serpent|{action}" for action in known}
    assert all(len(pairs) == F.EACH * len(F.VOICES) for pairs in done.values())
    assert {back for pairs in done.values() for _, back in pairs} == {known[0], None}
    assert all(all(f"- {action}:" in system for action in known) for system, _ in asked)
    assert all("'" not in user for system, user in asked if system.startswith("Each numbered line"))
    before = len(asked)
    assert F.write_sentences(tmp_path / "written.json", ask, log=lambda _: None) == done and len(asked) == before     # a rerun continues


def test_the_encoder_learns_with_its_head_and_the_reader_is_read_from_the_folder(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    import torch

    torch.manual_seed(0)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hop", "leap", "stroll", "amble", "up", "along", "please"]
    config = transformers.BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                                     hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    public = tmp_path / "public"
    transformers.BertModel(config).save_pretrained(public)
    (public / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(str(public / "vocab.txt")).save_pretrained(public)
    captions = [("humanoid", "hop up", "jump"), ("humanoid", "stroll along", "walk_forward"), ("humanoid", "please", "no_such_action")]
    written = [("humanoid", "leap", "jump"), ("humanoid", "amble", "walk_forward")]
    F.fit(captions, written, public, tmp_path / "reader", steps=300, batch=16, encoder_lr=1e-3, device="cpu", log=lambda _: None)

    reader = SmallReader.load(tmp_path / "reader")
    assert [action for action, _ in reader.classify("humanoid", ["leap up", "amble along"])] == ["jump", "walk_forward"]
    before, after = (transformers.AutoModel.from_pretrained(where).float().state_dict() for where in (public, tmp_path / "reader/encoder"))
    assert max(float((before[name] - after[name]).abs().max()) for name in before if before[name].is_floating_point()) > 1e-3
