"""Deaths that are falls are also asked for as falls (19 December: 3 training windows of a person's fall, 91 unused)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import recaption as R  # noqa: E402


def _clip(row: str, action: str, caption: str) -> dict:
    return {"row_id": row, "clip": f"{row}|native", "file": f"clip_{row}.npz", "split": "train", "family": "humanoid",
            "action": action, "caption": caption, "paraphrases": []}


def _index() -> dict:
    return {"clips": [_clip("d1", "die", "A person collapses and dies."), _clip("d2", "die", "A person collapses and dies."),
                      _clip("w1", "walk_forward", "A person walks forward.")], "skeletons": {}}


def test_only_the_chosen_deaths_are_also_called_falls_and_other_sentences_do_not_change(tmp_path) -> None:
    refused = {R._name("A person falls down.")}                             # an exam sentence stays out of training
    plain, _ = R.recaption(_index(), tmp_path, refused)
    new, report = R.recaption(_index(), tmp_path, refused, falls={"d1"})
    d1, d2, walk = (c["paraphrases"] for c in new["clips"])
    assert any("fall" in t.lower() or "topple" in t.lower() or "tumbl" in t.lower() for t in d1)
    assert "A person falls down." not in d1 and set(plain["clips"][0]["paraphrases"]) < set(d1)
    assert d2 == plain["clips"][1]["paraphrases"] and walk == plain["clips"][2]["paraphrases"]
    assert report["deaths also called falls"] == 1


def test_the_deaths_chosen_are_the_ones_the_fall_rule_passes(tmp_path, monkeypatch) -> None:
    rows = [{"row_id": "a", "family": "humanoid", "action": "die", "file": "a"},
            {"row_id": "b", "family": "humanoid", "action": "die", "file": "b"},
            {"row_id": "c", "family": "humanoid", "action": "idle", "file": "c"},
            {"row_id": "d", "family": "bird", "action": "die", "file": "d"}]
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    seen = []
    monkeypatch.setattr("forge_motion.manifest._load_window", lambda path: (path.name, path.name))
    monkeypatch.setattr("forge_motion.exam_rules.score",
                        lambda spec, family, action, clip: (seen.append((spec, family, action)), {"pass": spec != "b"})[1])
    assert R.deaths_that_fall(tmp_path, tmp_path) == {"a"}
    assert seen == [("a", "humanoid", "fall"), ("b", "humanoid", "fall")]
