"""The UniMate baseline on the exam set (``forge_motion.baseline``, data-curation-plan section 11)."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.baseline import load_exam_set, plan_pairs, run_baseline  # noqa: E402
from forge_motion.exam import exam_rigs  # noqa: E402
from forge_motion.manifest import fixture_rigs  # noqa: E402
from text2model_forge.articulation.synthetic import walk_clip  # noqa: E402


def _exam_set(root: Path) -> Path:
    rigs = root / "rigs"
    rigs.mkdir(parents=True)
    entries = []
    for key in ("forge-l1-00", "forge-l1-01"):
        path = rigs / f"{key}.json"
        path.write_text(dict(fixture_rigs())[key].model_dump_json(), encoding="utf-8")
        entries.append({"id": key, "family": "humanoid", "file": f"rigs/{key}.json",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    entries[1]["sha256"] = "0" * 64  # tampered: must be refused, never used
    exam = {"version": "exam-set-test", "seeds": [1, 2], "rigs": entries,
            "prompts": {"humanoid": {"walk_forward": "A person walks forward.", "wave": "A person waves.",
                                     "wiggle": "A person wiggles."}}}
    (root / "exam_set.json").write_text(json.dumps(exam), encoding="utf-8")
    return root


def test_rigs_with_a_wrong_hash_are_refused(tmp_path: Path) -> None:
    exam, rigs, refused = load_exam_set(_exam_set(tmp_path))
    assert list(rigs) == ["forge-l1-00"] and refused == ["forge-l1-01"]
    pairs = plan_pairs(exam, rigs)
    assert [(p.action, p.seed) for p in pairs] == [("walk_forward", 1), ("walk_forward", 2), ("wave", 1), ("wave", 2),
                                                  ("wiggle", 1), ("wiggle", 2)]


def test_m1_uses_verified_d5_rigs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGE_TRAIN_ROOT", str(tmp_path))
    folder = _exam_set(tmp_path / "train" / "exam-set-v1")
    manifest_path = folder / "exam_set.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixture = folder / "rigs" / "forge-l1-01.json"
    manifest["rigs"][1]["sha256"] = hashlib.sha256(fixture.read_bytes()).hexdigest()
    warrior = folder / "rigs" / "warrior.json"
    warrior.write_bytes(fixture.read_bytes())
    manifest["rigs"].append({"id": "warrior", "file": "rigs/warrior.json",
                             "sha256": hashlib.sha256(warrior.read_bytes()).hexdigest()})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "index.json").write_text('{"clips": []}', encoding="utf-8")

    assert exam_rigs({"cache": str(cache)})["warrior"] == dict(fixture_rigs())["forge-l1-01"]
    warrior.write_bytes(warrior.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="warrior"):
        exam_rigs({"cache": str(cache)})


def test_baseline_measures_with_the_exam_rules_and_resumes(tmp_path: Path) -> None:
    folder = _exam_set(tmp_path)
    calls = []

    def fake_unimate(pair, spec_json, out):
        calls.append(pair.stem)
        spec = dict(fixture_rigs())[pair.rig]
        walk_clip(spec, frames=60).save(out)
        return out

    result = run_baseline(folder, fake_unimate, log=lambda _: None)
    assert result["pairs"] == 6 and len(calls) == 6
    measured = [row for row in result["samples"] if row["measured"]]
    assert {row["action"] for row in measured} == {"walk_forward", "wave"}  # "wiggle" has no exam rule
    assert result["pass_counts"]["forge-l1-00"]["wave"] == [0, 2]          # a walk is not a wave (humanoid-v1)
    assert result["pass_counts"]["forge-l1-00"]["walk_forward"][1] == 2
    assert "research only" in result["licence"] and len(result["clip_hashes"]) == 6
    assert json.loads((folder / "baseline-unimate" / "baseline.json").read_text("utf-8"))["pairs"] == 6
    run_baseline(folder, fake_unimate, log=lambda _: None)
    assert len(calls) == 6, "clips already on disk are not generated again"
