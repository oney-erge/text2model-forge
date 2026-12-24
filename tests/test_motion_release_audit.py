"""Offline reports from the native dataset, T1, T2, T3 and portable bundle formats."""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

_script = Path(__file__).resolve().parents[1] / "scripts" / "motion_release_audit.py"
_spec = importlib.util.spec_from_file_location("motion_release_audit", _script)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_novelty_is_per_field_with_alternate_captions_separate(tmp_path, capsys):
    def row(clip, split, movement, rig, caption, *others):
        return {"id": clip, "split": split, "family": "bird", "action": "fly", "source_movement": movement, "rig_id": rig,
                    "caption": caption, "other_captions": list(others), "glb_sha256": "f" * 64, "bvh_sha256": clip * 64,
                    "npz_sha256": clip * 64}

    rows = [row("a", "train", "flap", "small", "Flap", "Fly"),
            row("b", "val", "glide", "large", "Glide"),
            row("c", "test", "glide", "large", "Glide", "Fly"),
            row("d", "test", "flap", "large", "Flap"),
            row("e", "test", "flap", "small", "flap")]
    path = tmp_path / "index.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    audit.main(["--index", str(path)])
    result = json.loads(capsys.readouterr().out)["dataset"]
    assert result["primary"] == {"new/new/new": 1, "seen/new/seen": 1, "seen/seen/new": 1}
    assert result["any_caption_overlap"]["new/new/seen"] == 1
    assert result["repeated_source_rig_pair_rows"] == 1
    assert result["distinct_shared_file_digests"]["train/test"] == {
        "glb_sha256": 1, "bvh_sha256": 0, "npz_sha256": 0,
    }
    assert result["primary_all_new_distinct"] == {"caption": 1, "rig_id": 1, "source_movement": 1}
    path.write_text("\n".join(map(json.dumps, rows + rows[:1])), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate clip"):
        audit.audit_index(path)


def test_t1_needs_both_sword_recall_and_low_body_error(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"archived T1")
    record = {"label": "best", "passes": False, "val": {"statues": {"held_recall": .95}},
                  "warrior": {"sword_recall": .7, "body_false_rigid": .91}}
    path = write(tmp_path / "exam/summary.json", [record])
    assert audit.audit_t1(tmp_path)["recorded_pass"] is False
    write(path, [dict(record, passes=True)])
    with pytest.raises(ValueError, match="inconsistent T1"):
        audit.audit_t1(tmp_path)


def archive(path, root, payload=b"weights"):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{root}/data.pkl", b"no unpickling")
        z.writestr(f"{root}/data/0", payload)


@pytest.fixture
def t2(tmp_path):
    run = tmp_path / "t2"
    meta = {"manifest_sha256": "a" * 64}
    write(run / "meta.json", meta)
    archive(run / "best.pt", "best")
    archive(run / "ema_0000100.pt", "ema")
    seeds = [1, 2, 3]
    raw, rows = [], []
    for n in range(52):
        ident = {"rig": f"rig-{n}", "action": "walk"}
        votes = [n < 46, True, False]
        raw.append(dict(ident, cohort="frozen D5", prompt="Walk", caption_seen_in_train=True,
                        samples=[{"seed": s, "pass": v} for s, v in zip(seeds, votes)],
                        verdict="pass" if n < 46 else "fail"))
        for prompt in ("Walk", "Step", "Move", "Stroll"):
            rows.append(dict(ident, kind="frozen" if prompt == "Walk" else "fresh", prompt=prompt,
                             by_seed=votes, passes=sum(votes)))
    counts = {"frozen D5": {"pass": 46, "fail": 6}}
    for group in ("rig", "both", "performance"):
        raw.append({"cohort": group, "samples": [{"seed": s, "pass": None} for s in seeds],
                    "verdict": "visual review"})
        counts[group] = {"visual review": 1}
    write(run / "exam/best/release-metrics.json",
          {"seeds": seeds, "gate_needs": 2, "planted": False, "checkpoint": "best.pt", "step": 100,
               "cases": raw, "counts": counts, "release_cache": meta})
    summary = {"kind": {"fresh": {"passed": 138, "sentences": 156}, "frozen": {"passed": 46, "sentences": 52}}}
    write(run / "exam/wording-dev.json", {"seeds": seeds, "checkpoint": "ema_0000100.pt", "run": run.name,
                                             "split": "dev", "rigs": None, "rows": rows, "summary": summary})
    return run


def test_same_checkpoint_under_different_names_and_stale_staging(t2):
    stage = t2 / "stage"
    write(stage / "config.json", {"manifest_sha256": "b" * 64, "checkpoint_step": 70})
    (stage / "model.safetensors").write_bytes(b"earlier export")
    out = audit.audit_t2(t2, stage)
    assert out["development_bars_met"] is True
    assert out["cohorts"]["both"] == {"visual review": 1}
    assert out["fresh_dev"] == {"cases": 156, "passed": 138, "distinct_sentences": 3}
    assert out["weights_sha256"] != out["wording_weights_sha256"]
    assert out["checkpoint_contents_match"] is True
    assert out["staging"]["step_matches"] is out["staging"]["manifest_matches"] is False
    archive(t2 / "ema_0000100.pt", "ema", payload=b"other model")
    with pytest.raises(ValueError, match="different checkpoint contents"):
        audit.audit_t2(t2)


@pytest.mark.parametrize("defect", ["partial", "duplicate", "bad_seed_count", "stale_summary"])
def test_invalid_wording_evidence_cannot_be_counted(t2, defect):
    path = t2 / "exam/wording-dev.json"
    doc = audit.read(path)
    if defect == "partial":
        doc["rows"].pop()
    elif defect == "duplicate":
        doc["rows"][-1] = doc["rows"][-2]
    elif defect == "bad_seed_count":
        doc["rows"][0]["by_seed"].pop()
    else:
        doc["summary"]["kind"]["fresh"]["passed"] = 156
    write(path, doc)
    with pytest.raises(ValueError, match="wording"):
        audit.audit_t2(t2)


def test_t3_checks_external_pair_identity_and_separates_physics(tmp_path):
    best = tmp_path / "best.pt"
    best.write_bytes(b"critic")
    metrics = {"test_auroc": .94, "false_alarms_clean_real_mocap": .08, "n_clean_real_mocap": 100}
    path = write(tmp_path / "t3_eval.json", metrics)
    pairs = {"wins": 80, "clips": 142, "ties": 0}
    comparison = write(tmp_path / "matched.json", {"checkpoints": {"x": dict(pairs, weights_sha256=audit.digest(best))}})
    result = audit.audit_t3(tmp_path, comparison)
    assert result["test_bars_met"] is False
    assert result["caption_pairs"] == pairs
    assert result["physical_auroc"] is None
    best.write_bytes(b"different critic")
    with pytest.raises(ValueError, match="matching T3"):
        audit.audit_t3(tmp_path, comparison)
    write(path, dict(metrics, caption_pairs=dict(pairs, wins=127), physical_auroc=.85))
    assert audit.audit_t3(tmp_path)["physical_auroc"] == .85


def test_cli_rejects_missing_run(tmp_path):
    with pytest.raises(SystemExit) as stop:
        audit.main(["--staged-model", str(tmp_path), "--t1", str(tmp_path)])
    assert stop.value.code == 2
