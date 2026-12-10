"""The motion cache must not normalize against held-out skeletons."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.data import WindowDataset, _held_out_skeletons, compute_stats  # noqa: E402
from forge_motion.release import _correct_mirrored_props, propose_splits  # noqa: E402
from text2model_forge.learn.synth import v3  # noqa: E402


def test_statistics_use_the_same_training_skeletons_as_dataset(tmp_path):
    keys = [f"skeleton-{i:02}" for i in range(20)]
    index = {"skeletons": {k: {"file": f"{k}.npz"} for k in keys}, "clips": []}
    held = _held_out_skeletons(index, 0.05, 0)
    for key in keys:
        value = 1000.0 if key in held else 2.0
        clip = f"{key}.npy"
        np.save(tmp_path / clip, np.full((60, 2, 12), value, dtype=np.float32))
        np.savez(tmp_path / f"{key}.npz", skeleton=np.zeros((2, 17)), graph=np.zeros((2, 2)), names=["a", "b"])
        index["clips"].append({"file": clip, "skeleton": key, "frames": 60, "caption": ""})
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    np.savez(tmp_path / "captions.npz", texts=[""], embeddings=np.zeros((1, 512)))
    np.savez(tmp_path / "joint_names.npz", texts=["a", "b"], embeddings=np.zeros((2, 512)))

    stats = compute_stats(tmp_path)
    train = WindowDataset(tmp_path, split="train")
    test = WindowDataset(tmp_path, split="test")

    assert np.allclose(stats["mean"], 2.0)
    assert stats["sample_count"] == 19
    with np.load(tmp_path / "stats.npz") as saved:
        assert int(saved["split_seed"]) == 0
        assert int(saved["sample_count"]) == 19
    assert set(test.held_out) == held
    assert all(clip["skeleton"] not in held for clip in train.clips)
    assert all(clip["skeleton"] in held for clip in test.clips)


def test_performance_holdout_follows_a_shared_source_across_actions_and_layers():
    def row(key, action, performance, split, *layers):
        return {"row_id": key, "family": "dragon", "action": action, "window": {"frames": 120}, "rig_id": key,
                "skeleton_sha256": key, "performance_id": performance, "contributors": [performance, *layers],
                "original_split": split}

    rows = [row("a", "fly", "flap", "test"), row("b", "glide", "flap", "test"),
            row("c", "glide", "soar", "train", "flap"), row("d", "glide", "soar", "train")]
    split, held, trained = propose_splits(rows)

    assert held == {"flap"}
    assert trained == {"soar"}
    assert {r["row_id"]: r.get("holdout") for r in split} == {"a": "both", "b": "both", "d": None}


def test_release_repairs_legacy_prop_labels_once():
    recipe = v3.RECIPES["humanoid"]["walk_sword_shield"]
    caption = v3.caption("humanoid", recipe, {})
    row = {"row_id": "sample", "family": "humanoid", "body": {"bank_id": "base"},
           "props": [{"category": c, "hand": h, "grip": g} for c, h, g in recipe.props],
           "text": {"caption_canonical": caption, "caption_original": caption,
                    "persona_captions": v3.persona_captions("humanoid", recipe, {}, "base", "sample")},
           "lineage": {"generator": "synth.v3", "params": {"recipe": recipe.key, "mirrored": True}}}
    corrected = _correct_mirrored_props(row)
    assert [p["hand"] for p in corrected["props"]] == ["l", "r"]
    assert "shield on the right arm" in corrected["text"]["caption_canonical"]
    assert [p["hand"] for p in row["props"]] == ["r", "l"]
    assert _correct_mirrored_props(corrected) == corrected


# --------------------------------------------------------------------------- one approval: the release follows its sources


def _fake_release(root, directory, datasets, window=120, source_status="ready_for_training"):
    """What release.build writes, minimally: the sources' receipts, the selection's own files and their hashes."""
    from forge_motion.release import _sha256

    exam = root / "train" / "exam-set-v1"
    exam.mkdir(parents=True, exist_ok=True)
    for name in ("exam_set.json", "open_prompts_v1.json"):
        (exam / name).write_text("{}", encoding="utf-8")
    receipts = {}
    for dataset in datasets:
        folder = root / dataset
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.jsonl").write_text("", encoding="utf-8")
        (folder / "splits.json").write_text("{}", encoding="utf-8")
        if not (folder / "status.json").exists():                       # a board decision already made stays
            (folder / "status.json").write_text(json.dumps({"status": source_status}), encoding="utf-8")
        receipts[dataset] = {name: _sha256(folder / name) for name in ("manifest.jsonl", "splits.json", "status.json")}
        receipts[dataset]["status"] = json.loads((folder / "status.json").read_text(encoding="utf-8"))["status"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.jsonl").write_text("", encoding="utf-8")
    from forge_motion.release import RULES_VERSION

    audit = {"rules": RULES_VERSION, "datasets": list(datasets), "sources": receipts, "window": window,
             "exam_sha256": _sha256(exam / "exam_set.json"), "open_exam_sha256": _sha256(exam / "open_prompts_v1.json")}
    (directory / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    # The selection's own flag is deliberately not "ready_for_training": it must not matter.
    (directory / "status.json").write_text(json.dumps({"status": "waiting_for_sources", "window": window,
                                                       "manifest_sha256": _sha256(directory / "manifest.jsonl"),
                                                       "audit_sha256": _sha256(directory / "audit.json")}), encoding="utf-8")


def test_a_release_needs_only_its_source_boards_approved_not_a_second_flag(tmp_path):
    from forge_motion.release import check_release

    _fake_release(tmp_path, tmp_path / "rel", ["train/a"])
    assert check_release(tmp_path / "rel", tmp_path, approved=True, window=120)["manifest_sha256"]
    _fake_release(tmp_path, tmp_path / "rel2", ["train/b"], source_status="ready_for_owner_review")
    try:
        check_release(tmp_path / "rel2", tmp_path, approved=True, window=120)
    except ValueError as error:
        assert "train/b" in str(error)
    else:
        raise AssertionError("an unapproved source board must refuse the release")


def test_ensure_release_builds_once_and_again_when_the_datasets_change(tmp_path, monkeypatch):
    import forge_motion.release as release

    calls = []

    def fake_build(root, out, datasets=None):
        calls.append(list(datasets))
        _fake_release(root, out, datasets)

    monkeypatch.setattr(release, "build", fake_build)
    out = tmp_path / "train" / "releases" / "t2-any"
    release.ensure_release(tmp_path, out, ["train/a", "train/b"], 120)
    release.ensure_release(tmp_path, out, ["train/a", "train/b"], 120)
    release.ensure_release(tmp_path, out, ["train/a"], 120)
    assert calls == [["train/a", "train/b"], ["train/a"]]
    (tmp_path / "train" / "a" / "status.json").write_text(json.dumps({"status": "needs_curation"}), encoding="utf-8")
    try:
        release.ensure_release(tmp_path, out, ["train/a"], 120)           # a source changed: rebuilt, then refused
    except ValueError as error:
        assert "train/a" in str(error)
    else:
        raise AssertionError("a source that is no longer approved must refuse the release")
    assert calls[-1] == ["train/a"] and len(calls) == 3


def test_a_ual2_clip_that_mesh2motion_also_carries_shares_its_performance_id():
    # Reviewer, 9 December: 39 of UAL2's 43 clips are Mesh2Motion human-library performances that D7 already uses. Without one
    # ID, the same performance could train on a D7 body and be the held-out test as the intake's native UAL2 take.
    from forge_motion.release import _performance

    intake = {"row_id": "u", "source_id": "quaternius-animated", "take_id": "quaternius-animated-UAL2_Standard_RM-Idle_FoldArms_Loop",
              "lineage": {"reference": "quaternius-ual2/UAL2_Standard_RM:Idle_FoldArms_Loop", "params": {}}}
    d7 = {"row_id": "d", "lineage": {"reference": "mesh2motion/human:Idle_FoldArms", "params": {}}}
    own = {"row_id": "o", "lineage": {"reference": "quaternius-ual2/UAL2_Standard_RM:TreeChopping_Loop", "params": {}}}
    assert _performance(intake, {})[0] == _performance(d7, {})[0] == "mesh2motion/human:idle_foldarms"
    assert _performance(own, {})[0] == "quaternius-ual2/ual2_standard_rm:treechopping_loop"


def test_a_100style_take_on_a_kaiju_shares_the_take_performance_id():
    # Data plan 11E, 9 December: kaiju walking styles retarget 100STYLE takes that D2.1 also holds on people. Under one ID
    # per rig, all 435 kaiju rows were one performance and went to test together; the same take must be one performance.
    from forge_motion.release import _performance

    person = {"row_id": "p", "source_id": "100style", "take_id": "100style-Proud_FW", "lineage": {"derived": False}}
    kaiju = {"row_id": "k", "lineage": {"reference": "100style/human:100style-Proud_FW", "params": {}}}
    other = {"row_id": "o", "lineage": {"reference": "100style/human:100style-Sad_FW", "params": {}}}
    assert _performance(kaiju, {})[0] == _performance(person, {})[0] == "100style:100style-Proud_FW"
    assert _performance(other, {})[0] != _performance(kaiju, {})[0]


def test_a_frozen_exam_rig_is_recognised_whatever_file_it_came_from(tmp_path):
    # Reviewer, 9 December: UAL2's takes are on benchmark rig 2 (the UAL mannequin): the same joints and rest pose, but a
    # different spec file (its source fields differ), so the exact-hash check let them through into validation.
    from forge_motion.release import frozen_rig_keys, skeleton_key
    from text2model_forge.learn.synth.rigs import make_rig

    rig = make_rig("humanoid", "L1", seed=3)
    (tmp_path / "rigs").mkdir()
    (tmp_path / "rigs" / "frozen.json").write_text(rig.model_dump_json(), encoding="utf-8")
    same_rig_other_file = rig.model_copy(update={"source_sha256": "f" * 64})
    other = make_rig("humanoid", "L1", seed=4)
    keys = frozen_rig_keys(tmp_path)
    assert same_rig_other_file.model_dump_json() != rig.model_dump_json()
    assert keys.get(skeleton_key(same_rig_other_file.model_dump_json())) == "frozen"
    assert skeleton_key(other.model_dump_json()) not in keys



def test_a_saved_release_built_under_older_rules_is_rebuilt(tmp_path, monkeypatch):
    # A saved selection is reused only while its sources and its rules are unchanged (9 December: the frozen-rig rule was
    # added after a selection had been built, and the build reused the old one).
    import forge_motion.release as release

    calls = []
    monkeypatch.setattr(release, "build", lambda root, out, datasets=None: (calls.append(1), _fake_release(root, out, datasets)))
    current = release.RULES_VERSION
    monkeypatch.setattr(release, "RULES_VERSION", "older rules")
    release.ensure_release(tmp_path, tmp_path / "rel", ["train/a"], 120)
    monkeypatch.setattr(release, "RULES_VERSION", current)
    release.ensure_release(tmp_path, tmp_path / "rel", ["train/a"], 120)
    assert len(calls) == 2
