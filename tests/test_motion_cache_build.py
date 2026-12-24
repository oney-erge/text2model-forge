"""Building the training cache (``forge_motion.manifest`` and ``go.build_cache``): parallel is serial, exam sentences never
train, and a build cut short is finished, not trusted."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import data, go, manifest, recaption, release  # noqa: E402
from forge_motion.manifest import fixture_rigs  # noqa: E402
from text2model_forge.articulation.synthetic import walk_clip  # noqa: E402


def test_windows_written_in_parallel_are_byte_for_byte_the_serial_ones(tmp_path, monkeypatch):
    spec = dict(fixture_rigs())["forge-l1-05"]
    clip = walk_clip(spec, frames=20)
    source = tmp_path / "w.npz"
    np.savez(source, spec_json=np.array(spec.model_dump_json()), fps=np.array(30.0), joint_ids=np.array(clip.joint_ids),
             rotations=clip.rotations, root_translation=clip.root_translation)
    mark = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = [{"row_id": f"r{n}", "dataset": "d", "file": "w.npz", "file_sha256": mark} for n in range(420)]
    (tmp_path / "parallel").mkdir()
    (tmp_path / "serial").mkdir()
    monkeypatch.setattr(os, "cpu_count", lambda: 4)                                 # two workers, on any machine
    together = manifest._release_windows(tmp_path, tmp_path / "parallel", rows, lambda _: None)
    one_by_one = [manifest._release_window((source, tmp_path / "serial", row)) for row in rows]
    assert together == one_by_one
    assert all((tmp_path / "parallel" / name).read_bytes() == (tmp_path / "serial" / name).read_bytes() for name, *_ in together)


CAPTION = "A person walks forward."


class _Build:
    """``go.build_cache`` with the heavy parts replaced: the release check, the window writer and the text encoder."""

    def __init__(self, tmp_path, monkeypatch, exam: list[str]):
        train = tmp_path / "train"
        for name, content in (("exam-set-v1/exam_set.json", {"prompts": {"humanoid": {"walk_forward": CAPTION}}}),
                              ("exam-set-v1/open_prompts_v1.json", {"prompts": []}),
                              ("exam-wording-v1/wording.json", {"dev": exam, "confirm": []})):
            (train / name).parent.mkdir(parents=True, exist_ok=True)
            (train / name).write_text(json.dumps(content), encoding="utf-8")
        self.cache, self.built, self.packed, self.fail = tmp_path / "cache", 0, 0, False
        monkeypatch.setattr(go, "data_root", lambda: tmp_path)
        monkeypatch.setattr(release, "check_release", lambda *a, **k: {"manifest_sha256": "m", "audit_sha256": "a", "exam_sha256": "e"})
        monkeypatch.setattr(manifest, "build_cache_from_manifest", self._windows)
        monkeypatch.setattr(data, "compute_stats", lambda *a, **k: None)
        monkeypatch.setattr(data, "embed_cache", self._embed)
        monkeypatch.setattr(data, "pack_windows", self._pack)

    def _windows(self, dataset, cache, **kwargs):
        self.built += 1
        cache.mkdir(parents=True, exist_ok=True)
        clip = {"clip": "c0", "file": "clip_0.npy", "split": "train", "caption": CAPTION, "family": "humanoid",
                "action": "walk_forward", "paraphrases": []}
        index = {"clips": [clip], "skeletons": {}, "manifest_sha256": "m", "splits_sha256": "a"}
        (cache / "index.json").write_text(json.dumps(index), encoding="utf-8")
        return index

    def _embed(self, *args, **kwargs):
        if self.fail:
            raise KeyboardInterrupt

    def _pack(self, cache):
        self.packed += 1
        (cache / "windows.npy").write_bytes(b"x")

    def run(self, **options):
        return go.build_cache(self.cache.parent, self.cache, {"window": 120, **options}, lambda _: None,
                              release=self.cache.parent / "release", device="cpu")


def test_wordings_never_put_an_exam_sentence_into_training(tmp_path, monkeypatch):
    free, _ = recaption.recaption({"clips": [{"clip": "c0", "file": "f", "split": "train", "caption": CAPTION, "family": "humanoid",
                                              "action": "walk_forward", "paraphrases": []}], "skeletons": {}}, tmp_path, set(), move=False)
    asked = free["clips"][0]["paraphrases"][0]
    build = _Build(tmp_path, monkeypatch, exam=[asked])
    index = build.run(wordings=True)
    assert index["clips"][0]["paraphrases"] and asked not in index["clips"][0]["paraphrases"]


def test_a_build_cut_short_is_built_again(tmp_path, monkeypatch):
    build = _Build(tmp_path, monkeypatch, exam=[])
    build.fail = True
    with pytest.raises(KeyboardInterrupt):
        build.run()
    build.fail = False
    assert build.run()["release_cache"]["manifest_sha256"] == "m" and build.built == 2
    assert build.run() and build.built == 2 and build.packed == 1                    # a finished one is reused as it is


def test_a_finished_cache_without_its_pack_is_packed(tmp_path, monkeypatch):
    build = _Build(tmp_path, monkeypatch, exam=[])
    build.run()
    (build.cache / "windows.npy").unlink()                                          # cut short while packing
    build.run()
    assert build.built == 1 and build.packed == 2
