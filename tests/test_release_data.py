"""The release's label fixes and its parallel row pass (``forge_motion.release``, 16 December)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import release  # noqa: E402
from forge_motion.manifest import fixture_rigs  # noqa: E402
from text2model_forge.articulation.synthetic import walk_clip  # noqa: E402


def test_ducking_is_not_a_duck():
    row = {"source_id": "quaternius-animated", "text": {"caption_canonical": "A person crouches like a duck.", "caption_original": "x"}}
    assert release.unducked(row)["text"]["caption_canonical"] == "A person crouches."
    captured = {"source_id": "cmu-mocap", "text": {"caption_canonical": "A person walks like a duck."}}
    assert release.unducked(captured) is captured                                    # a captured duck walk really is one


def test_sidewinding_is_not_slithering():
    row = {"action": "slither", "lineage": {"reference": "mesh2motion/snake:Side winding"},
           "text": {"caption_canonical": "A snake slithers forward.", "persona_captions": ["A viper slithers forward."]}}
    out = release.renamed(row)
    assert out["action"] == "sidewind" and out["text"]["caption_canonical"] == "A snake sidewinds forward."
    assert out["text"]["persona_captions"] == ["A viper sidewinds forward."]
    other = {"action": "slither", "lineage": {"reference": "forge-procedural/serpent-slither:x"}, "text": {}}
    assert release.renamed(other) is other


def test_rows_examined_in_parallel_are_the_rows_examined_one_by_one(tmp_path):
    spec = dict(fixture_rigs())["forge-l1-05"]
    clip = walk_clip(spec, frames=20)
    jobs = []
    for n in range(420):                                                             # past the size where workers start
        path = tmp_path / f"w{n % 3}.npz"
        if not path.exists():
            np.savez(path, spec_json=np.array(spec.model_dump_json()), fps=np.array(30.0), joint_ids=np.array(clip.joint_ids),
                     rotations=clip.rotations, root_translation=clip.root_translation + n % 3, family=np.array("humanoid"),
                     action=np.array("idle"))
        row = {"row_id": f"r{n}", "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "window": {"frames": 20},
               "family": "humanoid", "action": "idle", "source_id": "test", "text": {"caption_canonical": f"A person waits {n}."}}
        jobs.append((path, row, False))
    assert release.examine_rows(jobs, workers=2) == release.examine_rows(jobs, workers=1)
