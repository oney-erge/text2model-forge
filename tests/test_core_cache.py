"""Training data without fingers: the same motion, captions and splits on a smaller skeleton (22 December)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_motion.core_cache import build  # noqa: E402
from test_core_body import _artists, _moving  # noqa: E402
from text2model_forge.articulation.contracts import ArticulationSpec  # noqa: E402
from text2model_forge.articulation.motion import clip_world, joint_positions  # noqa: E402
from text2model_forge.learn.motion_features import clip_features, features_to_clip, graph_distances, skeleton_features  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _cache(folder: Path) -> dict:
    folder.mkdir()
    specs = {"skel_a": _artists(floor=False), "skel_b": make_rig("humanoid", seed=4), "skel_c": make_rig("dragon", seed=4)}
    skeletons, clips = {}, []
    for n, (key, spec) in enumerate(specs.items()):
        features = skeleton_features(spec)
        features[2, -2] = 1.0                                     # a joint that holds something
        np.savez(folder / f"{key}.npz", skeleton=features, graph=graph_distances(spec).astype(np.int16),
                 names=np.array([j.semantic or j.joint_id for j in spec.joints]), spec_json=np.array(spec.model_dump_json()))
        skeletons[key] = {"file": f"{key}.npz", "joints": len(spec.joints), "root": 0}
        np.save(folder / f"clip_{n}.npy", clip_features(spec, _moving(spec, n)))
        clips.append({"clip": str(n), "file": f"clip_{n}.npy", "skeleton": key, "family": spec.family, "split": "train", "frames": 12,
                      "caption": f"clip {n}", "action": "idle"})
    index = {"split_source": "manifest", "manifest_sha256": "0" * 64, "window": 12, "clips": clips, "skeletons": skeletons}
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    np.savez(folder / "captions.npz", texts=np.array(["clip 0", "clip 1", "clip 2"]), embeddings=np.zeros((3, 4), np.float32))
    return specs


def test_only_people_with_fingers_are_written_again_and_they_move_the_same(tmp_path) -> None:
    specs = _cache(tmp_path / "old")
    census = build(tmp_path / "old", tmp_path / "new", workers=1, log=lambda _: None)
    index = json.loads((tmp_path / "new/index.json").read_text(encoding="utf-8"))
    assert census["windows"] == 1 and census["joints_before"] - census["joints_after"] == 30
    assert [c["skeleton"] for c in index["clips"]] == ["skel_a-core", "skel_b", "skel_c"]
    assert [c["caption"] for c in index["clips"]] == ["clip 0", "clip 1", "clip 2"]
    with np.load(index["skeletons"]["skel_a-core"]["file"], allow_pickle=False) as data:
        core = ArticulationSpec.model_validate_json(str(data["spec_json"]))
        assert data["skeleton"].shape[0] == data["graph"].shape[0] == len(data["names"]) == len(core.joints) == len(specs["skel_a"].joints) - 30
        assert data["skeleton"][2, -2] == 1.0
    old = joint_positions(clip_world(specs["skel_a"], features_to_clip(specs["skel_a"], np.load(tmp_path / "old/clip_0.npy"))))
    new = joint_positions(clip_world(core, features_to_clip(core, np.load(index["clips"][0]["file"]))))
    names = [j.joint_id for j in specs["skel_a"].joints]
    assert np.abs(old[:, [names.index(j.joint_id) for j in core.joints]] - new).max() < 1e-5
    assert (tmp_path / "new/stats.npz").exists()
