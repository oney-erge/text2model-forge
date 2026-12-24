"""The creature dataset package (``forge_motion.package_dataset``): what may be shared, and files that read back."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion import dataset_verify  # noqa: E402
from forge_motion import package_dataset as pack  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, axis_angle_to_quat, clip_world, quat_multiply  # noqa: E402
from text2model_forge.learn.mocap_formats import read_bvh  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402


def _clip(spec, frames=12):
    """Every joint turning about its own axis, the body travelling and rising."""
    rest = MotionClip.rest(spec)
    rng = np.random.default_rng(0)
    axes = rng.normal(size=(len(spec.joints), 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    t = np.linspace(0, 1, frames)
    rotations = np.repeat(rest.rotations, frames, axis=0)
    for j in range(len(spec.joints)):
        turn = axis_angle_to_quat(np.tile(axes[j], (frames, 1)), 0.9 * t + 0.1 * j % 1.0)
        rotations[:, j] = quat_multiply(turn, rotations[:, j])
    path = np.stack([0.4 * t, -1.2 * t, 0.1 * np.sin(3 * t)], 1)
    return MotionClip(fps=30.0, joint_ids=list(rest.joint_ids), rotations=rotations, root_translation=path)


def test_a_bvh_reads_back_to_the_same_joint_positions(tmp_path):
    spec = make_rig("quadruped", "L3", seed=4)
    clip = _clip(spec)
    pack.write_bvh(spec, clip, tmp_path / "c.bvh")
    back = read_bvh(tmp_path / "c.bvh", family="quadruped")
    ids = {name: i for i, name in enumerate(back.clip.joint_ids)}
    order = [ids[joint.joint_id] for joint in spec.joints]
    want = clip_world(spec, clip)[..., :3, 3] @ pack.TO_YUP.T
    got = clip_world(back.spec, back.clip)[..., :3, 3]
    got = got[:, [next(i for i, j in enumerate(back.spec.joints) if j.joint_id == back.clip.joint_ids[k]) for k in order]]
    assert np.abs(got - want).max() < 1e-4


def _row(**changes):
    row = {"family": "quadruped", "window": {"frames": 120},
           "rights": {"source_id": "poly-pizza", "licence": "CC BY 3.0", "bucket": "commercial", "attribution": "Wolf by A, CC BY 3.0"}}
    row["rights"] = {**row["rights"], **changes.pop("rights", {})}
    return {**row, **changes}


@pytest.mark.parametrize("licence", ["CC0 1.0", "CC BY 4.0", "CC BY 4.0 (Zenodo record and project page agree)"])
def test_open_licences_are_shared(licence):
    assert pack.refusal(_row(rights={"licence": licence})) == ""


@pytest.mark.parametrize("changes", [{"family": "humanoid"}, {"window": {"frames": 60}},
                                     {"rights": {"licence": "CC BY-NC 4.0"}}, {"rights": {"licence": "CC BY-SA 4.0"}},
                                     {"rights": {"licence": "CC BY 4.0, non-commercial use only"}},
                                     {"rights": {"licence": "free for research, do not resell"}},
                                     {"rights": {"attribution": ""}}, {"rights": {"source_id": "unknown-source"}},
                                     {"rights": {"bucket": "research"}}])
def test_everything_else_stays_out(changes):
    assert pack.refusal(_row(**changes))


def _release(root: Path, licences: list[str]) -> Path:
    spec = make_rig("quadruped", "L2", seed=1)
    clip = _clip(spec, frames=120)
    (root / "train/set/w").mkdir(parents=True)
    rows = []
    for n, licence in enumerate(licences):
        path = root / f"train/set/w/{n}.npz"
        np.savez(path, spec_json=np.array(spec.model_dump_json()), fps=np.array(30.0), joint_ids=np.array(clip.joint_ids),
                 rotations=clip.rotations, root_translation=clip.root_translation, caption=np.array("A dog walks."))
        rows.append({"row_id": f"r{n}", "dataset": "train/set", "file": f"train/set/w/{n}.npz", "family": "quadruped", "action": "walk_forward",
                     "window": {"frames": 120}, "split": "train", "performance_id": f"p{n % 2}", "rig_id": "rig-a",
                     "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "text": {"caption_canonical": "A dog walks."},
                     "rights": {"source_id": "poly-pizza", "licence": licence, "bucket": "commercial", "attribution": "Dog by B",
                                "terms_url": "https://poly.pizza/m/x"}})
    release = root / "release"
    release.mkdir()
    (release / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return release


def test_a_package_holds_only_shareable_rows_and_verifies(tmp_path):
    release = _release(tmp_path, ["CC0 1.0", "CC BY 3.0", "CC BY-NC 4.0"])
    out = tmp_path / "package"
    summary = pack.build(release, tmp_path, out, workers=1, log=lambda _: None)
    assert summary["clips"] == 2 and summary["source_movements"] == 2
    assert json.loads((out / "excluded.json").read_text()) == {"licence does not allow sharing": 1}
    assert "Dog by B" in (out / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert dataset_verify.problems(out) == []
    assert (out / "sheets" / "quadruped_walk_forward.png").stat().st_size > 5_000
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "contains 2 animation clips" in readme and "$" not in readme and "| quadruped | 2 | 2 | 0 | 1 |" in readme
    entry = json.loads((out / "index.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (out / entry["bvh"]).write_text("changed", encoding="utf-8")
    assert dataset_verify.problems(out) == [f"{entry['bvh']}: changed"]


def test_a_private_path_stops_the_package(tmp_path):
    release = _release(tmp_path, ["CC0 1.0"])
    rows = [json.loads(line) for line in (release / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["rights"]["attribution"] = "Model from C:\\Users\\someone\\models"
    (release / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="private path"):
        pack.build(release, tmp_path, tmp_path / "package", workers=1, log=lambda _: None)


def test_a_row_is_filed_under_its_own_action_not_the_older_field(tmp_path):
    """The release renames the snake's sidewinding to "sidewind" in ``action``; ``compat_action`` still says slither."""
    release = _release(tmp_path, ["CC0 1.0"])
    rows = [json.loads(line) for line in (release / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0].update(action="sidewind", compat_action="slither")
    (release / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pack.build(release, tmp_path, tmp_path / "package", workers=1, sheets=False, log=lambda _: None)
    entry = json.loads((tmp_path / "package" / "index.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert entry["action"] == "sidewind" and "/sidewind/" in entry["npz"]
