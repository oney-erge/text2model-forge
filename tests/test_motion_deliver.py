"""M1 deliverables (``forge_motion.deliver``; plan, "Training roadmap"): loops, in-place walks, GLB export."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "training"))

from forge_motion.deliver import (best_loop, cycle_travel, deliver_clip, export_glb, in_place, repeat,  # noqa: E402
                                  seam_costs, wrap_jump)
from forge_motion.exam import measure, passes  # noqa: E402
from text2model_forge.articulation.compose import typed_binding  # noqa: E402
from text2model_forge.articulation.motion import MotionClip, standing_height  # noqa: E402
from text2model_forge.articulation.synthetic import toy_warrior  # noqa: E402
from text2model_forge.learn.synth.engine import synthesize  # noqa: E402
from text2model_forge.learn.synth.program import parse  # noqa: E402
from text2model_forge.learn.synth.rigs import make_rig  # noqa: E402

WALK = {"brief": "a person walks forward", "rig": "template:humanoid", "duration_s": 4.0,
        "root": {"path": "line", "speed_h_s": 0.8, "bob_h": 0.01},
        "gait": {"pattern": "walk", "cycle_s": 1.0, "duty": 0.6, "lift_h": 0.06},
        "layers": [{"joints": "upper_arm_?", "curve": "sine", "axis": "pitch", "amp_deg": 18, "period_s": 1.0,
                    "lag_per_joint": 0.5}]}
IDLE = {"brief": "a person stands idle", "rig": "template:humanoid", "duration_s": 4.5,
        "layers": [{"joints": "spine_02", "curve": "sine", "axis": "pitch", "amp_deg": 3, "period_s": 1.5},
                   {"joints": "upper_arm_?", "curve": "sine", "axis": "roll", "amp_deg": 2, "period_s": 1.5}]}


@pytest.fixture(scope="module")
def walk():
    spec = make_rig("humanoid", seed=5)
    clip, _ = synthesize(parse(WALK)[0], spec)
    return spec, clip


def test_the_best_loop_is_whole_gait_cycles_with_a_seamless_wrap(walk) -> None:
    spec, clip = walk
    loop, info = best_loop(spec, clip)
    cycles = info["seconds"] / 1.0
    assert abs(cycles - round(cycles)) < 0.1 and round(cycles) >= 1, info
    assert info["seam_mean_joint_deg"] < 3.0 and info["wrap_jump_h"] < 2.0, info
    assert abs(info["travel_per_cycle_h"] - 0.8 * round(cycles)) < 0.15, info
    # A cut a quarter cycle off the best one has a much worse seam.
    costs = seam_costs(spec, clip)
    quarter = round(0.25 * clip.fps)
    assert costs[info["start"], info["end"] - quarter] > 5 * max(costs[info["start"], info["end"]], 1e-3)
    # Every cycle of this walk fits as well as the next one. The first is taken, whatever the machine rounds.
    assert info["start"] == 6 and info["end"] == 96, info
    two = repeat(loop, 2)
    assert passes("walk_forward", measure(spec, two))


def test_a_cut_without_crossfade_would_pop_at_the_wrap(walk) -> None:
    spec, clip = walk
    raw = clip.subset(10, 10 + round(0.85 * clip.fps))      # 0.85 of a cycle: a bad loop
    assert wrap_jump(spec, raw) > 3.0


def test_in_place_keeps_the_steps_and_takes_out_the_travel(walk) -> None:
    spec, clip = walk
    loop, _ = best_loop(spec, clip)
    still = in_place(loop)
    assert np.linalg.norm(cycle_travel(still)[:2]) < 0.02 * standing_height(spec)
    two = repeat(still, 2)
    m = measure(spec, two)
    assert passes("walk_in_place", m), m
    assert wrap_jump(spec, still) < 2.0
    np.testing.assert_allclose(still.rotations, loop.rotations)
    np.testing.assert_allclose(still.root_translation[:, 2], loop.root_translation[:, 2])


def test_an_idle_loop_returns_to_where_it_started() -> None:
    spec = make_rig("humanoid", seed=5)
    clip, _ = synthesize(parse(IDLE)[0], spec)
    loop, info = best_loop(spec, clip, travel=False)
    assert abs(info["seconds"] / 1.5 - round(info["seconds"] / 1.5)) < 0.1 and info["travel_per_cycle_h"] == 0.0
    assert passes("idle", measure(spec, repeat(loop, 2, travel=False)))


def test_too_short_a_clip_is_refused(walk) -> None:
    spec, clip = walk
    with pytest.raises(ValueError, match="too short"):
        best_loop(spec, clip.subset(0, 20))


def _toy_asset(tmp_path: Path) -> dict:
    toy = toy_warrior()
    toy["binding"] = typed_binding(toy["spec"], toy["vertices"], toy["faces"], toy["part_masks"])
    toy["sidecar"] = {"source": str(tmp_path / "toy.blend"), "mesh": "toy_mesh"}
    return toy


class FakeBlender:
    """Stands in for Blender: records the command and writes the exporter's report and an empty GLB."""

    def __init__(self, exit_code: int = 0):
        self.commands, self.exit_code = [], exit_code

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        out = Path(command[command.index("--out") + 1])
        if self.exit_code == 0 and out.suffix == ".glb":
            out.write_bytes(b"glTF")
            out.with_suffix(".json").write_text(json.dumps({"reimport_max_error_m": 0.0001}), encoding="utf-8")
        return subprocess.CompletedProcess(command, self.exit_code, stdout="exported", stderr="")


def test_export_writes_the_rig_arrays_and_calls_the_exporter_on_the_source_mesh(tmp_path: Path) -> None:
    asset = _toy_asset(tmp_path)
    blender = FakeBlender()
    result = export_glb(asset, asset["clips"]["walk"], tmp_path / "walk.glb", "walk_forward", blender=Path("blender.exe"),
                        runner=blender)
    command = blender.commands[0]
    assert command[:3] == ["blender.exe", "--background", str(tmp_path / "toy.blend")]
    assert command[command.index("--mesh") + 1] == "toy_mesh" and command[command.index("--action") + 1] == "walk_forward"
    assert result["exit"] == 0 and result["glb"] == "walk.glb" and result["check"]["reimport_max_error_m"] < 0.001
    with np.load(tmp_path / "walk_rig.npz", allow_pickle=False) as rig:
        assert rig["world"].shape[0] == asset["clips"]["walk"].frames and len(rig["vertices"]) == len(asset["vertices"])
    assert set(result["baked_parts"]) == {"cape"}        # the cloth is baked into bones; the rigid sword is not
    failed = export_glb(asset, asset["clips"]["walk"], tmp_path / "bad.glb", "walk_forward", runner=FakeBlender(1))
    assert failed["exit"] == 1 and failed["glb"] is None and "exported" in failed["log"]


def test_deliver_clip_makes_the_walk_its_in_place_twin_and_their_glbs(tmp_path: Path) -> None:
    asset = _toy_asset(tmp_path)
    spec = asset["spec"]
    clip, _ = synthesize(parse({**WALK, "duration_s": 3.0})[0], spec)
    blender = FakeBlender()
    items = deliver_clip(spec, "walk_forward", clip, tmp_path / "out", asset=asset, runner=blender)
    assert [i["name"] for i in items] == ["walk_forward", "walk_in_place"]
    assert all(i["exam_check_on_two_loops"] for i in items), [i["measured"] for i in items]
    for item in items:
        assert (tmp_path / "out" / f"{item['name']}.gif").exists() and item["glb"]["glb"] == f"{item['name']}.glb"
        assert MotionClip.load(tmp_path / "out" / f"{item['name']}.npz").frames == item["loop"]["frames"]
    assert len(blender.commands) == 2


def test_a_giants_clip_plays_slower_by_the_square_root_of_its_height_and_keeps_its_path() -> None:
    from forge_motion.deliver import retime_for_size
    from text2model_forge.articulation.motion import quat_normalize

    frames, joints = 30, 3
    rng = np.random.default_rng(0)
    clip = MotionClip(fps=30.0, joint_ids=["a", "b", "c"], rotations=quat_normalize(rng.normal(size=(frames, joints, 4))),
                      root_translation=np.stack([np.zeros(frames), -np.linspace(0, 1, frames), np.zeros(frames)], axis=1))
    assert retime_for_size(clip, None) is clip and retime_for_size(clip, 1.75).frames == frames
    giant = retime_for_size(clip, 7.0)                       # sqrt(7 / 1.75) = 2: twice as long
    assert giant.frames == 2 * frames
    assert np.allclose(giant.root_translation[[0, -1]], clip.root_translation[[0, -1]])
    assert np.allclose(np.abs(np.sum(giant.rotations[-1] * clip.rotations[-1], axis=-1)), 1.0, atol=1e-6)
    assert retime_for_size(clip, 0.44).frames == 15         # a 44 cm imp: half as long
