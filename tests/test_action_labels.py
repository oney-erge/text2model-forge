"""Every delivered animation says what it is: asked or standard, how the words were read, its source clip and length."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from test_studio import (DESCRIPTION, FakeComfy, FakeQwen, FakeScriptRunner, FakeWorkerExecutor, _approve_gate,
                         _machine_config_with_blender, _wait_for_stage_settled)
from text2model_forge.action_labels import caption, describe
from text2model_forge.export_bundle import export_bundle
from text2model_forge.studio_pipeline import StudioCoordinator, action_board
from text2model_forge.studio_store import StudioStore

MOTION = {
    "clips": {"attack": {"source": "character", "reference": "mesh2motion/human:One_Hand_Slash_Combo"},
              "death": {"source": "library", "reference": "mesh2motion/human:Death_C"},
              "walk": {"source": "library", "reference": "human:Walk_Relaxed", "not_looped": "seam"}},
    "requests": [{"name": "request_1", "text": "Swing the axe twice, then stand ready.",
                  "read": [{"action": "attack_strike", "times": 2, "style": "neutral"}, {"action": "idle", "times": 1, "style": "sneaky"}],
                  "steps": [{"action": "attack_strike", "recipe": "strike_greataxe", "source": "library"}]}],
}


def test_a_request_shows_the_sentence_and_how_it_was_read() -> None:
    entry = describe("request_1", MOTION, 4.83)
    assert entry["title"] == "Your request" and entry["asked"].startswith("Swing the axe")
    assert entry["read_as"] == "attack strike x2, then idle (sneaky)"
    assert entry["made_from"] == "strike greataxe (library)" and entry["seconds"] == 4.8
    assert caption(entry)[0] == "Your request, 4.8 s" and any(line.startswith("Asked:") for line in caption(entry))


def test_a_standard_clip_says_it_was_not_asked_for_and_where_it_came_from() -> None:
    attack = describe("attack", MOTION, None)
    assert caption(attack) == ["Attack", "Standard clip, not asked for",
                               "Made from a library clip chosen for what the character holds: One Hand Slash Combo"]
    assert "loop's join is not clean" in describe("walk", MOTION, 1.5)["made_from"]
    assert describe("idle", {}, None)["made_from"] == ""                       # no record: nothing is made up


def test_the_board_writes_the_labels_beside_each_row(tmp_path) -> None:
    for name in ("attack", "request_1"):
        for k in range(16):
            Image.new("RGB", (64, 64), (90, 120, 90)).save(tmp_path / f"{name}_{k:02d}.png")
    index = {"size": 64, "actions": {name: [f"{name}_{k:02d}.png" for k in range(16)] for name in ("attack", "request_1")}}
    board = Image.open(action_board(tmp_path, index, tmp_path / "board.png",
                                    {name: describe(name, MOTION, 2.0) for name in ("attack", "request_1")}))
    assert board.size == (300 + 5 * 64, 2 * 64)                                 # five moments a row, a wide label column
    plain = Image.open(action_board(tmp_path, index, tmp_path / "plain.png"))
    assert plain.size == (150 + 5 * 64, 2 * 64)
    views = {}
    for number, name in enumerate(("front", "quarter", "right", "back")):
        views[name] = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), (number, 0, 200)).save(views[name])
    with Image.open(action_board(tmp_path, index, tmp_path / "review.png", views=views)) as review:
        assert review.size == (150 + 5 * 64, 3 * 64)
        assert review.getpixel((150 + 3 * 64 + 32, 32)) == (3, 0, 200)
        assert review.getpixel((150 + 32, 96)) == (90, 120, 90)


def test_the_delivery_record_and_the_bundles_report_say_what_each_animation_is(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("text2model_forge.studio_pipeline.load_local_config", lambda *a, **k: _machine_config_with_blender(tmp_path))
    monkeypatch.setattr("text2model_forge.studio_pipeline.glb_summary", lambda path: {
        "skins": 1, "joints": 21, "animations": ["attack", "request_1"], "colours": True, "triangles": 5120})
    from test_studio import measured_footman
    monkeypatch.setattr("text2model_forge.studio_pipeline.measure_delivered", lambda path, **_: measured_footman("attack", "request_1"))

    class Delivering(FakeScriptRunner):
        def _script_run_motion_candidate_pipeline(self, command):
            super()._script_run_motion_candidate_pipeline(command)
            root = Path(self._argument(command, "--output-root"))
            master = root / "surface" / "text2model_surface_master.blend"
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(b"painted master")
            checked = root / "checked_motion"
            checked.mkdir(parents=True, exist_ok=True)
            (checked / "motion.json").write_text(json.dumps(MOTION), encoding="utf-8")
            np.savez(checked / "request_1.npz", world=np.zeros((60, 2, 4, 4)), fps=30.0)

        def _script_export_runtime_glb(self, command):
            output = Path(self._argument(command, "--output"))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"character")

        def _script_render_character_actions(self, command):
            assert self._argument(command, "--frames") == "16"
            frames = Path(self._argument(command, "--output-directory"))
            frames.mkdir(parents=True, exist_ok=True)
            index = {}
            for action in ("attack", "request_1"):
                index[action] = [f"{action}_{k:02d}.png" for k in range(16)]
                for k, name in enumerate(index[action]):
                    Image.new("RGB", (32, 32), (k * 12, 120, 90)).save(frames / name)
            (frames / "index.json").write_text(
                json.dumps({"actions": index, "size": 32, "views": self._character_views(command)}), encoding="utf-8")

    store = StudioStore(tmp_path / "studio")
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(store, qwen_factory=lambda run: FakeQwen(), comfy_factory=lambda run: FakeComfy(),
                                        worker_executor=FakeWorkerExecutor(), script_runner=Delivering(), executor=executor)
        store.create("labels-v1", DESCRIPTION, {"stage_parameters": {"D9": {"sprites": "off"}}})
        coordinator.submit("labels-v1")
        for gate in ("D1", "D4", "D7", "D8"):
            _approve_gate(store, coordinator, "labels-v1", gate)
        run = _wait_for_stage_settled(store, "labels-v1", "D10")

    folder = store.run_root("labels-v1") / "D9_delivery" / "iteration-01"
    manifest = json.loads((folder / "delivery_manifest.json").read_text(encoding="utf-8"))
    labels = {entry["name"]: entry for entry in manifest["action_labels"]}
    assert labels["request_1"]["asked"].startswith("Swing") and labels["request_1"]["seconds"] == 2.0
    assert manifest["animation_files"] == {"attack": "attack.webp", "request_1": "request_1.webp"}
    assert Image.open(folder / "animations" / "request_1.webp").n_frames > 8
    assert Image.open(folder / "action_board.png").size == (300 + 5 * 32, 3 * 32)       # views and both actions

    bundle = tmp_path / "bundle"
    result = export_bundle(store, "labels-v1", bundle)
    report = (bundle / "report.html").read_text(encoding="utf-8")
    assert "<h2>Animations</h2>" in report and "Asked: &quot;Swing the axe" in report and "Standard clip, not asked for" in report
    assert report.index("animations/request_1.webp") < report.index("animations/attack.webp")   # what was asked, first
    assert (bundle / "animations" / "attack.webp").is_file()
    assert any(entry["path"] == "animations/attack.webp" for entry in result["files"])


def test_the_bundle_says_which_requirements_were_not_confirmed(tmp_path) -> None:
    """A character was delivered with its unmet checks named only in the terminal (19 December)."""
    from types import SimpleNamespace

    from text2model_forge.export_bundle import _requirement_record
    from text2model_forge.requirements import Requirement, RequirementResult

    sword = Requirement(id="req_part_sword", kind="part", text="has a sword", subject="sword")
    helm = Requirement(id="req_part_helm", kind="part", text="has a helmet", subject="helmet")
    stage = SimpleNamespace(requirement_results=[
        RequirementResult(requirement_id="req_part_sword", stage_id="D10", result="fail"),
        RequirementResult(requirement_id="req_part_helm", stage_id="D10", result="pass")],
        human_decisions=[], evidence=[], stage_id="D10", iteration=1, state="approved", metrics={})
    record = _requirement_record(SimpleNamespace(requirements=[sword, helm], stages=[stage]))
    assert record["asked"] == 2 and record["confirmed"] == 1 and record["not_confirmed"] == ["has a sword"]
