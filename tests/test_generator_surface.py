"""A character is delivered with the 3D generator's own textured mesh when it made one; the chain's rig carries it."""
from __future__ import annotations

import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from test_studio import (DESCRIPTION, FakeComfy, FakeQwen, FakeScriptRunner, FakeWorkerExecutor, _approve_gate,
                         _machine_config_with_blender, _wait_for_stage_settled)
from text2model_forge.studio_pipeline import StudioCoordinator, glb_has_texture
from text2model_forge.studio_store import StudioStore

ROOT = Path(__file__).resolve().parents[1]


def _glb(path: Path, document: dict) -> Path:
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
    return path


def test_a_texture_is_a_base_colour_image_not_just_any_file(tmp_path) -> None:
    textured = {"images": [{"mimeType": "image/png"}], "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]}
    assert glb_has_texture(_glb(tmp_path / "a.glb", textured))
    assert not glb_has_texture(_glb(tmp_path / "b.glb", {"materials": [{"pbrMetallicRoughness": {}}]}))
    assert not glb_has_texture(_glb(tmp_path / "c.glb", {"images": [{}], "materials": [{"normalTexture": {"index": 0}}]}))
    (tmp_path / "d.glb").write_bytes(b"not a glb")
    assert not glb_has_texture(tmp_path / "d.glb") and not glb_has_texture(tmp_path / "missing.glb")


def _deliver(tmp_path, monkeypatch, *, has_texture: bool, skin_writes: bool, settings: dict | None = None):
    monkeypatch.setattr("text2model_forge.studio_pipeline.load_local_config", lambda *a, **k: _machine_config_with_blender(tmp_path))
    monkeypatch.setattr("text2model_forge.studio_pipeline.glb_has_texture", lambda path: has_texture)
    monkeypatch.setattr("text2model_forge.studio_pipeline.glb_summary", lambda path: {
        "skins": 1, "joints": 21, "animations": ["idle"], "colours": False, "triangles": 280000,
        "textured": Path(path).read_bytes() == b"generator body"})
    monkeypatch.setattr("text2model_forge.studio_pipeline.measure_delivered", lambda path, **_: {
        "actions": {"idle": {"stretch": 0.001, "pieces": []}}, "pieces": [], "worst_stretch": 0.001, "worst_piece": None})

    class Skinning(FakeScriptRunner):
        skinned: list = []

        def _script_run_motion_candidate_pipeline(self, command):
            super()._script_run_motion_candidate_pipeline(command)
            master = Path(self._argument(command, "--output-root")) / "surface" / "text2model_surface_master.blend"
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_bytes(b"painted master")

        def _script_export_runtime_glb(self, command):
            output = Path(self._argument(command, "--output"))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"repainted body")

        def _script_skin_generator_mesh(self, command):
            Skinning.skinned.append(command)
            if skin_writes:
                Path(self._argument(command, "--output")).write_bytes(b"generator body")

        def _script_render_character_actions(self, command):
            frames = Path(self._argument(command, "--output-directory"))
            frames.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (90, 120, 90)).save(frames / "idle_00.png")
            (frames / "index.json").write_text(json.dumps({"actions": {"idle": ["idle_00.png"]}, "size": 32}), encoding="utf-8")

    Skinning.skinned = []
    store = StudioStore(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(store, qwen_factory=lambda run: FakeQwen(), comfy_factory=lambda run: FakeComfy(),
                                        worker_executor=FakeWorkerExecutor(), script_runner=Skinning(), executor=executor)
        store.create("skin-v1", DESCRIPTION, {"stage_parameters": {"D9": {"sprites": "off", **(settings or {})}}})
        coordinator.submit("skin-v1")
        for gate in ("D1", "D4", "D7", "D8"):
            _approve_gate(store, coordinator, "skin-v1", gate)
        run = _wait_for_stage_settled(store, "skin-v1", "D10")
    events = [json.loads(line)["event_type"] for line in (store.run_root("skin-v1") / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    folder = store.run_root("skin-v1") / "D9_delivery" / "iteration-01"
    return run, events, folder, Skinning.skinned


def test_the_generators_textured_mesh_is_delivered_on_the_chains_rig(tmp_path, monkeypatch) -> None:
    """The repaint dropped the generator's texture and drew the character again from words: a knight with a blue shield
    came out as blotches (19 December). The delivered file is the generator's mesh moved by the copy's skeleton."""
    run, events, folder, skinned = _deliver(tmp_path, monkeypatch, has_texture=True, skin_writes=True)
    assert "generator_surface_used" in events and run.stage("D9").state == "approved"
    assert (folder / "character.glb").read_bytes() == b"generator body"
    assert (folder / "character_painted.glb").read_bytes() == b"repainted body"      # the repaint stays beside it
    command = skinned[-1]
    assert command[command.index("--rigged") + 1].endswith("character_painted.glb")
    glb = next(item for item in run.stage("D9").evidence if item.metrics.get("role") == "candidate_runtime_glb")
    assert glb.metrics["painted"] is True


@pytest.mark.parametrize("has_texture, skin_writes, settings, used, tried", [
    (True, False, None, False, True),                       # not the same shape, or the export failed
    (False, True, None, False, False),                      # InstantMesh: no texture of its own
    (True, True, {"surface": "painted"}, False, False),     # told to deliver the repaint
])
def test_the_repaint_stays_when_the_generators_mesh_cannot_or_must_not_be_used(tmp_path, monkeypatch, has_texture,
                                                                              skin_writes, settings, used, tried) -> None:
    run, events, folder, skinned = _deliver(tmp_path, monkeypatch, has_texture=has_texture, skin_writes=skin_writes, settings=settings)
    assert run.stage("D9").state == "approved" and ("generator_surface_used" in events) == used
    assert bool(skinned) == tried and (folder / "character.glb").read_bytes() == b"repainted body"
    assert ("generator_surface_not_used" in events) == (tried and not used)


def test_the_blender_scripts_keep_the_generators_surface() -> None:
    skin = (ROOT / "resources/adapters/skin_generator_mesh.py").read_text(encoding="utf-8")
    assert "if mean > MAX_MEAN or p99 > MAX_P99:" in skin and "return NOT_THE_SAME_SHAPE" in skin
    attach = (ROOT / "resources/adapters/attach_props.py").read_text(encoding="utf-8")
    assert "if textured_body:" in attach and "_vertex_colour_material(" in attach
    render = (ROOT / "resources/adapters/render_character_actions.py").read_text(encoding="utf-8")
    assert "if any(textured(material) for material in mesh.data.materials):" in render
