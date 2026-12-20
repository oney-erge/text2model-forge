"""Native textured character faults must surface before rigging and cleanup."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from test_studio import (
    DESCRIPTION, FakeComfy, FakeQwen, FakeWorkerExecutor, _wait_for_stage_settled, wait_for,
)
from text2model_forge.studio_pipeline import StudioCoordinator
from text2model_forge.studio_store import StudioStore
from text2model_forge.studio_requirements import composed_concept_plan


def test_studio_holds_credible_geometry_with_a_bad_native_surface(tmp_path):
    class TexturedWorker(FakeWorkerExecutor):
        def _op_geometry_generate_from_rgba(self, request, output_root):
            outputs, metrics = super()._op_geometry_generate_from_rgba(request, output_root)
            sphere = trimesh.creation.icosphere(subdivisions=4)
            sphere.visual = trimesh.visual.TextureVisuals(
                uv=np.full((len(sphere.vertices), 2), 0.5),
                material=trimesh.visual.material.PBRMaterial(
                    baseColorTexture=Image.new("RGB", (16, 16), (254, 0, 0))
                ),
            )
            sphere.export(Path(outputs[0].path))
            return outputs, metrics

    store = StudioStore(tmp_path)
    worker = TexturedWorker()
    with ThreadPoolExecutor(max_workers=1) as executor:
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: FakeQwen(), comfy_factory=lambda run: FakeComfy(),
            worker_executor=worker, executor=executor,
        )
        coordinator._stage_settings = lambda run, stage_id: {
            "D2": {"backend": "trellis2.4b", "worker_id": "trellis2.4b"},
            "D9": {"sprites": "off"},
        }.get(stage_id, {})
        name = "d2-native-proof"
        store.create(name, DESCRIPTION)
        coordinator.submit(name)
        first = wait_for(store, name, "awaiting_review")
        choice = next(item for item in first.stage("D1").evidence if item.metrics.get("selectable"))
        store.decide(name, "D1", "approve", "Accept source", choice.evidence_id)
        coordinator.submit(name)
        run = _wait_for_stage_settled(store, name, "D2")
    stage = run.stage("D2")
    assert stage.state == "awaiting_review", stage.error
    assert stage.metrics["hard_gate_passed"] and stage.metrics["appearance_blockers"]
    board = next(item for item in stage.evidence if item.metrics.get("role") == "native_appearance")
    assert board.metrics["selectable"] and board.media_type == "image/png"
    assert store.artifact_path(name, board.relative_path).is_file()
    assert [job.operation_id for job in worker.requests] == ["geometry.generate_from_rgba"]


def test_body_only_camera_and_style_respect_the_brief(tmp_path):
    store = StudioStore(tmp_path)
    store.create("body-view", "A realistic steel-clad guard with empty hands in an A-pose.")
    run = store.load("body-view")
    run.stage("D0").metrics["carried"] = "sword"
    prompt = composed_concept_plan(run, run.stage("D1")).positive_prompt.lower()
    assert "straight front view" in prompt
    assert "three-quarter" not in prompt and "stylized" not in prompt
    run.description = "A realistic guard in three-quarter view with empty hands."
    assert "straight front view" not in composed_concept_plan(run, run.stage("D1")).positive_prompt.lower()
