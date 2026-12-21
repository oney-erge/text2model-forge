"""The local reconstruction bridge never needs CUDA or an installed worker here."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from test_construction_pose import _receipts
from test_texture_regions import textured_surface
from text2model_forge.asset_language import local_reconstruction as bridge
from text2model_forge.asset_language.local_construction import generate_construction
from text2model_forge.asset_language.syntax import read
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb
from text2model_forge.hashing import sha256_file, sha256_json
from text2model_forge.lineage import evaluate_release
from text2model_forge.registry import load_registry
from text2model_forge.schemas import ArtifactLineage, ExternalWorkerRequest, WorkerResult


SETTINGS = dict(pipeline_type="1024_cascade", faces=95000, texture_size=2048, cap_gib=6.25, reserve_gib=8)


def _construction(folder, **options):
    folder.mkdir()
    _receipts(folder, **options)
    program = read(folder / "actor.forge")
    manifest = generate_construction(program, folder / "planned", seed=0, dry_run=True)
    manifest["workflow"]["6"]["inputs"].update(width=240, height=320)
    manifest.update(status="needs_review", workflow_sha256=sha256_json(manifest["workflow"]),
                    image_path="do-not-read.png", image_sha256=sha256_file(folder / "construction.png"),
                    assessment={"hard_requirements_satisfied": True}, raw_sha256="a" * 64)
    (folder / "construction.json").write_text(json.dumps(manifest))
    return program, folder, folder / "observed.json"


@pytest.fixture(autouse=True)
def no_worker(tmp_path, monkeypatch):
    monkeypatch.setattr("text2model_forge.config.default_config_path", lambda: tmp_path / "config.toml")
    monkeypatch.setenv("GPU_GUARD_DIR", str(tmp_path / "guard"))
    monkeypatch.setattr(bridge.WorkerManager, "run", lambda *a: pytest.fail("unexpected worker"))


def test_dry_run_pins_the_screened_inputs_without_machine_binding(tmp_path, monkeypatch):
    source = _construction(tmp_path / "d1")
    out = tmp_path / "d2"
    monkeypatch.setattr(bridge, "load_local_config", lambda: pytest.fail("dry run requested a worker"))
    result = bridge.reconstruct(*source, out, dry_run=True, **SETTINGS)
    assert result == json.loads((out / "reconstruction.json").read_bytes())
    assert result["status"] == "dry_run" and not result["blockers"]
    assert result["review_required"] and not result["visual_approval"]
    assert result["source_path"] is result["source_sha256"] is None
    assert result["program_revision"] == source[0].revision
    assert result["image_sha256"] == sha256_file(source[1] / "construction.png")
    assert result["landmarks_sha256"] == sha256_file(source[2])
    assert result["seed"] == result["parameters"]["seed"] == 0
    assert not (out / "jobs").exists()
    with pytest.raises(FileExistsError):
        bridge.reconstruct(*source, out, dry_run=True, **SETTINGS)


@pytest.mark.parametrize("invalid", [
    {"faces": False}, {"texture_size": -1}, {"pipeline_type": "4096"},
    {"cap_gib": float("inf")}, {"reserve_gib": 0}, {"dry_run": None},
])
def test_reject_invalid_request_before_writing_or_launching(tmp_path, invalid):
    source = _construction(tmp_path / "d1")
    with pytest.raises(ValueError):
        bridge.reconstruct(*source, tmp_path / "out", **(SETTINGS | invalid))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("fault", ["on_hip", "stale_image", "seed", "workflow", "remote"])
def test_unverified_inputs_block_before_worker_configuration(tmp_path, monkeypatch, fault):
    source = _construction(tmp_path / "d1", on_hip=fault == "on_hip")
    path = source[1] / "construction.json"
    record = json.loads(path.read_bytes())
    if fault == "stale_image":
        record["image_sha256"] = "0" * 64
    if fault == "seed":
        record["seed"] = 42
    if fault == "workflow":
        record["workflow"]["1"]["inputs"]["unet_name"] = "different"
        record["workflow_sha256"] = sha256_json(record["workflow"])
    if fault == "remote":
        record["comfy_url"] = "http://remote.example"
    path.write_text(json.dumps(record))
    monkeypatch.setattr(bridge, "load_local_config", lambda: pytest.fail("binding requested"))
    result = bridge.reconstruct(*source, tmp_path / "blocked", **SETTINGS)
    assert result["status"] == "blocked" and result["blockers"]
    assert result["source_path"] is None and not result["visual_approval"]


def _surface(*, rigged=False):
    doc, blob = _unpack_glb(textured_surface()[0])
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], dtype="<f4")
    doc["scenes"] = [{"nodes": [0]}]
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": points.nbytes})
    doc["accessors"].append({"bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC3"})
    doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = 1
    doc["buffers"][0]["byteLength"] = len(blob) + points.nbytes
    if rigged:
        doc["skins"] = [{"joints": [0]}]
    return _pack_glb(doc, blob + points.tobytes())


def _binding(tmp_path):
    (tmp_path / "config.toml").write_text(
        'workspace_root = "."\n[workers."trellis2.4b"]\n'
        'command_prefix = ["fixture", "--memory-high-gib", "14", "--memory-max-gib", "19"]\n'
        '[workers."trellis2.4b".environment]\nBOUND = "1"\n'
    )


@pytest.mark.parametrize("fault", [None, "ignored_seed", "mutated_input", "outside", "invalid", "rigged", "failed"])
def test_reconstruction_through_real_adapter_and_mock_manager(tmp_path, monkeypatch, fault):
    source = _construction(tmp_path / "d1")
    _binding(tmp_path)
    out = tmp_path / "d2"
    calls = []

    def run(manager, job):
        calls.append(job)
        assert manager.workspace == out.resolve() and job.exclusive_gpu
        assert job.environment["GPU_SAFETY"] == job.environment["BOUND"] == "1"
        assert job.command[:5] == ["fixture", "--memory-high-gib", "14", "--memory-max-gib", "19"]
        request = ExternalWorkerRequest.model_validate_json(Path(job.command[-3]).read_bytes())
        assert request.operation_id == "geometry.generate_from_rgba" and request.stage.value == "D2_geometry"
        assert request.parameters == {
            "seed": 0, "pipeline_type": "1024_cascade", "decimation_target": 95000, "texture_size": 2048,
            "staged": True, "remesh": True, "torch_cap_gib": 6.25, "reserve_gib": 8,
        }
        concept, = request.inputs
        path = Path(request.input_paths[concept.artifact_id])
        assert path == out / concept.blob_path and sha256_file(path) == concept.sha256
        assert concept.sha256 == concept.lineage.artifact_sha256
        assert concept.lineage.source_license_status == "review_required"
        assert "user-authored" not in concept.lineage.source_license_ids
        if fault == "mutated_input":
            path.write_bytes(b"changed")
        dest = (tmp_path if fault == "outside" else Path(request.output_directory)) / "geometry.glb"
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(b"invalid" if fault == "invalid" else _surface(rigged=fault == "rigged"))
        diagnostics = dict(request.parameters, per_call_seed=fault != "ignored_seed", low_vram=True)
        response = dict(job_id=job.job_id, status="succeeded", diagnostics=diagnostics, outputs=[
            {"path": str(dest), "media_type": "model/gltf-binary", "role": "geometry_candidate"},
        ])
        if fault == "failed":
            response.update(status="failed", outputs=[], error="out of memory")
        Path(job.command[-1]).write_text(json.dumps(response))
        now = datetime.now(timezone.utc)
        return WorkerResult(job_id=job.job_id, worker_id=job.worker_id, return_code=0,
                            elapsed_seconds=0, started_at=now, finished_at=now, stdout_path="", stderr_path="")

    monkeypatch.setattr(bridge.WorkerManager, "run", run)
    report = bridge.reconstruct(*source, out, **SETTINGS)
    assert len(calls) == 1
    assert json.loads((out / "reconstruction.json").read_bytes()) == report
    assert not report["visual_approval"]
    if fault:
        assert report["status"] == "blocked" and report["blockers"]
        assert report["source_path"] is report["source_sha256"] is None
        return
    assert report["status"] == "needs_review" and report["triangles"] == 2
    assert Path(report["source_path"]).is_absolute()
    assert report["source_sha256"] == sha256_file(report["source_path"])
    assert report["worker_diagnostics"]["per_call_seed"]
    geometry = ArtifactLineage.model_validate(report["source_lineage"])
    concept = ArtifactLineage.model_validate(report["input_artifact"]["lineage"])
    assert geometry.parent_artifact_ids == [concept.artifact_id]
    items = {item.artifact_id: item for item in (concept, geometry)}
    assert not evaluate_release(geometry.artifact_id, items, load_registry()).allowed
    data, image, pose, provenance = bridge.read_reconstruction(out)
    assert data == Path(report["source_path"]).read_bytes()
    assert image == out / "inputs/construction.png" and provenance == report
    assert bridge.read_reconstruction(out, source[0])[3]["build_revision"] == source[0].revision
    with pytest.raises(ValueError, match="workflow"):
        bridge.read_reconstruction(out, source[0].model_copy(update={"brief": "A new humanoid"}))
    pose.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed reconstruction landmarks"):
        bridge.read_reconstruction(out)


def test_live_request_refuses_missing_binding_and_persistent_stop(tmp_path):
    source = _construction(tmp_path / "d1")
    missing = bridge.reconstruct(*source, tmp_path / "unconfigured", **SETTINGS)
    assert "config.local.toml" in missing["blockers"][0]
    _binding(tmp_path)
    stop = tmp_path / "guard" / "STOP"
    stop.parent.mkdir()
    stop.write_text("manual review")
    result = bridge.reconstruct(*source, tmp_path / "stopped", **SETTINGS)
    assert result["status"] == "blocked" and "STOP" in result["blockers"][0]
    assert stop.read_text() == "manual review"
