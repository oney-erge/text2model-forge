"""D8 requires the exact painting weights to be on record. Studio records what it can vouch for, and nothing else."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import text2model_forge.model_registry as registry_module
import text2model_forge.studio_pipeline as pipeline_module
from test_studio import CHAIR_DESCRIPTION
from text2model_forge.model_installer import CatalogModel, ModelFile
from text2model_forge.model_registry import ensure_registered, register_by_person
from text2model_forge.sprites.overpaint import DEPTH_CONTROLNET, _registered_model_hash
from text2model_forge.studio_pipeline import StudioCoordinator
from text2model_forge.studio_store import StudioStore

CHECKPOINT = b"sdxl weights"
CONTROLNET = b"depth controlnet weights"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def models(tmp_path: Path, monkeypatch) -> Path:
    catalog = tuple(
        CatalogModel(
            model_id=model_id, label=model_id, role="surface", description="", license_name="Test licence",
            license_url="https://example.test/l",
            files=(ModelFile(f"https://example.test/{model_id}", f"{folder}/{name}", len(data), digest(data)),),
        )
        for model_id, folder, name, data in (
            ("sdxl", "checkpoints", "sd_xl_base_1.0.safetensors", CHECKPOINT),
            ("depth", "controlnet", DEPTH_CONTROLNET, CONTROLNET),
        )
    )
    monkeypatch.setattr(registry_module, "CATALOG", catalog)
    root = tmp_path / "models-root"
    for folder, name, data in (("checkpoints", "sd_xl_base_1.0.safetensors", CHECKPOINT), ("controlnet", DEPTH_CONTROLNET, CONTROLNET)):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_bytes(data)
    return root


WANTED = [("checkpoints", "sd_xl_base_1.0.safetensors"), ("controlnet", DEPTH_CONTROLNET)]


def gate_sees(workspace: Path, filename: str) -> str | None:
    """The lookup the D8 bake itself performs, from its config deep inside a run folder."""
    config = workspace / "studio" / "runs" / "r1" / "D8_surface" / "iteration-01" / "production" / "surface_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    return _registered_model_hash(config, filename)


def test_catalog_files_are_recorded_where_the_bake_gate_reads_them(tmp_path: Path, models: Path) -> None:
    workspace = tmp_path / "ws"
    assert gate_sees(workspace, DEPTH_CONTROLNET) is None  # what every fresh install saw
    assert ensure_registered(workspace, WANTED, models) == []
    assert gate_sees(workspace, "sd_xl_base_1.0.safetensors") == digest(CHECKPOINT)
    assert gate_sees(workspace, DEPTH_CONTROLNET) == digest(CONTROLNET)


def test_a_file_that_does_not_match_the_catalog_is_not_vouched_for(tmp_path: Path, models: Path) -> None:
    workspace = tmp_path / "ws"
    (models / "checkpoints" / "sd_xl_base_1.0.safetensors").write_bytes(b"something else")
    (models / "checkpoints" / "my_own.safetensors").write_bytes(CHECKPOINT)
    missing = ensure_registered(workspace, [("checkpoints", "sd_xl_base_1.0.safetensors"), ("checkpoints", "my_own.safetensors")], models)
    assert missing == ["sd_xl_base_1.0.safetensors", "my_own.safetensors"]
    assert gate_sees(workspace, "sd_xl_base_1.0.safetensors") is None and gate_sees(workspace, "my_own.safetensors") is None


def test_a_record_studio_wrote_is_withdrawn_when_the_file_changes_but_a_persons_is_kept(tmp_path: Path, models: Path) -> None:
    workspace = tmp_path / "ws"
    assert ensure_registered(workspace, WANTED, models) == []
    (models / "controlnet" / DEPTH_CONTROLNET).write_bytes(b"swapped for other weights")
    assert ensure_registered(workspace, WANTED, models) == [DEPTH_CONTROLNET]
    assert gate_sees(workspace, DEPTH_CONTROLNET) is None

    entry = register_by_person(workspace, models / "controlnet" / DEPTH_CONTROLNET, "Ada")
    assert entry["reviewed_by"] == "Ada" and "verified_by" not in entry
    assert ensure_registered(workspace, WANTED, models) == []
    assert gate_sees(workspace, DEPTH_CONTROLNET) == digest(b"swapped for other weights")
    with pytest.raises(ValueError, match="who"):
        register_by_person(workspace, models / "controlnet" / DEPTH_CONTROLNET, "  ")


def test_d8_says_what_to_register_before_it_paints(tmp_path: Path, models: Path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline_module, "models_root", lambda: models)
    store = StudioStore(tmp_path / "ws")
    run = store.create("surface", CHAIR_DESCRIPTION, {"checkpoint": "my_own.safetensors"})
    coordinator = StudioCoordinator(store)
    try:
        with pytest.raises(RuntimeError, match="register-model --file") as caught:
            coordinator._require_registered_surface_models(run)
        assert "my_own.safetensors" in str(caught.value) and DEPTH_CONTROLNET not in str(caught.value)
    finally:
        coordinator.close()
