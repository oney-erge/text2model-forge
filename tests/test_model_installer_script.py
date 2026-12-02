"""Regression: on Linux the install script linked Hugging Face's symlinked cache entry, leaving a dangling link."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "resources" / "adapters" / "install_qwen_image_edit_models.py"


def import_script(name: str, monkeypatch):
    """Import the adapter even where huggingface_hub (an optional extra) is not installed: it only needs the name."""
    import sys
    import types

    if "huggingface_hub" not in sys.modules:
        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            stub = types.ModuleType("huggingface_hub")
            stub.hf_hub_download = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("stub"))
            monkeypatch.setitem(sys.modules, "huggingface_hub", stub)
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_script(monkeypatch, cache: Path):
    """The script with hf_hub_download replaced by one that returns what Linux returns: a relative symlink to a blob."""
    module = import_script("install_models_under_test", monkeypatch)

    def fake_download(*, repo_id: str, filename: str) -> str:
        blobs = cache / "blobs"
        snapshot = cache / "snapshots" / "rev" / Path(filename).parent
        blobs.mkdir(parents=True, exist_ok=True)
        snapshot.mkdir(parents=True, exist_ok=True)
        blob = blobs / "0f5c3a9e41d27c8b"  # a hash-named blob, as in the real cache
        blob.write_bytes(b"model-bytes-" + filename.encode())
        link = snapshot / Path(filename).name
        if not link.is_symlink():
            os.symlink(os.path.relpath(blob, snapshot), link)  # relative, like huggingface_hub
        return str(link)

    monkeypatch.setattr(module, "hf_hub_download", fake_download)
    return module


def test_a_symlinked_cache_entry_becomes_a_real_file_with_the_right_name(tmp_path: Path, monkeypatch) -> None:
    try:
        os.symlink("target", tmp_path / "probe")
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symlinks, so the Linux cache layout cannot be reproduced")
    module = load_script(monkeypatch, tmp_path / "hub")
    results = module.install(tmp_path / "models", "z-image-turbo")
    assert len(results) == 3
    for item in results:
        destination = Path(item["destination"])
        assert destination.is_file() and not destination.is_symlink(), destination
        assert item["size_bytes"] > 0
    names = {Path(item["destination"]).name for item in results}
    assert names == {"z_image_turbo_int8_convrot.safetensors", "qwen_3_4b_fp8_mixed.safetensors", "ae.safetensors"}
    assert "0f5c3a9e41d27c8b" not in names  # not named after the cache blob


def test_a_dangling_link_from_an_earlier_failed_install_is_replaced(tmp_path: Path, monkeypatch) -> None:
    try:
        os.symlink("target", tmp_path / "probe")
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symlinks")
    module = load_script(monkeypatch, tmp_path / "hub")
    folder = tmp_path / "models" / "diffusion_models"
    folder.mkdir(parents=True)
    os.symlink("../nowhere/blob", folder / "z_image_turbo_int8_convrot.safetensors")
    results = module.install(tmp_path / "models", "z-image-turbo")
    first = next(item for item in results if item["destination"].endswith("z_image_turbo_int8_convrot.safetensors"))
    assert Path(first["destination"]).is_file() and not Path(first["destination"]).is_symlink()


def test_an_existing_real_file_is_left_alone(tmp_path: Path, monkeypatch) -> None:
    module = import_script("install_models_existing", monkeypatch)
    cached = tmp_path / "cached.safetensors"
    cached.write_bytes(b"new")
    monkeypatch.setattr(module, "hf_hub_download", lambda **kwargs: str(cached))
    destination = tmp_path / "models" / "vae" / "ae.safetensors"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"already-here")
    results = module.install(tmp_path / "models", "z-image-turbo")
    assert destination.read_bytes() == b"already-here"
    assert next(item for item in results if item["destination"].endswith("ae.safetensors"))["materialization"] == "existing"


def test_the_installer_reports_one_line_per_model_not_a_json_dump(tmp_path: Path, monkeypatch, capsys) -> None:
    module = import_script("install_models_report", monkeypatch)
    cached = tmp_path / "cached.safetensors"
    cached.write_bytes(b"x")
    monkeypatch.setattr(module, "hf_hub_download", lambda **kwargs: str(cached))
    monkeypatch.setattr("sys.argv", ["x", "--models-root", str(tmp_path / "models"), "--profile", "z-image-turbo"])
    assert module.main() == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and all("installed, " in line for line in lines)
    assert module.main() == 0
    assert "already there" in capsys.readouterr().out


def test_the_models_folder_follows_the_windows_portable_layout(tmp_path: Path, monkeypatch) -> None:
    import sys

    from text2model_forge import model_installer

    monkeypatch.delenv("TEXT2MODEL_FORGE_COMFY_MODELS", raising=False)
    monkeypatch.setattr(model_installer, "source_checkout_root", lambda: tmp_path)
    portable = tmp_path / "runtime" / "ComfyUI_windows_portable" / "ComfyUI" / "models"
    portable.mkdir(parents=True)
    monkeypatch.setattr(sys, "platform", "win32")
    assert model_installer.models_root() == portable
    # A Linux run sharing the checkout (WSL) keeps its own ComfyUI.
    monkeypatch.setattr(sys, "platform", "linux")
    assert model_installer.models_root() == tmp_path / "runtime" / "ComfyUI" / "models"
