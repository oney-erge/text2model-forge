from pathlib import Path
import shutil
import subprocess
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = ROOT / "text2model-forge.ps1"
SHELL = ROOT / "text2model-forge.sh"
RUN_PS1 = ROOT / "run.ps1"
RUN_SH = ROOT / "run.sh"


def test_windows_launcher_exposes_bounded_install_start_and_ai_choices() -> None:
    source = POWERSHELL.read_text(encoding="utf-8")
    assert '"start", "install", "repair", "doctor"' in source
    assert '"auto", "qwen", "sdxl", "existing", "core"' in source
    assert "Invoke-WithRetry" in source
    assert '"--scope", "user"' in source
    assert "-Verb RunAs" in source
    assert "$NoElevation" in source
    assert "Write-Progress" in source
    assert "local-ai" in source
    assert '"requirements-all.lock"' in source
    assert '"--require-hashes"' in source
    assert '"--no-build-isolation"' in source
    assert "qwen_image_edit_models.py" in source
    assert "hunyuan3d-dit-v2_fp16.safetensors" in source
    assert "sd_xl_base_1.0.safetensors" in source
    assert "Keeping the existing gitignored config.local.toml unchanged" in source


def test_unix_launcher_has_native_linux_macos_install_start_and_repair_paths() -> None:
    source = SHELL.read_text(encoding="utf-8")
    assert source.startswith("#!/usr/bin/env bash")
    assert "Linux|Darwin" in source
    assert "start|install|repair|doctor" in source
    assert "auto|qwen|sdxl|existing|core" in source
    assert "with_retry" in source
    assert "UV_NO_MODIFY_PATH=1" in source
    assert 'UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${RUNTIME_ROOT}/python}"' in source
    assert "run_admin" in source and "sudo -n" in source
    assert "--no-elevation" in source
    assert "ComfyUI.git" in source
    assert "download.pytorch.org/whl/cu130" in source
    assert "qwen_image_edit_models.py" in source
    assert 'lock_name="requirements-all.lock"' in source
    assert "--require-hashes" in source
    assert "--no-build-isolation" in source
    assert "hunyuan3d-dit-v2_fp16.safetensors" in source
    assert "Keeping the existing gitignored config.local.toml unchanged" in source
    assert not (ROOT / "text2model-forge.cmd").exists()


def test_dependency_manifests_share_pyproject_as_the_source_of_truth() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "huggingface-hub>=0.27,<2" in project["project"]["optional-dependencies"]["local-ai"]
    assert (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()[-1] == "-e ."
    assert (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()[-1] == "-e .[dev]"
    assert (
        ROOT / "requirements-local-ai.txt"
    ).read_text(encoding="utf-8").splitlines()[-1] == "-e .[local-ai]"
    for filename in (
        "requirements.lock",
        "requirements-dev.lock",
        "requirements-local-ai.lock",
        "requirements-all.lock",
    ):
        lock = (ROOT / filename).read_text(encoding="utf-8")
        assert "--hash=sha256:" in lock
        assert "--no-emit-project" in lock


def test_docker_setup_is_local_only_persistent_and_uses_typed_config() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    nvidia = (ROOT / "compose.nvidia.yaml").read_text(encoding="utf-8")
    config = tomllib.loads((ROOT / "docker" / "config.local.toml").read_text(encoding="utf-8"))

    assert "USER text2model" in dockerfile
    assert "--require-hashes -r requirements.lock" in dockerfile
    assert '"--allow-non-loopback"' in dockerfile
    assert '127.0.0.1:${TEXT2MODEL_FORGE_PORT:-8766}:8766' in compose
    assert "workspace:/workspace" in compose
    assert 'profiles: ["models"]' in compose
    assert "condition: service_healthy" in compose
    assert "capabilities: [gpu]" in nvidia
    assert config["workspace_root"] == "/workspace"
    assert config["studio_defaults"]["localdeploy_url"] == "http://ollama:11434/v1"
    assert config["studio_defaults"]["comfy_url"] == "http://host.docker.internal:8188"


def test_run_wrapper_scripts_forward_to_the_real_launchers_with_a_fast_default_stack() -> None:
    """run.ps1/run.sh exist so this repo is discoverable the same way as the
    account's other repos (MetaScout, AgentGymnasium both use run.ps1/run.sh).
    They must not duplicate installer logic -- they are a thin front door
    that defaults to the fast core stack and delegates everything else to
    the real, already-tested launcher."""
    ps1 = RUN_PS1.read_text(encoding="utf-8")
    assert 'Join-Path $PSScriptRoot "text2model-forge.ps1"' in ps1
    assert '$forwardArgs.Insert($insertAt, "-AiStack")' in ps1
    assert '$forwardArgs.Insert($insertAt, "core")' in ps1
    assert "-contains \"-AiStack\"" in ps1
    assert "$forwardArgs" in ps1
    assert "docker compose up --detach --build" in ps1

    sh = RUN_SH.read_text(encoding="utf-8")
    assert sh.startswith("#!/usr/bin/env bash")
    assert "exec ./text2model-forge.sh" in sh
    assert "--ai-stack core" in sh
    assert '"$arg" = --ai-stack' in sh
    assert "docker compose up --detach --build" in sh


def test_run_ps1_wrapper_parses_when_powershell_is_available() -> None:
    executable = shutil.which("powershell") or shutil.which("pwsh")
    if executable is None:
        pytest.skip("PowerShell is not installed on this test host")
    path = str(RUN_PS1).replace("'", "''")
    command = (
        "$tokens=$null; $errors=$null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    subprocess.run(
        [executable, "-NoLogo", "-NoProfile", "-Command", command],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_run_sh_wrapper_parses_when_a_real_bash_is_available() -> None:
    candidates = [
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
    ]
    discovered = shutil.which("bash")
    if discovered:
        candidates.append(Path(discovered))
    executable = next((path for path in candidates if path.is_file()), None)
    if executable is None:
        pytest.skip("Bash is not installed on this test host")
    subprocess.run(
        [str(executable), "-n", str(RUN_SH)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_powershell_launcher_parses_when_powershell_is_available() -> None:
    executable = shutil.which("powershell") or shutil.which("pwsh")
    if executable is None:
        pytest.skip("PowerShell is not installed on this test host")
    path = str(POWERSHELL).replace("'", "''")
    command = (
        "$tokens=$null; $errors=$null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    subprocess.run(
        [executable, "-NoLogo", "-NoProfile", "-Command", command],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_unix_launcher_parses_when_a_real_bash_is_available() -> None:
    candidates = [
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
    ]
    discovered = shutil.which("bash")
    if discovered:
        candidates.append(Path(discovered))
    executable = next((path for path in candidates if path.is_file()), None)
    if executable is None:
        pytest.skip("Bash is not installed on this test host")
    subprocess.run(
        [str(executable), "-n", str(SHELL)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_unix_launcher_rebuilds_a_venv_that_cannot_install_packages() -> None:
    """Stock Ubuntu ships python3 without python3-venv. `python -m venv` then leaves a
    directory with no pip, and a bare "is the interpreter new enough" check kept
    treating it as healthy, so every rerun and `repair` failed at the pip step."""
    source = SHELL.read_text(encoding="utf-8")
    assert "venv_is_healthy()" in source
    assert '"$1" -m pip --version' in source
    assert "venv --seed --clear" in source  # the uv fallback must produce a pip-capable venv
    assert source.count("create_venv ") >= 3  # definition plus the project and ComfyUI call sites
    assert 'if ! venv_is_healthy "$VENV_PYTHON"; then' in source
    assert 'if ! venv_is_healthy "$COMFY_PYTHON"; then' in source
    assert "sudo apt install python3-venv" in source


def test_unix_launcher_installs_the_zstd_prerequisite_of_the_ollama_installer() -> None:
    source = SHELL.read_text(encoding="utf-8")
    assert "command -v zstd" in source
    assert "needed by the Ollama installer" in source


def test_launchers_use_the_product_name_and_a_fast_concept_model_by_default() -> None:
    shell = SHELL.read_text(encoding="utf-8")
    powershell = POWERSHELL.read_text(encoding="utf-8")
    for path in (SHELL, POWERSHELL, RUN_SH, RUN_PS1):
        assert "Asset Forge" not in path.read_text(encoding="utf-8"), path.name
    assert 'CONCEPT_MODEL="z-image"' in shell
    assert "--concept-model" in shell
    assert "backend=z_image_turbo" in shell
    assert '[string]$ConceptModel = "z-image"' in powershell
    assert '"z_image_turbo"' in powershell
    assert "Test-VenvHealthy" in powershell
    assert '"--clear"' in powershell


def test_both_installers_pin_a_checksummed_portable_blender() -> None:
    shell = SHELL.read_text(encoding="utf-8")
    powershell = POWERSHELL.read_text(encoding="utf-8")
    assert 'BLENDER_VERSION="4.5.17"' in shell and '$BlenderVersion = "4.5.17"' in powershell
    # The pinned digests are the ones published by the official mirror and verified against the archive already
    # downloaded for the 25 November field test; a changed digest must be a deliberate, reviewed edit.
    assert "b7d09d1aa7c346fed1e56390e815dbf1589d47324734fbad9e2007fe75ca0b8d" in shell
    assert "282b9bfc14065d6341c0d70d83992f80bde09d99e0099bff260c94bbec93803d" in powershell
    assert "install_pinned_blender" in shell and "Install-PinnedBlender" in powershell
    assert "did not match its pinned checksum" in shell and "did not match its pinned checksum" in powershell
    assert "blender-${BLENDER_VERSION}-linux-x64/blender" in shell


def test_launchers_pass_only_the_comfyui_flags_the_installed_copy_advertises() -> None:
    """A fresh clone of ComfyUI dropped --normalvram and refused to start ("unrecognized arguments"), on a clean install."""
    shell = SHELL.read_text(encoding="utf-8")
    powershell = POWERSHELL.read_text(encoding="utf-8")
    assert "comfy_flag_supported()" in shell and "--help 2>&1 | grep -q" in shell
    assert "args+=(--normalvram --reserve-vram" not in shell  # never unconditionally
    assert "comfy_flag_supported --normalvram && args+=(--normalvram)" in shell
    assert "$comfyHelp.Contains($flag[0])" in powershell
    assert '$arguments += @("--normalvram", "--reserve-vram"' not in powershell


def test_a_full_install_upgrades_the_core_only_config_the_launcher_itself_wrote() -> None:
    """Clean-machine finding: plain ./run.sh writes a core config, then the full install said "keeping the existing
    config", so Studio looked for the reviewer on the wrong port and Blender had no binding."""
    shell = SHELL.read_text(encoding="utf-8")
    powershell = POWERSHELL.read_text(encoding="utf-8")
    assert "config.local.toml.core-backup" in shell and "config.local.toml.core-backup" in powershell or ".core-backup" in powershell
    assert "grep -q '^# Generated once by text2model-forge'" in shell
    assert r"grep -q '^\[studio_defaults\]'" in shell
    assert '# Generated once by text2model-forge*' in powershell and "-not $hasAi" in powershell
    # Only a launcher-generated file without AI settings is replaced; anything a person wrote is kept.
    assert "Keeping the existing gitignored config.local.toml unchanged." in shell
    root = SHELL.parent
    assert "config.local.toml.core-backup" in (root / ".gitignore").read_text(encoding="utf-8")


def test_an_install_ends_with_a_short_report_not_internal_dumps() -> None:
    """A first install printed the demo's whole run record and every research worker with its internal notes."""
    windows = POWERSHELL.read_text(encoding="utf-8")
    unix = SHELL.read_text(encoding="utf-8")
    assert 'demo --workspace $smokeRoot --run-id "launcher.demo.v1" | Out-Null' in windows
    assert "--run-id launcher.demo.v1 >/dev/null" in unix
    assert "if ($Workers -and" in windows and '"${1:-}" == workers' in unix
    assert windows.count("Show-Doctor -Workers") == 1 and unix.count("show_doctor workers") == 1
