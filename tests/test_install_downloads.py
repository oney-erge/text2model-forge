"""A large model download that breaks mid-transfer resumes instead of ending the install.

A fresh GPU install died after 62 minutes on curl exit 92 (an HTTP/2 transfer interrupted): under ``set -E`` the ERR trap
fired despite ``set +e``, so there was no retry at all, and on Windows exit 92 matched no transient pattern."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _bash() -> str | None:
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if sys.platform == "win32":
        return str(git_bash) if git_bash.is_file() else None  # System32 bash is WSL, with other paths
    return shutil.which("bash")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    os.chmod(path, 0o755)


@pytest.mark.skipif(_bash() is None, reason="needs a POSIX bash")
def test_the_shell_downloader_resumes_after_an_interrupted_transfer(tmp_path: Path) -> None:
    _write(tmp_path / "bin" / "curl", """#!/usr/bin/env bash
here=$(cd "$(dirname "$0")/.." && pwd)
n=$(( $(cat "$here/count" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$here/count"
echo "$*" >> "$here/args"
out=""; while [ $# -gt 0 ]; do if [ "$1" = "--output" ]; then out=$2; fi; shift; done
if [ "$n" -eq 1 ]; then printf 'abc' > "$out"; printf '200'; exit 92; fi
printf 'def' >> "$out"; printf '206'; exit 0
""")
    _write(tmp_path / "run.sh", f"""set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PATH="$here/bin:$PATH"
source "{(ROOT / 'scripts' / 'install-utils.sh').as_posix()}"
install_init "$here" test
install_enable_traps
sleep() {{ :; }}
install_download "http://example.invalid/model" "$here/out.bin" "model"
printf 'CONTENT=%s\\n' "$(cat "$here/out.bin")"
""")
    completed = subprocess.run([_bash(), (tmp_path / "run.sh").as_posix()], capture_output=True, text=True, timeout=120,
                               encoding="utf-8", errors="replace")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "CONTENT=abcdef" in completed.stdout
    calls = (tmp_path / "args").read_text().splitlines()
    assert len(calls) == 2 and "--fail" in calls[0]
    assert "--http1.1" in calls[1] and "--continue-at -" in calls[1]


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_the_powershell_downloader_resumes_after_an_interrupted_transfer(tmp_path: Path) -> None:
    script = tmp_path / "run.ps1"
    script.write_text(f"""
$ErrorActionPreference = 'Stop'
. '{ROOT / 'scripts' / 'install-utils.ps1'}'
$global:calls = @()
function curl.exe {{
  $global:calls += ($args -join ' ')
  $out = $args[[array]::IndexOf($args, '--output') + 1]
  if ($global:calls.Count -eq 1) {{ [IO.File]::WriteAllText($out, 'abc'); $global:LASTEXITCODE = 92; return '200' }}
  [IO.File]::AppendAllText($out, 'def'); $global:LASTEXITCODE = 0; return '206'
}}
function Start-Sleep {{ }}
function Add-InstallLog {{ param($Message) }}
Save-InstallDownload -Url 'http://example.invalid/model' -Destination '{tmp_path / 'out.bin'}' -Label 'model'
"CONTENT=$([IO.File]::ReadAllText('{tmp_path / 'out.bin'}'))"
$global:calls
""", encoding="utf-8")
    completed = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                               capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = completed.stdout.splitlines()
    assert "CONTENT=abcdef" in lines
    calls = [line for line in lines if line.startswith("--fail")]
    assert len(calls) == 2 and "--http1.1" in calls[1] and "--continue-at -" in calls[1]


def test_the_windows_launcher_downloads_models_through_the_resumable_function() -> None:
    """It had its own downloader, which deleted the partial file before every retry, so the fix never reached it."""
    launcher = (ROOT / "text2model-forge.ps1").read_text(encoding="utf-8")
    body = launcher[launcher.index("function Save-Download {"):launcher.index("function Test-PythonExecutable {")]
    assert "Save-InstallDownload -Url $Url -Destination $Destination" in body
    assert "Remove-Item" not in body


def test_the_windows_launcher_unpacks_comfyui_without_installing_anything() -> None:
    """It installed 7-Zip first, a machine-wide installer: a standard user was asked for an administrator password."""
    launcher = (ROOT / "text2model-forge.ps1").read_text(encoding="utf-8")
    body = launcher[launcher.index("function Expand-ComfyArchive {"):launcher.index("function Find-SevenZip {")]
    assert "System32\\tar.exe" in body
    assert body.index("tar.exe") < body.index("Resolve-SevenZip")
    assert "Resolve-SevenZip" not in launcher[launcher.index("function Ensure-ComfyUI {"):launcher.index("function Start-ComfyUI {")]
