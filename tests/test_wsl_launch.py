from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# wsl_launch.py bridges native Windows drive paths to their WSL2 DrvFS
# mounts; windows_path_to_wsl() rejects any path resolve() doesn't turn into
# a `<drive>:\...` form, which is exactly what happens to every path here on
# a non-Windows runner. Same constraint ci.yml already applies to this
# adapter's other Windows-only steps.
pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="wsl_launch.py translates native Windows drive paths only",
)

ADAPTER = Path(__file__).resolve().parents[1] / "resources" / "adapters" / "wsl_launch.py"


def _load_adapter_namespace() -> dict:
    namespace = {"__name__": "wsl_launch_test"}
    exec(compile(ADAPTER.read_text(encoding="utf-8"), str(ADAPTER), "exec"), namespace)
    return namespace


def test_windows_path_to_wsl_translates_drive_paths(tmp_path) -> None:
    windows_path_to_wsl = _load_adapter_namespace()["windows_path_to_wsl"]
    target = tmp_path / "jobs" / "job.one" / "request.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    wsl_path = windows_path_to_wsl(str(target))
    drive = str(tmp_path.resolve())[0].lower()
    assert wsl_path.startswith(f"/mnt/{drive}/")
    assert wsl_path.endswith("jobs/job.one/request.json")
    assert "\\" not in wsl_path


def test_windows_path_to_wsl_rejects_unc_paths() -> None:
    namespace = _load_adapter_namespace()
    with pytest.raises(namespace["WslPathError"]):
        namespace["windows_path_to_wsl"](r"\\server\share\file.json")


def test_wsl_path_to_windows_round_trips(tmp_path) -> None:
    namespace = _load_adapter_namespace()
    target = tmp_path / "output" / "trellis2_candidate.glb"
    target.parent.mkdir(parents=True)
    target.write_text("glb", encoding="utf-8")

    wsl_path = namespace["windows_path_to_wsl"](str(target))
    back = namespace["wsl_path_to_windows"](wsl_path)
    assert Path(back).resolve() == target.resolve()


def test_wsl_path_to_windows_passes_through_non_mount_paths() -> None:
    wsl_path_to_windows = _load_adapter_namespace()["wsl_path_to_windows"]
    linux_only = "/home/user/.cache/trellis2/log.txt"
    assert wsl_path_to_windows(linux_only) == linux_only


def test_translate_request_rewrites_output_directory_and_input_paths(tmp_path) -> None:
    namespace = _load_adapter_namespace()
    output_dir = tmp_path / "jobs" / "job.one" / "output"
    output_dir.mkdir(parents=True)
    image = tmp_path / "concept.png"
    image.write_text("png", encoding="utf-8")

    original = {
        "job_id": "job.one",
        "output_directory": str(output_dir),
        "input_paths": {"concept.v1": str(image)},
    }
    translated = namespace["_translate_request"](original)

    assert translated["output_directory"].startswith("/mnt/")
    assert translated["input_paths"]["concept.v1"].startswith("/mnt/")
    assert translated["job_id"] == "job.one"
    assert original["output_directory"] == str(output_dir), "input dict must not be mutated"


def test_translate_response_paths_rewrites_outputs_back_to_windows(tmp_path) -> None:
    namespace = _load_adapter_namespace()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    glb = output_dir / "trellis2_candidate.glb"
    glb.write_text("glb", encoding="utf-8")

    response_path = tmp_path / "response.json"
    response_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "job_id": "job.one",
                "status": "succeeded",
                "outputs": [
                    {
                        "path": namespace["windows_path_to_wsl"](str(glb)),
                        "media_type": "model/gltf-binary",
                        "role": "geometry_candidate",
                    }
                ],
                "diagnostics": {},
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    namespace["_translate_response_paths_in_place"](response_path)

    payload = json.loads(response_path.read_text(encoding="utf-8"))
    assert Path(payload["outputs"][0]["path"]).resolve() == glb.resolve()


def test_translate_response_paths_is_a_noop_when_response_missing(tmp_path) -> None:
    namespace = _load_adapter_namespace()
    missing = tmp_path / "response.json"
    namespace["_translate_response_paths_in_place"](missing)
    assert not missing.exists()


def test_guard_marker_and_host_path_reach_wsl_before_worker_start(tmp_path, monkeypatch):
    namespace = _load_adapter_namespace()
    guard = tmp_path / "guard with spaces"
    guard.mkdir()
    monkeypatch.setenv("GPU_GUARD_DIR", str(guard))
    monkeypatch.setenv("GPU_SAFETY", "1")
    request = tmp_path / "request.json"
    request.write_text("{}")
    commands = []

    def launch(cmd):
        commands.append(cmd)
        return namespace["subprocess"].CompletedProcess(cmd, 0)

    monkeypatch.setattr(namespace["subprocess"], "run", launch)
    assert namespace["main"]([
        "--request", str(request), "--response", str(tmp_path / "resp.json"),
        "--distro", "test", "--wsl-python", "/bin/python", "--wsl-script", "/worker.py",
        "--env", "GPU_SAFETY=0", "--env", "GPU_GUARD_DIR=/other", "--env", "OTHER=1",
    ]) == 0
    cmd, = commands
    env = cmd[cmd.index("env") + 1:cmd.index("/bin/python")]
    assert "OTHER=1" in env
    assert [v for v in env if v.startswith("GPU_SAFETY=")] == ["GPU_SAFETY=1"]
    expected = namespace["windows_path_to_wsl"](str(guard))
    assert [v for v in env if v.startswith("GPU_GUARD_DIR=")] == [f"GPU_GUARD_DIR={expected}"]


def _worker_args(tmp_path):
    request = tmp_path / "request.json"
    request.write_text("{}")
    return [
        "--request", str(request), "--response", str(tmp_path / "response.json"),
        "--distro", "test", "--wsl-python", "/bin/python", "--wsl-script", "/worker.py",
        "--env", "GPU_SAFETY=1",
    ]


@pytest.mark.parametrize("limits", [[], ["--memory-high-gib", "14", "--memory-max-gib", "19"]])
def test_wsl_memory_scope_wraps_only_worker_and_preserves_status(tmp_path, monkeypatch, limits):
    namespace = _load_adapter_namespace()
    commands = []

    def launch(cmd):
        commands.append(cmd)
        return namespace["subprocess"].CompletedProcess(cmd, 75)

    monkeypatch.setattr(namespace["subprocess"], "run", launch)
    assert namespace["main"](_worker_args(tmp_path) + limits) == 75
    cmd, = commands
    scope = [
        "systemd-run", "--user", "--scope", "-p", "MemoryHigh=14G", "-p", "MemoryMax=19G",
    ] if limits else []
    assert cmd[:cmd.index("env")] == ["wsl.exe", "-d", "test", "--exec", *scope]
    assert "GPU_SAFETY=1" in cmd[cmd.index("env") + 1:cmd.index("/bin/python")]
    assert cmd[cmd.index("/bin/python") + 1] == "/worker.py"
    assert cmd[-3].endswith("/request.wsl.json")
    assert cmd[-1].endswith("/response.json")


@pytest.mark.parametrize("limits", [
    ["--memory-high-gib", "14"],
    ["--memory-max-gib", "19"],
    ["--memory-high-gib", "0", "--memory-max-gib", "19"],
    ["--memory-high-gib", "-1", "--memory-max-gib", "19"],
    ["--memory-high-gib", "14", "--memory-max-gib", "-2"],
    ["--memory-high-gib", "14", "--memory-max-gib", "14"],
    ["--memory-high-gib", "20", "--memory-max-gib", "19"],
    ["--memory-high-gib", "14.5", "--memory-max-gib", "19"],
])
def test_invalid_wsl_memory_scope_never_launches(tmp_path, monkeypatch, limits):
    namespace = _load_adapter_namespace()
    monkeypatch.setattr(namespace["subprocess"], "run", lambda command: pytest.fail("worker started"))
    with pytest.raises(SystemExit) as error:
        namespace["main"](_worker_args(tmp_path) + limits)
    assert error.value.code == 2
    assert not (tmp_path / "request.wsl.json").exists()


@pytest.mark.parametrize("admitted", ["6.55", None])
def test_only_the_admitted_gpu_bound_reaches_the_worker(tmp_path, monkeypatch, admitted):
    """Windows variables do not cross into WSL. The bound the forge admitted has to, and a binding cannot set one."""
    namespace = _load_adapter_namespace()
    monkeypatch.delenv("GPU_GUARD_DIR", raising=False)
    monkeypatch.delenv("GPU_SAFETY", raising=False)
    monkeypatch.setattr(namespace["Path"], "home", lambda: tmp_path)
    name = namespace["BOUND_ENV"]
    monkeypatch.delenv(name, raising=False)
    if admitted:
        monkeypatch.setenv(name, admitted)
    commands = []
    monkeypatch.setattr(namespace["subprocess"], "run", lambda cmd: commands.append(cmd) or namespace["subprocess"].CompletedProcess(cmd, 0))
    assert namespace["main"]([*_worker_args(tmp_path), "--env", f"{name}=30"]) == 0
    cmd, = commands
    assert [v for v in cmd if v.startswith(name)] == ([f"{name}={admitted}"] if admitted else [])


@pytest.mark.parametrize("user", [None, "maker"])
def test_the_worker_runs_as_the_linux_user_that_was_named(tmp_path, monkeypatch, user):
    namespace = _load_adapter_namespace()
    commands = []
    monkeypatch.setattr(namespace["subprocess"], "run", lambda cmd: commands.append(cmd) or namespace["subprocess"].CompletedProcess(cmd, 0))
    assert namespace["main"](_worker_args(tmp_path) + (["--user", user] if user else [])) == 0
    cmd, = commands
    assert cmd[:cmd.index("--exec")] == ["wsl.exe", "-d", "test", *(["-u", user] if user else [])]


def test_a_smoke_request_takes_more_parameters(tmp_path):
    import runpy

    builder = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resources" / "adapters" / "build_smoke_request.py"))
    image = Path(__file__).resolve().parent / "fixtures" / "concepts" / "short_biped_fixture_rgba_v1.png"
    out = tmp_path / "request.json"
    assert builder["main"]([
        "--image", str(image), "--output-directory", str(tmp_path / "out"), "--job-id", "smoke.v1", "--out", str(out),
        "--text", "pipeline_type=512", "--parameter", "texture_size=2048", "--parameter", "remesh=false",
    ]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["parameters"] == {"seed": 42, "pipeline_type": "512", "texture_size": 2048, "remesh": False}
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        builder["main"](["--image", str(image), "--output-directory", str(tmp_path), "--job-id", "smoke.v2", "--out", str(out), "--parameter", "512"])
