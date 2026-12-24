from __future__ import annotations

import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from PIL import Image


ADAPTER = Path(__file__).resolve().parents[1] / "resources" / "adapters" / "trellis2_worker.py"


def _load_adapter_namespace() -> dict:
    namespace = {"__name__": "trellis2_contract_test"}
    exec(compile(ADAPTER.read_text(encoding="utf-8"), str(ADAPTER), "exec"), namespace)
    return namespace


def test_trellis2_requires_meaningful_rgba_mask(tmp_path) -> None:
    valid = tmp_path / "valid.png"
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 0))
    for x in range(5, 15):
        for y in range(5, 15):
            image.putpixel((x, y), (50, 150, 50, 255))
    image.save(valid)

    rgb = tmp_path / "rgb.png"
    Image.new("RGB", (20, 20), (255, 255, 255)).save(rgb)
    opaque = tmp_path / "opaque.png"
    Image.new("RGBA", (20, 20), (255, 255, 255, 255)).save(opaque)

    valid_alpha = _load_adapter_namespace()["_valid_alpha"]
    assert valid_alpha(valid) is True
    assert valid_alpha(rgb) is False
    assert valid_alpha(opaque) is False


def test_trellis2_no_network_rembg_is_inert_but_fails_loudly_if_invoked() -> None:
    # preprocess_image() in trellis2's own pipeline only calls rembg_model
    # when the input lacks real alpha; this worker always supplies real
    # alpha, so construction/to/cuda/cpu must be safe no-ops (from_pretrained
    # constructs the object unconditionally) but __call__ must raise rather
    # than silently falling back to the gated, non-commercial briaai/RMBG-2.0.
    stub_cls = _load_adapter_namespace()["_NoNetworkRembg"]
    stub = stub_cls("briaai/RMBG-2.0")  # constructor args must be accepted and ignored
    stub.to("cuda")
    stub.cuda()
    stub.cpu()

    with pytest.raises(RuntimeError, match="RMBG"):
        stub(object())


@pytest.fixture
def run_adapter(tmp_path, monkeypatch):
    """Exercise the real seed path without importing CUDA or downloading weights."""
    worker = _load_adapter_namespace()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("TEXT2MODEL_FORGE_TRELLIS2_SOURCE", str(tmp_path))
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "policy.json").write_text('{"reserve_gib": 1, "warn_ram_free_gib": 4}')
    monkeypatch.setenv("GPU_GUARD_DIR", str(guard))
    monkeypatch.setenv("GPU_SAFETY", "1")
    monkeypatch.setitem(sys.modules, "gpu_safety_hook", SimpleNamespace(GUARD_DIR=guard))
    worker["_host_ram_gib"] = lambda: 48
    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    monkeypatch.delenv("TEXT2MODEL_FORGE_HOST_SMI", raising=False)
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setitem(sys.modules, "o_voxel", Mock())
    for name in ("trellis2", "trellis2.modules", "trellis2.models", "trellis2.pipelines",
                 "trellis2.modules.image_feature_extractor", "trellis2.pipelines.rembg"):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, field = name.rsplit(".", 1)
            setattr(sys.modules[parent], field, module)
    sys.modules["trellis2.modules.image_feature_extractor"].DinoV3FeatureExtractor = SimpleNamespace()
    source = tmp_path / "masked.png"
    image = Image.new("RGBA", (8, 8))
    image.putpixel((4, 4), (1, 2, 3, 255))
    image.save(source)

    def run(run_method, **parameters):
        class Pipeline:
            model_names_to_load = ["shape", "sparse", "unused"]

            @classmethod
            def from_pretrained(cls, path):
                run.pipeline = SimpleNamespace(
                    cuda=Mock(), run=run_method, default_pipeline_type="1024_cascade",
                    low_vram=False, models=dict.fromkeys(cls.model_names_to_load),
                    _pretrained_args={"models": {
                        "shape": "ckpts/shape", "sparse": "org/project/ckpts/sparse", "unused": "ckpts/unused",
                    }},
                )
                return run.pipeline

        sys.modules["trellis2.pipelines"].Trellis2ImageTo3DPipeline = Pipeline
        _, diagnostics = worker["_run"]({
            "inputs": [{"artifact_id": "concept"}],
            "input_paths": {"concept": str(source)},
            "output_directory": str(tmp_path),
            "parameters": parameters,
        })
        return diagnostics

    run.torch = sys.modules["torch"]
    run.guard = guard
    run.worker = worker
    run.torch.random.fork_rng.return_value = nullcontext()
    run.torch.cuda.max_memory_allocated.return_value = 0
    run.torch.cuda.max_memory_reserved.return_value = 1024
    run.torch.cuda.memory_reserved.return_value = 0
    run.torch.cuda.mem_get_info.return_value = (30 << 30, 32 << 30)
    run.load = sys.modules["trellis2.models"].from_pretrained = Mock(side_effect=lambda path: Mock())
    return run


def test_trellis2_passes_seed_to_sampler_and_preserves_weights_default(run_adapter):
    calls = []

    def sampler(image, seed=42, pipeline_type=None):
        calls.append((seed, pipeline_type))
        return [Mock()]

    defaults = run_adapter(sampler, seed=1234)
    custom = run_adapter(sampler, seed=0, pipeline_type="512")
    assert calls == [(1234, None), (0, "512")]
    assert defaults["pipeline_type"] == "1024_cascade"
    assert defaults["staged"] is False and defaults["low_vram"] is False
    run_adapter.torch.cuda.set_per_process_memory_fraction.assert_not_called()
    assert custom["seed"] == 0 and custom["pipeline_type"] == "512"


def test_trellis2_rejects_unsupported_overrides_before_sampling(run_adapter):
    def legacy(image):
        return [Mock()]

    assert run_adapter(legacy)["per_call_seed"] is False
    with pytest.raises(ValueError, match="seed"):
        run_adapter(legacy, seed=2025)
    with pytest.raises(ValueError, match="pipeline_type"):
        run_adapter(legacy, pipeline_type="512")
    with pytest.raises(ValueError, match="pipeline_type"):
        run_adapter(lambda image, **kwargs: [Mock()], pipeline_type="4096")


def test_trellis2_does_not_retry_sampler_errors_as_legacy_calls(run_adapter):
    calls = []

    def sampler(image, **kwargs):
        calls.append(kwargs)
        raise TypeError("decoder error")

    with pytest.raises(TypeError, match="decoder error"):
        run_adapter(sampler, pipeline_type="1024_cascade", seed=951)
    assert calls == [{"seed": 951, "pipeline_type": "1024_cascade"}]


def test_trellis2_stages_only_requested_models_preserving_rng(run_adapter, monkeypatch):
    monkeypatch.setenv("TEXT2MODEL_FORGE_TRELLIS2_WEIGHTS", "/local")

    def sampler(image, **kwargs):
        pipeline = run_adapter.pipeline
        assert pipeline.low_vram is True
        assert "unused" in pipeline.models
        assert not run_adapter.load.called
        model = pipeline.models["shape"]
        assert pipeline.models["shape"] is model
        assert pipeline.models["sparse"] is not model
        assert pipeline.models["shape"] is not model
        return [Mock()]

    result = run_adapter(sampler, staged=True, torch_cap_gib=6.25, reserve_gib=2.5)
    assert [call.args[0] for call in run_adapter.load.call_args_list] == [
        "/local/ckpts/shape", "org/project/ckpts/sparse", "/local/ckpts/shape",
    ]
    assert run_adapter.torch.random.fork_rng.call_count == 3
    run_adapter.torch.random.fork_rng.assert_called_with(devices=[])
    run_adapter.torch.cuda.set_per_process_memory_fraction.assert_called_once_with(6.25 / 32, 0)
    assert result["staged"] and result["peak_reserved_bytes"] == 1024


def test_trellis2_guards_shared_gpu_before_bake_on_wsl(run_adapter, monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    monkeypatch.setattr(shutil, "which", lambda name: "/system/nvidia-smi.exe")
    readings = iter(["9216", "9216", "2048"])

    def host_free(command, **kwargs):
        assert command[0] == "/system/nvidia-smi.exe"
        assert "--query-gpu=memory.free" in command
        assert not kwargs.get("shell")
        return next(readings)

    monkeypatch.setattr(subprocess, "check_output", host_free)
    with pytest.raises(RuntimeError, match="bake"):
        run_adapter(lambda image, **opts: [Mock()], torch_cap_gib=6.25, reserve_gib=2.5)
    sys.modules["o_voxel"].postprocess.to_glb.assert_not_called()


def test_trellis2_cap_fails_closed_when_host_unavailable(run_adapter, monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    monkeypatch.setitem(run_adapter.worker, "_windows_tool", lambda name: None)
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        run_adapter(lambda image, **opts: [Mock()], torch_cap_gib=5)


@pytest.mark.parametrize("parameters", [
    {"staged": "false"}, {"torch_cap_gib": 0}, {"torch_cap_gib": float("nan")},
    {"reserve_gib": 1}, {"torch_cap_gib": 4, "reserve_gib": -1},
])
def test_trellis2_invalid_limits_fail_before_sampling(run_adapter, parameters):
    with pytest.raises(ValueError):
        run_adapter(lambda image, **opts: [Mock()], **parameters)


@pytest.mark.parametrize("wsl", [True, False])
def test_trellis2_stop_blocks_even_eager_worker_before_torch(run_adapter, monkeypatch, wsl):
    if wsl:
        monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    (run_adapter.guard / "STOP").write_text("low memory")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="STOP"):
        run_adapter(lambda image, **opts: [Mock()])


def test_trellis2_installed_inactive_guard_blocks_staged_run(run_adapter, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpu_safety_hook", SimpleNamespace(GUARD_DIR=None))
    with pytest.raises(RuntimeError, match="GPU_SAFETY"):
        run_adapter(lambda image, **opts: [Mock()], staged=True)
    run_adapter.torch.cuda.manual_seed_all.assert_not_called()


def test_trellis2_stops_before_next_model_under_host_pressure(run_adapter):
    def sampler(image, **opts):
        _ = run_adapter.pipeline.models["shape"]
        run_adapter.worker["_host_ram_gib"] = lambda: 2.5
        _ = run_adapter.pipeline.models["sparse"]
        return [Mock()]

    with pytest.raises(RuntimeError, match="sparse.*RAM"):
        run_adapter(sampler, staged=True)
    assert run_adapter.load.call_count == 1


def test_trellis2_stop_during_inference_prevents_bake(run_adapter):
    def sampler(image, **opts):
        (run_adapter.guard / "STOP").touch()
        return [Mock()]

    with pytest.raises(RuntimeError, match="STOP"):
        run_adapter(sampler, staged=True)
    sys.modules["o_voxel"].postprocess.to_glb.assert_not_called()


def test_trellis2_worker_cannot_lower_registered_gpu_reserve(run_adapter):
    (run_adapter.guard / "policy.json").write_text('{"reserve_gib": 8}')
    run_adapter.torch.cuda.mem_get_info.return_value = (12 << 30, 32 << 30)
    with pytest.raises(RuntimeError, match="including reserve"):
        run_adapter(lambda image, **opts: [Mock()], torch_cap_gib=6, reserve_gib=2)


def test_trellis2_cannot_redirect_guard_to_miss_stop(run_adapter, monkeypatch):
    (run_adapter.guard / "STOP").touch()
    monkeypatch.setenv("GPU_GUARD_DIR", str(run_adapter.guard.parent))
    with pytest.raises(RuntimeError, match="STOP"):
        run_adapter(lambda image, **opts: [Mock()])
    run_adapter.torch.cuda.reset_peak_memory_stats.assert_not_called()


def test_trellis2_eager_rejects_low_host_ram_before_torch(run_adapter, monkeypatch):
    run_adapter.worker["_host_ram_gib"] = lambda: 12
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="RAM"):
        run_adapter(lambda image, **opts: [Mock()])


def test_trellis2_reads_windows_memory_under_wsl(monkeypatch):
    worker = _load_adapter_namespace()
    monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    monkeypatch.setattr(shutil, "which", lambda name: f"/host/{name}")

    def memory(cmd, **kwargs):
        assert cmd[0].endswith("powershell.exe")
        assert "FreePhysicalMemory" in cmd[-1]
        assert kwargs["timeout"] > 0 and not kwargs.get("shell")
        return "25165824\r\n"

    monkeypatch.setattr(subprocess, "check_output", memory)
    assert worker["_host_ram_gib"]() == 24


def test_trellis2_unguarded_environment_retains_default_behavior(run_adapter, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delitem(sys.modules, "gpu_safety_hook")
    monkeypatch.delenv("GPU_GUARD_DIR")
    monkeypatch.delenv("GPU_SAFETY")
    monkeypatch.delenv("CLAUDECODE", raising=False)
    result = run_adapter(lambda image, **opts: [Mock()])
    assert not result["staged"]
    run_adapter.torch.cuda.set_per_process_memory_fraction.assert_not_called()


def test_trellis2_rechecks_stop_after_gpu_bake(run_adapter):
    output = Mock()

    def bake(**kwargs):
        (run_adapter.guard / "STOP").touch()
        return output

    sys.modules["o_voxel"].postprocess.to_glb.side_effect = bake
    with pytest.raises(RuntimeError, match="STOP"):
        run_adapter(lambda image, **opts: [Mock()])
    output.export.assert_not_called()


def test_trellis2_host_binaries_work_with_linux_only_path(monkeypatch):
    worker = _load_adapter_namespace()
    monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    root = "/mnt/c/Windows/System32/"
    assert worker["_windows_tool"]("nvidia-smi.exe") == root + "nvidia-smi.exe"
    assert worker["_windows_tool"]("powershell.exe") == root + "WindowsPowerShell/v1.0/powershell.exe"


def test_trellis2_default_wsl_guard_narrows_to_host_headroom(run_adapter, monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "test")
    monkeypatch.setenv("TEXT2MODEL_FORGE_HOST_SMI", "/system/nvidia-smi.exe")
    (run_adapter.guard / "policy.json").write_text('{"reserve_gib": 8, "max_job_gib": 24}')
    readings = iter(["28672", "27648", "28672", "28672", "28672"])
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: next(readings))
    result = run_adapter(lambda image, **opts: [Mock()])
    caps = run_adapter.torch.cuda.set_per_process_memory_fraction.call_args_list
    assert [call.args[0] for call in caps] == [20 / 32, 19 / 32]
    assert result["torch_cap_gib"] == 19
    assert result["host_ram_floor_gib"] == 16
    assert result["min_sampled_host_ram_gib"] == 48
    assert result["guard_active"] is True


def test_trellis2_worker_enforces_registered_job_limits(run_adapter):
    (run_adapter.guard / "policy.json").write_text('{"min_job_gib": 2, "max_job_gib": 20}')
    for cap in (1, 21):
        with pytest.raises(ValueError, match="registered GPU guard policy"):
            run_adapter(lambda image, **opts: [Mock()], torch_cap_gib=cap)


def test_trellis2_keeps_within_the_bound_it_was_admitted_for(run_adapter, monkeypatch):
    """On a card smaller than the whole model the worker stages its parts and gives PyTorch the bound less what its
    other tools take. It says what each stage took, so the next card knows what to expect."""
    monkeypatch.setenv(run_adapter.worker["BOUND_ENV"], "6.5")
    peaks = iter([10, 3_600, 4_600, 2_000, 0])
    run_adapter.torch.cuda.max_memory_allocated.side_effect = lambda: next(peaks)

    def sampler(image, **kwargs):
        assert run_adapter.pipeline.low_vram is True
        run_adapter.pipeline.models["shape"]
        return [Mock()]

    result = run_adapter(sampler, pipeline_type="512")
    run_adapter.torch.cuda.set_per_process_memory_fraction.assert_called_once_with(5.0 / 32, 0)
    assert result["staged"] is True and result["gpu_bound_gb"] == 6.5 and result["outside_gib"] == 1.5
    assert {name: result[f"peak_bytes.{name}"] for name in ("load", "sample", "shape", "bake")} == {"load": 10, "sample": 3_600, "shape": 4_600, "bake": 2_000}
    assert result["peak_vram_bytes"] == 4_600


def test_a_bound_alone_makes_the_worker_watch_its_stages(run_adapter, monkeypatch, tmp_path):
    """Found by the first run on a card with 8 GB: without a guard on the machine, a job that was admitted for a bound
    reported no stage and never looked at the memory of the computer."""
    for name in ("GPU_GUARD_DIR", "GPU_SAFETY"):
        monkeypatch.delenv(name)
    monkeypatch.delitem(sys.modules, "gpu_safety_hook")
    monkeypatch.setattr(run_adapter.worker["Path"], "home", lambda: tmp_path / "nobody")
    monkeypatch.setenv(run_adapter.worker["BOUND_ENV"], "6.5")
    looked = []
    run_adapter.worker["_host_ram_gib"] = lambda: looked.append(1) or 48
    peaks = iter([10, 3_600, 4_600, 2_000, 0])
    run_adapter.torch.cuda.max_memory_allocated.side_effect = lambda: next(peaks)

    def sampler(image, **kwargs):
        run_adapter.pipeline.models["shape"]
        return [Mock()]

    result = run_adapter(sampler, pipeline_type="512")
    assert result["guard_active"] is False and looked
    # One part at a time needs less of the computer's memory than the whole model does.
    assert result["host_ram_floor_gib"] == 8
    assert {name: result[f"peak_bytes.{name}"] for name in ("load", "sample", "shape", "bake")} == {"load": 10, "sample": 3_600, "shape": 4_600, "bake": 2_000}


def test_trellis2_names_the_stage_that_did_not_fit_and_does_not_try_again(run_adapter, monkeypatch):
    monkeypatch.setenv(run_adapter.worker["BOUND_ENV"], "6.5")

    class Full(RuntimeError):
        pass

    run_adapter.torch.cuda.OutOfMemoryError = Full
    calls = []

    def sampler(image, **kwargs):
        calls.append(kwargs)
        run_adapter.pipeline.models["shape"]
        raise Full("CUDA out of memory")

    with pytest.raises(RuntimeError, match="shape did not fit: the job was admitted for 6.50 GiB.*smaller pipeline_type than 1024"):
        run_adapter(sampler, pipeline_type="1024")
    assert len(calls) == 1
    sys.modules["o_voxel"].postprocess.to_glb.assert_not_called()


def test_trellis2_refuses_a_bound_that_leaves_nothing_for_the_model(run_adapter, monkeypatch):
    monkeypatch.setenv(run_adapter.worker["BOUND_ENV"], "1.5")
    with pytest.raises(ValueError, match="must be more than the 1.5 GiB"):
        run_adapter(lambda image, **opts: [Mock()])
