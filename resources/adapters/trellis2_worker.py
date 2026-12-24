"""Text2Model external-worker wrapper for MIT TRELLIS.2-4B.

Runs on the Linux side of the WSL2 boundary (see resources/adapters/wsl_launch.py,
which bridges the Windows-side --request/--response paths into this
process). The request/response file contract exactly matches
triposg_worker.py so SubprocessWorkerAdapter does not need to know which
side of the WSL2 boundary a given worker runs on.

Grounded against the official TRELLIS.2 README example
(https://github.com/microsoft/TRELLIS.2) as of 2026-07-12: pipeline import
path, pipeline setup and `o_voxel.postprocess.to_glb(...)` export follow that
example. The qualified pipeline calls torch.manual_seed(seed) inside run(),
so pass the seed directly. Leave pipeline_type to the loaded checkpoint
unless the request explicitly selects a resolution.

Optional request parameters:
  staged=true loads only the current stage's weights into host RAM and
  enables the native low_vram GPU transfers. A cascade can use two flows.
  torch_cap_gib limits this process's PyTorch allocator. reserve_gib
  defaults to the request's GPU safety margin. Other CUDA allocations
  (including mesh baking) and concurrent jobs are outside this limit.
  Managed WSL jobs also need Windows powershell.exe and nvidia-smi.exe
  (or its WSL path in TEXT2MODEL_FORGE_HOST_SMI) for host RAM and VRAM.
  A machine with gpu_safety_hook installed requires GPU_SAFETY=1 before
  interpreter startup. The worker never starts or clears a stopped guard.

A card smaller than the whole model: the forge admits the job for what is
free and names that bound in TEXT2MODEL_FORGE_GPU_BOUND_GB. The worker then
runs staged, gives PyTorch the bound less outside_gib (what CUDA itself, the
mesh tools and the baking take beside PyTorch) and confirms the bound in its
diagnostics. Staging changes how the weights are held, not what is computed.
A stage that does not fit ends the job with its name; nothing is retried
with other settings.

Background removal (found by reading trellis2/pipelines/trellis2_image_to_3d.py
directly after a live smoke test failed): `preprocess_image()` uses the input
image's own alpha channel unchanged whenever it already carries real
transparency, and only invokes the pipeline's internal `rembg_model` otherwise.
That internal model is a `BiRefNet` instance whose TRELLIS.2-4B pipeline
config points at the gated, non-commercial `briaai/RMBG-2.0` -- the exact
model Text2Model's RGBA-in policy (already applied to TripoSG and InstantMesh)
exists to avoid. Worse, `from_pretrained()` unconditionally *constructs* that
`BiRefNet` object regardless of whether `run()` will ever call it, which
downloads RMBG-2.0's config eagerly at load time. This worker therefore does
two things: (1) passes the caller-owned RGBA image through with its alpha
channel intact (not composited to opaque RGB) so `preprocess_image()` takes
the has-alpha path, and (2) monkeypatches `trellis2.pipelines.rembg.BiRefNet`
to a stub that never touches the network, so RMBG-2.0 is never downloaded or
constructed even during pipeline load, and fails loudly if ever actually
invoked (which would mean the alpha channel was insufficient for a given
input).
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path


SOURCE_REVISION_ENV = "TEXT2MODEL_FORGE_TRELLIS2_SOURCE_REVISION"
PIPELINE_TYPES = ("512", "1024", "1024_cascade", "1536_cascade")
GIB = 1024 ** 3
# A 4B model can hold both a half-precision checkpoint and the module
# receiving its weights. Check the host before each load, including WSL.
HOST_RAM_FLOOR_GIB = 16
# A staged job holds one part of the model, of 2.6 GB at most, or two in a cascade, and reads one more beside them.
STAGED_HOST_RAM_FLOOR_GIB = 8
BOUND_ENV = "TEXT2MODEL_FORGE_GPU_BOUND_GB"
# CUDA's own context, the sparse kernels, the mesh tools and the baking allocate beside PyTorch.
OUTSIDE_GIB = 1.5


def _wsl():
    return bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()


def _windows_tool(name):
    # Machine bindings often replace PATH with the Linux CUDA tools only.
    executable = shutil.which(name)
    if executable or not _wsl():
        return executable
    system32 = Path("/mnt/c/Windows/System32")
    if name == "powershell.exe":
        system32 /= "WindowsPowerShell/v1.0"
    fallback = system32 / name
    return fallback.as_posix() if fallback.is_file() else None


def _host_ram_gib():
    if _wsl() or sys.platform == "win32":
        shell = _windows_tool("powershell.exe")
        if not shell:
            raise RuntimeError("Windows host RAM check requires powershell.exe on PATH")
        kib = subprocess.check_output([
            shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
            "(Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory).FreePhysicalMemory",
        ], text=True, timeout=10)
        return int(kib.strip()) / 1024**2
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    raise RuntimeError("Cannot determine available host RAM")


def _peak_process_ram():
    """The most memory of the computer this process held, where the system says it."""
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _check_stop(directory):
    if (directory / "STOP").exists():
        raise RuntimeError(f"GPU guard STOP at {directory}. Human review required before restarting GPU work.")


def _guard_policy():
    """Never import a hook late. The startup hook owns registration and monitoring."""
    hook = sys.modules.get("gpu_safety_hook")
    active = getattr(hook, "GUARD_DIR", None)
    if active is not None:
        _check_stop(active)
    configured = os.environ.get("GPU_GUARD_DIR")
    directory = Path(configured) if configured else active or Path.home() / ".gpu_guard"
    if not (hook or configured or directory.is_dir() or os.environ.get("GPU_SAFETY") == "1"):
        return None, {}
    _check_stop(directory)
    if active is None or active.resolve() != directory.resolve():
        raise RuntimeError(
            "Missing or inactive GPU guard. Install its hook and set GPU_SAFETY=1 "
            "before starting Python with the registered GPU_GUARD_DIR."
        )
    policy = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
    if not isinstance(policy, dict):
        raise ValueError("Invalid GPU guard policy")
    for name in ("warn_ram_free_gib", "min_job_gib", "max_job_gib", "reserve_gib"):
        value = policy.get(name, 0)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid GPU guard policy limit {name}")
    return directory, policy


class _MemoryBudget:
    """A worker runs one job. Limit its allocator before loading the first model."""

    def __init__(self, request):
        self.guard, policy = _guard_policy()
        params = request.get("parameters", {})
        self.staged = params.get("staged", False)
        if not isinstance(self.staged, bool):
            raise ValueError("staged must be a boolean")
        self.cap = params.get("torch_cap_gib")
        self.reserve = params.get("reserve_gib", 0)
        requested_margin = request.get("gpu_safety_margin_gb", 0.75)
        self.host_min_seen = None
        self.host_smi = None
        if self.cap is None and "reserve_gib" in params:
            raise ValueError("reserve_gib requires torch_cap_gib")
        for name, value in (("torch_cap_gib", self.cap), ("reserve_gib", self.reserve),
                            ("gpu_safety_margin_gb", requested_margin)):
            if name == "torch_cap_gib" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a nonnegative finite number")
        if self.cap == 0:
            raise ValueError("torch_cap_gib must be positive")
        self.reserve = max(self.reserve, requested_margin, policy.get("reserve_gib", 0))
        self.bound, self.outside = os.environ.get(BOUND_ENV), params.get("outside_gib", OUTSIDE_GIB)
        self.stage, self.peaks, self.reserved = None, {}, 0
        if self.bound is not None:
            self.bound = float(self.bound)
            if type(self.outside) not in (int, float) or not math.isfinite(self.outside) or self.outside < 0:
                raise ValueError("outside_gib must be a nonnegative finite number")
            if not math.isfinite(self.bound) or self.bound <= self.outside:
                raise ValueError(f"{BOUND_ENV} must be more than the {self.outside} GiB taken beside PyTorch")
            self.staged = True
            self.cap = min(self.cap or math.inf, self.bound - self.outside)
        # A job with a guard, a limit or a bound is watched between its stages. A bound sets both of the others.
        self.managed = bool(self.guard or self.staged or self.cap is not None)
        floor = STAGED_HOST_RAM_FLOOR_GIB if self.staged else HOST_RAM_FLOOR_GIB
        self.min_host_ram = max(floor, policy.get("warn_ram_free_gib", 0))
        self.max_job = policy.get("max_job_gib", math.inf)
        self.min_job = policy.get("min_job_gib", 0)
        if self.cap is not None and not self.min_job <= self.cap <= self.max_job:
            raise ValueError("torch_cap_gib outside the registered GPU guard policy")
        self.auto_cap = self.cap is None and self.managed and _wsl()
        if self.managed and _wsl():
            self.host_smi = os.environ.get("TEXT2MODEL_FORGE_HOST_SMI") or _windows_tool("nvidia-smi.exe")
            if not self.host_smi:
                raise RuntimeError("Managed WSL jobs need Windows nvidia-smi.exe on PATH or TEXT2MODEL_FORGE_HOST_SMI")
        self._check_host("startup")

    def _check_host(self, stage):
        if not self.managed:
            return
        if self.guard:
            _check_stop(self.guard)
        available = _host_ram_gib()
        if available < self.min_host_ram:
            raise RuntimeError(
                f"{stage}: {available:.2f} GiB host RAM free, need at least {self.min_host_ram} GiB. "
                "Wait for other jobs to finish before retrying."
            )
        if self.host_min_seen is None or available < self.host_min_seen:
            self.host_min_seen = available

    def bind(self, cuda):
        self.cuda = cuda
        if self.auto_cap:
            # The hook sees the guest's CUDA reading. Narrow the allocation
            # to the actual Windows headroom even for a default D2 request.
            free, total = self._vram()
            self.cap = min(free / GIB - self.reserve, self.max_job)
            if self.cap <= 0 or self.cap < self.min_job:
                raise RuntimeError("Host GPU memory below reserve")
        if self.cap is not None:
            _, total = cuda.mem_get_info()
            if self.cap * GIB > total:
                raise ValueError("torch_cap_gib exceeds device capacity")
            cuda.set_per_process_memory_fraction(self.cap * GIB / total, 0)

    def _vram(self):
        free, total = self.cuda.mem_get_info()
        if self.host_smi:
            # CUDA in WSL can report nearly the whole GPU as free even when
            # Windows is training. Take the smallest reading for safety if
            # host and guest use different GPU ordering.
            try:
                rows = subprocess.check_output(
                    [self.host_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    text=True, timeout=10,
                )
            except subprocess.CalledProcessError as error:
                # The tool says what is wrong on its standard output, and an exit code alone does not.
                raise RuntimeError(f"{self.host_smi} could not read the card: {(error.output or '').strip() or error}") from None
            free = min(free, min(int(row) for row in rows.splitlines() if row.strip()) * 1024 ** 2)
        return free, total

    def note(self, stage):
        """Close the stage that ran until now and keep its peak."""
        if self.stage is not None:
            self.peaks[self.stage] = max(self.peaks.get(self.stage, 0), int(self.cuda.max_memory_allocated()))
        self.reserved = max(self.reserved, int(self.cuda.max_memory_reserved()))
        self.cuda.reset_peak_memory_stats()
        self.stage = stage

    def check(self, stage):
        if not self.managed:
            return
        self.note(stage)
        gc.collect()
        self.cuda.empty_cache()
        self._check_host(stage)
        if self.cap is None:
            return
        free, total = self._vram()
        reserved = self.cuda.memory_reserved()
        if self.auto_cap:
            # CUDA contexts and native kernels allocate outside PyTorch.
            # Tighten an inferred cap when that happens. Never enlarge it.
            headroom = (free + reserved) / GIB - self.reserve
            if 0 < headroom < self.cap and headroom >= self.min_job and headroom * GIB >= reserved:
                self.cap = headroom
                self.cuda.set_per_process_memory_fraction(self.cap * GIB / total, 0)
        remaining = max(0, self.cap * GIB - reserved)
        required = remaining + self.reserve * GIB
        if free < required:
            raise RuntimeError(f"{stage}: {free / GIB:.2f} GiB free, need {required / GIB:.2f} GiB including reserve")


class _StagedModels(Mapping):
    """Load a module on first access and release the prior cache reference.

    The native sampler holds its own references to both flows in a cascade.
    Membership checks never cause a load.
    """

    def __init__(self, weights, names, budget):
        self.weights, self.names, self.budget = weights, names, budget
        self.current = self.model = None

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        return name in self.names

    def __getitem__(self, name):
        if self.current != name:
            import torch
            from trellis2 import models

            path = self.names[name]
            if path.startswith("ckpts/"):
                path = f"{self.weights}/{path}"
            self.current = self.model = None
            self.budget.check(name)
            # Module construction initializes random CPU parameters before
            # reading weights. Keep these draws out of the sampler's stream.
            with torch.random.fork_rng(devices=[]):
                self.model = models.from_pretrained(path).eval()
            self.current = name
        return self.model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    return parser


def _valid_alpha(path: Path) -> bool:
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "RGBA":
            return False
        alpha = image.getchannel("A")
        low, high = alpha.getextrema()
        if low == high:
            return False
        histogram = alpha.histogram()
        pixels = image.width * image.height
        return histogram[0] >= pixels * 0.01 and histogram[255] >= pixels * 0.01


class _NoNetworkRembg:
    """Stand-in for trellis2.pipelines.rembg.BiRefNet that never touches the network.

    preprocess_image() only calls self.rembg_model when the input lacks real
    alpha; this worker always supplies real alpha, so __call__ should never
    actually run. It raises instead of silently falling back to a
    non-commercial gated model if that assumption is ever wrong.
    """

    def __init__(self, *args, **kwargs) -> None:
        pass

    def to(self, device) -> None:
        pass

    def cuda(self) -> None:
        pass

    def cpu(self) -> None:
        pass

    def __call__(self, image):
        raise RuntimeError(
            "TRELLIS.2 tried to run its internal background-removal model (briaai/RMBG-2.0, "
            "gated and non-commercial). Text2Model never invokes it; this means the supplied "
            "RGBA image did not carry the meaningful alpha channel preprocess_image() expects."
        )


def _dinov3_extract_features_compat(self, image):
    """Compatibility shim for trellis2.modules.image_feature_extractor.DinoV3FeatureExtractor.

    TRELLIS.2's own code (found live 2026-07-12, source_revision
    75fbf018...) reads `self.model.layer` directly, assuming the
    transformers version at the time it was written kept DINOv3ViTModel's
    transformer blocks at the top level. transformers==5.13.1 -- what
    setup.sh's unpinned `pip install transformers` actually resolves to --
    moved them one level deeper, under `model.model.layer`
    (DINOv3ViTModel.model is now a DINOv3ViTEncoder). This is TRELLIS.2's own
    unpinned-dependency drift, not a Text2Model policy decision; the fix
    below is the smallest change that makes both layouts work.
    """
    import torch.nn.functional as F

    image = image.to(self.model.embeddings.patch_embeddings.weight.dtype)
    hidden_states = self.model.embeddings(image, bool_masked_pos=None)
    position_embeddings = self.model.rope_embeddings(image)
    encoder = self.model.model if hasattr(self.model, "model") and hasattr(self.model.model, "layer") else self.model
    for layer_module in encoder.layer:
        hidden_states = layer_module(hidden_states, position_embeddings=position_embeddings)
    return F.layer_norm(hidden_states, hidden_states.shape[-1:])


def _run(request: dict) -> tuple[Path, dict]:
    parameters = request.get("parameters", {})
    pipeline_type = parameters.get("pipeline_type")
    if pipeline_type is not None and pipeline_type not in PIPELINE_TYPES:
        raise ValueError(f"pipeline_type must be one of {PIPELINE_TYPES}")

    budget = _MemoryBudget(request)
    import torch

    source = Path(os.environ["TEXT2MODEL_FORGE_TRELLIS2_SOURCE"]).resolve()
    if not source.is_dir():
        raise FileNotFoundError("TRELLIS.2 source checkout is missing")
    # trellis2 is a repo-relative package, not pip-installed: its own README
    # examples only work run from the repo root. cwd is changed (not just
    # sys.path) because verified live behavior showed the package resolving
    # its sparse-conv/attention backends relative to the working directory.
    os.chdir(source)
    sys.path.insert(0, str(source))

    import o_voxel
    import trellis2.modules.image_feature_extractor as ife_module
    import trellis2.pipelines.rembg as rembg_module
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    # Both must happen before from_pretrained(): it unconditionally
    # constructs rembg_model and image_cond_model. See the module docstring
    # and _dinov3_extract_features_compat's docstring for why each is needed.
    rembg_module.BiRefNet = _NoNetworkRembg
    ife_module.DinoV3FeatureExtractor.extract_features = _dinov3_extract_features_compat

    weights = os.environ.get("TEXT2MODEL_FORGE_TRELLIS2_WEIGHTS", "microsoft/TRELLIS.2-4B")

    inputs = request.get("inputs", [])
    input_paths = request.get("input_paths", {})
    if len(inputs) != 1:
        raise ValueError("TRELLIS.2 requires exactly one input artifact")
    input_id = inputs[0]["artifact_id"]
    image_path = Path(input_paths[input_id]).resolve()
    if not _valid_alpha(image_path):
        raise ValueError(
            "TRELLIS.2 input must be an RGBA PNG with at least 1% transparent and 1% opaque pixels; "
            "the alpha channel is passed through as-is so the pipeline's has-alpha path is used and "
            "its internal (gated, non-commercial) background-removal model is never invoked."
        )
    with Image.open(image_path) as source:
        image = source.convert("RGBA")

    seed = int(parameters.get("seed", 42))
    decimation_target = int(parameters.get("decimation_target", 1_000_000))
    texture_size = int(parameters.get("texture_size", 4096))
    remesh = bool(parameters.get("remesh", True))
    if decimation_target <= 0:
        raise ValueError("decimation_target must be positive")
    if texture_size <= 0:
        raise ValueError("texture_size must be positive")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    budget.bind(torch.cuda)
    budget.check("load")
    if budget.staged:
        class StagedPipeline(Trellis2ImageTo3DPipeline):
            model_names_to_load = ()

        pipeline = StagedPipeline.from_pretrained(weights)
        if pipeline.models:
            raise RuntimeError("Installed TRELLIS.2 does not support deferred module loading")
        pipeline.low_vram = True
        pipeline.models = _StagedModels(weights, pipeline._pretrained_args["models"], budget)
    else:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(weights)
    # Check compatibility before sampling. Never retry a failed run with
    # different settings, even if the sampler itself raises TypeError.
    signature = inspect.signature(pipeline.run)
    options = {}
    try:
        signature.bind_partial(image, seed=seed)
    except TypeError as exc:
        if "seed" in parameters:
            raise ValueError("Installed TRELLIS.2 run() does not support seed") from exc
    else:
        options["seed"] = seed
    if pipeline_type is not None:
        try:
            signature.bind_partial(image, pipeline_type=pipeline_type)
        except TypeError as exc:
            raise ValueError("Installed TRELLIS.2 run() does not support pipeline_type") from exc
        options["pipeline_type"] = pipeline_type
    budget.check("sample")
    try:
        pipeline.cuda()
        mesh = pipeline.run(image, **options)[0]

        effective_type = pipeline_type or getattr(pipeline, "default_pipeline_type", None)
        low_vram = getattr(pipeline, "low_vram", None)
        if budget.staged:
            # Drop the last decoder and DINO weights before baking the mesh.
            del pipeline
        budget.check("bake")
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=remesh,
        )
    except Exception as exc:
        full = getattr(torch.cuda, "OutOfMemoryError", None)
        if budget.bound is None or not (isinstance(full, type) and isinstance(exc, full)):
            raise
        # Say which stage did not fit. The same request is never tried again with less.
        raise RuntimeError(
            f"{budget.stage} did not fit: the job was admitted for {budget.bound:.2f} GiB of graphics memory, "
            f"{budget.cap:.2f} GiB of it for PyTorch. Ask for a smaller pipeline_type than "
            f"{pipeline_type or 'the default'}, or free the card and run it again."
        ) from exc

    budget._check_host("export")
    output_root = Path(request["output_directory"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "trellis2_candidate.glb"
    # extension_webp=True (the README's default) failed live 2026-07-12 with
    # "module 'PIL._webp' has no attribute 'HAVE_WEBPANIM'" -- a libwebp/
    # Pillow build mismatch in this environment. PNG textures are the safe,
    # universally-supported fallback and cost only file size, not quality.
    glb.export(str(output_path), extension_webp=False)

    if budget.managed:
        budget.note(None)
    diagnostics = {
        "peak_vram_bytes": max([int(torch.cuda.max_memory_allocated()), *budget.peaks.values()]),
        "seed": seed,
        "per_call_seed": "seed" in options,
        "pipeline_type": effective_type,
        "staged": budget.staged,
        "low_vram": low_vram,
        "decimation_target": decimation_target,
        "texture_size": texture_size,
        "remesh": remesh,
        "source_revision": os.environ.get(SOURCE_REVISION_ENV, "unpinned"),
        "weights": weights,
        "background_removal": "owned_rgba_alpha_passthrough_no_rmbg",
    }
    if budget.managed:
        diagnostics["peak_reserved_bytes"] = budget.reserved
        # What each stage took of PyTorch's memory, so the next card knows what to expect.
        diagnostics.update({f"peak_bytes.{name}": peak for name, peak in budget.peaks.items()})
        diagnostics["min_sampled_host_ram_gib"] = budget.host_min_seen
        diagnostics["host_ram_floor_gib"] = budget.min_host_ram
        diagnostics["peak_process_ram_bytes"] = _peak_process_ram()
        diagnostics["guard_active"] = budget.guard is not None
    if budget.bound is not None:
        diagnostics.update(gpu_bound_gb=budget.bound, outside_gib=budget.outside)
    if budget.cap is not None:
        diagnostics.update(torch_cap_gib=budget.cap, reserve_gib=budget.reserve,
                           host_vram_check=bool(budget.host_smi))
    return output_path, diagnostics


def main() -> int:
    args = _parser().parse_args()
    started = time.monotonic()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    response: dict
    try:
        output_path, diagnostics = _run(request)
        diagnostics["elapsed_seconds"] = round(time.monotonic() - started, 3)
        response = {
            "schema_version": 1,
            "job_id": request["job_id"],
            "status": "succeeded",
            "outputs": [
                {
                    "path": str(output_path),
                    "media_type": "model/gltf-binary",
                    "role": "geometry_candidate",
                    "metadata": {
                        "candidate_id": "trellis2-4b",
                        "source_revision": diagnostics["source_revision"],
                    },
                }
            ],
            "diagnostics": diagnostics,
            "warnings": [
                "Generated bodies remain topology targets until the D2b retopology sub-stage "
                "and deformation-ready fitting pass.",
            ],
        }
        if not diagnostics["per_call_seed"]:
            response["warnings"].append("Legacy run() accepted only the global torch seed.")
    except Exception as exc:
        response = {
            "schema_version": 1,
            "job_id": request.get("job_id", "unknown"),
            "status": "failed",
            "outputs": [],
            "diagnostics": {"elapsed_seconds": round(time.monotonic() - started, 3)},
            "warnings": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
    args.response.parent.mkdir(parents=True, exist_ok=True)
    args.response.write_text(json.dumps(response, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
