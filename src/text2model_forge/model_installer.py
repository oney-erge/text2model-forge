"""Models Studio needs, what each costs, and a downloader a first-time user can trust.

A person who has never run this should see, before anything is fetched: which models, how large, under what terms,
and how long it will take at their measured speed. During: one progress bar per file with bytes, speed and time
left. After: every file verified against a pinned SHA-256 and moved into place only when it matches, so an
interrupted or corrupted download can never be mistaken for a model. Downloads resume.

Sizes and digests below are the Hugging Face LFS values read on 25 November 2026 (``X-Linked-Size`` and
``X-Linked-ETag``). They are pinned, not fetched at install time: a mirror cannot swap a file for another one.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import shutil
import tarfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from .paths import source_checkout_root

GB = 1024**3


@dataclass(frozen=True)
class ModelFile:
    url: str
    destination: str  # relative to the ComfyUI models folder, or to the tools folder for an archive
    size: int
    sha256: str
    extract: str | None = None  # "tar.xz" | "zip" for a tool archive


@dataclass(frozen=True)
class CatalogModel:
    model_id: str
    label: str
    role: str  # reviewer | concept | surface | geometry | tool
    description: str
    license_name: str
    license_url: str
    # Terms a person must accept before download. The installer scripts ask for the same two.
    needs_acceptance: bool = False
    files: tuple[ModelFile, ...] = ()
    ollama_model: str | None = None
    ollama_size: int = 0
    minimum_vram_gb: float = 0.0
    speed_note: str = ""
    platforms: tuple[str, ...] = ("linux", "windows", "darwin")

    @property
    def total_bytes(self) -> int:
        return self.ollama_size + sum(item.size for item in self.files)


_HF = "https://huggingface.co"

CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        model_id="reviewer-qwen3-vl-4b",
        label="Qwen3-VL 4B reviewer",
        role="reviewer",
        description="The compact vision reviewer selected by the 8 GB profile.",
        license_name="Apache-2.0",
        license_url="https://ollama.com/library/qwen3-vl:4b-instruct",
        ollama_model="qwen3-vl:4b-instruct",
        ollama_size=3_300_000_000,
        minimum_vram_gb=6,
    ),
    CatalogModel(
        model_id="reviewer-qwen3-5-9b",
        label="Qwen 3.5 9B reviewer",
        role="reviewer",
        description="Local vision reviewer for the brief, stage checks, and targeted corrections.",
        license_name="Apache-2.0 (upstream model card)",
        license_url="https://ollama.com/library/qwen3.5",
        ollama_model="qwen3.5:9b",
        ollama_size=6_550_825_550,
        minimum_vram_gb=8,
    ),
    CatalogModel(
        model_id="reviewer-qwen3-6-27b",
        label="Qwen 3.6 27B reviewer (best judgement)",
        role="reviewer",
        description=(
            "A larger reviewer for cards with 24 GB or more: the judge makes fewer mistakes and the spec compiles in one "
            "call. After it installs, choose it as the reviewer model under New project > Generation options."
        ),
        license_name="Apache-2.0 (upstream model card)",
        license_url="https://ollama.com/library/qwen3.6",
        ollama_model="qwen3.6:27b",
        ollama_size=17_420_432_739,
        minimum_vram_gb=24,
        speed_note="needs a 24 GB card",
    ),
    CatalogModel(
        model_id="concept-z-image-turbo",
        label="Z-Image Turbo (fast concepts)",
        role="concept",
        description="Text to concept image in about a minute. The recommended default.",
        license_name="Apache-2.0 (upstream model card)",
        license_url=f"{_HF}/Comfy-Org/z_image_turbo",
        files=(
            ModelFile(f"{_HF}/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
                      "diffusion_models/z_image_turbo_int8_convrot.safetensors", 6_201_001_296,
                      "be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635"),
            ModelFile(f"{_HF}/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
                      "text_encoders/qwen_3_4b_fp8_mixed.safetensors", 5_631_994_051,
                      "72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15"),
            ModelFile(f"{_HF}/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
                      "vae/ae.safetensors", 335_304_388,
                      "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38"),
        ),
        minimum_vram_gb=8,
        speed_note="about 50 s per image",
    ),
    CatalogModel(
        model_id="concept-qwen-image-2512",
        label="Qwen Image 2512 (best concept quality)",
        role="concept",
        description="Higher fidelity concepts at a much higher cost: about ten minutes per image and a 30 GB download.",
        license_name="Apache-2.0 (upstream model card)",
        license_url=f"{_HF}/Comfy-Org/Qwen-Image_ComfyUI",
        files=(
            ModelFile(f"{_HF}/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors",
                      "diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors", 20_430_679_144,
                      "5dc80554d5d83390046a2f4a94ece06afb7700bf7b0aaf8bde9769793875876b"),
            ModelFile(f"{_HF}/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                      "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", 9_384_670_680,
                      "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4"),
            ModelFile(f"{_HF}/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
                      "vae/qwen_image_vae.safetensors", 253_806_246,
                      "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
        ),
        minimum_vram_gb=24,
        speed_note="about 10 min per image",
    ),
    CatalogModel(
        model_id="concept-dreamshaper-xl-turbo",
        label="DreamShaper XL v2 Turbo (SDXL)",
        role="concept",
        description="The default SDXL checkpoint for generating concept images.",
        license_name="CreativeML Open RAIL++-M",
        license_url=f"{_HF}/Lykon/dreamshaper-xl-v2-turbo",
        needs_acceptance=True,
        files=(
            ModelFile(f"{_HF}/Lykon/dreamshaper-xl-v2-turbo/resolve/main/DreamShaperXL_Turbo_v2.safetensors",
                      "checkpoints/dreamshaper_xl_v2_turbo.safetensors", 6_939_220_250,
                      "4726d3bab1876f5c23734c871c47901fde305115e15fbfa3f33354ac45b11c67"),
        ),
        minimum_vram_gb=8,
    ),
    CatalogModel(
        model_id="surface-sdxl-base",
        label="SDXL 1.0 base (surface painting)",
        role="surface",
        description="Paints the model's surface from the approved concept (stage D8) and is the fastest concept backend.",
        license_name="CreativeML Open RAIL++-M",
        license_url=f"{_HF}/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
        needs_acceptance=True,
        files=(
            ModelFile(f"{_HF}/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
                      "checkpoints/sd_xl_base_1.0.safetensors", 6_938_078_334,
                      "31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b"),
        ),
        minimum_vram_gb=8,
    ),
    CatalogModel(
        model_id="surface-depth-controlnet",
        label="Depth ControlNet for SDXL (surface painting)",
        role="surface",
        description="Keeps the painted surface locked to the mesh's true depth. Stage D8 cannot run without it.",
        license_name="Apache-2.0",
        license_url=f"{_HF}/xinsir/controlnet-depth-sdxl-1.0",
        files=(
            # Upstream names the file diffusion_pytorch_model.safetensors; the pipeline asks ComfyUI for this name.
            ModelFile(f"{_HF}/xinsir/controlnet-depth-sdxl-1.0/resolve/main/diffusion_pytorch_model.safetensors",
                      "controlnet/controlnet_depth_sdxl_xinsir.safetensors", 2_502_139_104,
                      "ea3770af4c33ea8ba8dccc0106ec5d5c5c6e504eb382119a3ccac3c9d973d344"),
        ),
        minimum_vram_gb=8,
    ),
    CatalogModel(
        model_id="geometry-hunyuan3d-2",
        label="Hunyuan3D-2 (image to 3D)",
        role="geometry",
        description="Turns the approved concept into a 3D mesh. Runs natively in ComfyUI and fits an 8 GB card.",
        license_name="Tencent Hunyuan 3D 2.0 Community License (not available in the EU, UK or South Korea)",
        license_url=f"{_HF}/tencent/Hunyuan3D-2/blob/main/LICENSE",
        needs_acceptance=True,
        files=(
            ModelFile(f"{_HF}/Comfy-Org/hunyuan3D_2.0_repackaged/resolve/main/split_files/hunyuan3d-dit-v2_fp16.safetensors",
                      "checkpoints/hunyuan3d-dit-v2_fp16.safetensors", 4_928_151_562,
                      "360bc281fc956d4acac0c3d36d5ec0ebf8cdddbf4b8892e894d12419388d479b"),
        ),
        minimum_vram_gb=8,
    ),
)

# Pinned portable Blender 4.5 LTS (the version the pipeline's scripts were qualified on). The Windows digest matches
# the archive verified independently on 25 November 2026; the Linux digest is the one the official mirror publishes.
_BLENDER_MIRROR = "https://ftp.nluug.nl/pub/graphics/blender/release/Blender4.5"
TOOLS: tuple[CatalogModel, ...] = (
    CatalogModel(
        model_id="tool-blender-4-5-linux", label="Blender 4.5 LTS (portable)", role="tool",
        description="Cleans, rigs and renders the mesh. A pinned portable copy, not your system Blender.",
        license_name="GPL-3.0", license_url="https://www.blender.org/about/license/", platforms=("linux",),
        files=(ModelFile(f"{_BLENDER_MIRROR}/blender-4.5.17-linux-x64.tar.xz", "blender-4.5.17-linux-x64.tar.xz",
                         377_826_816, "b7d09d1aa7c346fed1e56390e815dbf1589d47324734fbad9e2007fe75ca0b8d", extract="tar.xz"),),
    ),
    CatalogModel(
        model_id="tool-blender-4-5-windows", label="Blender 4.5 LTS (portable)", role="tool",
        description="Cleans, rigs and renders the mesh. A pinned portable copy, not your system Blender.",
        license_name="GPL-3.0", license_url="https://www.blender.org/about/license/", platforms=("windows",),
        files=(ModelFile(f"{_BLENDER_MIRROR}/blender-4.5.17-windows-x64.zip", "blender-4.5.17-windows-x64.zip",
                         398_351_060, "282b9bfc14065d6341c0d70d83992f80bde09d99e0099bff260c94bbec93803d", extract="zip"),),
    ),
)

_BY_ID = {item.model_id: item for item in (*CATALOG, *TOOLS)}


def catalog_model(model_id: str) -> CatalogModel:
    try:
        return _BY_ID[model_id]
    except KeyError as exc:
        raise ValueError(f"unknown model: {model_id}") from exc


def recommended_models(vram_gb: float | None) -> list[str]:
    """What a first-time user should tick: the fast path. Qwen Image 2512 is offered but never pre-ticked (30 GB)."""
    reviewer, concept = ("reviewer-qwen3-vl-4b", "concept-dreamshaper-xl-turbo") if vram_gb and vram_gb <= 8.5 else (
        "reviewer-qwen3-5-9b", "concept-z-image-turbo",
    )
    return [reviewer, concept, "surface-sdxl-base", "surface-depth-controlnet",
            "geometry-hunyuan3d-2"]


def models_root() -> Path:
    override = os.environ.get("TEXT2MODEL_FORGE_COMFY_MODELS", "").strip()
    if override:
        return Path(override).expanduser()
    checkout = source_checkout_root()
    base = checkout if checkout is not None else Path.cwd()
    # The Windows portable build nests ComfyUI one level deeper than the clone the Linux and macOS launcher makes. Looking
    # in the Linux place, D8 could never find the painting models, and Set up downloaded where ComfyUI does not read.
    portable = base / "runtime" / "ComfyUI_windows_portable" / "ComfyUI" / "models"
    if sys.platform == "win32" and portable.is_dir():
        return portable
    return base / "runtime" / "ComfyUI" / "models"


def tools_root() -> Path:
    checkout = source_checkout_root()
    return (checkout if checkout is not None else Path.cwd()) / "runtime" / "tools"


def file_is_present(item: ModelFile, root: Path, *, verify: bool = False) -> bool:
    target = root / item.destination
    if not target.is_file() or target.stat().st_size != item.size:
        return False
    return (not verify) or _sha256(target) == item.sha256


def _sha256(path: Path, on_bytes: Callable[[int], None] | None = None) -> str:
    return _digest(path, "sha256", on_bytes)


def _digest(path: Path, kind: str, on_bytes: Callable[[int], None] | None = None) -> str:
    digest = hashlib.new(kind, usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            if on_bytes:
                on_bytes(len(chunk))
    return digest.hexdigest()


def installed_status(model: CatalogModel, *, root: Path | None = None, ollama_models: set[str] | None = None) -> dict[str, Any]:
    root = root or (tools_root() if model.role == "tool" else models_root())
    missing = [item for item in model.files if not file_is_present(item, root)]
    ollama_ok = model.ollama_model is None or (ollama_models is not None and model.ollama_model in ollama_models)
    return {
        "model_id": model.model_id,
        "installed": not missing and ollama_ok,
        "missing_bytes": sum(item.size for item in missing) + (0 if ollama_ok else model.ollama_size),
        "total_bytes": model.total_bytes,
    }


@dataclass
class FileProgress:
    name: str
    size: int
    done: int = 0
    state: str = "waiting"  # waiting | downloading | verifying | done | failed | skipped
    speed: float = 0.0
    error: str = ""


@dataclass
class InstallState:
    state: str = "idle"  # idle | running | done | failed | cancelled
    selection: list[str] = field(default_factory=list)
    files: list[FileProgress] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""

    def snapshot(self) -> dict[str, Any]:
        total = sum(item.size for item in self.files)
        done = sum(item.size if item.state in {"done", "skipped"} else item.done for item in self.files)
        elapsed = max(0.001, (self.finished_at or time.time()) - self.started_at) if self.started_at else 0.0
        speed = sum(item.speed for item in self.files if item.state == "downloading")
        remaining = max(0, total - done)
        return {
            "state": self.state,
            "selection": self.selection,
            "total_bytes": total,
            "done_bytes": done,
            "fraction": round(done / total, 4) if total else 0.0,
            "speed_bytes_per_second": speed,
            "eta_seconds": round(remaining / speed) if speed > 1 else None,
            "elapsed_seconds": round(elapsed),
            "files": [item.__dict__ for item in self.files],
            "log": self.log[-12:],
            "error": self.error,
        }


class DownloadError(RuntimeError):
    pass


class Cancelled(Exception):
    pass


def download_verified(
    url: str,
    destination: Path,
    *,
    size: int,
    sha256: str | None = None,
    md5: str | None = None,
    progress: FileProgress,
    cancel: threading.Event,
    client: httpx.Client | None = None,
    attempts: int = 4,
) -> None:
    """Fetch ``url`` into ``destination``, resuming a partial file, and move it into place only if its digest matches.

    A short or corrupted file is deleted rather than left where something might load it as a model. Whoever publishes no
    SHA-256 may publish an MD5, which finds a broken download as well. With neither only the size is checked, and the
    caller has to write that down.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    own_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, read=120), headers={"User-Agent": "text2model-forge"})
    try:
        last_error = ""
        for attempt in range(1, attempts + 1):
            have = partial.stat().st_size if partial.is_file() else 0
            if have > size:
                partial.unlink()
                have = 0
            progress.state, progress.done, progress.error = "downloading", have, ""
            started, started_at_bytes = time.monotonic(), have
            try:
                if have < size:
                    headers = {"Range": f"bytes={have}-"} if have else {}
                    with client.stream("GET", url, headers=headers) as response:
                        if response.status_code == 416:
                            have = 0
                            partial.unlink(missing_ok=True)
                            raise DownloadError("the server rejected the resume point; starting over")
                        if response.status_code not in (200, 206):
                            raise DownloadError(f"HTTP {response.status_code} from {response.url.host}")
                        if response.status_code == 200 and have:
                            have, started_at_bytes = 0, 0  # the server ignored Range: start the file over
                            partial.unlink(missing_ok=True)
                            progress.done = 0
                        with partial.open("ab" if have else "wb") as stream:
                            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                                if cancel.is_set():
                                    raise Cancelled()
                                stream.write(chunk)
                                progress.done += len(chunk)
                                lapse = max(0.001, time.monotonic() - started)
                                progress.speed = (progress.done - started_at_bytes) / lapse
                if partial.stat().st_size != size:
                    raise DownloadError(f"received {partial.stat().st_size:,} bytes, expected {size:,}")
                progress.state, progress.speed = "verifying", 0.0
                if (sha256 and _sha256(partial) != sha256) or (md5 and _digest(partial, "md5") != md5):
                    partial.unlink(missing_ok=True)
                    raise DownloadError(f"the downloaded file does not match its pinned {'SHA-256' if sha256 else 'MD5'} and was deleted")
                os.replace(partial, destination)
                progress.state, progress.done = "done", size
                return
            except Cancelled:
                raise
            except (httpx.HTTPError, DownloadError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if "does not match" in last_error:
                    break  # re-downloading the same bytes from the same place will not change the answer
                time.sleep(min(2.0 * attempt, 8.0))
        progress.state, progress.error = "failed", last_error
        raise DownloadError(last_error)
    finally:
        if own_client:
            client.close()


def extract_archive(archive: Path, destination: Path, kind: str) -> None:
    """Unpack a tool archive beside its final home and swap it in; refuses entries that would escape the folder."""
    staging = destination.with_name(destination.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    root = staging.resolve()
    if kind == "zip":
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if root not in (staging / name).resolve().parents and (staging / name).resolve() != root:
                    raise DownloadError(f"unsafe path in archive: {name}")
            bundle.extractall(staging)
    else:
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                if root not in (staging / member.name).resolve().parents and (staging / member.name).resolve() != root:
                    raise DownloadError(f"unsafe path in archive: {member.name}")
            bundle.extractall(staging, filter="data")
    inner = [entry for entry in staging.iterdir() if entry.is_dir()]
    source = inner[0] if len(inner) == 1 and not any(entry.is_file() for entry in staging.iterdir()) else staging
    shutil.rmtree(destination, ignore_errors=True)
    shutil.move(str(source), str(destination))
    shutil.rmtree(staging, ignore_errors=True)


class ModelInstaller:
    """One background installation at a time, observable from any request thread."""

    def __init__(self, *, root: Path | None = None, tools: Path | None = None, ollama_url: str = "http://127.0.0.1:11434",
                 client: httpx.Client | None = None) -> None:
        self.root = root or models_root()
        self.tools = tools or tools_root()
        self.ollama_url = ollama_url.rstrip("/").removesuffix("/v1")
        self._client = client
        self._lock = threading.Lock()
        self._state = InstallState()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    # -- queries -----------------------------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._state.snapshot()

    def ollama_models(self) -> set[str] | None:
        try:
            response = (self._client or httpx).get(f"{self.ollama_url}/api/tags", timeout=2)
            return {item["name"] for item in response.json().get("models", [])}
        except Exception:
            return None

    def overview(self, platform: str) -> list[dict[str, Any]]:
        names = self.ollama_models()
        rows = []
        for model in (*CATALOG, *TOOLS):
            if platform not in model.platforms:
                continue
            rows.append(
                {
                    **installed_status(model, root=self.tools if model.role == "tool" else self.root, ollama_models=names),
                    "label": model.label,
                    "role": model.role,
                    "description": model.description,
                    "license_name": model.license_name,
                    "license_url": model.license_url,
                    "needs_acceptance": model.needs_acceptance,
                    "minimum_vram_gb": model.minimum_vram_gb,
                    "speed_note": model.speed_note,
                    "reviewer_server_reachable": names is not None if model.ollama_model else None,
                }
            )
        return rows

    # -- control -----------------------------------------------------------------------------------------------

    def start(self, model_ids: list[str], *, accepted: set[str]) -> None:
        models = [catalog_model(item) for item in dict.fromkeys(model_ids)]
        refused = [item.label for item in models if item.needs_acceptance and item.model_id not in accepted]
        if refused:
            raise ValueError("accept the terms of " + ", ".join(refused) + " before downloading")
        with self._lock:
            if self._state.state == "running":
                raise ValueError("an installation is already running")
            files = [
                FileProgress(name=f"{model.label}: {Path(item.destination).name}", size=item.size)
                for model in models
                for item in model.files
            ] + [FileProgress(name=f"{model.label}: pulling {model.ollama_model}", size=model.ollama_size) for model in models if model.ollama_model]
            self._state = InstallState(state="running", selection=[m.model_id for m in models], files=files, started_at=time.time())
            self._cancel = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(models,), name="model-installer", daemon=True)
            self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def wait(self, timeout: float = 30) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- work --------------------------------------------------------------------------------------------------

    def _log(self, text: str) -> None:
        with self._lock:
            self._state.log.append(text)

    def _run(self, models: list[CatalogModel]) -> None:
        try:
            index = 0
            for model in models:
                root = self.tools if model.role == "tool" else self.root
                for item in model.files:
                    progress = self._state.files[index]
                    index += 1
                    if file_is_present(item, root):
                        progress.state, progress.done = "skipped", item.size
                        self._log(f"{progress.name}: already installed")
                        continue
                    self._log(f"{progress.name}: downloading {item.size / GB:.2f} GB")
                    download_verified(
                        item.url, root / item.destination, size=item.size, sha256=item.sha256,
                        progress=progress, cancel=self._cancel, client=self._client,
                    )
                    if item.extract:
                        target = root / item.destination.removesuffix(".tar.xz").removesuffix(".zip")
                        self._log(f"{progress.name}: unpacking")
                        extract_archive(root / item.destination, target, item.extract)
                    self._log(f"{progress.name}: verified")
            for model in models:
                if model.ollama_model:
                    progress = self._state.files[index]
                    index += 1
                    self._pull(model, progress)
            with self._lock:
                self._state.state, self._state.finished_at = "done", time.time()
        except Cancelled:
            with self._lock:
                self._state.state, self._state.finished_at = "cancelled", time.time()
                self._state.log.append("cancelled; partial files are kept so a later install resumes")
        except Exception as exc:
            with self._lock:
                self._state.state, self._state.finished_at = "failed", time.time()
                self._state.error = f"{type(exc).__name__}: {exc}"

    def _pull(self, model: CatalogModel, progress: FileProgress) -> None:
        names = self.ollama_models()
        if names is None:
            progress.state = "failed"
            progress.error = "Ollama is not running"
            raise DownloadError(
                "Ollama is not running, so the reviewer model cannot be pulled. Start it (ollama serve) or install it from "
                "https://ollama.com/download, then try again."
            )
        if model.ollama_model in names:
            progress.state, progress.done = "skipped", progress.size
            return
        progress.state = "downloading"
        started = time.monotonic()
        client = self._client or httpx.Client(timeout=httpx.Timeout(30, read=None))
        try:
            with client.stream("POST", f"{self.ollama_url}/api/pull", json={"model": model.ollama_model, "stream": True}) as response:
                response.raise_for_status()
                best = 0
                for line in response.iter_lines():
                    if self._cancel.is_set():
                        raise Cancelled()
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise DownloadError(f"Ollama: {event['error']}")
                    if event.get("total"):
                        # Ollama reports each layer separately; show the furthest one rather than a bar that jumps back.
                        best = max(best, int(event.get("completed", 0)))
                        progress.size = max(progress.size, int(event["total"]))
                        progress.done = min(best, progress.size)
                        progress.speed = progress.done / max(0.001, time.monotonic() - started)
        except httpx.HTTPError as exc:
            progress.state, progress.error = "failed", f"{type(exc).__name__}: {exc}"
            raise DownloadError(f"could not pull {model.ollama_model}: {exc}") from exc
        finally:
            if self._client is None:
                client.close()
        progress.state, progress.done, progress.speed = "done", progress.size, 0.0
        self._log(f"{progress.name}: ready")

    def remove(self, model_id: str) -> int:
        """Delete a model's files (never the reviewer, which belongs to Ollama). Returns bytes freed."""
        model = catalog_model(model_id)
        if self._state.state == "running":
            raise ValueError("wait for the running installation to finish")
        root = self.tools if model.role == "tool" else self.root
        freed = 0
        for item in model.files:
            for path in (root / item.destination, root / (item.destination + ".partial")):
                if path.is_file():
                    freed += path.stat().st_size
                    path.unlink()
            if item.extract:
                shutil.rmtree(root / item.destination.removesuffix(".tar.xz").removesuffix(".zip"), ignore_errors=True)
        return freed
