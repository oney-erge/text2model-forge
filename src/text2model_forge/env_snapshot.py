"""What a run ran on, written once to ``<run>/env.json`` so timings from different machines can be compared."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

from .paths import resource_root


def _command(args: list[str]) -> str:
    try:
        completed = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _http_json(url: str) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def _memory_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                        ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.total / 1024**3, 1)
    return None


def snapshot(run: Any) -> dict[str, Any]:
    comfy_url = str(getattr(run, "comfy_url", "") or "").rstrip("/")
    reviewer_url = str(getattr(run, "localdeploy_url", "") or "").rstrip("/")
    reviewer_root = reviewer_url[:-3] if reviewer_url.endswith("/v1") else reviewer_url
    comfy = _http_json(comfy_url + "/system_stats") if comfy_url else None
    tags = _http_json(reviewer_root + "/api/tags") if reviewer_root else None
    model = str(getattr(run, "model", ""))
    reviewer_digest = next(
        (str(item.get("digest", ""))[:12] for item in (tags or {}).get("models", []) if item.get("name") == model), None
    )
    repo = resource_root()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "container": Path("/.dockerenv").exists(),
        "wsl": "microsoft" in platform.release().lower() or Path("/dev/dxg").exists(),
        "gpu_drawing": os.environ.get("GALLIUM_DRIVER") or ("native" if sys.platform != "linux" else "default"),
        "gpu": _command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "memory_gb": _memory_gb(),
        "cpu_count": os.cpu_count(),
        "comfyui": {
            "version": ((comfy or {}).get("system") or {}).get("comfyui_version"),
            "argv": ((comfy or {}).get("system") or {}).get("argv"),
        } if comfy else None,
        "reviewer": {"model": model, "digest": reviewer_digest, "url": reviewer_url},
        "git": {
            "commit": _command(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"]) or None,
            "dirty": bool(_command(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"])),
        },
        "settings": {
            "autonomy": getattr(getattr(run, "autonomy", None), "level", None),
            "optimizer": getattr(getattr(run, "optimizer", None), "enabled", None),
            "concept_backend": getattr(run, "concept_backend", None),
            "checkpoint": getattr(run, "checkpoint", None),
            "device_policy": getattr(run, "device_policy", None),
        },
    }


def record_environment(store: Any, run_id: str) -> None:
    """Write ``env.json`` once per run. Never lets a probe failure touch the run."""
    try:
        path = store.run_root(run_id) / "env.json"
        if path.is_file():
            return
        path.write_text(json.dumps(snapshot(store.load(run_id)), indent=2, default=str) + "\n", encoding="utf-8")
    except Exception:
        return
