"""Make Blender draw on the GPU inside WSL.

WSL exposes the GPU to OpenGL through Mesa's d3d12 driver, which Mesa does not pick for headless drawing by itself:
every review render then runs in software. On a clean WSL container a 512 px EEVEE render took 13 s in software and
0.4 s on the GPU, and software rendering was most of a 26-minute run.
"""
from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

WSL_LIBRARIES = "/usr/lib/wsl/lib"


def wsl_gpu_drawing_environment(environment: Mapping[str, str], *, root: Path = Path("/")) -> dict[str, str]:
    """The variables to add for GPU drawing; empty outside WSL with a GPU. A value already set is kept."""
    if not sys.platform.startswith("linux"):
        return {}
    libraries = root / WSL_LIBRARIES.lstrip("/")
    if not (root / "dev/dxg").exists() or not any(libraries.glob("libd3d12*.so")):
        return {}
    additions: dict[str, str] = {}
    if "GALLIUM_DRIVER" not in environment:
        additions["GALLIUM_DRIVER"] = "d3d12"
        additions.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", environment.get("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA"))
    search = environment.get("LD_LIBRARY_PATH", "")
    if WSL_LIBRARIES not in search.split(":"):
        additions["LD_LIBRARY_PATH"] = f"{WSL_LIBRARIES}:{search}" if search else WSL_LIBRARIES
    return additions
