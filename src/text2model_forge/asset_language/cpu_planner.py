"""One private, CPU-only draft using a local llama.cpp executable and GGUF weights."""
from __future__ import annotations

import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import time

import httpx

from ..localdeploy import LocalDeployStructuredClient
from .performance import propose_performance


def _environment(key: str) -> dict[str, str]:
    # Ignore inherited remote model IDs, server options and accelerator settings.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    env.update(LLAMA_API_KEY=key, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1",
               HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", GGML_VK_VISIBLE_DEVICES="-1")
    return env


def _command(exe: str, gguf: Path, alias: str, port: int) -> list[str]:
    return [
        exe, "--offline", "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        "--model", str(gguf), "--alias", alias, "--device", "none", "--gpu-layers", "0",
        "--no-op-offload", "--fit", "off", "--no-repack", "--threads", "4",
        "--threads-batch", "4", "--parallel", "1", "--ctx-size", "4096", "--batch-size", "256",
        "--ubatch-size", "128", "--cache-ram", "0", "--reasoning", "off",
    ]


def _wait_for_model(client, process, alias, log):
    until = time.monotonic() + 60
    while time.monotonic() < until:
        if process.poll() is not None:
            log.seek(0)
            detail = log.read().decode(errors="replace").strip().splitlines()
            raise ValueError("CPU llama-server failed to start. " + (detail[-1] if detail else "Check the model."))
        try:
            result = client.get("/v1/models", timeout=2)
        except (httpx.ConnectError, httpx.TimeoutException):
            pass
        else:
            if result.status_code == 200 and any(row.get("id") == alias for row in result.json()["data"]):
                return
            if result.status_code != 503:
                raise ValueError("Unexpected local server. The request was not sent.")
        time.sleep(.2)
    raise ValueError("CPU llama-server did not load the model in 60 seconds.")


def propose_cpu(text: str, gguf: Path, server: Path | None = None) -> dict:
    """Never use another running service if this worker fails."""
    if not text.strip() or len(text) > 4096:
        raise ValueError("supply a nonempty request up to 4096 characters")
    binary = shutil.which(str(server.resolve()) if server else "llama-server")
    if not binary:
        raise ValueError("provide a local llama.cpp binary with --llama-server")
    gguf = gguf.resolve(strict=True)
    with gguf.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("expected local GGUF weights")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    key, alias = secrets.token_urlsafe(32), "motion-" + secrets.token_hex(8)
    with tempfile.TemporaryFile() as log, httpx.Client(
        base_url=f"http://127.0.0.1:{port}", headers={"Authorization": "Bearer " + key},
        trust_env=False, follow_redirects=False, timeout=180,
    ) as loopback:
        process = subprocess.Popen(_command(binary, gguf, alias, port), env=_environment(key),
                                   stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            _wait_for_model(loopback, process, alias, log)

            def send(payload):
                if process.poll() is not None:
                    raise ValueError("CPU llama-server stopped before the draft finished.")
                response = loopback.post("/v1/chat/completions", json=dict(payload, model=alias))
                response.raise_for_status()
                return response.json()

            client = LocalDeployStructuredClient(sender=send, reasoning_effort=None)
            return propose_performance(text, lambda: (client, gguf.name))
        except httpx.HTTPError as exc:
            raise ValueError(f"CPU planning failed. {exc}") from exc
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
