"""The model downloader: resume, verify, refuse, cancel, pull the reviewer, and unpack a tool safely."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
import zipfile
from pathlib import Path

import httpx
import pytest

import text2model_forge.model_installer as mi
from text2model_forge.model_installer import (
    CATALOG,
    TOOLS,
    CatalogModel,
    Cancelled,
    DownloadError,
    FileProgress,
    ModelFile,
    ModelInstaller,
    catalog_model,
    download_verified,
    extract_archive,
    file_is_present,
    installed_status,
    recommended_models,
)

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB of known bytes
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


def server(payload: bytes = PAYLOAD, *, honor_range: bool = True, fail_first: int = 0, ollama: dict | None = None):
    """A fake origin: serves one file (with Range support) plus a tiny Ollama API."""
    state = {"failures": fail_first, "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append((request.method, request.url.path, request.headers.get("range")))
        if request.url.path == "/api/tags":
            names = (ollama or {}).get("have", [])
            return httpx.Response(200, json={"models": [{"name": name} for name in names]})
        if request.url.path == "/api/pull":
            lines = [
                {"status": "pulling manifest"},
                {"status": "pulling a", "total": 1000, "completed": 400},
                {"status": "pulling a", "total": 1000, "completed": 1000},
                {"status": "pulling b", "total": 200, "completed": 50},  # a smaller layer must not move the bar back
                {"status": "success"},
            ]
            if (ollama or {}).get("error"):
                lines = [{"error": ollama["error"]}]
            return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines).encode())
        if state["failures"] > 0:
            state["failures"] -= 1
            return httpx.Response(503)
        header = request.headers.get("range")
        if header and honor_range:
            start = int(header.removeprefix("bytes=").split("-")[0])
            return httpx.Response(206, content=payload[start:], headers={"Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}"})
        return httpx.Response(200, content=payload)

    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True), state


def fetch(tmp_path: Path, client, *, sha=DIGEST, size=len(PAYLOAD), cancel=None, name="m.bin"):
    progress = FileProgress(name=name, size=size)
    download_verified(
        "https://origin.example/m.bin", tmp_path / "out" / name, size=size, sha256=sha, progress=progress,
        cancel=cancel or threading.Event(), client=client,
    )
    return progress


def test_a_download_is_verified_and_moved_into_place(tmp_path: Path) -> None:
    client, _ = server()
    progress = fetch(tmp_path, client)
    assert progress.state == "done" and progress.done == len(PAYLOAD)
    assert (tmp_path / "out" / "m.bin").read_bytes() == PAYLOAD
    assert not (tmp_path / "out" / "m.bin.partial").exists()


def test_an_interrupted_download_resumes_from_the_partial_file(tmp_path: Path) -> None:
    client, state = server()
    partial = tmp_path / "out" / "m.bin.partial"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(PAYLOAD[:300_000])
    progress = fetch(tmp_path, client)
    assert progress.state == "done" and (tmp_path / "out" / "m.bin").read_bytes() == PAYLOAD
    assert ("GET", "/m.bin", "bytes=300000-") in state["requests"]  # only the rest was requested


def test_a_server_that_ignores_range_restarts_the_file_rather_than_corrupting_it(tmp_path: Path) -> None:
    client, _ = server(honor_range=False)
    partial = tmp_path / "out" / "m.bin.partial"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(PAYLOAD[:1000])
    fetch(tmp_path, client)
    assert (tmp_path / "out" / "m.bin").read_bytes() == PAYLOAD


def test_a_file_that_does_not_match_its_pinned_digest_is_deleted_and_never_installed(tmp_path: Path) -> None:
    client, _ = server()
    with pytest.raises(DownloadError, match="does not match its pinned SHA-256"):
        fetch(tmp_path, client, sha="0" * 64)
    assert not (tmp_path / "out" / "m.bin").exists() and not (tmp_path / "out" / "m.bin.partial").exists()


def test_transient_server_errors_are_retried(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mi.time, "sleep", lambda seconds: None)
    client, state = server(fail_first=2)
    progress = fetch(tmp_path, client)
    assert progress.state == "done" and len([r for r in state["requests"] if r[1] == "/m.bin"]) == 3


def test_persistent_failure_reports_the_reason(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mi.time, "sleep", lambda seconds: None)
    client, _ = server(fail_first=99)
    with pytest.raises(DownloadError, match="HTTP 503"):
        fetch(tmp_path, client)


def test_cancelling_keeps_the_partial_file_so_a_later_install_resumes(tmp_path: Path) -> None:
    client, _ = server()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        fetch(tmp_path, client, cancel=cancel)
    assert not (tmp_path / "out" / "m.bin").exists()


def test_presence_checks_size_and_optionally_the_hash(tmp_path: Path) -> None:
    item = ModelFile("https://x/m.bin", "m.bin", len(PAYLOAD), DIGEST)
    assert not file_is_present(item, tmp_path)
    (tmp_path / "m.bin").write_bytes(PAYLOAD)
    assert file_is_present(item, tmp_path) and file_is_present(item, tmp_path, verify=True)
    (tmp_path / "m.bin").write_bytes(PAYLOAD[:-1] + b"X")
    assert file_is_present(item, tmp_path) and not file_is_present(item, tmp_path, verify=True)
    (tmp_path / "m.bin").write_bytes(b"short")
    assert not file_is_present(item, tmp_path)


@pytest.fixture
def small_catalog(monkeypatch):
    models = (
        CatalogModel(model_id="free", label="Free model", role="concept", description="d", license_name="Apache-2.0", license_url="u",
                     files=(ModelFile("https://origin.example/m.bin", "checkpoints/free.bin", len(PAYLOAD), DIGEST),)),
        CatalogModel(model_id="gated", label="Gated model", role="surface", description="d", license_name="Special", license_url="u",
                     needs_acceptance=True, files=(ModelFile("https://origin.example/m.bin", "checkpoints/gated.bin", len(PAYLOAD), DIGEST),)),
        CatalogModel(model_id="reviewer", label="Reviewer", role="reviewer", description="d", license_name="Apache-2.0", license_url="u",
                     ollama_model="tiny:1b", ollama_size=1000),
    )
    monkeypatch.setattr(mi, "CATALOG", models)
    monkeypatch.setattr(mi, "_BY_ID", {item.model_id: item for item in models})
    return models


def finish(installer: ModelInstaller) -> dict:
    installer.wait(30)
    return installer.snapshot()


def test_the_installer_downloads_selected_models_and_reports_progress(tmp_path: Path, small_catalog) -> None:
    client, _ = server(ollama={"have": []})
    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)
    installer.start(["free", "reviewer"], accepted=set())
    snapshot = finish(installer)
    assert snapshot["state"] == "done" and snapshot["fraction"] == 1.0
    assert (tmp_path / "models" / "checkpoints" / "free.bin").read_bytes() == PAYLOAD
    states = {item["name"]: item["state"] for item in snapshot["files"]}
    assert set(states.values()) == {"done"} and any("pulling tiny:1b" in name for name in states)
    assert snapshot["total_bytes"] == len(PAYLOAD) + 1000  # the pull's largest layer total, not a guess
    assert any("verified" in line for line in snapshot["log"])


def test_terms_must_be_accepted_before_anything_is_downloaded(tmp_path: Path, small_catalog) -> None:
    client, state = server()
    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)
    with pytest.raises(ValueError, match="accept the terms of Gated model"):
        installer.start(["gated"], accepted=set())
    assert state["requests"] == [] and installer.snapshot()["state"] == "idle"
    installer.start(["gated"], accepted={"gated"})
    assert finish(installer)["state"] == "done"


def test_already_installed_files_are_skipped(tmp_path: Path, small_catalog) -> None:
    client, state = server()
    (tmp_path / "models" / "checkpoints").mkdir(parents=True)
    (tmp_path / "models" / "checkpoints" / "free.bin").write_bytes(PAYLOAD)
    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)
    installer.start(["free"], accepted=set())
    snapshot = finish(installer)
    assert snapshot["files"][0]["state"] == "skipped" and state["requests"] == []
    assert installed_status(small_catalog[0], root=tmp_path / "models")["installed"] is True


def test_a_reviewer_server_that_is_not_running_is_explained_not_hidden(tmp_path: Path, small_catalog) -> None:
    def refuse(request):
        raise httpx.ConnectError("refused")

    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=httpx.Client(transport=httpx.MockTransport(refuse)))
    installer.start(["reviewer"], accepted=set())
    snapshot = finish(installer)
    assert snapshot["state"] == "failed" and "Ollama is not running" in snapshot["error"] and "ollama serve" in snapshot["error"]


def test_an_ollama_error_stops_the_install_with_its_message(tmp_path: Path, small_catalog) -> None:
    client, _ = server(ollama={"have": [], "error": "pull model manifest: file does not exist"})
    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)
    installer.start(["reviewer"], accepted=set())
    snapshot = finish(installer)
    assert snapshot["state"] == "failed" and "file does not exist" in snapshot["error"]


def test_removing_a_model_frees_its_files(tmp_path: Path, small_catalog) -> None:
    client, _ = server()
    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)
    installer.start(["free"], accepted=set())
    finish(installer)
    assert installer.remove("free") == len(PAYLOAD)
    assert not (tmp_path / "models" / "checkpoints" / "free.bin").exists()
    with pytest.raises(ValueError, match="unknown model"):
        installer.remove("nope")


def test_the_overview_marks_what_is_installed_and_what_needs_terms(tmp_path: Path, small_catalog) -> None:
    client, _ = server(ollama={"have": ["tiny:1b"]})
    (tmp_path / "models" / "checkpoints").mkdir(parents=True)
    (tmp_path / "models" / "checkpoints" / "free.bin").write_bytes(PAYLOAD)
    installer = ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)
    rows = {row["model_id"]: row for row in installer.overview("linux")}
    assert rows["free"]["installed"] and rows["reviewer"]["installed"] and not rows["gated"]["installed"]
    assert rows["gated"]["needs_acceptance"] and rows["gated"]["missing_bytes"] == len(PAYLOAD)


def test_archives_cannot_write_outside_their_folder(tmp_path: Path) -> None:
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as bundle:
        bundle.writestr("../escaped.txt", "x")
    with pytest.raises(DownloadError, match="unsafe path"):
        extract_archive(evil, tmp_path / "tool", "zip")
    assert not (tmp_path / "escaped.txt").exists()

    good = tmp_path / "good.tar.xz"
    with tarfile.open(good, "w:xz") as bundle:
        data = b"#!/bin/sh\n"
        info = tarfile.TarInfo("blender-4.5.17-linux-x64/blender")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
    extract_archive(good, tmp_path / "tool2", "tar.xz")
    assert (tmp_path / "tool2" / "blender").read_bytes() == b"#!/bin/sh\n"  # the single top-level folder is flattened


def test_the_real_catalog_is_consistent() -> None:
    ids = [item.model_id for item in (*CATALOG, *TOOLS)]
    assert len(ids) == len(set(ids))
    for item in (*CATALOG, *TOOLS):
        for file in item.files:
            assert len(file.sha256) == 64 and set(file.sha256) <= set("0123456789abcdef"), file.destination
            assert file.size > 0 and file.url.startswith("https://"), file.destination
    # The two models whose licences the launchers also gate must be gated here too.
    assert catalog_model("surface-sdxl-base").needs_acceptance and catalog_model("geometry-hunyuan3d-2").needs_acceptance
    assert "concept-qwen-image-2512" not in recommended_models(32)  # 30 GB: offered, never pre-ticked
    assert catalog_model("reviewer-qwen3-vl-8b").ollama_model == "qwen3-vl:8b-instruct"
    large = catalog_model("reviewer-qwen3-6-27b")
    assert large.ollama_model == "qwen3.6:27b" and large.minimum_vram_gb >= 24
    assert "reviewer-qwen3-6-27b" not in recommended_models(32)  # offered, never pre-ticked: 17 GB
    assert catalog_model("concept-z-image-turbo").total_bytes == 6_201_001_296 + 5_631_994_051 + 335_304_388
    # D8 loads this ControlNet by name; the installer, the launchers and the pipeline must agree on it.
    from text2model_forge.sprites.overpaint import DEPTH_CONTROLNET

    controlnet = catalog_model("surface-depth-controlnet")
    assert controlnet.files[0].destination == f"controlnet/{DEPTH_CONTROLNET}" and not controlnet.needs_acceptance
    assert "surface-depth-controlnet" in recommended_models(8)
    root = Path(__file__).resolve().parents[1]
    for launcher in ("text2model-forge.sh", "text2model-forge.ps1"):
        text = (root / launcher).read_text(encoding="utf-8")
        assert controlnet.files[0].url in text and DEPTH_CONTROLNET in text, launcher
    # The pinned Blender digests are the same ones the launchers pin.
    launcher = (Path(__file__).resolve().parents[1] / "text2model-forge.sh").read_text(encoding="utf-8")
    assert catalog_model("tool-blender-4-5-linux").files[0].sha256 in launcher
