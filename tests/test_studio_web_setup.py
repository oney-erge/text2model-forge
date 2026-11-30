"""Studio's first-run setup page and the progress API behind it, over real HTTP with a fake origin."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest

import text2model_forge.model_installer as mi
from test_model_installer import DIGEST, PAYLOAD, server
from text2model_forge.model_installer import CatalogModel, ModelFile, ModelInstaller
from text2model_forge.studio_web import build_server


@pytest.fixture
def small_catalog(monkeypatch):
    models = (
        CatalogModel(model_id="free", label="Free model", role="concept", description="A free model.", license_name="Apache-2.0", license_url="https://example.test/l",
                     files=(ModelFile("https://origin.example/m.bin", "checkpoints/free.bin", len(PAYLOAD), DIGEST),)),
        CatalogModel(model_id="gated", label="Gated model", role="surface", description="Needs terms.", license_name="Special", license_url="https://example.test/g",
                     needs_acceptance=True, files=(ModelFile("https://origin.example/m.bin", "checkpoints/gated.bin", len(PAYLOAD), DIGEST),)),
    )
    monkeypatch.setattr(mi, "CATALOG", models)
    monkeypatch.setattr(mi, "_BY_ID", {item.model_id: item for item in models})
    monkeypatch.setattr("text2model_forge.studio_web.recommended_models", lambda vram: ["free"])
    return models


@pytest.fixture
def installer(tmp_path: Path, small_catalog) -> ModelInstaller:
    client, _ = server(ollama={"have": []})
    return ModelInstaller(root=tmp_path / "models", tools=tmp_path / "tools", client=client)


@pytest.fixture
def studio(tmp_path: Path, installer: ModelInstaller):
    running = build_server(tmp_path / "ws", port=0, installer_factory=lambda: installer)
    thread = threading.Thread(target=running.server.serve_forever, daemon=True)
    thread.start()
    try:
        yield running
    finally:
        running.server.shutdown()
        running.server.server_close()
        running.coordinator.close()
        thread.join(timeout=5)


def get(studio, path: str):
    try:
        with urllib.request.urlopen(studio.url + path, timeout=10) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def post(studio, path: str, pairs: list[tuple[str, str]]):
    request = urllib.request.Request(studio.url + path, data=urllib.parse.urlencode(pairs).encode(), method="POST")

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=10) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def token(studio) -> str:
    _, page = get(studio, "/setup")
    marker = 'name=csrf value="'
    start = page.index(marker) + len(marker)
    return page[start : page.index('"', start)]


def test_the_setup_page_shows_every_model_its_size_terms_and_a_tick_for_the_recommended_ones(studio) -> None:
    status, page = get(studio, "/setup")
    assert status == 200
    assert "AI setup" in page and "Free model" in page and "Gated model" in page
    assert 'name=models value="free" checked' in page  # the recommended model is pre-ticked
    assert 'name=models value="gated">' in page  # a model that is not recommended is not
    assert "I accept the terms" in page and "example.test/g" in page  # gated terms need an explicit tick
    assert "static/setup.js" in page and "install-progress" in page


def test_the_models_api_reports_what_is_installed_and_the_recommendation(studio, installer) -> None:
    status, body = get(studio, "/api/setup/models")
    data = json.loads(body)
    assert status == 200 and data["recommended"] == ["free"]
    rows = {row["model_id"]: row for row in data["models"]}
    assert rows["free"]["installed"] is False and rows["gated"]["needs_acceptance"] is True
    assert get(studio, "/api/setup/progress") == (200, json.dumps(installer.snapshot()))


def test_installing_needs_the_csrf_token_a_selection_and_acceptance_of_any_gated_terms(studio, installer) -> None:
    assert post(studio, "/setup/install", [("csrf", "forged"), ("models", "free")])[0] == 400
    status, body = post(studio, "/setup/install", [("csrf", token(studio))])
    assert status == 400 and "tick at least one model" in body
    status, body = post(studio, "/setup/install", [("csrf", token(studio)), ("models", "gated")])
    assert status == 400 and "accept the terms of Gated model" in body
    assert installer.snapshot()["state"] == "idle"


def test_a_selected_model_downloads_and_the_page_then_shows_it_installed(studio, installer, tmp_path: Path) -> None:
    status, _ = post(studio, "/setup/install", [("csrf", token(studio)), ("models", "free"), ("models", "gated"), ("accept", "gated")])
    assert status == 303
    installer.wait(30)
    progress = json.loads(get(studio, "/api/setup/progress")[1])
    assert progress["state"] == "done" and progress["fraction"] == 1.0
    assert (tmp_path / "models" / "checkpoints" / "free.bin").read_bytes() == PAYLOAD
    _, page = get(studio, "/setup")
    assert page.count("Installed") >= 2 and "Remove" in page

    status, _ = post(studio, "/setup/remove", [("csrf", token(studio)), ("model_id", "free")])
    assert status == 303 and not (tmp_path / "models" / "checkpoints" / "free.bin").exists()
    assert post(studio, "/setup/remove", [("csrf", token(studio)), ("model_id", "nope")])[0] == 400


def test_the_header_script_shows_a_running_download_on_every_page(studio) -> None:
    _, script = get(studio, "/static/active-runs.js")
    assert "/api/setup/progress" in script and "Downloading models" in script
    _, setup_script = get(studio, "/static/setup.js")
    assert "verifying checksum" in setup_script and "left" in setup_script


class _FormOwners(HTMLParser):
    """Which form each control submits to, the way a browser decides it: its ``form`` attribute, else the form it is
    inside. Nested forms are recorded, because a browser drops the inner tag and its end tag closes the outer one."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[dict[str, str]] = []
        self.forms: dict[str, str] = {}
        self.controls: list[tuple[str, str, str | None]] = []
        self.nested = 0

    def handle_starttag(self, tag, attrs):
        a = {key: value or "" for key, value in attrs}
        if tag == "form":
            self.nested += 1 if self.open else 0
            self.open.append(a)
            if a.get("id"):
                self.forms[a["id"]] = a.get("action", "")
        elif tag in {"input", "button"}:
            action = a.get("formaction") or (
                self.forms.get(a["form"]) if "form" in a else (self.open[-1].get("action") if self.open else None)
            )
            self.controls.append((tag, a.get("name") or a.get("value") or a.get("id", ""), action))

    def handle_endtag(self, tag):
        if tag == "form" and self.open:
            self.open.pop()


def test_install_remove_and_cancel_each_submit_to_their_own_route(studio, installer) -> None:
    """With any model installed, its Remove form was nested inside the install form: Remove started a download and
    the Download button belonged to no form, so clicking it did nothing."""
    installed = installer.root / "checkpoints" / "free.bin"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(PAYLOAD)
    status, page = get(studio, "/setup")
    parser = _FormOwners()
    parser.feed(page)
    assert status == 200 and parser.nested == 0
    owners = {name: action for _, name, action in parser.controls}
    assert owners["models"] == "/setup/install" and owners["accept"] == "/setup/install"
    assert owners["model_id"] == "/setup/remove"
    buttons = [action for tag, _, action in parser.controls if tag == "button"]
    assert buttons == ["/setup/reviewer", "/setup/remove", "/setup/install", "/setup/cancel"]
    assert "Selected: 0.0 GB" in page  # the only recommended model is already installed
