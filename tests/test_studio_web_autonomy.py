"""Studio's autonomy, reference-image and release surfaces, over real HTTP."""
from __future__ import annotations

import html
import io
import json
import re
from types import SimpleNamespace
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from test_studio import CHAIR_DESCRIPTION
from test_studio_web import _get, _only_run_id, _post, studio  # noqa: F401  (fixture)
from text2model_forge.autonomy import AutonomyPolicy
from text2model_forge.make import DEFAULT_IMAGE_BRIEF
from text2model_forge.studio_web import _completion_words, _policy_overrides


def csrf_token(studio) -> str:
    status, body, _ = _get(studio, "/new")
    assert status == 200
    marker = 'name=csrf value="'
    start = body.index(marker) + len(marker)
    return body[start : body.index('"', start)]


def multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "----t2m" + uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, (filename, data, content_type) in files.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode() + data + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post_multipart(studio, path: str, fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]):
    body, content_type = multipart(fields, files)
    request = urllib.request.Request(studio.url + path, data=body, method="POST", headers={"Content-Type": content_type})

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=15) as response:
            return response.status, response.read().decode("utf-8"), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8"), dict(error.headers)


def png_bytes(color=(110, 70, 35)) -> bytes:
    image = Image.new("RGB", (160, 220), (200, 205, 215))
    ImageDraw.Draw(image).rectangle([40, 30, 120, 190], fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_the_new_project_form_offers_autonomy_ai_corrections_and_a_reference_image(studio) -> None:
    _, body, _ = _get(studio, "/new")
    assert "enctype=multipart/form-data" in body
    assert 'name=source_image type=file' in body
    assert "How often should Studio ask you?" in body and "Autopilot" in body and "Checkpoints" in body
    assert "AI corrections" in body


def test_blank_policy_fields_inherit_the_profile_and_bad_values_are_refused() -> None:
    assert _policy_overrides({}) == {}
    assert _policy_overrides({"autonomy": "3", "optimizer": "off"}) == {"autonomy": {"level": 3}, "optimizer": {"enabled": False}}
    with pytest.raises(ValueError, match="autonomy"):
        _policy_overrides({"autonomy": "7"})
    with pytest.raises(ValueError, match="on or off"):
        _policy_overrides({"optimizer": "maybe"})


def test_a_project_created_with_autonomy_three_records_it_and_shows_it(studio) -> None:
    fields = {"csrf": csrf_token(studio), "description": CHAIR_DESCRIPTION, "profile": "simple", "autonomy": "3", "optimizer": "off"}
    status, _, headers = post_multipart(studio, "/runs", fields, {})
    assert status == 303
    run = studio.store.load(_only_run_id(studio))
    assert run.autonomy.level == 3 and run.optimizer.enabled is False
    _, page, _ = _get(studio, headers["Location"])
    assert "Autonomy 3" in page and "AI corrections off" in page and "/report" in page


def test_a_reference_image_is_validated_stored_in_the_run_and_used_to_start_it(studio) -> None:
    fields = {"csrf": csrf_token(studio), "description": CHAIR_DESCRIPTION, "profile": "simple", "autonomy": "2"}
    status, _, _ = post_multipart(studio, "/runs", fields, {"source_image": ("chair.png", png_bytes(), "image/png")})
    assert status == 303
    run_id = _only_run_id(studio)
    run = studio.store.load(run_id)
    assert run.source_image == "source/reference.png"
    stored = studio.store.run_root(run_id) / run.source_image
    assert stored.read_bytes() == png_bytes()


def test_something_that_is_not_a_picture_is_refused_before_a_run_exists(studio) -> None:
    fields = {"csrf": csrf_token(studio), "description": CHAIR_DESCRIPTION, "profile": "simple"}
    status, body, _ = post_multipart(studio, "/runs", fields, {"source_image": ("chair.png", b"MZ not an image", "image/png")})
    assert status == 400 and "not a readable picture" in body
    assert studio.store.list() == []
    gif = io.BytesIO()
    Image.new("P", (8, 8)).save(gif, format="GIF")
    status, body, _ = post_multipart(studio, "/runs", fields, {"source_image": ("x.gif", gif.getvalue(), "image/gif")})
    assert status == 400 and "PNG, JPEG or WebP" in body
    assert studio.store.list() == []


def test_the_report_route_serves_a_self_contained_page_with_artifact_links(studio) -> None:
    fields = {"csrf": csrf_token(studio), "description": CHAIR_DESCRIPTION, "profile": "simple"}
    post_multipart(studio, "/runs", fields, {})
    run_id = _only_run_id(studio)
    status, body, headers = _get(studio, f"/run/{run_id}/report")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert "<!doctype html>" in body and "D2 · 3D generation" in body
    assert _get(studio, "/run/nope/report")[0] in {400, 404}


def test_confirming_a_release_needs_the_csrf_token_and_an_approved_final_gate(studio) -> None:
    fields = {"csrf": csrf_token(studio), "description": CHAIR_DESCRIPTION, "profile": "simple"}
    post_multipart(studio, "/runs", fields, {})
    run_id = _only_run_id(studio)
    forged = _post(studio, f"/run/{run_id}/confirm-release", {"csrf": "wrong", "confirmed_by": "Mallory"})
    assert forged[0] == 400
    not_ready = _post(studio, f"/run/{run_id}/confirm-release", {"csrf": csrf_token(studio), "confirmed_by": "Ada"})
    assert not_ready[0] == 400 and "final gate is approved" in not_ready[1]
    assert studio.store.load(run_id).release_confirmed_by is None


def test_a_picture_alone_starts_a_project(studio) -> None:
    _, form, _ = _get(studio, "/new")
    assert "A description or reference image is enough" in form
    fields = {"csrf": csrf_token(studio), "description": "", "profile": "simple"}
    status, _, _ = post_multipart(studio, "/runs", fields, {"source_image": ("chair.png", png_bytes(), "image/png")})
    assert status == 303
    run = studio.store.load(_only_run_id(studio))
    assert run.description == DEFAULT_IMAGE_BRIEF and run.source_image == "source/reference.png"


def test_the_retry_after_a_missing_service_keeps_the_picture_and_the_review_choices(studio, monkeypatch) -> None:
    """The retry form carried the text only, so a picture project came back as a text one with default review."""
    missing = [{"name": "Reviewer model", "url": "http://127.0.0.1:11434/v1", "remedy": "ollama serve"}]
    monkeypatch.setattr(type(studio.coordinator), "missing_services", lambda self, settings: missing)
    fields = {"csrf": csrf_token(studio), "description": "", "profile": "simple", "autonomy": "3", "optimizer": "off"}
    status, page, _ = post_multipart(studio, "/runs", fields, {"source_image": ("chair.png", png_bytes(), "image/png")})
    assert status == 200 and "reference picture is kept" in page and studio.store.list() == []

    retry = dict(re.findall(r'<input type=hidden name="?([a-z_]+)"? value="([^"]*)">', page))
    assert retry["autonomy"] == "3" and retry["optimizer"] == "off"
    held = studio.store.workspace / "pending_uploads" / retry["pending_image"]
    assert held.read_bytes() == png_bytes()

    monkeypatch.setattr(type(studio.coordinator), "missing_services", lambda self, settings: [])
    status, _, _ = post_multipart(studio, "/runs", {key: html.unescape(value) for key, value in retry.items()}, {})
    assert status == 303
    run = studio.store.load(_only_run_id(studio))
    assert run.autonomy.level == 3 and run.optimizer.enabled is False and run.description == DEFAULT_IMAGE_BRIEF
    assert (studio.store.run_root(run.run_id) / run.source_image).read_bytes() == png_bytes()
    assert not held.exists()


def test_a_held_picture_name_cannot_reach_other_files(studio) -> None:
    for name in ("../../studio/runs/x/run.json", "0" * 32 + ".exe", "0" * 32 + ".png"):
        fields = {"csrf": csrf_token(studio), "description": CHAIR_DESCRIPTION, "profile": "simple", "pending_image": name}
        status, body, _ = post_multipart(studio, "/runs", fields, {})
        assert status == 400 and "choose it again" in body, name
    assert studio.store.list() == []


def test_an_ai_approved_run_is_not_announced_as_ready() -> None:
    def run(run_id: str, actor: str, attention: bool):
        decision = SimpleNamespace(actor=actor, decision="approve", needs_attention=attention)
        stages = [SimpleNamespace(stage_id="D10", state="approved", human_decisions=[decision])]
        built = SimpleNamespace(run_id=run_id, stages=stages, release_confirmed_by=None, autonomy=AutonomyPolicy())
        built.stage = lambda stage_id: stages[0]
        return built

    _, heading, note = _completion_words(run("asset-1", "ai_judge", True))
    assert "ready" not in heading and "person must confirm" in note and "D10" in note
    assert _completion_words(run("asset-1", "human", False))[1] == "Your validated asset is ready"
    assert "sample" in _completion_words(run("tutorial-1", "human", False))[1].lower()

