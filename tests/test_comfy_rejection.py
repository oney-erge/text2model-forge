"""ComfyUI says why it refuses a workflow; the client must pass that on.

A fresh install that lacked the depth ControlNet failed stage D8 with "HTTP Error 400: Bad Request" and nothing
else, which reads as a broken ComfyUI. ComfyUI's 400 body names the missing file.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from text2model_forge.sprites.comfy import ComfyClient
from text2model_forge.sprites.core import ForgeError
from text2model_forge.studio_comfy import StudioComfyClient, StudioComfyError

# The shape ComfyUI returns for a workflow that names a model it does not have.
MISSING_CONTROLNET = {
    "error": {
        "type": "prompt_outputs_failed_validation",
        "message": "Prompt outputs failed validation",
        "details": "",
        "extra_info": {},
    },
    "node_errors": {
        "7": {
            "errors": [
                {
                    "type": "value_not_in_list",
                    "message": "Value not in list",
                    "details": "control_net_name: 'controlnet_depth_sdxl_xinsir.safetensors' not in []",
                    "extra_info": {},
                }
            ],
            "dependent_outputs": ["9"],
            "class_type": "ControlNetLoader",
        }
    },
}


def _serve(status: int, body: bytes):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server API
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _submit_to(status: int, body: bytes) -> ForgeError:
    server = _serve(status, body)
    try:
        with pytest.raises(ForgeError) as caught:
            ComfyClient(f"http://127.0.0.1:{server.server_port}").submit({"1": {"class_type": "X", "inputs": {}}})
        return caught.value
    finally:
        server.shutdown()
        server.server_close()


def test_a_refused_workflow_names_the_missing_model() -> None:
    error = _submit_to(400, json.dumps(MISSING_CONTROLNET).encode())
    text = str(error)
    assert "HTTP Error 400" in text
    assert "ControlNetLoader" in text
    assert "controlnet_depth_sdxl_xinsir.safetensors" in text


def test_a_refusal_that_is_not_json_still_shows_what_came_back() -> None:
    assert "upstream gateway says no" in str(_submit_to(400, b"upstream gateway says no"))


def test_a_refusal_with_no_body_is_unchanged() -> None:
    text = str(_submit_to(400, b""))
    assert text.endswith("HTTP Error 400: Bad Request")


@pytest.mark.parametrize("running", [True, False])
def test_a_job_that_timed_out_is_taken_back(monkeypatch, tmp_path, running):
    """Left in the queue it kept the card busy, and the next jobs timed out behind it."""
    asked = []

    def answer(self, path, payload=None):
        asked.append((path, payload))
        if path == "/prompt":
            return {"prompt_id": "mine"}
        if path == "/queue" and payload is None:
            mine, other = [7, "mine", {}, {}, []], [3, "other", {}, {}, []]
            return {"queue_running": [mine if running else other], "queue_pending": [] if running else [mine]}
        return {}

    monkeypatch.setattr(StudioComfyClient, "_json", answer)
    with pytest.raises(StudioComfyError, match="timed out"):
        StudioComfyClient("http://127.0.0.1:8188").generate(workflow={}, destination=tmp_path, timeout_seconds=0)
    assert asked[-1] == (("/interrupt", {"prompt_id": "mine"}) if running else ("/queue", {"delete": ["mine"]}))


def test_a_slow_answer_while_a_model_loads_does_not_end_the_job(tmp_path):
    """One drawing of a gate wall was lost because a single status answer took longer than the request timeout."""

    class Answer:
        def __init__(self, body: bytes) -> None:
            self.read = lambda: body

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            pass

    done = {"job": {"status": {"completed": True}, "outputs": {"9": {"images": [{"filename": "wall.png"}]}}}}
    answers = [{"prompt_id": "job"}, TimeoutError("timed out"), {}, done]

    class Opener:
        def open(self, request, timeout):
            if "/view" in getattr(request, "full_url", request):
                return Answer(b"picture")
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return Answer(json.dumps(answer).encode())

    client = StudioComfyClient("http://127.0.0.1:8188", opener=Opener())
    assert client.generate(workflow={}, destination=tmp_path)[0].read_bytes() == b"picture"
    assert not answers
