"""Exercise the local preview endpoint with the same source as the command line."""

import base64
import json
import runpy
import threading
from http.client import HTTPConnection
from pathlib import Path

from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.syntax import parse

ROOT = Path(__file__).resolve().parents[1]
EDITOR = runpy.run_path(str(ROOT / "scripts/armour_editor.py"))
SOURCE = (ROOT / "examples/asset-language/armour/start.forge").read_text()


def test_model_request_uses_program_and_creates_a_new_preview(monkeypatch):
    class Client:
        def request(self, response_model, **kwargs):
            return response_model(operation="shape weapon mace", value="")

    monkeypatch.setattr(
        "text2model_forge.asset_language.cli._model", lambda: (Client(), "test")
    )
    result = EDITOR["compile_edit"](
        {"source": SOURCE, "request": "Make the sword a mace."}, live=True
    )
    glb, _ = preview(parse(SOURCE.replace(" sword #", " mace #")))
    assert base64.b64decode(result["glb"]) == glb


def test_edit_and_recover():
    with EDITOR["server"](b'<html lang="en">', 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        address = f"127.0.0.1:{server.server_port}"

        def post(source=SOURCE, origin="http://" + address, request=""):
            connection = HTTPConnection(address, timeout=5)
            connection.request(
                "POST",
                "/compile",
                json.dumps({"source": source, "request": request}),
                {"Content-Type": "application/json", "Origin": origin},
            )
            reply = connection.getresponse()
            result = reply.status, json.loads(reply.read())
            connection.close()
            return result

        try:
            assert post(origin="https://example.org")[0] == 403
            assert post(request="Swap the sword for a mace.")[0] == 422
            assert post(SOURCE.replace(" sword #", " flail #"))[0] == 422
            assert post("x" * 40000)[0] == 413
            for source in (
                SOURCE.replace(" sword #", " flamberge #").replace(
                    "#244DC2", "#A134D8"
                ),
                SOURCE,
            ):
                status, result = post(source)
                assert status == 200
                glb, report = preview(parse(source))
                assert base64.b64decode(result["glb"]) == glb
                assert result["report"]["revision"] == report["revision"]
        finally:
            server.shutdown()
            thread.join(timeout=2)
