"""Compile Forge programs from the local character viewer. No run store or file writes."""

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from text2model_forge.asset_language.biped import preview
from text2model_forge.asset_language.syntax import parse


def compile_edit(payload, live=False):
    if not isinstance(payload, dict) or not isinstance(payload.get("source"), str):
        raise TypeError("Expected a Forge program")
    program = parse(payload["source"])
    request = payload.get("request", "")
    if not isinstance(request, str) or len(request) > 400:
        raise ValueError("Use a single instruction up to 400 characters")
    if request.strip():
        if not live:
            raise ValueError("The local model is disabled")
        from text2model_forge.asset_language.armour_design import ask_kit
        from text2model_forge.asset_language.biped import _validate
        from text2model_forge.asset_language.cli import _model
        from text2model_forge.asset_language.program import apply

        _validate(program)
        program = apply(program, ask_kit(program, request, *_model()))
    data, report = preview(program)
    return {
        "program": program.model_dump(mode="json"),
        "report": report,
        "glb": base64.b64encode(data).decode("ascii"),
    }


def server(page, port=8767, live=False):
    mode = b"live" if live else b"offline"
    html = page.replace(
        b'<html lang="en">', b'<html lang="en" data-compiler="' + mode + b'">', 1
    )
    if html == page:
        raise ValueError(
            "Expected the HTML built by examples/asset-language/review/build.cjs"
        )

    class Editor(BaseHTTPRequestHandler):
        timeout = 10

        def reply(self, status, value):
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                ("text/html" if isinstance(value, bytes) else "application/json")
                + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") != address or self.path != "/":
                return self.reply(404, {})
            self.reply(200, html)

        def do_POST(self):
            if (
                self.path != "/compile"
                or self.headers.get("Host") != address
                or self.headers.get("Origin") != "http://" + address
                or self.headers.get_content_type() != "application/json"
                or "Transfer-Encoding" in self.headers
            ):
                return self.reply(403, {})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32768:
                    return self.reply(413, {"error": "Expected a program under 32 KiB"})
                result = compile_edit(json.loads(self.rfile.read(length)), live)
            except (ValueError, TypeError, RecursionError) as error:
                return self.reply(422, {"error": str(error)[:400]})
            except (OSError, RuntimeError):
                return self.reply(
                    500, {"error": "Compile failed. Check the program or local model."}
                )
            self.reply(200, result)

    httpd = HTTPServer(("127.0.0.1", port), Editor)
    address = "127.0.0.1:" + str(httpd.server_port)
    return httpd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow edit requests to the configured loopback model",
    )
    args = parser.parse_args()
    with server(args.html.read_bytes(), args.port, args.live) as httpd:
        print(
            f"Edit at http://127.0.0.1:{httpd.server_port}/  (Ctrl+C to stop)",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
