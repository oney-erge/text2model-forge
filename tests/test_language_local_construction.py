"""Exercise the local-only construction path with no ComfyUI or GPU."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from test_texture_regions import textured_surface
from text2model_forge.asset_language.local_construction import cached_studio_source, generate_construction
from text2model_forge.asset_language.syntax import parse
from text2model_forge.hashing import sha256_bytes, sha256_file, sha256_json
from text2model_forge.studio_comfy import StudioComfyError
from text2model_forge.studio_models import StudioEvidence, StudioRun, StudioStageState

FIXTURES = Path(__file__).parent / "fixtures" / "concepts"
PROGRAM = parse("""
asset 1 guard "A brass automaton carrying a sabre and a shield"
part body skin - - "armoured biped with shield" "green enamel and brass"
part head skin body neck "round face and short spikes" copper
protect head left_eye
protect head right_eye
part cloth cloth body shoulders "tall cape" red
part blade rigid_held body hand_r sabre steel
phase march walk body 2 1 "march in a circle"
""")


def test_single_body_prompt_excludes_attachment_and_motion_words(tmp_path):
    result = generate_construction(PROGRAM, tmp_path / "plan", dry_run=True, seed=7)
    assert result["status"] == "dry_run" and result["image_path"] is None
    assert result["deferred_parts"] == ["cloth", "blade"]
    assert result["backdrop"] == "magenta"
    assert result["program_revision"] == PROGRAM.revision
    assert result["workflow_sha256"] == sha256_json(result["workflow"])
    assert result["workflow"]["7"]["inputs"]["seed"] == 7
    assert result["workflow"]["4"]["inputs"]["text"] == result["prompt"]
    assert not re.search(r"\b(sabre|shield|cape|red|march|steel)\b", result["prompt"], re.I)
    for detail in ("automaton", "spikes", "eyes", "empty open hands", "straight front view"):
        assert detail in result["prompt"].lower()
    assert list((tmp_path / "plan").iterdir()) == [tmp_path / "plan" / "construction.json"]
    with pytest.raises(FileExistsError):
        generate_construction(PROGRAM, tmp_path / "plan", dry_run=True)


def test_hex_colours_are_considered_before_keying_the_body(tmp_path):
    body = parse('asset 1 subject "A guard"\npart root skin - - biped #00dd00')
    assert generate_construction(body, tmp_path / "plan", dry_run=True)["backdrop"] == "magenta"
    all_keys = parse('asset 1 subject "A guard"\npart root skin - - biped "#00dd00 #ff00ff #0000ff"')
    with pytest.raises(ValueError, match="chroma keys"):
        generate_construction(all_keys, tmp_path / "conflict", dry_run=True)


@pytest.mark.parametrize("endpoint", [
    "https://example.test", "http://127.0.0.1@example.test", "http://user@localhost:8188",
    "http://localhost:8188/redirect", "http://localhost.example.test", "file:///tmp/comfy",
])
def test_refuses_remote_or_ambiguous_endpoints_before_writing(tmp_path, endpoint):
    with pytest.raises(ValueError, match="loopback"):
        generate_construction(PROGRAM, tmp_path / "live", comfy_url=endpoint)
    assert not (tmp_path / "live").exists()


@pytest.mark.parametrize("redirect", [False, True])
def test_real_loopback_transport_never_follows_redirects(tmp_path, redirect, monkeypatch):
    calls = []
    png = (FIXTURES / "short_biped_fixture_chroma_v1.png").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["prompt"]["1"]["inputs"]["unet_name"].startswith("z_image_turbo")
            if redirect:
                self.send_response(302)
                self.send_header("Location", "/unexpected")
                self.end_headers()
            else:
                self.reply(b'{"prompt_id":"local"}')

        def do_GET(self):
            calls.append(self.path.split("?")[0])
            history = {"local": {"status": {"completed": True}, "outputs": {
                "9": {"images": [{"filename": "raw.png"}]}
            }}}
            self.reply(json.dumps(history).encode() if self.path == "/history/local" else png)

        def reply(self, body):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    output = tmp_path / "concept"
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://localhost:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            if redirect:
                with pytest.raises(StudioComfyError, match="302"):
                    generate_construction(PROGRAM, output, comfy_url=url)
                assert calls == ["/prompt"]
                assert json.loads((output / "construction.json").read_text())["status"] == "failed"
                return
            result = generate_construction(PROGRAM, output, comfy_url=url)
        finally:
            server.shutdown()
            thread.join()
    assert calls == ["/prompt", "/history/local", "/view"]
    assert result == json.loads((output / "construction.json").read_text())
    assert result["status"] == "needs_review"
    assert result["raw_sha256"] == sha256_bytes(png)
    assert result["image_sha256"] == sha256_file(output / "construction.png")
    assert result["assessment"]["hard_requirements_satisfied"]


def _cached_run(folder, *, backend="z_image_turbo", swap=False):
    d1, d2 = [
        StudioStageState(stage_id=stage, label=stage, gate_required=False, iteration=iteration)
        for stage, iteration in [("D1", 1), ("D2", 2)]
    ]

    def add(stage, name, data, media, **metrics):
        dest = folder / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
        stage.evidence.append(StudioEvidence(
            evidence_id=f"item-{stage.stage_id}-{len(stage.evidence)}", label=name,
            relative_path=name, media_type=media, sha256=sha256_bytes(data), metrics=metrics,
        ))

    flow = {"concept_backend": backend, "effective_positive_prompt": "A biped."}
    concept = (FIXTURES / "short_biped_fixture_chroma_v1.png").read_bytes()
    image = (FIXTURES / "short_biped_fixture_rgba_v1.png").read_bytes()
    a, b = "D1_concept/iteration-01", "D2_geometry/iteration-02"
    add(d1, f"{a}/workflow_profile.json", json.dumps(flow).encode(), "application/json")
    add(d1, f"{a}/candidate-2/asset.png", concept, "image/png", seed=9)
    add(d1, f"{a}/candidate-2/geometry_ready_rgba.png", image, "image/png")
    add(d2, f"{b}/geometry_seed_rgba.png", concept if swap else image, "image/png",
        source_sha256=sha256_bytes(concept), meaningful_alpha=True)
    add(d2, f"{b}/trellis2.4b/trellis2_candidate.glb", textured_surface()[0], "model/gltf-binary")
    record = StudioRun(run_id="cache", description="test", stages=[d1, d2])
    (folder / "run.json").write_text(record.model_dump_json(), encoding="utf-8")


def test_replay_uses_evidence_and_never_selects_an_unrecorded_iteration(tmp_path):
    _cached_run(tmp_path)
    result = cached_studio_source(tmp_path)
    assert result["seed"] == 9 and result["iteration"] == 2 and result["triangles"] == 2
    assert result["image_sha256"] == sha256_file(result["image_path"])
    assert result["source_sha256"] == sha256_file(result["source_path"])
    with pytest.raises(ValueError, match="D2 evidence"):
        cached_studio_source(tmp_path, iteration=1)
    Path(result["source_path"]).write_bytes(b"stale mesh")
    with pytest.raises(ValueError, match="unverified D2"):
        cached_studio_source(tmp_path)


def test_replay_rejects_other_backend_and_mismatched_image(tmp_path):
    _cached_run(tmp_path, backend="external")
    with pytest.raises(ValueError, match="Z-Image Turbo"):
        cached_studio_source(tmp_path)
    _cached_run(tmp_path, swap=True)
    with pytest.raises(ValueError, match="different image"):
        cached_studio_source(tmp_path)


def test_replay_checks_hashes_seen_by_d1_approver(tmp_path):
    _cached_run(tmp_path)
    path = tmp_path / "run.json"
    data = json.loads(path.read_text())
    stage = data["stages"][0]
    stage["state"] = "approved"
    stage["human_decisions"] = [{
        "decision_id": "d1", "decision": "approve", "selected_evidence_id": "item-D1-1",
        "evidence_hashes": {e["evidence_id"]: e["sha256"] for e in stage["evidence"]},
    }]
    path.write_text(json.dumps(data))
    assert cached_studio_source(tmp_path)["seed"] == 9
    stage["human_decisions"][0]["evidence_hashes"]["item-D1-0"] = "a" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="approved"):
        cached_studio_source(tmp_path)
