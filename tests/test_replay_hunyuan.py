import json
import sys
from types import SimpleNamespace

from scripts import replay_hunyuan


def test_replay_records_each_step_and_stops_after_failure(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    calls = []

    class FakeComfy:
        def __init__(self, url):
            pass

        def upload_image(self, name, data):
            assert name.startswith("replay-")
            return name

        def generate(self, *, workflow, destination, timeout_seconds):
            calls.append(workflow["6"]["inputs"]["steps"])
            if len(calls) == 2:
                raise TimeoutError("generation timed out")
            mesh = destination / "asset.glb"
            mesh.write_bytes(b"mesh")
            return [mesh]

    monkeypatch.setattr(replay_hunyuan, "ComfyClient", FakeComfy)
    monkeypatch.setattr(replay_hunyuan, "snapshot", lambda run: {})
    monkeypatch.setattr(replay_hunyuan, "measure", lambda mesh: SimpleNamespace(to_dict=lambda: {"supports": 3}))
    monkeypatch.setattr(sys, "argv", ["replay_hunyuan", "--image", str(image), "--out", str(tmp_path / "out")])
    assert replay_hunyuan.main() == 1
    rows = [json.loads(line) for line in (tmp_path / "out" / "results.jsonl").read_text().splitlines()]
    assert calls == [20, 10]
    assert [row["status"] for row in rows] == ["completed", "error"]
    assert rows[0]["measurements"]["supports"] == 3
