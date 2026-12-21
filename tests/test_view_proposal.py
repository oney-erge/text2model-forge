"""Bind local camera proposals to their exact source cutouts."""
import json

import pytest
from PIL import Image

from text2model_forge.asset_language.reference_review import _extra_views
from text2model_forge.asset_language.view_proposal import propose_view
from text2model_forge.hashing import sha256_bytes
from text2model_forge.cli import main


def construction(root):
    image = Image.new("RGBA", (64, 100))
    image.paste((95, 43, 19, 255), (18, 8, 39, 93))
    image.save(root / "construction.png")
    front = (root / "construction.png").read_bytes()
    (root / "construction.json").write_text(json.dumps(dict(
        status="needs_review", image_sha256=sha256_bytes(front), backdrop="green",
    )))
    return front


def test_profile_proposal_is_loopback_and_hash_bound(tmp_path):
    front = construction(tmp_path)
    target = tmp_path / "proposal"
    assert main(["program", "propose-view", str(tmp_path), "--view", "right", "--dry-run",
                 "--comfy-url", "http://127.0.0.1:8197", "--out", str(target)]) == 0
    receipt = json.loads((target / "view.json").read_bytes())
    assert receipt["source_sha256"] == sha256_bytes(front)
    assert receipt["status"] == "dry_run"
    assert not receipt["visual_approval"] and receipt["evidence"] == "generated"
    assert receipt["workflow"]["8"]["inputs"]["image1"] == ["7", 0]
    assert not (target / "view.png").exists()
    with pytest.raises(ValueError, match="loopback"):
        propose_view(tmp_path, target, view="back", comfy_url="https://example.org", dry_run=True)
    (tmp_path / "construction.png").write_bytes(front+b"modified")
    with pytest.raises(ValueError, match="matching"):
        propose_view(tmp_path, target, view="back", comfy_url="http://localhost", dry_run=True)


def test_generated_view_cannot_relabel_its_origin_or_follow_a_changed_front(tmp_path, monkeypatch):
    from text2model_forge.asset_language import view_proposal
    front = construction(tmp_path)
    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def upload_image(self, name, data):
            assert name == sha256_bytes(data) + ".png"
            return "text2model_studio/" + name

        def generate(self, *, workflow, destination, timeout_seconds):
            destination.mkdir()
            image = Image.new("RGB", (128, 192), "#00ff00")
            image.paste((150, 63, 42), (25, 12, 99, 179))
            image.save(destination / "raw.png")
            return [destination / "raw.png"]

    monkeypatch.setattr(view_proposal, "StudioComfyClient", Client)
    target = tmp_path / "new"
    record = propose_view(tmp_path, target, view="right", comfy_url="http://localhost")
    path = target / "view.png"
    assert record["status"] == "needs_review"
    views, hashes = _extra_views(front, {"right": path}, None, "generated")
    assert set(views) == {"right", "front"}
    assert hashes["right"] == sha256_bytes(path.read_bytes())
    for payload, camera, origin in [(front, "left", "generated"), (front, "right", "reference"),
                                     (front+b"extra", "right", "generated")]:
        with pytest.raises(ValueError, match="does not match"):
            _extra_views(payload, {camera: path}, None, origin)
    path.write_bytes(front)
    with pytest.raises(ValueError, match="does not match"):
        _extra_views(front, {"right": path}, None, "generated")
