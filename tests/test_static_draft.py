"""A plain-language request for static geometry must survive model and GLB export."""

import pytest
from pydantic import ValidationError

from text2model_forge.asset_language import cli
from text2model_forge.asset_language.blockout import BoxDesign, StaticBoxDesign, preview, static_request
from text2model_forge.asset_language.syntax import read
from text2model_forge.asset_language.timing import _unpack_glb
from text2model_forge.cli import main


DESIGN = dict(
    asset="container", kind="hinged_box", width_m=1.2, height_m=0.6, depth_m=0.7, thickness_m=0.05,
    base_color="#2456A2", lid_color="#feffd0",
)
OPEN = [{"action": "open", "seconds": 1, "words": "open"}]


@pytest.mark.parametrize("request_text", [
    "A static object.",
    "Non-animated, please.",
    "A lidless storage block",
    "Without any movement",
    "No animation.",
    "Don't animate this.",
    "I don't want any movement.",
    "It must not move.",
    "Do not include a lid.",
    "Make a box without a lid.",
    "No moving parts, please.",
    "Make it static. Do not open the lid.",
])
def test_static_beats_an_invented_model_action(request_text):
    program = BoxDesign(**DESIGN, actions=OPEN).program(request_text)
    assert program.phases == []
    assert all(p.kind in {"static", "rigid_mounted"} for p in program.parts)
    assert "animations" not in _unpack_glb(preview(program)[0])[0]


@pytest.mark.parametrize("request_text", [
    "Do not make it static.",
    "Don’t make it static. Open and close the lid.",
    "Not a static object.",
    "Avoid a non-animated prop.",
    "A stationary base with an animated lid.",
    "Static base. Open the lid.",
    "Do not move the base, only open the lid.",
    "Make an opening chest.",
    "No static poses. Open and close it.",
])
def test_does_not_suppress_requested_motion(request_text):
    assert not static_request(request_text)
    program = BoxDesign(**DESIGN, actions=OPEN).program(request_text)
    assert program.parts[1].kind == "rigid_jointed"
    assert _unpack_glb(preview(program)[0])[0]["animations"]


@pytest.mark.parametrize(("options", "request_text", "has_lid"), [
    (["--blockout"], "A blue storage box. No lid and no movement.", False),
    (["--static"], "A shipping carton.", False),
    (["--blockout", "--static"], "A box with a pale lid.", True),
])
def test_static_cli_uses_a_geometry_only_schema(tmp_path, monkeypatch, options, request_text, has_lid):
    class Local:
        def request(self, *, response_model, **kwargs):
            assert response_model is StaticBoxDesign
            assert "actions" not in response_model.model_json_schema()["properties"]
            with pytest.raises(ValidationError):
                response_model(**DESIGN, actions=OPEN)
            return response_model(**DESIGN)

    monkeypatch.setattr(cli, "_model", lambda: (Local(), "fixture"))
    source, output = tmp_path / "static.json", tmp_path / "static.glb"
    assert main(["program", "draft", *options, request_text, "--out", str(source)]) == 0
    doc = read(source)
    assert doc.parts[0].box.size == (1.2, 0.6, 0.7)
    assert doc.parts[0].paint == "#2456A2"
    assert doc.parts[0].shape == ("open box" if has_lid or "No lid" in request_text else "box")
    assert [p.kind for p in doc.parts] == (["static", "rigid_mounted"] if has_lid else ["static"])
    assert main(["program", "preview", str(source), "--out", str(output)]) == 0
    gltf, _ = _unpack_glb(output.read_bytes())
    assert len(gltf["nodes"]) == len(doc.parts)
    assert "animations" not in gltf


def test_static_preserves_unsupported_and_rejects_wrong_backend(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="choose a static box"):
        StaticBoxDesign(**{**DESIGN, "kind": "unsupported"}).program("A static sphere")
    monkeypatch.setattr(cli, "_model", lambda: pytest.fail("should not load a model"))
    source = tmp_path / "static.json"
    assert main(["program", "draft", "--armour", "--static", "A box", "--out", str(source)]) == 2
    assert not source.exists()
