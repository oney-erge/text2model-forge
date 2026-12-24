"""A stored surface and its edited motions stay independent."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language.flight import _rotations, preview
from text2model_forge.asset_language.program import apply, compile_program
from text2model_forge.asset_language.syntax import parse, parse_patch
from text2model_forge.asset_language.timing import _unpack_glb

SOURCE = Path("examples/asset-language/flight/dragon.forge").read_text()


@pytest.mark.parametrize(
    "changes",
    [
        ("fly body", "walk body"),
        ("part wings skin", "part wings static"),
        ("shoulders membrane", "shoulders feathers"),
        ("land body", "land wings"),
        ("takeoff body 1.4", "takeoff body 0.3"),
    ],
)
def test_unplayable_request_rejected(changes):
    with pytest.raises(ValueError):
        preview(parse(SOURCE.replace(*changes)))


def test_edit_rate_keeps_mesh_and_limits_scope():
    raw, report = preview(parse(SOURCE.split("phase ")[0]))
    assert report["sha256"] == hashlib.sha256(raw).hexdigest()
    rest, blob = _unpack_glb(raw)
    assert "animations" not in rest
    prog = parse(
        SOURCE.replace("part body", f"reference {report['sha256']}\npart body")
    )
    child = apply(prog, parse_patch(f"from {prog.revision}\nrate cruise 0.75"))
    plan = compile_program(child, prog)
    assert "shape/wings" in plan["reuse"]
    assert "timing/cruise" in plan["build"]
    for p, expected in ((prog, 10.0), (child, 11.0)):
        data, receipt = preview(p, raw)
        doc, binary = _unpack_glb(data)
        assert binary[: len(blob)] == blob
        assert receipt["samples"] == int(expected * 60) + 1
        assert receipt["duration_seconds"] == pytest.approx(expected)
        for section in ("materials", "meshes", "skins", "nodes", "images", "textures"):
            assert doc[section] == rest[section]
        assert doc["animations"][0]["extras"]["intervals"] == receipt["intervals"]
    with pytest.raises(ValueError, match="hash"):
        preview(prog, raw[:-1] + b"x")
    repaint = apply(prog, parse_patch(f"from {prog.revision}\npaint wings #A12122"))
    with pytest.raises(ValueError, match="matching parts"):
        preview(repaint, raw)


def test_quaternion_sweep():
    angles = np.linspace(0, 2 * np.pi, 65)
    r = np.array(
        [
            [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
            for t in angles
        ]
    )
    q = _rotations(r)
    np.testing.assert_allclose(q[:, 2], np.sin(angles / 2), atol=1e-12)
    np.testing.assert_allclose(q[:, 3], np.cos(angles / 2), atol=1e-12)


@pytest.mark.parametrize("rate", [1.0, 1.3])
def test_standalone_walk_reuses_the_flight_surface(rate):
    raw, report = preview(parse(SOURCE.split("phase ")[0]))
    program = parse(SOURCE.replace("part body", f"reference {report['sha256']}\npart body"))
    walk = apply(program, parse_patch(
        f'from {program.revision}\nsequence\nphase crossing walk body 2 {rate} "Walk on the ground"'
    ))
    data, receipt = preview(walk, raw)
    doc, binary = _unpack_glb(data)
    original, original_binary = _unpack_glb(raw)
    assert binary[:len(original_binary)] == original_binary
    for section in ("materials", "meshes", "skins", "nodes", "images", "textures"):
        assert doc[section] == original[section]
    assert receipt["sample_rate"] == 180
    assert receipt["samples"] == (361 if rate == 1 else 278)
    assert receipt["forward_m"] == pytest.approx(2.079)
    assert receipt["intervals"][0]["target"] == "body"
    assert receipt["motion_phases"] == compile_program(walk)["motion_phases"]
