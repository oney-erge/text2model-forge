"""The robed rig needs no network or GPU in CI."""

from pathlib import Path

import numpy as np
import pytest

from text2model_forge.asset_language import robed
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import parse, parse_patch
from text2model_forge.asset_language.timing import _accessor, _unpack_glb

SOURCE = (
    Path(__file__).resolve().parents[1] / "examples/asset-language/robed/mage.forge"
).read_text()


@pytest.mark.parametrize(
    "old,new",
    [
        ("hand_right", "forearm_left"),
        ("crystal", "flail"),
        ("walk body", "jump body"),
        ("#135060", "teal"),
    ],
)
def test_unsupported_request_rejected_before_asset_access(tmp_path, old, new):
    with pytest.raises(ValueError):
        robed.build(parse(SOURCE.replace(old, new)), tmp_path)


def test_unverified_head_refused(tmp_path):
    (tmp_path / "base.obj").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="Unexpected MakeHuman"):
        robed.build(parse(SOURCE), tmp_path)


def test_program_rebuilds_and_checks_rigid_attachment(monkeypatch, tmp_path):
    # The full preview consumes a pinned CC0 head. Exercise the rig with a triangle offline.
    monkeypatch.setattr(
        robed,
        "_head_geometry",
        lambda _: (
            np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0]]),
            np.array([[0, 1, 2]]),
        ),
    )
    p = parse(SOURCE)
    data, report = robed.build(p, tmp_path)
    doc, buf = _unpack_glb(data)
    ids = {node["name"]: i for i, node in enumerate(doc["nodes"])}
    assert ids["staff"] in doc["nodes"][ids["hand_right"]]["children"]
    assert ids["cape"] in doc["scenes"][0]["nodes"]
    assert len(doc["skins"][0]["joints"]) == 7
    assert report["intervals"][0]["end_z"] == pytest.approx(0.792)
    tracks = doc["animations"][0]
    for c in tracks["channels"]:
        assert c["target"]["node"] != ids["staff"]
        sampler = tracks["samplers"][c["sampler"]]
        assert len(_accessor(doc, buf, sampler["input"], "SCALAR")) == 121
    patch = parse_patch(f"from {p.revision}\npaint cape #A52334")
    edited, _ = robed.build(apply(p, patch), tmp_path)
    other, blob = _unpack_glb(edited)
    assert buf == blob
    assert [
        m["name"] for m, n in zip(doc["materials"], other["materials"]) if m != n
    ] == ["cloth"]


def test_walk_stance_and_staff_axis():
    for t in np.linspace(0, 1, 121):
        p = robed._pose(t, 4, 0, {"staff", "cape"})
        pitch = sum(
            2 * np.arcsin(p[name + "_right", "rotation"][0])
            for name in ("arm", "forearm", "hand")
        )
        assert abs(pitch) < 1e-8
        hips = p["body", "translation"]
        floor = []
        for side in ("left", "right"):
            hip, knee = [
                2 * np.arcsin(p[name + "_" + side, "rotation"][0])
                for name in ("thigh", "shin")
            ]
            floor.append(
                hips[1] - robed.ANKLE - robed.LEG * (np.cos(hip) + np.cos(hip + knee))
            )
        assert min(floor) == pytest.approx(0, abs=1e-6)
