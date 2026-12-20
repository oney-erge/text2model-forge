"""Tiny meshes exercise the same parser, GLB writer, grip split and walk as the local fixtures."""

import json

import numpy as np
import pytest

from scripts.hybrid_equipment.build import EXAMPLES, Fixture, assemble, build, intent
from scripts.hybrid_equipment.geometry import Mesh, reached, read_mesh
from scripts.hybrid_equipment.motion import pose, skeleton, stride, tracks, weights
from scripts.hybrid_equipment.propose import suggest
from text2model_forge.asset_language.program import apply
from text2model_forge.asset_language.syntax import parse_patch, read
from text2model_forge.asset_language.timing import _unpack_glb


def fixtures():
    bodies, inventory = {}, {}
    for name, binding in json.loads((EXAMPLES / "bindings.json").read_text()).items():
        source = read(EXAMPLES / f"{name}.forge")
        positions = np.array([[0, 0.1, 0], [0.1, 0, 0], [0, 0, 0]])
        mesh = Mesh(
            positions,
            np.tile([0, 0, 1], (3, 1)),
            positions[:, :2],
            np.array([[0, 1, 2]]),
        )
        textures = {"baseColorTexture": ("image/png", source.reference_sha256.encode())}
        item = intent(source)
        fixture = Fixture(source, binding, mesh, mesh, textures, {})
        bodies[name] = inventory[item.shape, item.paint] = fixture
    return bodies, inventory


@pytest.mark.parametrize(("name", "swap"), [("mage", "axe"), ("warrior", "staff")])
def test_equipment_edit_preserves_animated_body_and_socket(name, swap):
    bodies, inventory = fixtures()
    base = bodies[name].source
    patch = parse_patch((EXAMPLES / f"{name}-{swap}.edit").read_text())
    changed = apply(base, patch)
    _, first = assemble(base, bodies, inventory)
    glb, second = assemble(changed, bodies, inventory)
    assert first["body_buffer_sha256"] == second["body_buffer_sha256"]
    assert first["weapon_source"] != second["weapon_source"]
    doc, _ = _unpack_glb(glb)
    ids = {node["name"]: i for i, node in enumerate(doc["nodes"])}
    weapon = doc["nodes"][ids["weapon"]]
    assert ids["weapon"] in doc["nodes"][ids["hand_right"]]["children"]
    assert "skin" not in weapon and weapon["extras"]["shape"] == swap
    assert doc["nodes"][ids["body"]]["skin"] == 0
    assert doc["animations"][0]["name"] == "walk"
    with pytest.raises(ValueError, match="stale"):
        apply(changed, patch)


def test_split_follows_xyz_over_uv_seams_and_stops_at_grip():
    points = np.array([[i, 0, 0] for i in (0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9)])
    seed = points[:, 0] == 0
    found = reached(points, np.arange(12).reshape(-1, 3), seed, points[:, 0] != 5)
    np.testing.assert_array_equal(found, points[:, 0] <= 4)


def test_bindings_refuse_other_geometry(tmp_path):
    path = tmp_path / "warrior.glb"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_mesh(path, read(EXAMPLES / "warrior.forge").reference_sha256)
    with pytest.raises(ValueError, match="separate output"):
        build(tmp_path, tmp_path)


def test_unknown_equipment_is_never_silently_substituted():
    bodies, inventory = fixtures()
    program = bodies["mage"].source
    change = parse_patch(f"from {program.revision}\nshape weapon hammer")
    with pytest.raises(ValueError, match="Unbound"):
        assemble(apply(program, change), bodies, inventory)


def test_pose_loops_and_grip_is_driven_only_by_hand():
    bodies, _ = fixtures()
    for body in bodies.values():
        f = body.binding
        rig = skeleton(f)
        keys = tracks(rig, f)
        for positions, quaternions in keys.values():
            np.testing.assert_allclose(positions[0], positions[-1], atol=1e-8)
            np.testing.assert_allclose(quaternions[0], quaternions[-1], atol=1e-8)
        arm = "hand_right"
        xyz = np.array([f["grip"]])
        ids, normalized = weights(xyz, f, rig)
        assert list(rig)[ids[0, 0]] == arm
        np.testing.assert_allclose(normalized, [[1.0, 0.0, 0.0, 0.0]])
        assert (
            np.linalg.norm(pose(0, rig, f)[arm][0] - pose(0.5, rig, f)[arm][0]) > 0.05
        )
    assert stride(0) == (1.0, 0.0)
    assert stride(0.55) == (-1.0, 0.0)
    assert stride(0.775)[1] == pytest.approx(1.0)


def pole(grip=True):
    rings = 16
    a = np.arange(rings) * 2 * np.pi / rings
    levels = [
        (-0.5, 0.013),
        (-0.028, 0.013),
        (-0.025, 0.051),
        (0.025, 0.051),
        (0.028, 0.013),
        (0.5, 0.013),
    ]
    if not grip:
        levels = [levels[0], levels[-1]]
    xyz = np.vstack(
        [
            np.c_[
                -0.25 + r * np.sin(a) + (0.03 if r > 0.04 else 0),
                np.full(rings, h),
                0.12 + r * np.cos(a),
            ]
            for h, r in levels
        ]
    )
    xyz = np.vstack((xyz, [0.25, 0, -0.15]))
    i = np.arange((len(levels) - 1) * rings)
    j = np.where(i % rings == rings - 1, i + 1 - rings, i + 1)
    tri = np.vstack([np.c_[i, j, j + rings], np.c_[i, j + rings, i + rings]])
    return Mesh(xyz, np.zeros_like(xyz), np.zeros((len(xyz), 2)), tri)


def test_vertical_grip_needs_an_obstruction_and_requested_side():
    f = pole()
    np.testing.assert_allclose(suggest(f)["grip"], [-0.25, 0, 0.12], atol=0.006)
    with pytest.raises(ValueError):
        suggest(f, "left")
    with pytest.raises(ValueError):
        suggest(pole(False))
