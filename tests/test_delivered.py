"""Measuring the delivered file: a skinned, animated GLB posed with numpy, frame by frame."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from text2model_forge.articulation.delivered import (
    Delivered,
    _carried_masks,
    measure,
    rigid_residual,
)


def test_grip_socket_is_measured_without_becoming_a_limb(monkeypatch):
    from types import SimpleNamespace

    names = ["elbow_l", "wrist_l", "hand_l", "grip_socket", "elbow_r", "wrist_r", "hand_r"]
    weights = np.eye(7)[[6, 6, 6, 3, 3, 3, 6]]
    weights[-1, [3, 6]] = [0.2, 0.8]
    sample = SimpleNamespace(names=names, weights=weights, rest=np.zeros((7, 3)),
                             triangles=np.array([[0, 1, 2], [3, 4, 5]]), segments=dict)

    def detect(vertices, faces, body_weights, bones, segments):
        assert "grip_socket" not in bones and np.all(body_weights[:3, bones.index("hand_r")] == 1)
        assert faces.tolist() == [[0, 1, 2]]
        return []

    monkeypatch.setattr("text2model_forge.articulation.delivered.welds.carried_pieces", detect)
    piece, = _carried_masks(sample)
    assert piece["vertices"].tolist() == [3, 4, 5, 6]
    assert piece["kind"] == "held"


def write_glb(path: Path, vertices, triangles, joints, weights, heads, turn_degrees: float = 90.0) -> None:
    """Two joints in a chain along x (the second a child of the first) and one action, "bend", that turns the second about z."""
    vertices = np.asarray(vertices, np.float32)
    triangles = np.asarray(triangles, np.uint32)
    inverse = np.stack([np.eye(4, dtype=np.float32) for _ in heads])
    for j, head in enumerate(heads):
        inverse[j][:3, 3] = -np.asarray(head, np.float32)
    half = np.radians(turn_degrees) / 2
    chunks = [vertices.tobytes(), triangles.tobytes(), np.asarray(joints, np.uint16).tobytes(), np.asarray(weights, np.float32).tobytes(),
              inverse.transpose(0, 2, 1).astype(np.float32).tobytes(), np.array([0.0, 1.0], np.float32).tobytes(),
              np.array([[0, 0, 0, 1], [0, 0, np.sin(half), np.cos(half)]], np.float32).tobytes()]
    views, offset = [], 0
    for chunk in chunks:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(chunk)})
        offset += len(chunk)
    n = len(vertices)
    document = {
        "asset": {"version": "2.0"}, "buffers": [{"byteLength": offset}], "bufferViews": views,
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3"},
                      {"bufferView": 1, "componentType": 5125, "count": int(triangles.size), "type": "SCALAR"},
                      {"bufferView": 2, "componentType": 5123, "count": n, "type": "VEC4"},
                      {"bufferView": 3, "componentType": 5126, "count": n, "type": "VEC4"},
                      {"bufferView": 4, "componentType": 5126, "count": len(heads), "type": "MAT4"},
                      {"bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR"},
                      {"bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC4"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3}, "indices": 1}]}],
        "nodes": [{"name": "body", "mesh": 0, "skin": 0},
                  {"name": "upper", "translation": list(map(float, heads[0])), "children": [2]},
                  {"name": "lower", "translation": list(map(float, np.subtract(heads[1], heads[0])))}],
        "skins": [{"joints": [1, 2], "inverseBindMatrices": 4}],
        "animations": [{"name": "bend", "samplers": [{"input": 5, "output": 6, "interpolation": "LINEAR"}],
                        "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}],
    }
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    binary = b"".join(chunks)
    binary += b"\0" * (-len(binary) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary)) + struct.pack("<I4s", len(text), b"JSON") + text
                     + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def strip(blend: bool):
    """A flat strip along x from 0 to 2, the joint at x = 1. ``blend`` mixes the two joints over the middle, as skin; without
    it each half follows one joint, as two solid pieces."""
    xs = np.linspace(0, 2, 21)
    vertices = np.array([[x, y, 0.0] for x in xs for y in (0.0, 0.2)])
    triangles = []
    for i in range(len(xs) - 1):
        a = 2 * i
        triangles += [[a, a + 1, a + 2], [a + 1, a + 3, a + 2]]
    share = np.clip((vertices[:, 0] - 0.6) / 0.8, 0, 1) if blend else (vertices[:, 0] > 1.0).astype(float)
    weights = np.zeros((len(vertices), 4))
    weights[:, 0], weights[:, 1] = 1 - share, share
    joints = np.tile(np.array([0, 1, 0, 0]), (len(vertices), 1))
    return vertices, triangles, joints, weights


def test_the_frames_are_the_ones_the_file_describes(tmp_path) -> None:
    """Checked against Blender on a delivered dwarf (18 December: every frame's bounds equal to three decimals). Here the
    answer is known: what follows the second joint ends a quarter turn about it."""
    vertices, triangles, joints, weights = strip(blend=False)
    # The first joint sits away from the origin, so a parent applied on the wrong side of its child moves the result.
    write_glb(tmp_path / "strip.glb", vertices, triangles, joints, weights, heads=[(-0.5, 0.3, 0), (1, 0, 0)])
    asset = Delivered(tmp_path / "strip.glb")
    assert asset.names == ["upper", "lower"] and asset.actions == ["bend"]
    frames = asset.frames("bend", 5)
    assert np.allclose(frames[0], asset.rest, atol=1e-6)
    lower = asset.rest[:, 0] > 1.0
    turned = np.column_stack([1.0 - asset.rest[lower, 1], asset.rest[lower, 0] - 1.0, asset.rest[lower, 2]])   # about (1, 0, 0)
    assert np.allclose(frames[-1][lower], turned, atol=1e-5)
    assert np.allclose(frames[-1][~lower], asset.rest[~lower], atol=1e-6)
    halfway = frames[2][lower] - np.array([1.0, 0, 0])                                                          # an eighth turn
    angle = np.degrees(np.arctan2(halfway[-1, 1], halfway[-1, 0])) - np.degrees(np.arctan2(asset.rest[lower][-1, 1], asset.rest[lower][-1, 0] - 1.0))
    assert abs(angle - 45.0) < 1.5


def test_corners_at_one_place_are_one_vertex_and_the_two_sides_of_a_cut_stay_two(tmp_path) -> None:
    """An exporter writes a vertex once per face corner (the dwarf: 202,498 for 67,528 faces), which leaves no connected
    surface to find a piece on. A weld cut's copies share a place and differ in weights; joining them would weld it back."""
    vertices, triangles, joints, weights = strip(blend=False)
    corners = np.asarray(triangles).ravel()
    write_glb(tmp_path / "corners.glb", vertices[corners], np.arange(len(corners)).reshape(-1, 3), joints[corners], weights[corners],
              heads=[(0, 0, 0), (1, 0, 0)])
    asset = Delivered(tmp_path / "corners.glb")
    assert len(asset.rest) == len(vertices) and len(asset.triangles) == len(triangles)
    cut = np.concatenate([vertices, vertices[20:22]])                    # the two vertices at x = 1, once more for the other side
    cut_weights = np.concatenate([weights, [[0, 1, 0, 0], [0, 1, 0, 0]]])
    cut_joints = np.concatenate([joints, joints[:2]])
    write_glb(tmp_path / "cut.glb", cut, triangles, cut_joints, cut_weights, heads=[(0, 0, 0), (1, 0, 0)])
    assert len(Delivered(tmp_path / "cut.glb").rest) == len(vertices) + 2


def test_a_solid_piece_reads_zero_and_blended_skin_reads_as_bent(tmp_path) -> None:
    vertices, triangles, joints, weights = strip(blend=False)
    write_glb(tmp_path / "solid.glb", vertices, triangles, joints, weights, heads=[(0, 0, 0), (1, 0, 0)])
    solid = Delivered(tmp_path / "solid.glb")
    lower = solid.rest[:, 0] > 1.0
    assert max(rigid_residual(solid.rest[lower], frame[lower]) for frame in solid.frames("bend", 9)) < 1e-6
    vertices, triangles, joints, weights = strip(blend=True)
    write_glb(tmp_path / "skin.glb", vertices, triangles, joints, weights, heads=[(0, 0, 0), (1, 0, 0)])
    skin = Delivered(tmp_path / "skin.glb")
    outer = skin.rest[:, 0] > 0.6                                        # the blend and all beyond it: what a bent sword is
    assert max(rigid_residual(skin.rest[outer], frame[outer]) for frame in skin.frames("bend", 9)) > 0.004   # F3's limit
    report = measure(tmp_path / "skin.glb", frames=9)
    assert set(report["actions"]) == {"bend"} and report["pieces"] == [] and 0.0 <= report["worst_stretch"] < 1.0
