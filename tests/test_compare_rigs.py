"""The rig comparison of plan W6 (``resources/adapters/compare_rigs.py``): joints read from a skin's bind matrices."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "adapters"))

import compare_rigs  # noqa: E402


def _box(size: float) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (0.0, 1.0) for z in (-0.5, 0.5)]) * [size, 1.0, size]
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
             [1, 5, 7], [1, 7, 3]]
    return corners, np.array(faces)


def _skinned_glb(path: Path, joints: list[tuple[float, float, float]], *, node_offset=(0.0, 0.0, 0.0)) -> Path:
    """A 0.16 x 1 x 0.16 box skinned to joints at ``joints`` (mesh space); the joint nodes are moved by ``node_offset``, which
    the reader must ignore (it reads the bind matrices)."""
    vertices, faces = _box(0.16)
    inverse = np.stack([np.linalg.inv(np.block([[np.eye(3), np.array(j)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
                        for j in joints]).astype(np.float32)
    blobs = [vertices.astype(np.float32).tobytes(), faces.astype(np.uint16).tobytes(), inverse.transpose(0, 2, 1).tobytes()]
    offsets = np.cumsum([0] + [len(b) + (-len(b) % 4) for b in blobs])
    blob = b"".join(b + b"\0" * (-len(b) % 4) for b in blobs)
    nodes = [{"name": "body", "mesh": 0, "skin": 0}]
    nodes += [{"name": f"joint{n}", "translation": [float(a + b) for a, b in zip(j, node_offset)]} for n, j in enumerate(joints)]
    nodes[1]["children"] = list(range(2, len(nodes)))
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "skins": [{"joints": list(range(1, len(nodes))), "inverseBindMatrices": 2}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": faces.size, "type": "SCALAR"},
                         {"bufferView": 2, "componentType": 5126, "count": len(joints), "type": "MAT4"}],
           "bufferViews": [{"buffer": 0, "byteOffset": int(o), "byteLength": len(b)} for o, b in zip(offsets, blobs)],
           "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


def test_joints_come_from_the_bind_matrices_and_outside_ones_are_named(tmp_path):
    inside = [(0.0, 0.3, 0.0), (0.0, 0.5, 0.0), (0.0, 0.7, 0.0)]
    glb = _skinned_glb(tmp_path / "rig.glb", [*inside, (0.5, 0.5, 0.0)], node_offset=(3.0, 0.0, 0.0))
    rig = compare_rigs.read_rig(glb)
    assert np.allclose(rig["joints"][0], inside[0], atol=1e-6) and rig["parents"] == [-1, 0, 0, 0]
    result = compare_rigs.check(rig)
    assert (result["inside"], result["joints"], result["outside"], result["pass"]) == (3, 4, ["joint3"], False)


def test_a_joint_at_the_centre_of_a_thick_body_is_enclosed_though_not_surrounded():
    """The stocky dwarf, 17 December: its spine was inside its torso and farther than 0.15 body heights from its own skin."""
    import trimesh

    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))                # as thick as it is tall
    joints = np.array([[0.0, 0.0, 0.0], [0.0, 0.45, 0.0], [0.0, 0.7, 0.0], [0.9, 0.0, 0.0]])
    assert compare_rigs.enclosed(box.vertices, box.faces, joints).tolist() == [True, True, False, False]
    got = compare_rigs.check({"vertices": np.asarray(box.vertices), "faces": np.asarray(box.faces), "joints": joints[:2],
                              "names": ["centre", "under the skin"], "parents": [None, 0]})
    assert got["enclosed"] == 2 and got["enclosed_pass"] and got["not_enclosed"] == []
    assert "centre" in got["outside"] and not got["pass"]              # the data's test, unchanged, still says outside
