import numpy as np
import pytest

from text2model_forge.articulation.motion import (
    MotionClip,
    axis_angle_to_quat,
    clip_world,
)
from text2model_forge.asset_language.rig_import import BASIS, _world_matrices, read_rig


def test_non_aligned_skin_roundtrip():
    quarter = np.sqrt(0.5)
    nodes = [
        {"name": "container", "rotation": [0, 0, quarter, quarter], "children": [1]},
        {
            "name": "root",
            "translation": [0.2, 0.3, 0.4],
            "rotation": [quarter, 0, 0, quarter],
            "children": [2],
        },
        {
            "name": "hips",
            "translation": [0, 0.7, 0],
            "rotation": [0, quarter, 0, quarter],
        },
    ]
    doc = {"nodes": nodes, "skins": [{"joints": [1, 2], "inverseBindMatrices": 0}]}
    _, world = _world_matrices(nodes)
    inverse = np.linalg.inv(world[[1, 2]]).transpose(0, 2, 1).reshape(2, 16)
    imported = read_rig(doc, b"", "0" * 64, lambda *args: inverse)
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (2, 2, 1))
    rotations[1, 1] = axis_angle_to_quat(np.array([1.0, 0.0, 0.0]), 0.5)
    clip = MotionClip(
        1.0, ["root", "hips"], rotations, np.array([[0.0, 0.0, 0.0], [0.0, -0.4, 0.2]])
    )
    expected = clip_world(imported.spec, clip)
    tracks = list(imported.tracks(clip))
    for f in range(2):
        posed = [dict(n) for n in nodes]
        for name, q, t in tracks:
            n = posed[imported.nodes[name]]
            n["rotation"] = q[f].tolist()
            if t is not None:
                n["translation"] = t[f].tolist()
        _, actual = _world_matrices(posed)
        assert np.allclose(actual[[1, 2], :3, 3] @ BASIS.T, expected[f, :, :3, 3])
        for i, node in enumerate((1, 2)):
            delta = actual[node, :3, :3] @ world[node, :3, :3].T
            assert np.allclose(BASIS @ delta @ BASIS.T, expected[f, i, :3, :3])


def test_bad_bind_is_refused():
    doc = {
        "nodes": [{"name": "root", "translation": [1, 0, 0]}],
        "skins": [{"joints": [0], "inverseBindMatrices": 0}],
    }
    with pytest.raises(ValueError, match="inverse binds"):
        read_rig(doc, b"", "0" * 64, lambda *args: np.eye(4).reshape(1, 16))
