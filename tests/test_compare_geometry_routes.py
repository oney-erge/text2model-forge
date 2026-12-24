import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import trimesh

tool = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "compare_geometry_routes.py"))


def test_exact_weld_recovers_index_seams_without_hiding_extra_faces():
    box = trimesh.creation.box()
    corners = np.vstack([box.triangles, box.triangles[:1, ::-1]]).reshape(-1, 3)
    mesh = trimesh.Trimesh(corners, np.arange(len(corners)).reshape(-1, 3), process=False)
    assert tool["edges"](mesh.faces) == {"boundary": 39, "overused": 0}
    vertices, faces = tool["weld"](mesh)
    assert len(vertices) == 8
    assert tool["edges"](faces[:-1]) == {"boundary": 0, "overused": 0}
    assert tool["edges"](faces) == {"boundary": 0, "overused": 3}


def test_depth_and_silhouette_measure_different_errors():
    reference = np.array([1.0, 1.0, np.nan, 0.8, np.nan])
    candidate = np.array([1.0, 1.2, 0.7, np.nan, np.nan])
    score = tool["compare"](reference, candidate)
    assert score["iou"] == pytest.approx(0.5)
    assert score["missing"] == score["added"] == 1
    assert score["overlap"] == 2
    assert score["depth_changed_fraction"] == pytest.approx(0.5)
    empty = tool["compare"](reference, np.full_like(reference, np.nan))
    assert empty["iou"] == 0
    assert empty["depth_changed_fraction"] is None


def test_fit_reverts_vertex_updates_that_reverse_a_face():
    pytest.importorskip("scipy")
    triangle = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], process=False)

    class Opposite:
        def squared_distance(self, vertices, faces, points):
            moved = points[[0, 2, 1]]
            return np.sum((points - moved) ** 2, axis=1), None, moved

    result = tool["fit"](triangle, triangle, Opposite(), pitch=2)
    np.testing.assert_array_equal(result.vertices, triangle.vertices)


def test_cpu_routes_round_trip_geometry_and_preserve_inputs(tmp_path):
    for library in ("igl", "manifold3d", "skimage.measure"):
        pytest.importorskip(library)
    source = tmp_path / "source.glb"
    box = trimesh.creation.box()
    box.export(source)
    before = source.read_bytes()
    output = tmp_path / "comparison"
    result = tool["audit"](source, [source], output, resolution=32, size=144)
    assert result == json.loads((output / "metrics.json").read_text())
    assert (output / "comparison.png").is_file()
    routes = result["routes"]
    assert set(routes) == {"D2", "Archived D3 #1", "Manifold", "Envelope", "Fitted"}
    assert routes["Archived D3 #1"]["mean_iou"] == 1
    for name in ("Manifold", "Envelope", "Fitted"):
        assert routes[name]["mean_iou"] > 0.86
        assert routes[name]["indexed"]["boundary"] == 0
        assert routes[name]["signed_volume"] > 0
        assert (output / routes[name]["file"]).is_file()
    assert source.read_bytes() == before
    assert routes["Fitted"]["triangles"] == routes["Envelope"]["triangles"]
    with pytest.raises(ValueError, match="overwriting"):
        tool["audit"](output / "manifold.glb", [], output)
