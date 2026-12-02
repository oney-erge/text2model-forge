from pathlib import Path
import runpy

import numpy as np
import trimesh


def test_component_sizes_match_trimesh_without_copying_fragments():
    from text2model_forge.mesh_metrics import face_component_sizes

    first = trimesh.creation.box()
    second = trimesh.creation.icosphere(subdivisions=1)
    second.apply_translation([3, 0, 0])
    combined = trimesh.util.concatenate([first, second])
    expected = sorted((len(part.faces) for part in combined.split(only_watertight=False)), reverse=True)
    assert face_component_sizes(combined) == expected

    # Three faces share one non-manifold edge; match trimesh's adjacency
    # semantics and include the isolated triangle as its own component.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                         [0, -1, 0], [4, 0, 0], [4, 1, 0], [4, 0, 1]])
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [5, 6, 7]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    expected = sorted((len(part.faces) for part in mesh.split(only_watertight=False)), reverse=True)
    assert face_component_sizes(mesh) == expected


def test_component_sizes_match_connected_graphs():
    import networkx as nx
    from text2model_forge.mesh_metrics import face_component_sizes

    rng = np.random.default_rng(42)
    for _ in range(20):
        count = 40
        edges = rng.integers(0, count, size=(45, 2))
        mesh = type("AdjacencyMesh", (), {"faces": [None] * count, "face_adjacency": edges})()
        graph = nx.Graph()
        graph.add_nodes_from(range(count))
        graph.add_edges_from(edges.tolist())
        expected = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
        assert face_component_sizes(mesh) == expected

    # A long connected strip exercises path compression without recursion.
    count = 20000
    chain = np.column_stack((np.arange(count - 1), np.arange(1, count)))
    mesh = type("AdjacencyMesh", (), {"faces": [None] * count, "face_adjacency": chain})()
    assert face_component_sizes(mesh) == [count]


def test_dense_mesh_diagnostic_keeps_the_surface_visible():
    renderer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resources/adapters/render_glb_diagnostic.py"))
    size = 80
    vertices = np.array([(x, y, 0) for y in range(size + 1) for x in range(size + 1)])
    faces = []
    for y in range(size):
        for x in range(size):
            a = y * (size + 1) + x
            faces.extend(((a, a + 1, a + size + 1), (a + 1, a + size + 2, a + size + 1)))
    image = renderer["render_view"](vertices, np.array(faces), 0, size=256)
    pixels = np.asarray(image)[45:210, 45:210]
    assert (pixels[:, :, 1] > 75).mean() > 0.8


def test_diagnostic_batches_normal_calculation_and_preserves_surface_color(monkeypatch):
    renderer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resources/adapters/render_glb_diagnostic.py"))
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.tile(np.array([[0, 1, 2]]), (300, 1))
    real_cross = np.cross
    calls = []

    def counted_cross(*args, **kwargs):
        calls.append(1)
        return real_cross(*args, **kwargs)

    monkeypatch.setattr(np, "cross", counted_cross)
    image = renderer["render_view"](vertices, faces, 0, size=100)
    assert len(calls) == 1
    assert image.getpixel((30, 70)) == (135, 180, 120)
