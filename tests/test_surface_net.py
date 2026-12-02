"""The fast surface net: used only when ComfyUI has it, and (with torch installed) a watertight mesh of a sphere."""
from __future__ import annotations

import runpy
from collections import Counter
from pathlib import Path

import pytest

from text2model_forge.studio_comfy import StudioComfyClient, StudioComfyError, hunyuan3d_workflow

NODE = Path(__file__).resolve().parents[1] / "resources/comfy_nodes/t2mf_surface_net/__init__.py"


def test_the_workflow_uses_the_fast_mesher_only_when_asked() -> None:
    assert hunyuan3d_workflow(image="a.png", prefix="p", seed=1)["8"]["class_type"] == "VoxelToMesh"
    fast = hunyuan3d_workflow(image="a.png", prefix="p", seed=1, fast_mesher=True)["8"]
    assert fast == {"class_type": "T2MFSurfaceNet", "inputs": {"voxel": ["7", 0], "threshold": 0.6}}


def test_a_comfyui_without_the_node_is_reported_as_such(monkeypatch: pytest.MonkeyPatch) -> None:
    client = StudioComfyClient("http://127.0.0.1:9")
    for answer, expected in (({"T2MFSurfaceNet": {}}, True), ({}, False)):
        monkeypatch.setattr(client, "_json", lambda path, payload=None, answer=answer: answer)
        assert client.has_node("T2MFSurfaceNet") is expected

    def unreachable(path, payload=None):
        raise StudioComfyError("not running")

    monkeypatch.setattr(client, "_json", unreachable)
    assert client.has_node("T2MFSurfaceNet") is False


def test_the_surface_net_of_a_sphere_is_closed() -> None:
    torch = pytest.importorskip("torch")
    surface_net = runpy.run_path(str(NODE))["surface_net"]
    axis = torch.linspace(-1, 1, 24)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    vertices, faces = surface_net((0.7 - torch.sqrt(x**2 + y**2 + z**2)) * 8 + 0.6, 0.6)

    assert len(vertices) > 500 and int(faces.max()) == len(vertices) - 1
    edges = Counter()
    for a, b, c in faces.tolist():
        for edge in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted(edge))] += 1
    assert set(edges.values()) == {2}  # every edge joins exactly two triangles
    assert float(vertices.abs().max()) < 1
