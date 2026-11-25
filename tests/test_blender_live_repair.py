"""Optional live Blender regression for a closed mesh with reversed winding."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh
from PIL import Image


def test_blender_repairs_reversed_face_winding(tmp_path):
    blender = os.environ.get("TEXT2MODEL_TEST_BLENDER")
    if not blender:
        pytest.skip("Set TEXT2MODEL_TEST_BLENDER to run live Blender checks")
    root = Path(__file__).resolve().parents[1]
    mesh = trimesh.creation.box()
    mesh.faces[0] = mesh.faces[0][::-1]
    source = tmp_path / "source.glb"
    source.write_bytes(mesh.export(file_type="glb"))
    request, response = tmp_path / "request.json", tmp_path / "response.json"
    subprocess.run([
        sys.executable, str(root / "resources/adapters/build_blender_request.py"),
        "--input", str(source), "--output-directory", str(tmp_path / "output"),
        "--out", str(request), "--job-id", "winding.test", "--operation-id", "blender.repair",
    ], check=True, capture_output=True, text=True)
    subprocess.run([
        blender, "--background", "--factory-startup", "--offline-mode", "--python-exit-code", "23",
        "--python", str(root / "resources/adapters/blender_worker.py"), "--",
        "--request", str(request), "--response", str(response),
    ], capture_output=True, text=True, timeout=180)
    result = json.loads(response.read_text(encoding="utf-8"))
    assert result["status"] == "succeeded", result.get("error")
    validation = json.loads((tmp_path / "output/export_validation.json").read_text(encoding="utf-8"))
    assert validation["analysis"]["inconsistent_winding_edges"] == 0


def test_blender_compares_materialized_geometry_consistently(tmp_path):
    blender = os.environ.get("TEXT2MODEL_TEST_BLENDER")
    if not blender:
        pytest.skip("Set TEXT2MODEL_TEST_BLENDER to run live Blender checks")
    root = Path(__file__).resolve().parents[1]
    mesh = trimesh.creation.box()
    mesh.visual.vertex_colors = [180, 90, 35, 255]
    source = tmp_path / "source.glb"
    source.write_bytes(mesh.export(file_type="glb"))
    request, response = tmp_path / "request.json", tmp_path / "response.json"
    subprocess.run([
        sys.executable, str(root / "resources/adapters/build_blender_request.py"),
        "--input", str(source), "--output-directory", str(tmp_path / "output"),
        "--out", str(request), "--job-id", "material.test", "--operation-id", "blender.repair",
    ], check=True, capture_output=True, text=True)
    subprocess.run([
        blender, "--background", "--factory-startup", "--offline-mode", "--python-exit-code", "23",
        "--python", str(root / "resources/adapters/blender_worker.py"), "--",
        "--request", str(request), "--response", str(response),
    ], capture_output=True, text=True, timeout=180)
    result = json.loads(response.read_text(encoding="utf-8"))
    assert result["status"] == "succeeded", result.get("error")


def test_blender_delivery_diagnostic_renders_source_material(tmp_path):
    blender = os.environ.get("TEXT2MODEL_TEST_BLENDER")
    if not blender:
        pytest.skip("Set TEXT2MODEL_TEST_BLENDER to run live Blender checks")
    root = Path(__file__).resolve().parents[1]
    mesh = trimesh.creation.box()
    mesh.visual.vertex_colors = [220, 25, 20, 255]
    source = tmp_path / "source.glb"
    source.write_bytes(mesh.export(file_type="glb"))
    request, response = tmp_path / "request.json", tmp_path / "response.json"
    subprocess.run([
        sys.executable, str(root / "resources/adapters/build_blender_request.py"),
        "--input", str(source), "--output-directory", str(tmp_path / "output"),
        "--out", str(request), "--job-id", "material.delivery", "--operation-id", "blender.analyze",
    ], check=True, capture_output=True, text=True)
    value = json.loads(request.read_text(encoding="utf-8"))
    value["operation_id"] = "blender.render_diagnostics"
    value["parameters"]["render_materials"] = True
    request.write_text(json.dumps(value), encoding="utf-8")
    subprocess.run([
        blender, "--background", "--factory-startup", "--offline-mode", "--python-exit-code", "23",
        "--python", str(root / "resources/adapters/blender_worker.py"), "--",
        "--request", str(request), "--response", str(response),
    ], capture_output=True, text=True, timeout=180)
    result = json.loads(response.read_text(encoding="utf-8"))
    assert result["status"] == "succeeded", result.get("error")
    front = next(Path(item["path"]) for item in result["outputs"] if item["role"] == "source_front")
    with Image.open(front).convert("RGB") as image:
        red, green, _ = image.getpixel((image.width // 2, image.height // 2))
    assert red > 1.1 * green
