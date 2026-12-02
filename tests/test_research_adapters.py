import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh


PREPARE = Path(__file__).resolve().parents[1] / "resources" / "adapters" / "unirig_prepare_trial.py"


def test_unirig_preparation_retains_a_small_valid_mesh(tmp_path):
    source = tmp_path / "mesh.npz"
    np.savez(source, xyz=np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
             faces=np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]))
    before = source.read_bytes()
    output = tmp_path / "prepared"
    result = subprocess.run([sys.executable, str(PREPARE), "--mesh", str(source), "--output-dir", str(output),
                             "--target-faces", "100"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == before
    record = json.loads((output / "preprocessing.json").read_text())
    assert record["source_faces"] == record["result_faces"] == 4
    with np.load(output / "asset" / "raw_data.npz", allow_pickle=True) as data:
        assert data["vertices"].shape == (4, 3)
        assert data["faces"].shape == (4, 3)
    assert (output / "items.txt").read_text().strip() == "asset"


def test_unirig_preparation_rejects_topology_damage(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    source = tmp_path / "mesh.npz"
    np.savez(source, xyz=mesh.vertices, faces=mesh.faces)
    (tmp_path / "fast_simplification.py").write_text(
        "import numpy as np\n"
        "def simplify(vertices, faces, target_count):\n"
        "    damaged = faces[:target_count].copy()\n"
        "    damaged[1] = damaged[0]\n"
        "    return vertices, damaged\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    output = tmp_path / "prepared"
    result = subprocess.run([sys.executable, str(PREPARE), "--mesh", str(source), "--output-dir", str(output),
                             "--target-faces", "100"], capture_output=True, text=True, env=env)
    assert result.returncode != 0
    record = json.loads((output / "preprocessing.json").read_text())
    assert record["status"] == "rejected_topology_regression"
    assert record["source_topology"]["watertight"]
    assert record["result_topology"]["duplicate_faces"] > 0
    assert not (output / "asset" / "raw_data.npz").exists()
