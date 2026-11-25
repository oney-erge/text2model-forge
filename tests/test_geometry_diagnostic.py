from pathlib import Path
import runpy

import numpy as np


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
