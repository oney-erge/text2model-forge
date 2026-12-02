"""Paint cameras must frame the mesh being painted.

They were framed from the spec's size in metres while the mesh is in the generator's units (about 2 tall): the seat and
feet were out of frame, 28% of vertices were never painted on a 0.45 m stool, and D8 failed."""
from __future__ import annotations

import ast
import math
import runpy
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _function(path: Path, name: str):
    """One function from a Blender script, without importing bpy."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    namespace = {"math": math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def test_static_assets_are_framed_from_their_own_bounds(tmp_path: Path) -> None:
    config = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))["_config"]
    args = Namespace(checkpoint="sd_xl_base_1.0.safetensors", seed=1)
    static = config(args, tmp_path, tmp_path / "a.blend", tmp_path / "b.blend",
                    {"asset_id": "stool", "behavior": "static", "dimensions_m": [0.35, 0.45, 0.35]})
    assert static["texture_master"]["view_fit"] == "bounds"


def test_the_fitted_width_holds_the_whole_mesh_from_every_view() -> None:
    fitted = _function(ROOT / "resources/blender/bake_texture_master.py", "fitted_scale")
    stool = SimpleNamespace(x=1.47, y=1.37, z=1.97)  # the mesh that failed; the old width was 0.79
    diagonal = math.hypot(stool.x, stool.y)
    assert fitted(stool, 14.0) >= max(diagonal, stool.z)
    for elevation in (58.0, -34.0):  # from above and from underneath
        tilted = stool.z * math.cos(math.radians(abs(elevation))) + diagonal * math.sin(math.radians(abs(elevation)))
        assert fitted(stool, elevation) >= max(diagonal, tilted)
