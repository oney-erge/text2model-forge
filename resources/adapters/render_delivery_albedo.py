"""Render a delivered GLB without lighting using the surface review camera."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import bpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--view-index", type=int, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    script = Path(__file__).resolve().parents[1] / "blender" / "bake_texture_master.py"
    render = runpy.run_path(str(script))["render_views"]
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # A delivered static GLB has no original armature or animation actions.
    config.pop("animation_object", None)
    render(SimpleNamespace(work=str(args.work.resolve()), beauty_only=True, albedo=True,
                           view_index=args.view_index), config)


if __name__ == "__main__":
    main()
