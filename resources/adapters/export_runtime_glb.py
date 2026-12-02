"""Export the opened Blender scene as an unapproved portable GLB candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB", export_materials="EXPORT",
                              export_animations=False)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Blender did not produce a GLB candidate")


if __name__ == "__main__":
    main()
