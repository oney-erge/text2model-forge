"""Export the opened Blender scene as an unapproved portable GLB candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--animated", action="store_true",
                        help="a rigged character: its skin and every action go with it (one animation per action)")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.animated:
        # As the motion bake exports its actions (retarget_humanoid_motion.py), with the painted materials kept: the
        # delivered character was the bare D3 shape while its paint, rig and motion sat in separate files (17 December).
        bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB", export_materials="EXPORT", export_skins=True,
                                  export_animations=True, export_animation_mode="ACTIONS", export_anim_single_armature=True,
                                  export_reset_pose_bones=True, export_anim_slide_to_zero=True,
                                  export_rest_position_armature=True)
    else:
        bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB", export_materials="EXPORT",
                                  export_animations=False)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Blender did not produce a GLB candidate")


if __name__ == "__main__":
    main()
