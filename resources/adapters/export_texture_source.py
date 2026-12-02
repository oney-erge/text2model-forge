"""Export evaluated master geometry for an existing-mesh texturing worker."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pose-action", default="idle")
    parser.add_argument("--pose-frame", type=int, default=1)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    targets = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and not obj.hide_render]
    if not targets:
        raise RuntimeError("The master contains no renderable mesh")
    rig = bpy.data.objects.get("Text2ModelShortBipedRig")
    if rig:
        action = next((item for item in bpy.data.actions if item.name.lower() == args.pose_action.lower()), None)
        if action is None:
            raise RuntimeError(f"Pose action not found: {args.pose_action}")
        rig.animation_data_create()
        rig.animation_data.action = action
    bpy.context.scene.frame_set(args.pose_frame)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bpy.ops.object.select_all(action="DESELECT")
    for index, obj in enumerate(targets):
        evaluated = obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=depsgraph, preserve_all_data_layers=False)
        if len(mesh.vertices) != len(obj.data.vertices) or len(mesh.loops) != len(obj.data.loops):
            raise RuntimeError(f"Evaluated topology changed for {obj.name}")
        # The worker consumes geometry, not source split normals. Exporting a
        # flat-shaded mesh duplicates every corner in glTF (six times as many
        # vertices on the mage) and makes texturing much slower. The original
        # master's shading is never changed.
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=np.bool_))
        duplicate = bpy.data.objects.new(f"TextureInput{index}", mesh)
        bpy.context.scene.collection.objects.link(duplicate)
        duplicate.matrix_world = evaluated.matrix_world.copy()
        duplicate.select_set(True)
        bpy.context.view_layer.objects.active = duplicate
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(args.output.resolve()), export_format="GLB", use_selection=True,
                              export_animations=False, export_skins=False, export_materials="NONE")


if __name__ == "__main__":
    main()
