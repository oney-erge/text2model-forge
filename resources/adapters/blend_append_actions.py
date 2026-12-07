"""Append the actions of other .blend files into the open one, before an export script runs.

Run: blender --background RIG.blend --python blend_append_actions.py --python articulation_blend_export.py -- --out OUT

The files to read come from the environment variable ``APPEND_ACTIONS_FROM`` (paths separated by ``;``). Animation
files that link their rig from a path that does not exist here still carry their actions, and an action drives the
rig's bones by name, so the open rig file plays them. Helper actions whose name starts with ``RIG_`` are skipped.
Nothing on disk is changed.
"""
import os

import bpy

for path in [p for p in os.environ.get("APPEND_ACTIONS_FROM", "").split(";") if p]:
    with bpy.data.libraries.load(path, link=False) as (source, target):
        target.actions = [name for name in source.actions if not name.startswith("RIG_")]
    for action in target.actions:
        if action is not None:
            action.use_fake_user = True
            print(f"APPENDED {action.name} from {os.path.basename(path)}")
