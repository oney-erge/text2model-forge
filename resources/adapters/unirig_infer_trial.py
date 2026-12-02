"""Invoke UniRig's real inference with pre-extracted data and NPZ-only output.

UniRig imports bpy to obtain a file-list helper even when extraction and FBX
export are disabled. A deliberately empty bpy stub permits those imports;
any attempt to actually call Blender through it fails rather than fabricating
an output. Install Blender separately for mesh extraction or FBX export.
"""
from __future__ import annotations

import argparse
import runpy
import sys
import types
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if not (args.source / "run.py").is_file() or not args.task.is_file():
        raise ValueError("UniRig source and a real task file are required")
    import os
    os.chdir(args.source)
    sys.path.insert(0, str(args.source.resolve()))
    # The upstream skin checkpoint contains Box configuration objects. Keep
    # PyTorch's weights-only loader enabled and allow only this required type.
    import torch
    from box import Box
    torch.serialization.add_safe_globals([Box])
    try:
        import bpy  # noqa: F401
    except ImportError:
        sys.modules["bpy"] = types.ModuleType("bpy")
    sys.argv = [str(args.source / "run.py"), "--task", str(args.task.resolve()), "--seed", str(args.seed)]
    runpy.run_path(str(args.source / "run.py"), run_name="__main__")


if __name__ == "__main__":
    main()
