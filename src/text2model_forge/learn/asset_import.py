"""Animated game assets (Quaternius CC0 packs, permissive Objaverse items) -> Forge rigs and clips.

Blender imports the FBX, glTF or GLB headless and exports bones, weights and every action
(``resources/adapters/articulation_blend_export.py --import``); ``articulation.blend_import.load_export`` reads that
into an ``ArticulationSpec`` and one ``MotionClip`` per action. Rigs whose bones carry Mixamo names are refused
(rule 1.1), and so are files whose source licence is not recorded by the caller.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from ..articulation.blend_import import load_export
from ..articulation.skeletons import mixamo_skeleton

ADAPTER = Path(__file__).resolve().parents[3] / "resources" / "adapters" / "articulation_blend_export.py"


def import_animated(path: Path | str, *, blender: Path | str, family: str, licence: str, timeout: float = 900.0) -> dict:
    """Rig and clips of one animated asset. ``licence`` is the source's licence, carried onto every clip."""
    if not licence:
        raise ValueError("record the asset's licence before importing it (rule 1.2)")
    path = Path(path)
    with tempfile.TemporaryDirectory(prefix="t2mf-import-") as tmp:
        out = Path(tmp) / "export.npz"
        command = [str(blender), "--background", "--factory-startup", "--python", str(ADAPTER), "--",
                   "--import", str(path), "--out", str(out)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        if result.returncode != 0 or not out.exists():
            raise RuntimeError(f"Blender import of {path.name} failed ({result.returncode}): {result.stderr[-1500:]}")
        exported = load_export(out, family=family)
    names = [joint.joint_id for joint in exported["spec"].joints]
    if mixamo_skeleton(names):
        raise ValueError(f"{path.name} has a Mixamo rig (rule 1.1)")
    clips = {}
    for action, clip in exported["clips"].items():
        clip.licence = licence
        clip.source = f"{path.name}:{action}"
        clips[action] = clip
    return {"spec": exported["spec"], "clips": clips, "fps": exported["fps"], "bones": len(names),
            "unnamed": [name for name, semantic in exported["semantics"].items() if not semantic]}
