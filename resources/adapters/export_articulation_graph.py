"""Export a Blender armature's rest graph as an experimental articulation spec.

Run in Blender: blender --background FILE.blend --python this_script --
    --armature NAME --output graph.json [--joint-overrides overrides.json]

Joints default to fixed. Rotational axes, joint limits and semantic ownership
cannot be inferred from Blender rest bones, and must be supplied as evidence-
backed overrides. The export does not copy meshes, weights or animation.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--armature", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--joint-overrides", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    source = Path(bpy.data.filepath)
    if not source.is_file():
        raise ValueError("save the Blender file before exporting its graph")
    obj = bpy.data.objects.get(args.armature)
    if obj is None or obj.type != "ARMATURE":
        raise ValueError("--armature must name an existing armature object")
    overrides = json.loads(args.joint_overrides.read_text(encoding="utf-8-sig")) if args.joint_overrides else {}
    if not isinstance(overrides, dict) or set(overrides) - set(obj.data.bones.keys()):
        raise ValueError("joint overrides must be a mapping of existing bone names")
    root_id = "__armature_root__"
    if root_id in obj.data.bones:
        raise ValueError("reserved armature root conflicts with a bone name")

    def transform(matrix):
        location, rotation, scale = matrix.decompose()
        if any(not math.isclose(component, 1.0, abs_tol=1e-5) for component in scale):
            raise ValueError("armature and rest-bone transforms must not have scale or reflection")
        rigid = Matrix.Translation(location) @ rotation.to_matrix().to_4x4()
        if any(abs(matrix[row][col] - rigid[row][col]) > 1e-5 for row in range(4) for col in range(4)):
            raise ValueError("armature and rest-bone transforms must not have shear or reflection")
        return list(location), [rotation.x, rotation.y, rotation.z, rotation.w]

    translation, rotation = transform(obj.matrix_world)
    joints = [{"joint_id": root_id, "parent_id": None, "kind": "fixed", "translation": translation,
               "rotation_xyzw": rotation, "confidence": 1.0, "evidence_ids": []}]
    for bone in obj.data.bones:
        matrix = bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local
        translation, rotation = transform(matrix)
        override = overrides.get(bone.name, {})
        if not isinstance(override, dict) or set(override) - {"kind", "axis", "lower", "upper", "confidence", "evidence_ids"}:
            raise ValueError(f"{bone.name}: unsupported joint override")
        kind = override.get("kind", "fixed")
        if kind not in {"fixed", "revolute", "prismatic"}:
            raise ValueError(f"{bone.name}: exporter supports fixed, revolute and prismatic joints")
        if kind != "fixed":
            axis, lower, upper = override.get("axis"), override.get("lower"), override.get("upper")
            if not isinstance(axis, list) or len(axis) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in axis):
                raise ValueError(f"{bone.name}: provide a finite three-component local axis")
            if not math.isclose(sum(x*x for x in axis), 1, abs_tol=1e-5):
                raise ValueError(f"{bone.name}: axis must be unit length")
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (lower, upper)) or not lower <= 0 <= upper:
                raise ValueError(f"{bone.name}: finite ordered limits must contain the neutral pose")
        joint = {"joint_id": bone.name, "parent_id": bone.parent.name if bone.parent else root_id,
                 "kind": kind, "translation": translation, "rotation_xyzw": rotation,
                 "confidence": override.get("confidence", 0.0), "evidence_ids": override.get("evidence_ids", [])}
        for key in ("axis", "lower", "upper"):
            if key in override:
                joint[key] = override[key]
        joints.append(joint)
    graph = {"schema_version": 1, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
             "family": "unspecified", "coordinate_system": "Blender world coordinates; scene units unverified",
             "joints": joints, "parts": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(graph, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Exported {len(joints) - 1} rest bones to {args.output}; axes and limits are unverified unless supplied.")


if __name__ == "__main__":
    main()
