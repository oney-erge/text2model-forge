"""Animated files read as reference rigs (``learn.creature_packs``, data plan 15): tiny skeletons built here, no downloads."""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from text2model_forge.learn import creature_packs as C


def _glb(path, names, parents, heads):
    """A binary glTF with these bones, one skin and one animation that turns the first bone a little."""
    nodes = []
    for i, name in enumerate(names):
        parent = parents[i]
        local = np.subtract(heads[i], heads[parent] if parent >= 0 else (0.0, 0.0, 0.0))
        nodes.append({"name": name, "translation": [float(v) for v in local],
                      "children": [j for j, p in enumerate(parents) if p == i]})
    times = np.array([0.0, 0.2, 0.4], np.float32)
    turns = np.array([[0, 0, 0, 1], [0.1, 0, 0, 0.995], [0, 0, 0, 1]], np.float32)
    blob = times.tobytes() + turns.tobytes()
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": list(range(len(names)))}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "SCALAR"},
                         {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12}, {"buffer": 0, "byteOffset": 12, "byteLength": 48}],
           "buffers": [{"byteLength": len(blob)}],
           "animations": [{"name": "Walk", "samplers": [{"input": 0, "output": 1}],
                           "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


def test_read_glb_refuses_a_mixamo_skeleton(tmp_path):
    heads = [(0, 1, 0), (0, 1.3, 0)]
    fine = C.read_glb(_glb(tmp_path / "fine.glb", ["Hips", "Spine"], [-1, 0], heads))
    assert fine["names"] == ["Hips", "Spine"] and "Walk" in fine["clips"]
    with pytest.raises(ValueError, match="Mixamo"):
        C.read_glb(_glb(tmp_path / "banned.glb", ["mixamorig:Hips", "mixamorig:Spine"], [-1, 0], heads))


def _raw(names, parents, heads, frames=3):
    heads = np.array(heads, dtype=np.float64)
    count = len(names)
    return {"names": list(names), "parents": list(parents), "heads": heads, "rest": np.tile(np.eye(3), (count, 1, 1)),
            "clips": {"Walk": {"rotation": np.tile(np.eye(3), (frames, count, 1, 1)), "position": np.tile(heads, (frames, 1, 1))}},
            "sha256": "0" * 64}


def test_a_foot_hung_at_the_root_is_hung_under_its_shin():
    names = ["Root", "Hips", "Thigh.L", "Shin.L", "Foot.L", "Thigh.R", "Shin.R", "Foot.R", "Spine", "Head", "Arm.L", "Arm.R"]
    parents = [-1, 0, 1, 2, 0, 1, 5, 0, 1, 8, 8, 8]
    heads = [(0, 0, 0), (0, 0, 1.0), (0.2, 0, 1.0), (0.2, 0, 0.55), (0.2, 0, 0.05), (-0.2, 0, 1.0), (-0.2, 0, 0.55),
             (-0.2, 0, 0.05), (0, 0, 1.3), (0, 0, 1.6), (0.9, 0, 1.35), (-0.9, 0, 1.35)]
    tree = C.one_tree(_raw(names, parents, heads))
    above = {name: (tree["names"][p] if p >= 0 else None) for name, p in zip(tree["names"], tree["parents"])}
    assert "Root" not in above                                        # a control bone under the whole body is dropped
    assert above["Foot.L"] == "Shin.L" and above["Foot.R"] == "Shin.R" and above["Hips"] is None


def _person():
    """An upright person facing -y (its left is +x), in metres."""
    names = ["Hips", "Abdomen", "Torso", "Neck", "Head"]
    parents = [-1, 0, 1, 2, 3]
    heads = [(0, 0, 1.0), (0, 0, 1.2), (0, 0, 1.4), (0, 0, 1.55), (0, 0, 1.7)]
    for side, x in (("L", 1.0), ("R", -1.0)):
        start = len(names)
        names += [f"UpperArm.{side}", f"LowerArm.{side}", f"Wrist.{side}", f"UpperLeg.{side}", f"LowerLeg.{side}", f"Foot.{side}"]
        parents += [2, start, start + 1, 0, start + 3, start + 4]
        heads += [(0.2 * x, 0, 1.45), (0.45 * x, 0, 1.45), (0.7 * x, 0, 1.45), (0.1 * x, 0, 1.0), (0.1 * x, 0, 0.55),
                  (0.1 * x, 0, 0.1)]
    return names, parents, np.array(heads, dtype=np.float64)


def test_a_person_bound_on_its_side_comes_out_upright_facing_front_where_the_clip_starts():
    names, parents, standing = _person()
    lying = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)          # the mesh exported on its side
    moving = standing + np.array([3.0, 2.0, 0.0])                                   # the skeleton the clips move starts here
    raw = _raw(names, parents, standing)
    raw["heads"] = standing @ lying.T * 100.0                                       # and in centimetres
    raw["clips"]["Walk"]["position"] = np.tile(moving, (3, 1, 1))
    out, roles = C.a_person(raw)
    at = {role: out["heads"][out["names"].index(name)] for role, name in roles.items()}
    assert at["head"][2] - at["pelvis"][2] == pytest.approx(0.7, abs=1e-6)          # upright, in metres again
    assert at["upper_arm_l"][0] - at["upper_arm_r"][0] == pytest.approx(0.4, abs=1e-6)     # left is +x: it faces -y
    assert at["pelvis"][:2] == pytest.approx([3.0, 2.0], abs=1e-6)
    assert min(at["foot_l"][2], at["foot_r"][2]) == pytest.approx(0.1, abs=1e-6)


def _four_legs(leg_bones):
    """A four-legged body facing -y whose legs have ``leg_bones`` bones each."""
    names = ["pelvis", "spine", "chest", "neck", "head", "tail_1", "tail_2"]
    parents = [-1, 0, 1, 2, 3, 0, 5]
    heads = [(0, 0.5, 1.0), (0, 0.0, 1.0), (0, -0.5, 1.0), (0, -0.75, 1.2), (0, -0.95, 1.35), (0, 0.7, 1.0), (0, 0.95, 0.9)]
    for end, y, under in (("front", -0.5, 2), ("back", 0.5, 0)):
        for side, x in (("l", 0.25), ("r", -0.25)):
            parent = under
            for k in range(leg_bones):
                names.append(f"{end}_leg{k}_{side}")
                parents.append(parent)
                heads.append((x, y, 1.0 - 0.95 * k / max(leg_bones - 1, 1)))
                parent = len(names) - 1
    return names, parents, np.array(heads, dtype=np.float64)


def test_a_body_with_one_bone_legs_is_refused():
    roles = C.role_map(*_four_legs(4), "quadruped")                                 # the same body with jointed legs maps
    assert roles["front_foot_l"].startswith("front_leg") and roles["back_foot_r"].startswith("back_leg")
    with pytest.raises(ValueError, match="legs"):
        C.role_map(*_four_legs(1), "quadruped")
