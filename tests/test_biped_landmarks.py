"""A rigger's skeleton read as Forge's landmarks (``articulation.biped_landmarks``): by shape, with no bone names."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from text2model_forge.articulation.biped_landmarks import NAMES, NotABiped, check, landmarks_from_skeleton, read_positions, read_skin


def _body() -> np.ndarray:
    """Surface points of a standing figure 2 m tall (z up, facing -y): a torso, a head, two arms out and down, two legs with feet."""
    rng = np.random.default_rng(0)
    def tube(a, b, radius, n=1500):
        t = rng.random(n)[:, None]
        axis = np.asarray(b, float) - np.asarray(a, float)
        side = np.cross(axis, [0.3, 0.9, 0.1]); side /= np.linalg.norm(side)
        other = np.cross(axis, side); other /= np.linalg.norm(other)
        angle = rng.random(n) * 2 * np.pi
        return np.asarray(a, float) + axis * t + radius * (np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * other)
    parts = [tube((0, 0, 0.95), (0, 0, 1.55), 0.17, 4000), tube((0, 0, 1.55), (0, 0, 2.0), 0.11)]
    for s in (-1, 1):
        parts += [tube((0.2 * s, 0, 1.5), (0.55 * s, 0, 1.2), 0.06), tube((0.55 * s, 0, 1.2), (0.75 * s, 0, 0.9), 0.05),
                  tube((0.75 * s, 0, 0.9), (0.8 * s, 0, 0.75), 0.04, 600),
                  tube((0.12 * s, 0, 1.0), (0.13 * s, 0, 0.5), 0.08), tube((0.13 * s, 0, 0.5), (0.13 * s, 0, 0.08), 0.06),
                  tube((0.13 * s, 0.02, 0.04), (0.13 * s, -0.22, 0.04), 0.04, 600)]
    return np.concatenate(parts)


def _skeleton(*, collar: bool, fingers: bool, toes: bool, lead: bool = False):
    """Joints and parents of a rigger's biped, bones in the rigger's own order and unnamed."""
    joints, parents = [], []
    def add(place, parent):
        joints.append(place); parents.append(parent); return len(joints) - 1
    top = add((0, 0, 0.0), None) if lead else None            # a placement bone above the hips
    hips = add((0, 0, 1.0), top)
    s1 = add((0, 0, 1.15), hips); s2 = add((0, 0, 1.3), s1); chest = add((0, 0, 1.45), s2)
    neck = add((0, 0, 1.6), chest); add((0, 0, 1.75), neck)
    for s in (1, -1):                                         # the +x side first: sides come from places, not order
        start = add((0.08 * s, 0, 1.5), chest) if collar else chest
        shoulder = add((0.2 * s, 0, 1.5), start); elbow = add((0.55 * s, 0, 1.2), shoulder); wrist = add((0.75 * s, 0, 0.9), elbow)
        if fingers:
            palm = add((0.77 * s, 0, 0.84), wrist); add((0.79 * s, 0, 0.78), palm); add((0.76 * s, -0.03, 0.82), wrist)   # and a thumb
        hip = add((0.12 * s, 0, 1.0), hips); knee = add((0.13 * s, 0, 0.5), hip); ankle = add((0.13 * s, 0, 0.08), knee)
        if toes:
            add((0.13 * s, -0.2, 0.03), ankle)
    return np.array(joints, dtype=float), parents


@pytest.mark.parametrize(("collar", "fingers", "toes", "lead"), [(True, True, True, False), (False, False, False, False), (True, False, True, True)])
def test_a_biped_is_read_by_shape_whatever_extra_bones_it_has(collar, fingers, toes, lead):
    joints, parents = _skeleton(collar=collar, fingers=fingers, toes=toes, lead=lead)
    body = _body()
    marks = {name: np.array(place) for name, place in landmarks_from_skeleton(joints, parents, body)["landmarks"].items()}
    assert set(marks) == set(NAMES)
    assert np.allclose(marks["hips"], (0, 0, 1.0)) and np.allclose(marks["head"], (0, 0, 1.75)) and np.allclose(marks["neck"], (0, 0, 1.6))
    for s, x in (("l", -1), ("r", 1)):                        # Forge's _l is the -x side; the collar bone is not the shoulder
        assert np.allclose(marks[f"shoulder_{s}"], (0.2 * x, 0, 1.5)) and np.allclose(marks[f"elbow_{s}"], (0.55 * x, 0, 1.2))
        assert np.allclose(marks[f"wrist_{s}"], (0.75 * x, 0, 0.9))
        assert np.allclose(marks[f"hip_{s}"], (0.12 * x, 0, 1.0)) and np.allclose(marks[f"knee_{s}"], (0.13 * x, 0, 0.5))
        assert np.allclose(marks[f"ankle_{s}"], (0.13 * x, 0, 0.08))
        assert marks[f"toe_{s}"][1] < marks[f"ankle_{s}"][1] - 0.05          # the toe is in front (-y), with a toe bone or without
        assert marks[f"hand_end_{s}"][2] < marks[f"wrist_{s}"][2]            # the hand goes on down the arm
    assert marks["hips"][2] < marks["spine"][2] < marks["chest"][2] < marks["neck"][2] < marks["head"][2] < marks["head_end"][2] <= 2.0
    assert not check(marks, body.min(axis=0), body.max(axis=0))


def test_a_robed_body_with_one_bone_legs_a_low_root_and_centre_collars_is_read():
    """Live, 17 December: for a mage in a long robe the rigger gave each leg one bone from the pelvis centre to the ankle, a root
    bone at the hem, and arms that start with a collar bone at the chest's centre."""
    joints, parents = [], []
    def add(place, parent):
        joints.append(place); parents.append(parent); return len(joints) - 1
    hem = add((0, 0, 0.5), None)                               # the root, under the pelvis
    pelvis = add((0, 0, 1.0), hem); chest = add((0, 0, 1.45), pelvis)
    neck = add((0, 0, 1.6), chest); add((0, 0, 1.75), neck)
    for s in (1, -1):
        collar = add((0, 0, 1.6), chest)                       # at the centre, the same place for both arms, and a long bone:
        shoulder = add((0.3 * s, 0, 1.5), collar); elbow = add((0.55 * s, 0, 1.2), shoulder); add((0.7 * s, 0, 1.0), elbow)   # longer than the forearm
        top = add((0, 0, 1.0), hem); add((0.13 * s, 0, 0.08), top)
    marks = {name: np.array(place) for name, place in landmarks_from_skeleton(np.array(joints, float), parents, _body())["landmarks"].items()}
    assert np.allclose(marks["hips"], (0, 0, 1.0))                                           # where the legs attach, not the hem
    for s, x in (("l", -1), ("r", 1)):
        assert np.allclose(marks[f"shoulder_{s}"], (0.3 * x, 0, 1.5)) and np.allclose(marks[f"wrist_{s}"], (0.7 * x, 0, 1.0))
        assert np.allclose(marks[f"ankle_{s}"], (0.13 * x, 0, 0.08))
        assert np.isclose(marks[f"hip_{s}"][0], 0.6 * 0.13 * x) and np.isclose(marks[f"hip_{s}"][2], 1.0)   # spread toward the ankle
        assert np.allclose(marks[f"knee_{s}"], (marks[f"hip_{s}"] + marks[f"ankle_{s}"]) / 2)              # halfway
    assert marks["hips"][2] < marks["spine"][2] < marks["chest"][2] < marks["neck"][2]


def test_what_is_not_a_standing_biped_is_refused_with_the_reason():
    body = _body()
    joints, parents = _skeleton(collar=False, fingers=False, toes=False)
    with pytest.raises(NotABiped, match="2 roots"):
        landmarks_from_skeleton(joints, [None if n == 5 else p for n, p in enumerate(parents)], body)
    one_leg = [n for n, p in enumerate(parents) if n < len(parents) - 3]          # the last limb added is a leg
    with pytest.raises(NotABiped, match="hips have 2 branches"):
        landmarks_from_skeleton(joints[one_leg], [parents[n] for n in one_leg], body)
    mirrored = joints.copy(); mirrored[:, 0] = np.abs(mirrored[:, 0])           # both arms and legs on +x
    with pytest.raises(NotABiped, match="one side"):
        landmarks_from_skeleton(mirrored, parents, body)
    upside = joints.copy(); upside[:, 2] = 2.0 - upside[:, 2]
    with pytest.raises(NotABiped):
        landmarks_from_skeleton(upside, parents, body)


def test_a_bone_end_that_left_the_body_is_pulled_back_in():
    joints, parents = _skeleton(collar=False, fingers=False, toes=False)
    body = _body()
    short = body[~((np.abs(body[:, 0]) > 0.75) & (body[:, 2] < 0.9))]             # hands cut off at the wrist
    marks = landmarks_from_skeleton(joints, parents, short)["landmarks"]
    whole = landmarks_from_skeleton(joints, parents, body)["landmarks"]
    reach = lambda m: np.linalg.norm(np.array(m["hand_end_r"]) - np.array(m["wrist_r"]))      # noqa: E731
    assert reach(marks) < reach(whole)


def _skinned_glb(path: Path) -> None:
    """A two-joint skinned triangle, glTF frame: joint 1 is 1 up (+y) and 0.5 forward (+z) of joint 0; node transforms lie."""
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0.5]], dtype=np.float32)
    binds = np.stack([np.eye(4), np.eye(4)]).astype(np.float32)
    binds[1][3, :3] = (0, -1, -0.5)                       # column-major: the inverse of a translation by (0, 1, 0.5)
    blob = positions.tobytes() + binds.tobytes()
    document = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 128}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 2, 0.5]},
                              {"bufferView": 1, "componentType": 5126, "count": 2, "type": "MAT4"}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                "nodes": [{"mesh": 0, "skin": 0}, {"name": "bone_0", "children": [2], "translation": [9, 9, 9]}, {"name": "bone_1"}],
                "skins": [{"joints": [1, 2], "inverseBindMatrices": 1}], "scenes": [{"nodes": [0, 1]}], "scene": 0}
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack("<I", len(text)) + b"JSON" + text
                     + struct.pack("<I", len(blob)) + b"BIN\x00" + blob)


def test_a_skinned_glb_is_read_in_blenders_frame_from_its_bind_matrices(tmp_path: Path):
    _skinned_glb(tmp_path / "rig.glb")
    joints, parents, vertices = read_skin(tmp_path / "rig.glb")
    assert parents == [None, 0]
    assert np.allclose(joints, [[0, 0, 0], [0, -0.5, 1]])                         # y up -> z up, +z front -> -y; not the node's (9, 9, 9)
    assert np.allclose(vertices, [[0, 0, 0], [1, 0, 0], [0, -0.5, 2]]) and np.allclose(read_positions(tmp_path / "rig.glb"), vertices)
