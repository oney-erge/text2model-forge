"""A plain figure with one arm and a pole in its hand is moved in ways that cannot be, and each of them has to be named."""

import json
import struct

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from text2model_forge.asset_language.figure_audit import audit
from text2model_forge.asset_language.figure_clear import (
    Body,
    Solid,
    about,
    lay_down,
    open_arm,
    path,
    swing_elbow,
    turn_weapon,
    way_round,
)
from text2model_forge.cli import main

TRUNK, ARM, HAND = 0, 1, 2
PLACES = np.array([[0.0, 0.0, 0.0], [0.35, 1.3, 0.0], [0.75, 1.3, 0.0]])


def block(low, high, size=0.05):
    mesh = trimesh.creation.box(bounds=[low, high])
    points, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, size)
    solid = trimesh.Trimesh(points, faces, process=True)
    return np.asarray(solid.vertices, np.float32), np.asarray(solid.faces, np.uint32)


def figure():
    """A trunk of two metres and an arm that stands off to the side, with the joint that leads each point."""
    (trunk, one), (arm, two) = block([-0.2, 0, -0.15], [0.2, 2, 0.15]), block([0.35, 1.25, -0.05], [0.95, 1.35, 0.05], 0.03)
    points, faces = np.concatenate([trunk, arm]), np.concatenate([one, two + len(trunk)])
    return points, faces, np.r_[np.full(len(trunk), TRUNK), np.where(arm[:, 0] > 0.75, HAND, ARM)]


def turn_y(degrees):
    half = np.radians(degrees) / 2
    return [0.0, float(np.sin(half)), 0.0, float(np.cos(half))]


def glb(clips):
    """`clips` names, for every clip, which node goes where: (node, "rotation" or "translation", the last value)."""
    points, faces, lead = figure()
    pole, pole_faces = block([-0.02, -0.02, -0.1], [0.02, 0.02, 0.9], 0.1)
    inverse = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    inverse[:, :3, 3] = -PLACES
    views, accessors, blob = [], [], b""

    def put(data, kind, type_):
        nonlocal blob
        raw = np.ascontiguousarray(data).tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
        accessors.append({"bufferView": len(views) - 1, "componentType": kind, "count": len(data), "type": type_})
        blob += raw + b"\0" * (-len(raw) % 4)
        return len(accessors) - 1

    bones = np.zeros((len(points), 4), np.uint16)
    bones[:, 0] = lead
    body = {"attributes": {"POSITION": put(points, 5126, "VEC3"), "JOINTS_0": put(bones, 5123, "VEC4"),
                           "WEIGHTS_0": put(np.tile(np.float32([1, 0, 0, 0]), (len(points), 1)), 5126, "VEC4")},
            "indices": put(faces.reshape(-1), 5125, "SCALAR")}
    thing = {"attributes": {"POSITION": put(pole, 5126, "VEC3")}, "indices": put(pole_faces.reshape(-1), 5125, "SCALAR")}
    nodes = [{"name": "root", "children": [1]}, {"name": "lowerarm_r", "translation": PLACES[1].tolist(), "children": [2]},
             {"name": "hand_r", "translation": (PLACES[2] - PLACES[1]).tolist(), "children": [3]},
             {"name": "pole", "translation": [0.1, 0, 0], "mesh": 1}, {"name": "body", "mesh": 0, "skin": 0}]
    times = put(np.float32([0, 1]), 5126, "SCALAR")
    animations = []
    for name, (node, what, last) in clips.items():
        first = nodes[node].get(what, [0, 0, 0, 1] if what == "rotation" else [0, 0, 0])
        values = put(np.float32([first, last]), 5126, "VEC4" if what == "rotation" else "VEC3")
        animations.append({"name": name, "channels": [{"sampler": 0, "target": {"node": node, "path": what}}],
                           "samplers": [{"input": times, "output": values}]})
    skin = {"joints": [0, 1, 2], "inverseBindMatrices": put(inverse.transpose(0, 2, 1).reshape(3, 16), 5126, "MAT4")}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 4]}], "nodes": nodes, "skins": [skin],
           "meshes": [{"primitives": [body]}, {"primitives": [thing]}], "animations": animations,
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(blob), len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(blob), 0x004E4942) + blob)


def kinds(clip, **names):
    faults, _ = audit(glb({"move": clip}), frames=6, **names)
    return {one.kind for one in faults}


def test_a_figure_that_stands_still_has_no_fault():
    faults, numbers = audit(glb({"idle": (HAND, "rotation", turn_y(0))}), frames=3)
    assert faults == []
    assert numbers["tall"] == pytest.approx(2)


@pytest.mark.parametrize("clip, kind", [
    ((HAND, "rotation", turn_y(-90)), "a weapon in the body"),
    ((ARM, "rotation", turn_y(180)), "an arm in the body"),
    ((TRUNK, "translation", [0, -0.3, 0]), "under the ground"),
    ((TRUNK, "translation", [0, 0.3, 0]), "above the ground"),
    ((HAND, "translation", [1.4, 0, 0]), "torn skin"),
    ((3, "translation", [0.1, 0.6, 0]), "a hand beside the weapon"),
])
def test_what_cannot_be_is_named(clip, kind):
    assert kind in kinds(clip)


def test_what_a_clip_is_meant_to_do_is_no_fault():
    assert "above the ground" not in kinds((TRUNK, "translation", [0, 0.3, 0]), flies=("move",))
    assert "under the ground" not in kinds((TRUNK, "translation", [0, -0.3, 0]), from_ground=("move",))
    assert "a hand beside the weapon" not in kinds((3, "translation", [0.1, 0.6, 0]), lets_go=("move",))


def test_the_command_says_which_moment_is_wrong(tmp_path, capsys):
    file = tmp_path / "figure.glb"
    file.write_bytes(glb({"strike": (HAND, "rotation", turn_y(-90))}))
    assert main(["program", "audit-figure", str(file), "--frames", "6"]) == 1
    answer = json.loads(capsys.readouterr().out)
    assert answer["status"] == "blocked"
    assert {(one["clip"], one["kind"]) for one in answer["faults"]} == {("strike", "a weapon in the body")}
    assert main(["program", "audit-figure", str(file), "--flies", "jump"]) == 2
    assert "no such clip: jump" in capsys.readouterr().err


def test_depth_is_asked_at_rest():
    points, faces, _ = figure()
    still = np.tile(np.eye(4)[:3], (len(points), 1, 1))
    deep, _ = Solid(points, faces).under(np.array([[0.0, 1.0, 0.0], [0.28, 1.0, 0.0]]), cKDTree(points), np.arange(len(points)), still)
    assert deep[0] == pytest.approx(0.15, abs=0.03)
    assert deep[1] == 0


def test_an_arm_opens_only_while_it_is_in_the_body():
    points, faces, lead = figure()
    body = Body(points, faces, np.eye(5)[lead], np.tile(np.eye(3), (5, 1, 1)), np.vstack([PLACES, PLACES[:2]]))
    turns, places = np.tile(np.eye(3), (30, 5, 1, 1)), np.tile(body.places, (30, 1, 1))
    wanted = {"shoulder": ARM, "arm": [ARM, HAND], "trunk": [TRUNK], "forward": np.tile([0.0, 0.0, 1.0], (30, 1))}
    assert np.abs(open_arm(body, turns, places, outward=1, **wanted)).max() < 1
    half = np.radians(-110)  # hanging down and inwards, so that the hand is in the hip
    hang = np.array([[np.cos(half), -np.sin(half), 0], [np.sin(half), np.cos(half), 0], [0, 0, 1]])
    turns[:, [ARM, HAND]] = hang
    places[:, HAND] = places[:, ARM] + hang @ (PLACES[HAND] - PLACES[ARM])
    opened = open_arm(body, turns, places, outward=1, **wanted)
    assert opened.min() > 5
    assert np.abs(np.diff(opened)).max() < 3


def test_the_path_does_not_jump():
    places = np.arange(3.0)[:, None]
    cost = np.array([[0, 1, 9], [0, 1, 9], [9, 1, 0], [0, 1, 9]], float)
    assert path(cost, places, 0.0).tolist() == [0, 0, 2, 0]
    assert path(cost, places, 5.0).tolist() == [1, 1, 1, 1]


def held():
    """The body at rest for ten pictures, and a pole that the hand points at the trunk."""
    points, faces, lead = figure()
    body = Body(points, faces, np.eye(5)[lead], np.tile(np.eye(3), (5, 1, 1)), np.vstack([PLACES, PLACES[:2]]))
    return body, np.tile(np.eye(3), (10, 5, 1, 1)), np.tile(body.places, (10, 1, 1))


def inside(body, spots):
    still = np.tile(np.eye(4)[:3], (len(body.points), 1, 1))
    return float((body.solid.under(spots, cKDTree(body.points), np.arange(len(body.points)), still)[0] > 0.01 * body.tall).mean())


def test_a_wrist_turns_the_weapon_out_of_the_body():
    body, turns, places = held()
    pole = np.stack([np.linspace(0, -0.9, 40), np.full(40, 0.2), np.zeros(40)], 1)  # over the arm and into the trunk
    assert inside(body, pole + PLACES[HAND]) > 0.3
    turned = turn_weapon(body, turns, places, hand=HAND, weapon=pole, axes=np.array([[0.0, 1, 0], [0, 0, 1]]), not_near=[HAND])
    assert inside(body, pole @ turned[5].T + PLACES[HAND]) < 0.1


def test_a_weapon_that_was_let_go_lands_beside_the_body():
    body, turns, places = held()
    lying = np.stack([np.zeros(40), np.full(40, 0.05), np.linspace(-0.4, 0.4, 40)], 1)
    aside, _ = lay_down(body, turns, places, np.tile(lying, (10, 1, 1)), let_go=0, lands=5)
    assert inside(body, lying) > 0.2
    assert inside(body, lying + aside) == 0


def test_a_falling_weapon_goes_around_what_is_in_its_way():
    body, turns, places = held()
    way = np.linspace([-0.6, 1.0, 0.0], [0.6, 1.0, 0.0], 10)[:, None]
    weapon = way + np.stack([np.zeros(20), np.linspace(-0.1, 0.1, 20), np.zeros(20)], 1)[None]
    aside = way_round(body, turns, places, weapon, let_go=0, lands=9, wide=0.3)
    middle = np.sin(np.pi * np.arange(10) / 9)[:, None, None] * aside
    assert inside(body, weapon.reshape(-1, 3)) > 0.2
    assert inside(body, (weapon + middle).reshape(-1, 3)) < 0.1


def test_an_elbow_swings_out_of_the_body_while_the_hand_stays():
    body, turns, places = held()
    shoulder, upper, fore = np.array([0.3, 1.5, 0.0]), np.array([-0.6, -0.8, 0.0]), np.array([0.9, -np.sqrt(1 - 0.81), 0.0])

    def along(way):
        return np.stack([way, [-way[1], way[0], 0], [0, 0, 1]], 1)

    elbow = shoulder + 0.4 * upper
    wrist = elbow + 0.2 * fore
    turns[:, ARM], turns[:, HAND] = along(upper), along(fore)
    places[:, ARM], places[:, HAND], places[:, 3], places[:, 4] = shoulder, elbow, shoulder, wrist
    swung = swing_elbow(body, turns, places, shoulder=3, wrist=4, arm=[ARM, HAND], trunk=[TRUNK], outward=1)
    arm = body.part([ARM, HAND], 400)
    points = body.skin(body.moves(turns[0], places[0], arm), arm)
    after = (points - shoulder) @ about(wrist - shoulder, np.radians(swung[5])).T + shoulder
    assert inside(body, points) > 0.5
    assert inside(body, after) < 0.5 * inside(body, points)
