"""Hands with fingers around what a sculpted body holds, on bodies and weapons made of capsules."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from test_drape import posed, skin_of
from test_sculpted_fighter import BACK, FRONT, STEEL, WORDS, Pose, person, silhouette, skin

from text2model_forge.asset_language import embody, holding
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.asset_language.timing import _accessor

SHIELD = 'part shield rigid_mounted body forearm_left round #2F62C9\nsculpt shield 0.8 "A shield"\n'
SWORD = 'part weapon rigid_held body hand_right sword #E4EEF7\nsculpt weapon 1.2 "A sword" grip 0.15\n'
BODY = WORDS.replace(SHIELD, "").replace(SWORD, "")
AXE = 'part weapon rigid_held body hand_right axe #E4EEF7\nsculpt weapon 1.3 "An axe" grip 0.25\n'
BOW = 'part bow rigid_held body hand_left recurve #6E4A2E\nsculpt bow 1.3 "A bow"\n'
HANDS = "hands with fingers\n"
# A blade is wide from edge to edge, and an axe has its head on one side.
BLADE = [((0, 0.02, 0), (0, 0.04, 0), 0.032), ((0, 0.06, 0), (0, 0.24, 0), 0.016), ((-0.11, 0.26, 0), (0.11, 0.26, 0), 0.018),
         *[((x, 0.28, 0), (x, 1.0, 0), 0.012) for x in (-0.03, -0.015, 0, 0.015, 0.03)]]
HEAD = [((0, 0.02, 0), (0, 1.0, 0), 0.018), *[((0.02, y, 0), (0.16, y + 0.4 * (y - 0.87), 0), 0.014) for y in np.linspace(0.8, 0.94, 8)]]
ARC = [((0.24 * (abs(t) / 0.65) ** 2, t, 0), (0.24 * (abs(t + 0.05) / 0.65) ** 2, t + 0.05, 0), 0.016) for t in np.arange(-0.65, 0.6, 0.05)]


def thing(limbs):
    return skin(limbs, (-0.2, -0.7 if limbs is ARC else -0.04, -0.06), (86, 172 if limbs is ARC else 134, 15), size=0.008 if limbs is not ARC else 0.0082)


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    root = tmp_path_factory.mktemp("held")
    disc = trimesh.creation.cylinder(radius=0.4, height=0.05).subdivide().subdivide()
    for kind, parts in {"sword": {"weapon": thing(BLADE), "shield": disc}, "axe": {"weapon": thing(HEAD)}, "bow": {"bow": thing(ARC)}}.items():
        for name, mesh in {"body": person(), **parts}.items():
            (root / kind / name).mkdir(parents=True)
            mesh.export(root / kind / name / "mesh.glb")
            silhouette(mesh, FRONT if name == "body" else STEEL).save(root / kind / name / "front.png")
            if name == "body":
                silhouette(mesh, BACK, -1).save(root / kind / name / "back.png")
    return root


MOVES = 'phase a idle body 1.0 1 "a"\nphase b march body 1.5 1 "b"\nphase c swing weapon 0.8 1 "c"\nphase d hit body 0.5 1 "d"\n'
SHOOTS = 'phase a idle body 1.0 1 "a"\nphase b shoot bow 1.0 1 "b"\nphase c run body 1.0 1 "c"\n'


@pytest.fixture(scope="module")
def knight(art):
    return embody.preview(parse(BODY + SWORD + SHIELD + HANDS + MOVES), art / "sword")


@pytest.fixture(scope="module")
def woodcutter(art):
    return embody.preview(parse(BODY + AXE + "stance ready\n" + HANDS + MOVES + "strike c cleave\n"), art / "axe")


@pytest.fixture(scope="module")
def archer(art):
    return embody.preview(parse(BODY + BOW + HANDS + SHOOTS), art / "bow")


def fingers(clip, side, kind=None):
    """Which points of the figure belong to a hand."""
    _, weights, owner, names = skin_of(clip)
    name = f"{kind}_{side}" if kind else "hand_" + side
    return (weights * (owner == names.index(name))).sum(axis=1) > 0.99


def closed(points):
    """The largest gap in degrees that a hand leaves around a shaft."""
    angle = np.sort(np.arctan2(points[:, 0], points[:, 2]))
    return np.degrees(np.diff(np.append(angle, angle[0] + 2 * np.pi)).max())


def test_the_line_is_read_and_written_and_older_programs_stay_as_they_were(tmp_path):
    plain, said = parse(WORDS), parse(WORDS + "hands with fingers wide 0.08\n")
    assert parse(expanded_source(said)) == said and said.hands.wide == 0.08
    assert "hands" not in plain.model_dump() and "hands" not in expanded_source(plain)
    assert parse(WORDS + HANDS).revision != plain.revision
    for line in ("hands", "hands with claws", "hands with fingers thick 1", "hands with fingers wide 0.5"):
        with pytest.raises(ValueError):
            parse(WORDS + line + "\n")
    # One shared file gives them to a whole set, and a program of it can do without.
    (tmp_path / "set.forge").write_text(HANDS, encoding="utf-8")
    one = tmp_path / "one.forge"
    one.write_text(WORDS + 'include "set.forge"\n', encoding="utf-8")
    assert read(one).hands
    one.write_text(WORDS + 'include "set.forge"\nwithout hands\n', encoding="utf-8")
    assert read(one) == plain


def test_a_body_on_four_legs_has_no_hands():
    with pytest.raises(ValueError, match="leave out the hands line"):
        embody.checked(parse(BODY + "stands on four legs\n" + HANDS))


@pytest.mark.parametrize("turn", [0, 90])
def test_a_grip_is_found_between_the_pommel_and_the_guard_and_the_edge_by_the_width_of_the_blade(turn):
    mesh = thing(BLADE)
    spin = trimesh.transformations.rotation_matrix(np.radians(turn), (0, 1, 0))[:3, :3]
    grip = holding.grasp(mesh.vertices @ spin.T, mesh.faces, 0.02, at=0.11)
    assert 0.1 < grip.at[1] < 0.2 and np.hypot(grip.at[0], grip.at[2]) < 0.005
    assert 0.012 < grip.radius < 0.02 and grip.along[1] > 0.99
    assert abs(grip.ahead @ spin @ (1, 0, 0)) > 0.98 and not grip.single
    assert grip.ends[0] < 0.17


def test_an_axe_strikes_with_its_head_and_its_shaft_may_stand_askew():
    mesh = thing(HEAD)
    lean = trimesh.transformations.rotation_matrix(np.radians(6), (1, 0, 0))[:3, :3]
    grip = holding.grasp(mesh.vertices @ lean.T, mesh.faces, 0.02, at=0.3)
    assert grip.single and grip.ahead @ (1, 0, 0) > 0.98
    assert np.degrees(np.arccos(grip.along @ lean @ (0, 1, 0))) < 1.5
    laid = holding.laid(mesh.vertices @ lean.T, grip)
    shaft = laid[(np.abs(laid[:, 1]) < 0.15)]
    assert np.abs(shaft[:, [0, 2]].mean(axis=0)).max() < 0.004 and laid[laid[:, 2].argmax(), 1] > 0.4


@pytest.mark.parametrize("radius", [0.3, 0.9, 1.5])
def test_fingers_and_thumb_close_around_a_shaft_and_do_not_run_through_it(radius):
    hand = holding.shape("grip", radius)
    points, faces = holding._mesh(hand, (1.0, 1.3))
    around = points[np.abs(points[:, 1]) < 1.6] - hand.middle
    far = np.hypot(around[:, 0], around[:, 2])
    # Flesh gives way a little.
    assert far.min() > radius - 0.35
    assert closed(around[far < radius + 1.4]) < 25
    # The surface looks outwards.
    solid = trimesh.Trimesh(points, faces, process=False)
    assert solid.volume > 0


@pytest.mark.parametrize("who, side, slot", [("knight", "right", "weapon"), ("woodcutter", "right", "weapon"), ("archer", "left", "bow")])
def test_a_thing_lies_in_the_fist_the_right_way_round_in_every_move(request, who, side, slot):
    data, report = request.getfixturevalue(who)
    clip = Pose(data)
    mine, pitch = fingers(clip, side), report["hands"]["finger_m"]
    assert mine.sum() > 3000
    # It never turns in the hand: neither of the two is moved against the other.
    assert not any((clip.ids[slot], what) in clip.tracks for what in ("rotation", "translation"))
    radius = report["hands"]["things"][slot]["radius_m"]
    middle = 0.0 if slot == "weapon" else holding.OVER * pitch
    for seconds in np.linspace(0, clip.times[-1], 14):
        world = clip.world(slot, clip.at(seconds))
        axes = world[:3, :3] / np.linalg.norm(world[:3, 1])
        points = (posed(clip, seconds)[mine] - world[:3, 3]) @ axes - (0, middle, 0)
        beside = points[np.abs(points[:, 1]) < 1.6 * pitch]
        far = np.hypot(beside[:, 0], beside[:, 2])
        assert closed(beside[far < radius + 1.5 * pitch]) < 30
        # The thumb is on the side of the blade. How far its edge is turned from the knuckles is chosen once, and a bow looks ahead.
        hand = clip.world("hand_" + side, clip.at(seconds))[:3, :3]
        assert hand[:, 1] @ axes[:, 1] > 0.999
        turned = np.degrees(np.arctan2(hand[:, 0] @ axes[:, 2], hand[:, 2] @ axes[:, 2]))
        assert abs((turned - report["hands"]["edge_from_the_knuckles_deg"].get(side, 0) + 180) % 360 - 180) < 1


@pytest.mark.parametrize("who, both", [("knight", True), ("woodcutter", False)])
def test_a_blow_lands_with_the_edge(request, who, both):
    """The blade of this sword is alike on both sides, and the axe has its head on one of them. Someone who is hit moves the weapon
    faster than any blow does, and that does not count."""
    data, report = request.getfixturevalue(who)
    clip = Pose(data)
    worlds = np.stack([clip.world("weapon", i) for i in range(len(clip.times))])
    shaft = worlds[:, :3, 1]
    way = np.gradient(worlds[:, :3, 3] + 0.8 * shaft, axis=0)
    way -= np.einsum("ni,ni->n", way, shaft)[:, None] * shaft
    ahead = np.einsum("ni,ni->n", way, worlds[:, :3, 2]) / np.linalg.norm(way, axis=1)
    lands = next(i["contact_s"] for i in report["intervals"] if i["phase"] == "c")
    met = ahead[np.abs(clip.times - lands) < 0.03]
    assert len(met) >= 3 and (np.abs(met) if both else met).min() > np.cos(np.radians(45))


def test_nothing_of_the_drawn_fist_is_left_however_large_it_was(art, tmp_path):
    shutil.copytree(art / "axe", tmp_path / "ogre")
    mesh = person(((0.63, 0.82, -0.12), (0.63, 0.82, 0.12), 0.09))
    mesh.export(tmp_path / "ogre" / "body" / "mesh.glb")
    for name, colour, side in (("front", FRONT, 1), ("back", BACK, -1)):
        silhouette(mesh, colour, side).save(tmp_path / "ogre" / "body" / f"{name}.png")
    data, report = embody.preview(parse(BODY + AXE + HANDS + 'phase a idle body 0.8 1 "a"\n'), tmp_path / "ogre")
    clip = Pose(data)
    points, (_, weights, owner, names) = posed(clip, 0.0), skin_of(clip)
    entry = clip.doc["accessors"][next(m for m in clip.doc["meshes"] if m["name"] == "figure")["primitives"][0]["indices"]]
    corners = np.frombuffer(clip.blob, "<u4", entry["count"], clip.doc["bufferViews"][entry["bufferView"]]["byteOffset"])
    shown = np.isin(np.arange(len(points)), corners)
    for side in ("right", "left"):
        fore, wrist = clip.world("forearm_" + side, 0)[:3, :3], clip.world("hand_" + side, 0)[:3, 3]
        arm = shown & ((weights * (owner == names.index("forearm_" + side))).sum(axis=1) > 0.99)
        assert arm.sum() > 500 and ((points[arm] - wrist) @ -fore[:, 1]).max() < 0.5 * report["hands"]["finger_m"]


def test_a_drawn_fist_holds_a_weapon_beside_it_and_lets_it_turn(art):
    """What the line is for. Without it nothing changed."""
    data, report = embody.preview(parse(BODY + SWORD + SHIELD + MOVES), art / "sword")
    clip = Pose(data)
    assert "hands" not in report and (clip.ids["weapon"], "rotation") in clip.tracks
    assert [clip.doc["nodes"][i]["name"] for i in clip.doc["skins"][0]["joints"]] == list(embody.BONES)


def test_wrists_stay_within_what_a_wrist_does(knight, woodcutter):
    limits = embody.resolve_settings().get("hold")
    for data, _ in (knight, woodcutter):
        clip = Pose(data)
        for i in range(0, len(clip.times), 5):
            fore, hand = (clip.world(name, i)[:3, :3] for name in ("forearm_right", "hand_right"))
            straight = holding.GRIP.T @ (0, -1.0, 0)
            bent = np.degrees(np.arccos(np.clip(-fore[:, 1] @ hand @ straight, -1, 1)))
            assert bent < np.hypot(max(np.abs(limits["aside"])), max(np.abs(limits["bend"]))) + 3


def test_a_hand_stays_outside_a_body_that_is_stouter_than_the_motion_thinks():
    turn, height = (m.ravel() for m in np.meshgrid(np.linspace(0, 2 * np.pi, 90), np.linspace(-0.3, 0.3, 40)))
    barrel = np.column_stack([0.25 * np.sin(turn), height, 0.25 * np.cos(turn)])
    # A wing behind a gap that a hand fits into does not push it away.
    wing = np.column_stack([np.repeat(np.linspace(-0.9, -0.5, 60), 5), np.tile(np.linspace(-0.2, 0.2, 5), 60), np.zeros(300)])
    pitch, count = 0.02, 80
    scene = SimpleNamespace(ids={"body": 0, "chest": 1}, doc={"nodes": [{"translation": (0, 1, 0), "children": [1]}, {"translation": (0, 0.2, 0)}]})
    task = SimpleNamespace(trunk={"chest": np.concatenate([barrel, wing]), "body": np.zeros((0, 3))}, pitch=pitch)
    # It is led past close to the middle, from the right side of the body to its front.
    way = np.linspace(-1, 1, count)
    asked = np.column_stack([-0.2 - 0.25 * way * (way < 0) * -1, 0 * way, 0.15 + 0.3 * np.maximum(way, 0)])
    spot = holding._outside(scene, task, [{}] * count, asked)
    far = np.hypot(spot[:, 0], spot[:, 2])
    assert np.hypot(asked[:, 0], asked[:, 2]).min() < 0.26 and far.min() > 0.25 + 1.5 * pitch
    assert np.linalg.norm(np.diff(spot, axis=0), axis=1).max() < 0.03
    beside = np.tile((-0.38, 0.0, 0.0), (count, 1))
    assert np.allclose(holding._outside(scene, task, [{}] * count, beside), beside)


def test_the_second_hand_closes_on_the_haft_and_opens_beside_it(woodcutter):
    data, report = woodcutter
    clip = Pose(data)
    assert report["hands"]["second_hand"]["moments"] > 0.5 and report["hands"]["second_hand"]["off_m"] < 0.02
    scale = _accessor(clip.doc, clip.blob, clip.tracks[clip.ids["grip_left"], "scale"]["output"], "VEC3")[:, 0]
    open_ = _accessor(clip.doc, clip.blob, clip.tracks[clip.ids["rest_left"], "scale"]["output"], "VEC3")[:, 0]
    assert np.allclose(scale + open_, 1.001) and scale[0] == 1
    pitch, mine = report["hands"]["finger_m"], fingers(clip, "left", "grip")
    for i in np.flatnonzero(scale > 0.5)[::12]:
        points = posed(clip, clip.times[i])[mine]
        world = clip.world("weapon", i)
        inside = (points - world[:3, 3]) @ world[:3, :3]
        middle = np.median(inside[:, 1])
        beside = inside[np.abs(inside[:, 1] - middle) < pitch]
        assert abs(middle) > 3.5 * pitch and closed(beside[np.hypot(beside[:, 0], beside[:, 2]) < 0.06]) < 60


def test_an_arrow_is_only_there_while_a_hand_draws_it_and_the_hand_stops_at_the_body(archer):
    data, report = archer
    clip = Pose(data)
    arrow, string = (_accessor(clip.doc, clip.blob, clip.tracks[clip.ids[name], "scale"]["output"], "VEC3")[:, 0] for name in ("arrow", "hook_right"))
    assert np.array_equal(arrow > 0.5, string > 0.5) and 0.05 < (arrow > 0.5).mean() < 0.3
    assert arrow[0] < 0.01 and arrow[-1] < 0.01
    mine = fingers(clip, "right", "hook")
    _, weights, owner, names = skin_of(clip)
    trunk = (weights * np.isin(owner, [names.index("chest"), names.index("head")])).sum(axis=1) > 0.9
    for i in np.flatnonzero(arrow > 0.5)[3::4]:
        body = posed(clip, clip.times[i])
        nock = clip.world("arrow", i)[:3, 3]
        assert np.linalg.norm(body[mine] - nock, axis=1).min() < 1.2 * report["hands"]["finger_m"]
        assert np.linalg.norm(body[trunk] - nock, axis=1).min() > 1.2 * report["hands"]["finger_m"]
    assert report["hands"]["second_hand"]["draw_m"] > 0.15


def test_a_loose_strap_does_not_keep_the_arm_from_the_shield():
    disc = trimesh.creation.cylinder(radius=0.4, height=0.05).subdivide().subdivide().subdivide()
    strap = trimesh.creation.box((0.02, 0.02, 0.3)).apply_translation((0.05, 0.1, -0.17))
    both = trimesh.util.concatenate([disc, strap])
    inner = holding.inside(both.vertices, both.faces, 0.025)
    assert both.vertices[:, 2].min() < -0.3 and abs(inner[:, 2].min() + 0.025) < 0.01
    assert np.ptp(inner[:, 0]) > 0.7
