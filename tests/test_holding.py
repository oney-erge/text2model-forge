"""Hands with fingers around what a sculpted body holds, on bodies and weapons made of capsules."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation
from test_drape import posed, skin_of
from test_sculpted_fighter import BACK, FRONT, STEEL, WORDS, Pose, person, silhouette, skin

from text2model_forge.asset_language import embody, holding
from text2model_forge.asset_language.syntax import expanded_source, parse, read
from text2model_forge.asset_language.timing import _accessor

SHIELD = 'part shield rigid_mounted body forearm_left round #2F62C9\nsculpt shield 0.8 "A shield"\n'
SWORD = 'part weapon rigid_held body hand_right sword #E4EEF7\nsculpt weapon 1.2 "A sword" grip 0.15\n'
BODY = WORDS.replace(SHIELD, "").replace(SWORD, "")
# Someone turned this axe by hand for a fist without fingers.
AXE = 'part weapon rigid_held body hand_right axe #E4EEF7\nsculpt weapon 1.3 "An axe" grip 0.25 roll 55\n'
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
    return embody.preview(parse(BODY + AXE + "stance ready\n" + HANDS + MOVES + 'phase e swing weapon 1.0 1 "e"\nstrike c cleave\nstrike e sweep\n'), art / "axe")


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


def about(hand, axes):
    """How far a thing is turned about its own shaft in a hand, in degrees, however its shaft leans there."""
    shaft, edge = hand.T @ axes[:, 1], hand.T @ axes[:, 2]
    axis = np.cross(shaft, (0, 1.0, 0))
    size = np.linalg.norm(axis)
    if size > 1e-9:
        edge = Rotation.from_rotvec(axis / size * np.arctan2(size, shaft[1])).apply(edge)
    return np.degrees(np.arctan2(edge[0], edge[2]))


def test_the_line_is_read_and_written_and_older_programs_stay_as_they_were(tmp_path):
    plain, said = parse(WORDS), parse(WORDS + "hands with fingers wide 0.08\n")
    assert parse(expanded_source(said)) == said and said.hands.wide == 0.08 and not said.hands.firm
    for line in ("hands with fingers firm", "hands with fingers wide 0.08 firm"):
        firm = parse(WORDS + line + "\n")
        assert firm.hands.firm and parse(expanded_source(firm)) == firm and firm.revision != said.revision
        # A word that came later is not in a program that does not say it, so that program is the one it was.
        assert not firm.hands.easy and "easy" not in firm.model_dump()["hands"]
    for line in ("hands with fingers easy", "hands with fingers firm easy", "hands with fingers easy wide 0.08 firm"):
        easy = parse(WORDS + line + "\n")
        assert easy.hands.easy and easy.hands.firm == ("firm" in line) and parse(expanded_source(easy)) == easy
        assert easy.revision != parse(WORDS + line.replace(" easy", "") + "\n").revision
    assert "hands" not in plain.model_dump() and "hands" not in expanded_source(plain)
    assert parse(WORDS + HANDS).revision != plain.revision
    for line in ("hands", "hands with claws", "hands with fingers thick 1", "hands with fingers wide 0.5", "hands with fingers firm firm", "hands with fingers easy easy", "hands with fingers narrow"):
        with pytest.raises(ValueError):
            parse(WORDS + line + "\n")
    # One shared file gives them to a whole set, and a program of it can do without.
    (tmp_path / "set.forge").write_text(HANDS, encoding="utf-8")
    one = tmp_path / "one.forge"
    one.write_text(WORDS + 'include "set.forge"\n', encoding="utf-8")
    assert read(one).hands
    one.write_text(WORDS + 'include "set.forge"\nwithout hands\n', encoding="utf-8")
    assert read(one) == plain


def test_hands_that_hold_nothing_stay_as_they_were_drawn(art):
    """Claws, paws and the tips of wings are not fists. So a set can share the line with its beasts."""
    (said, report), (plain, _) = (embody.preview(parse(BODY + line + MOVES.replace("weapon", "body")), art / "sword") for line in (HANDS, ""))
    assert "hands" not in report and Pose(said).blob == Pose(plain).blob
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
    # It stays where it is in the hand and turns about its own shaft only.
    assert (clip.ids[slot], "translation") not in clip.tracks
    radius = report["hands"]["things"][slot]["radius_m"]
    middle = 0.0 if slot == "weapon" else holding.OVER * pitch
    for seconds in np.linspace(0, clip.times[-1], 14):
        world = clip.world(slot, clip.at(seconds))
        axes = world[:3, :3] / np.linalg.norm(world[:3, 1])
        points = (posed(clip, seconds)[mine] - world[:3, 3]) @ axes - (0, middle, 0)
        beside = points[np.abs(points[:, 1]) < 1.6 * pitch]
        far = np.hypot(beside[:, 0], beside[:, 2])
        assert closed(beside[far < radius + 1.5 * pitch]) < 30
        # The thumb is on the side of the blade. Between two blows the shaft lies straight in the fist and its edge has one place,
        # and a bow looks ahead.
        hand = clip.world("hand_" + side, clip.at(seconds))[:3, :3]
        if not any("strike" in i and i["start_s"] < seconds < i["end_s"] for i in report["intervals"]):
            assert hand[:, 1] @ axes[:, 1] > 0.999
            assert abs((about(hand, axes) - report["hands"]["edge_from_the_knuckles_deg"].get(side, 0) + 180) % 360 - 180) < 1


@pytest.mark.parametrize("who, both", [("knight", True), ("woodcutter", False)])
def test_every_blow_lands_with_the_edge_in_the_plane_of_its_swing(request, who, both):
    """The blade of this sword is alike on both sides, and the axe has its head on one of them and swings in two planes. Someone who is
    hit moves the weapon faster than any blow does, and that does not count."""
    data, report = request.getfixturevalue(who)
    clip = Pose(data)
    worlds = np.stack([clip.world("weapon", i) for i in range(len(clip.times))])
    shaft, hands = worlds[:, :3, 1], np.stack([clip.world("hand_right", i)[:3, :3] for i in range(len(clip.times))])
    way = np.gradient(worlds[:, :3, 3] + 0.8 * shaft, axis=0)
    way -= np.einsum("ni,ni->n", way, shaft)[:, None] * shaft
    ahead = np.einsum("ni,ni->n", way, worlds[:, :3, 2]) / np.linalg.norm(way, axis=1)
    turned = np.array([about(hand, world[:3, :3] / np.linalg.norm(world[:3, 1])) for hand, world in zip(hands, worlds)])
    blows = [i for i in report["intervals"] if "strike" in i]
    assert len(blows) == (1 if both else 2)
    for blow in blows:
        # A swing is no perfect circle, so its plane leans a little before and after the moment it lands.
        for near, off in ((0.012, 15), (0.035, 40)):
            met = ahead[np.abs(clip.times - blow["contact_s"]) < near]
            assert len(met) and (np.abs(met) if both else met).min() > np.cos(np.radians(off))
        # While it swings, it does not turn about its shaft in the fist.
        swing = turned[(clip.times > blow["contact_s"] - 0.08) & (clip.times < blow["contact_s"] + 0.05)]
        assert np.abs((swing - swing[0] + 180) % 360 - 180).max() < 2
    shifts = report["hands"]["edge_shifts_for_a_blow_deg"]["right"]
    assert len(shifts) == len(blows) and max(np.abs(shifts)) <= (90 if both else 110)


def test_who_stands_holds_a_sword_as_upright_as_the_motion_asks(art, knight):
    """The motion holds the fist low. A wrist cannot point a sword up there, so the fist goes up."""
    plain = Pose(embody.preview(parse(BODY + SWORD + SHIELD + MOVES), art / "sword")[0])
    held = Pose(knight[0])
    for seconds in (0.1, 0.5, 0.9):
        one, two = (clip.world("weapon", clip.at(seconds)) for clip in (plain, held))
        one, two = (m[:3, 1] / np.linalg.norm(m[:3, 1]) for m in (one, two))
        assert np.degrees(np.arccos(np.clip(one @ two, -1, 1))) < 10


def test_in_a_blow_a_weapon_keeps_the_line_of_its_stroke(art, knight):
    """A wrist does not go as far as a stroke asks. The sword stays on the line of the stroke, and its shaft leans in the fist."""
    plain = Pose(embody.preview(parse(BODY + SWORD + SHIELD + MOVES), art / "sword")[0])
    data, report = knight
    held = Pose(data)
    blow = next(i for i in report["intervals"] if "strike" in i)
    for seconds in np.linspace(blow["start_s"] + 0.4 * (blow["contact_s"] - blow["start_s"]), blow["contact_s"] + 0.5 * (blow["end_s"] - blow["contact_s"]), 9):
        one, two = (clip.world("weapon", clip.at(seconds)) for clip in (plain, held))
        one, two = (m[:3, 1] / np.linalg.norm(m[:3, 1]) for m in (one, two))
        assert np.degrees(np.arccos(np.clip(one @ two, -1, 1))) < 3
    assert report["hands"]["off_the_stroke_deg"]["right"] < 1 and report["hands"]["shaft_in_the_fist_deg"]["right"] < 90


def test_told_so_a_wrist_is_at_ease_and_every_movement_begins_in_the_hold_the_figure_rests_in(art, knight):
    """A wrist that goes as far as it can while the figure only stands looks buckled. Told so, the fist goes on along its shaft until
    the wrist is at ease. A game plays each movement by itself, so each of them begins in that hold, whatever follows it in the clip."""
    plain = Pose(embody.preview(parse(BODY + SWORD + SHIELD + MOVES), art / "sword")[0])
    data, report = embody.preview(parse(BODY + SWORD + SHIELD + "hands with fingers easy\n" + MOVES), art / "sword")
    first, easy = Pose(knight[0]), Pose(data)

    def bent(clip, i):
        fore, hand = (clip.world(name, i)[:3, :3] for name in ("forearm_right", "hand_right"))
        return np.degrees(np.arccos(np.clip(-fore[:, 1] @ hand @ (holding.GRIP.T @ (0, -1.0, 0)), -1, 1)))

    def fist(clip, i):
        """Where the right hand is, as the chest sees it."""
        return (np.linalg.inv(clip.world("chest", i)) @ clip.world("hand_right", i))[:3, 3]

    begins = [i["start_s"] for i in report["intervals"]]
    there = lambda clip: np.array([fist(clip, clip.at(seconds)) for seconds in begins])  # noqa: E731
    assert bent(easy, easy.at(0.0)) < bent(first, first.at(0.0)) - 8
    # The fist is where it rests at the first moment of every movement. Without the word it is where the next moments let it be.
    assert np.linalg.norm(there(easy) - there(easy)[0], axis=1).max() < 0.005 < 0.02 < np.linalg.norm(there(first) - there(first)[0], axis=1).max()
    assert max(bent(easy, easy.at(seconds)) for seconds in begins) < bent(easy, easy.at(0.0)) + 1
    # The sword stands as the motion asks, and keeps the line of its stroke.
    blow = next(i for i in report["intervals"] if "strike" in i)
    swing = np.linspace(blow["start_s"] + 0.4 * (blow["contact_s"] - blow["start_s"]), blow["contact_s"] + 0.5 * (blow["end_s"] - blow["contact_s"]), 9)
    for seconds, most in [(0.1, 10), (0.5, 10), (0.9, 10), *((moment, 3) for moment in swing)]:
        one, two = (clip.world("weapon", clip.at(seconds))[:3, 1] for clip in (plain, easy))
        assert np.degrees(np.arccos(np.clip(one @ two / np.linalg.norm(one) / np.linalg.norm(two), -1, 1))) < most
    assert len(easy.times) == len(first.times)


def flat(clip, seconds):
    """Where the flat side of a blade looks at a moment."""
    node = clip.nodes[clip.ids["weapon"]]
    points = _accessor(clip.doc, clip.blob, clip.doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"], "VEC3")
    side = clip.world("weapon", clip.at(seconds))[:3, :3] @ np.linalg.eigh(np.cov(points.T))[1][:, 0]
    return side / np.linalg.norm(side)


def test_told_so_a_weapon_lies_in_the_fist_as_the_motion_turns_it(art, knight):
    """A hand with fingers turns the edge ahead for a blow. Told so, it holds a sword as the kit's fist does, which does not let go."""
    plain = Pose(embody.preview(parse(BODY + SWORD + SHIELD + MOVES), art / "sword")[0])
    data, report = embody.preview(parse(BODY + SWORD + SHIELD + "hands with fingers firm\n" + MOVES), art / "sword")
    off = lambda clip, moments: max(np.degrees(np.arccos(min(1.0, abs(flat(clip, t) @ flat(plain, t))))) for t in moments)  # noqa: E731
    blow = next(i for i in report["intervals"] if "strike" in i)
    swing = np.linspace(blow["start_s"] + 0.4 * (blow["contact_s"] - blow["start_s"]), blow["contact_s"] + 0.5 * (blow["end_s"] - blow["contact_s"]), 9)
    assert off(Pose(data), swing) < 5 < 40 < off(Pose(knight[0]), swing)
    assert report["hands"]["edge_shifts_for_a_blow_deg"]["right"] == []


def test_a_thing_that_does_not_turn_in_the_fist_lies_as_near_to_the_motion_as_it_can():
    turn = np.linspace(-3.0, 3.0, 40)
    axes = Rotation.from_euler("zxy", np.column_stack([0.3 * turn, np.sin(turn), turn])).as_matrix()
    about_shaft = Rotation.from_euler("y", 1.5 * np.sin(turn)[:, None]).as_matrix()
    assert np.allclose(holding._as_moved(axes, axes @ about_shaft), 1.5 * np.sin(turn))
    # A shaft that leans in the fist: the turn about it is still the one that brings the edge nearest.
    leans = Rotation.from_euler("x", 0.5).as_matrix()
    found = holding._as_moved(axes, axes @ leans @ about_shaft)
    near = lambda angle: np.einsum("nij,nij->n", axes @ Rotation.from_euler("y", angle[:, None]).as_matrix(), axes @ leans @ about_shaft)  # noqa: E731
    assert all((near(found) >= near(found + step) - 1e-9).all() for step in (-0.05, 0.05))


def test_a_shield_is_carried_outside_a_body_that_is_stouter_than_the_motion_thinks():
    turn, height = (m.ravel() for m in np.meshgrid(np.linspace(0, 2 * np.pi, 90), np.linspace(-0.3, 0.3, 40)))
    barrel = np.column_stack([0.25 * np.sin(turn), height, 0.25 * np.cos(turn)])
    pitch, count = 0.02, 40
    nodes = [{"translation": (0, 1, 0), "children": [1]}, {"translation": (0, 0.2, 0)}, {"translation": (0.0, -0.1, 0.06)}]
    scene = SimpleNamespace(ids={"body": 0, "chest": 1, "shield": 2}, doc={"nodes": nodes})
    # A board in front of the forearm, as wide as the chest. The kit carries it where a slim chest would be.
    board = np.array([(x, y, 0.0) for x in np.linspace(-0.2, 0.2, 9) for y in np.linspace(-0.2, 0.2, 9)])
    task = SimpleNamespace(trunk={"chest": barrel, "body": np.zeros((0, 3))}, pitch=pitch, guard=board)
    arm = SimpleNamespace(shoulder=np.array([0.3, 0.2, 0.0]), upper=0.3)
    still = np.broadcast_to(np.eye(3), (count, 3, 3))
    upper, moved = holding._clear(scene, task, [{}] * count, arm, still, still)
    place = lambda turns: (arm.shoulder - arm.upper * turns[:, :, 1])[:, None] + np.array(nodes[2]["translation"]) + board  # noqa: E731
    far = lambda points: np.hypot(points[..., 0], points[..., 2])  # noqa: E731
    assert far(place(still)).min() < 0.2 and far(place(upper)).min() > 0.25 and 0.05 < moved < holding.FAR * pitch
    # One that hangs beside the body stays where it is.
    arm = SimpleNamespace(shoulder=np.array([0.7, 0.2, 0.0]), upper=0.3)
    upper, moved = holding._clear(scene, task, [{}] * count, arm, still, still)
    assert np.allclose(upper, still) and moved == 0


def test_the_points_on_a_thing_are_as_far_apart_as_asked():
    """A shape of many small triangles must not give a point for each of them: every one is asked again for every moment of a clip."""
    disc = trimesh.creation.cylinder(radius=0.4, height=0.05).subdivide().subdivide().subdivide()
    points = holding.spread(disc.vertices, disc.faces, 0.06)
    assert len(disc.faces) > 5000 and 150 < len(points) < 700
    # And none of the thing is left out: every corner of it has a point within a cell.
    assert np.linalg.norm(disc.vertices[:, None] - points[None], axis=2).min(axis=1).max() < 0.06 * 3**0.5


def test_the_arm_of_a_shield_keeps_its_slope(art, knight):
    """A shield looks where the forearm that carries it points it. Hands with fingers move that arm and do not turn the shield."""
    plain = Pose(embody.preview(parse(BODY + SWORD + SHIELD + MOVES), art / "sword")[0])
    held = Pose(knight[0])
    assert knight[1]["hands"]["shield_carried_out_m"] >= 0
    for seconds in np.linspace(0, held.times[-1], 12):
        one, two = (clip.world("shield", clip.at(seconds))[:3, :3] for clip in (plain, held))
        one, two = one / np.linalg.norm(one[:, 0]), two / np.linalg.norm(two[:, 0])
        assert np.degrees(np.arccos(np.clip((np.trace(one.T @ two) - 1) / 2, -1, 1))) < 3


def fist(back, seed=3):
    """A drawn fist as points on a barrel: its back in the colours `back` gives for a random number, a steel sleeve over the wrist, a
    dark line between fingers, blue cloth that got onto it, and a side towards the thigh that no drawing shows."""
    rng, pitch = np.random.default_rng(seed), 0.02
    along, turn = rng.uniform(-1, 4.5, 120000), rng.uniform(-np.pi, np.pi, 120000)
    points = np.column_stack([2.2 * pitch * np.cos(turn), -pitch * along, 2.2 * pitch * np.sin(turn)])
    patch = np.random.default_rng(1).uniform(0, 1, (12, 24))[np.floor((along + 1) * 2).astype(int), np.floor((turn + np.pi) / (2 * np.pi) * 24).astype(int) % 24]
    colour, drawn = back(patch), np.abs(turn) < 2.0
    colour[along < 0.8] = 150, 155, 165
    colour[np.abs(turn - 0.5) < 0.05] *= 0.2
    colour[(turn > 1.6) & drawn] = 30, 50, 140
    colour[~drawn] = 110, 70, 25
    place = np.zeros(3), np.array([0.0, -1.0, 0.0]), np.eye(3), pitch
    return points, colour, drawn, place


def test_a_hand_has_the_skin_that_was_drawn_with_its_contrast_and_nothing_else():
    green = lambda patch: np.where((patch > 0.7)[:, None], (150.0, 175, 80), (85.0, 120, 45))  # noqa: E731
    points, colour, drawn, place = fist(green)
    skin_, _ = holding._skin(points, colour, drawn, place)
    seen = skin_.reshape(-1, 3)
    # Neither sleeve nor cloth, neither lines nor the blur of what was not drawn: green all over, in both of its tones.
    assert ((seen[:, 1] > seen[:, 0]) & (seen[:, 0] > seen[:, 2])).mean() > 0.99
    light = seen.mean(axis=1)
    assert np.quantile(light, 0.95) > 1.5 * np.quantile(light, 0.2) and light.min() > 60
    # The paint runs on from the back of the hand along the fingers, also where the drawn fist ended.
    hand = holding.shape("grip", 0.8)
    mesh, faces = holding._mesh(hand, (1.0, 1.3))
    flat = holding._straight(mesh, hand, holding._distance(mesh, hand, (1.0, 1.3))[1])
    assert flat[:, 2].max() > 8.5 and np.allclose(flat[mesh[:, 2] < 0], mesh[mesh[:, 2] < 0])
    long = np.linalg.norm(flat[faces[:, 0]] - flat[faces[:, 1]], axis=1)
    assert np.quantile(long, 0.98) < 3 * np.linalg.norm(mesh[faces[:, 0]] - mesh[faces[:, 1]], axis=1).max()


def test_a_fist_drawn_in_steel_becomes_a_gauntlet():
    steel = lambda patch: np.repeat((25 + 215 * patch**4)[:, None], 3, axis=1)  # noqa: E731
    warm = lambda patch: steel(patch) * np.where((patch > 0.7)[:, None], 1.0, (1.0, 0.7, 0.45))  # noqa: E731
    leather = lambda patch: np.repeat((45 + 40 * patch)[:, None], 3, axis=1)  # noqa: E731
    wet = lambda patch: steel(patch) * (1.0, 0.8, 0.6)  # noqa: E731
    is_steel = {}
    for name, back in (("steel", steel), ("warm", warm), ("leather", leather), ("wet", wet)):
        tint, shine = holding._steel(holding._skin(*fist(back))[1])
        is_steel[name] = tint < holding.TINT and shine > holding.SHINE
    # Steel may mirror something warm. Grey leather has no mirror in it, and wet skin shines in its own color.
    assert is_steel == {"steel": True, "warm": True, "leather": False, "wet": False}
    bare, plated = (holding._mesh(holding.shape("grip", 0.8, steel), (1.0, 1.3))[0] for steel in (False, True))
    # Plates over its back, nothing in its palm, where the shaft lies.
    assert plated[:, 0].min() < bare[:, 0].min() - 0.15
    middle = holding.shape("grip", 0.8).middle
    inner = [np.hypot(*(p[np.abs(p[:, 1]) < 1.6] - middle)[:, [0, 2]].T).min() for p in (bare, plated)]
    assert abs(inner[0] - inner[1]) < 0.1


def test_a_wide_sleeve_stays_when_the_fist_in_it_goes():
    def tube(radius, low, high, open_, first):
        """Points along and around a wrist, in finger's breadths, and the triangles between them."""
        along, turn = np.meshgrid(np.arange(low, high, 0.25), np.linspace(-np.pi, np.pi, 48, endpoint=False), indexing="ij")
        i, j = np.meshgrid(np.arange(len(along) - 1), np.arange(open_, 48), indexing="ij")
        k = lambda i, j: (first + i * 48 + j % 48).ravel()  # noqa: E731
        faces = np.concatenate([np.stack([k(i, j), k(i + 1, j), k(i, j + 1)], axis=1), np.stack([k(i, j + 1), k(i + 1, j), k(i + 1, j + 1)], axis=1)])
        return along.ravel(), turn.ravel(), np.full(along.size, radius), faces

    # The sleeve is cut open at the front, ends below the wrist and hangs on the knuckles by one corner.
    arm = tube(1.2, -3, 6, 0, 0)
    sleeve = tube(3.0, -3, 5, 12, len(arm[0]))
    along, turn, off = (np.concatenate([arm[i], sleeve[i]]) for i in range(3))
    faces = np.concatenate([arm[3], sleeve[3], [[33 * 48 + 20, 34 * 48 + 20, len(arm[0]) + 31 * 48 + 20]]])
    points = np.stack([off * np.cos(turn), -along, off * np.sin(turn)], axis=1)
    alone = np.arange(len(points)) < len(arm[0])
    mine = holding._limb(points, faces, np.ones(len(points), bool), along, off, turn)
    cloth = np.unique(sleeve[3])
    assert mine[alone].all() and mine[cloth].mean() < 0.02
    # An arm without a sleeve is an arm all over.
    assert holding._limb(points, faces, alone, along, off, turn)[alone].all()


@pytest.mark.parametrize("fist", [((0.63, 0.82, -0.12), (0.63, 0.82, 0.12), 0.09), ((0.64, 0.82, 0), (0.8, 0.44, 0), 0.045)])
def test_nothing_of_the_drawn_fist_is_left_however_large_or_long_it_was(art, tmp_path, fist):
    shutil.copytree(art / "axe", tmp_path / "ogre")
    mesh = person(fist)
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
            # Not as far as it goes to the side and to the back at once.
            assert bent < max(*np.abs(limits["aside"]), *np.abs(limits["bend"])) + 4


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


def test_a_hand_that_helps_takes_the_haft_the_way_round_that_asks_less_of_its_wrist(art, woodcutter):
    """A second hand can close on a haft with its thumb to either end of it. Told that wrists are to be at ease, it takes the way
    round that asks less of its wrist, keeps it through the clip, and still closes on the haft."""
    more = 'phase e swing weapon 1.0 1 "e"\nstrike c cleave\nstrike e sweep\n'

    def bent(data):
        """How far the left wrist is bent, in every third moment."""
        clip = Pose(data)
        turns = [[clip.world(name, i)[:3, :3] for name in ("forearm_left", "hand_left")] for i in range(0, len(clip.times), 3)]
        return np.degrees([np.arccos(np.clip(-fore[:, 1] @ hand @ (holding.GRIP.T @ (0, -1.0, 0)), -1, 1)) for fore, hand in turns])

    for stance, turned in (("spear", True), ("ready", False)):
        words = BODY + AXE + f"stance {stance}\n" + "{}" + MOVES + more
        first = woodcutter if stance == "ready" else embody.preview(parse(words.format(HANDS)), art / "axe")
        made = [first, embody.preview(parse(words.format("hands with fingers easy\n")), art / "axe")]
        (plain, easy), (was, now) = [report["hands"] for _, report in made], [bent(data) for data, _ in made]
        assert "second_hand_turned_round" not in plain and easy["second_hand_turned_round"] == turned
        assert easy["second_hand"]["moments"] >= plain["second_hand"]["moments"] and easy["second_hand"]["off_m"] < 0.02
        assert now.max() < was.max() - 5 and now.mean() < was.mean() if turned else abs(now.mean() - was.mean()) < 1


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


def test_a_thrown_axe_leaves_an_open_hand_and_the_next_one_comes_from_the_belt(art):
    data, report = embody.preview(parse(BODY + AXE + HANDS + MOVES + "strike c throw\n"), art / "axe")
    clip = Pose(data)
    blow = next(i for i in report["intervals"] if "strike" in i)
    axe, closed, open_ = (_accessor(clip.doc, clip.blob, clip.tracks[clip.ids[name], "scale"]["output"], "VEC3")[:, 0] for name in ("weapon", "grip_right", "open_right"))
    gone = (clip.times >= blow["contact_s"] - 1e-4) & (clip.times < blow["release"]["back_s"] - 1e-4)
    # The hand opens where the axe goes, and has it everywhere else in the clip.
    assert np.array_equal(axe < 0.5, gone) and np.array_equal(closed > 0.5, ~gone) and np.array_equal(open_ > 0.5, gone)
    hand = np.stack([clip.world("hand_right", i)[:3, 3] for i in range(len(clip.times))])
    behind, leaves = (int(np.abs(clip.times - t).argmin()) for t in (blow["start_s"] + 0.22 * (blow["end_s"] - blow["start_s"]), blow["contact_s"]))
    shoulder = clip.world("arm_right", leaves)[:3, 3]
    reach = sum(np.linalg.norm(clip.world(b, leaves)[:3, 3] - clip.world(a, leaves)[:3, 3]) for a, b in (("arm_right", "forearm_right"), ("forearm_right", "hand_right")))
    # From behind the shoulder to the full length of the arm.
    assert hand[leaves, 2] - hand[behind, 2] > reach and np.linalg.norm(hand[leaves] - shoulder) > 0.9 * reach


def test_a_spear_keeps_its_point_ahead_until_it_leaves(art):
    data, report = embody.preview(parse(BODY + AXE + HANDS + MOVES + "strike c hurl\n"), art / "axe")
    clip = Pose(data)
    blow = next(i for i in report["intervals"] if "strike" in i)
    drawn = blow["start_s"] + 0.26 * (blow["end_s"] - blow["start_s"])
    held = [i for i, t in enumerate(clip.times) if drawn - 1e-4 <= t < blow["contact_s"] - 1e-4]
    ahead = [clip.world("weapon", i)[2, 1] / np.linalg.norm(clip.world("weapon", i)[:3, 1]) for i in held]
    hand, head = (np.stack([clip.world(name, i)[:3, 3] for i in held]) for name in ("hand_right", "head"))
    assert len(held) > 3 and min(ahead) > 0.8 and (hand[:, 1] > head[:, 1]).all()


def test_finger_size_changes_binding_without_redrawing_the_body():
    from text2model_forge.asset_language.program import recipes

    plain = recipes(parse(BODY + AXE + MOVES))
    fingers = recipes(parse(BODY + AXE + HANDS + MOVES))
    wide = recipes(parse(BODY + AXE + "hands with fingers wide 0.09\n" + MOVES))
    assert plain["shape/body"] == fingers["shape/body"] == wide["shape/body"]
    assert len({jobs["bind/body"] for jobs in (plain, fingers, wide)}) == 3


def test_fitting_precedes_finger_measurement_and_release(art, tmp_path):
    from text2model_forge.asset_language import sprite_audit

    folder = tmp_path / "wide"
    shutil.copytree(art / "axe", folder)
    # A straight haft with enough cross sections for the taper and an exactly known radius.
    outline = [(0, 0), *((0.09, y) for y in np.linspace(0, 1, 201)), (0, 1)]
    shaft = trimesh.creation.revolve(outline, sections=32)
    shaft.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    shaft.export(folder / "weapon" / "mesh.glb")
    silhouette(shaft, STEEL).save(folder / "weapon" / "front.png")
    source = BODY + AXE + MOVES + "hands with fingers wide 0.06\nfree_arms body\nfit_grip weapon\nstrike c throw\n"
    data, report = embody.preview(parse(source), folder)
    assert report["binding"]["free_arms"]["bridges_removed"] == 0
    assert report["intervals"][2]["release"]["detach"]
    fit = report["equipment"][0]["grip_fit"]
    assert fit["changed"]
    radius = report["hands"]["things"]["weapon"]["radius_m"]
    fitted = fit["radius_before_m"] * fit["scale"]
    # The hand solver estimates area on a grid with six cells per finger.
    assert radius == pytest.approx(fitted, abs=report["hands"]["finger_m"] / 6)
    assert sprite_audit.grips(data, report)[0]["surface_m"] == pytest.approx(fitted, abs=0.002)


@pytest.mark.parametrize("who, slot", [("knight", "weapon"), ("archer", "bow")])
def test_grip_audit_uses_the_centre_of_the_generated_hand(request, who, slot):
    from text2model_forge.asset_language import sprite_audit

    data, report = request.getfixturevalue(who)
    measured, = sprite_audit.grips(data, report)
    # The nearest surface of a noncircular section can be closer than its area-equivalent radius.
    assert 0 < measured["surface_m"] <= report["hands"]["things"][slot]["radius_m"]
    assert abs(measured["winding"]) == pytest.approx(1.0, abs=0.01)
