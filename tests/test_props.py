"""A prop made on its own: where it is held, which way it points, how big it is."""
from __future__ import annotations

from pathlib import Path
import runpy

import numpy as np
import pytest

from text2model_forge.articulation import props


def test_socket_frame_preserves_prop_winding_and_direction():
    frame_for = runpy.run_path(str(Path(__file__).resolve().parents[1] / "resources/adapters/attach_props.py"))["_socket_frame"]
    for across, forward in (((1., 0., 0.), (0., -0.8, 0.6)), ((0., 0., -1.), (1., 0., 0.)),
                            ((0., 0., -1.), (-1., 0., 0.))):
        frame = frame_for(across, forward)
        assert np.linalg.det(frame) == pytest.approx(1.0)
        np.testing.assert_allclose(frame[:, 0], across)
        np.testing.assert_allclose(frame[:, 1], forward)
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-7)
    with pytest.raises(ValueError, match="Degenerate"):
        frame_for((1., 0., 0.), (1., 0., 0.))


def box(low, high, n=400, seed=0):
    return np.random.default_rng(seed).uniform(low, high, size=(n, 3))


def sword():
    """Along x: pommel end at 0, handle to 0.2, a cross-guard at 0.2, a tapering blade to 1.0."""
    handle = box((0.0, -0.02, -0.02), (0.2, 0.02, 0.02), seed=1)
    guard = box((0.2, -0.13, -0.02), (0.23, 0.13, 0.02), seed=2)
    blade = box((0.23, -1.0, -0.006), (1.0, 1.0, 0.006), n=1500, seed=3)
    blade[:, 1] *= 0.035 * (1.0 - 0.7 * (blade[:, 0] - 0.23) / 0.77)          # tapers toward the tip
    return np.concatenate([handle, guard, blade])


def axe():
    """Along x: the butt at 0, a haft to 1.0, the head on one side near the far end."""
    haft = box((0.0, -0.02, -0.02), (1.0, 0.02, 0.02), n=900, seed=4)
    head = box((0.78, -0.02, -0.015), (0.95, 0.30, 0.015), n=700, seed=5)
    return np.concatenate([haft, head])


def staff():
    shaft = box((0.0, -0.015, -0.015), (1.5, 0.015, 0.015), n=1200, seed=6)
    knob = box((1.4, -0.07, -0.07), (1.5, 0.07, 0.07), n=300, seed=7)
    return np.concatenate([shaft, knob])


def shield():
    """A round shield in the xy plane, its face bulging toward +z."""
    rng = np.random.default_rng(8)
    r, a = 0.4 * np.sqrt(rng.uniform(0, 1, 3000)), rng.uniform(0, 2 * np.pi, 3000)
    bulge = 0.08 * (1 - (r / 0.4) ** 2)
    z = bulge + rng.uniform(-0.015, 0.015, 3000)
    return np.column_stack([r * np.cos(a), 0.8 * r * np.sin(a), z])        # a little taller than wide


def turned(points, seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    shift = rng.normal(size=3)
    return points @ q.T + shift, q, shift


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_sword_is_held_between_its_guard_and_its_pommel_and_points_along_its_blade(seed: int) -> None:
    points, q, shift = turned(sword(), seed)                                   # a generated prop lies any way round
    held = props.grip(points, "blade")
    assert np.allclose(held["point"], np.array([0.1, 0, 0]) @ q.T + shift, atol=0.035)
    assert held["axis"] @ (np.array([1.0, 0, 0]) @ q.T) > 0.99
    assert abs(held["length"] - 1.0) < 0.03


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_axe_is_held_low_on_its_haft_and_points_at_its_head(seed: int) -> None:
    points, q, shift = turned(axe(), seed)
    held = props.grip(points, "hafted")
    place = (held["point"] - shift) @ q                                         # back in the axe's own frame
    assert 0.15 < place[0] < 0.35 and held["axis"] @ (np.array([1.0, 0, 0]) @ q.T) > 0.95


def test_a_staff_is_held_below_its_middle_with_its_head_up_and_a_shield_at_the_centre_of_its_back() -> None:
    points, q, shift = turned(staff(), 3)
    held = props.grip(points, "pole")
    place = (held["point"] - shift) @ q
    assert 0.55 < place[0] < 0.80 and held["axis"] @ (np.array([1.0, 0, 0]) @ q.T) > 0.99    # 45% of 1.5 from the foot
    points, q, shift = turned(shield(), 4)
    held = props.grip(points, "shield")
    place = (held["point"] - shift) @ q
    assert np.linalg.norm(place[:2]) < 0.03 and place[2] < 0.08                # the middle of the disc, behind the bulge
    assert held["axis"] @ (np.array([0, 0, 1.0]) @ q.T) > 0.99                  # the face points away from the arm
    assert abs(held["across"] @ (np.array([1.0, 0, 0]) @ q.T)) > 0.99          # its long side, for the strap


def test_a_fitted_prop_sits_on_the_grip_socket_at_its_owners_size() -> None:
    """The motion step's socket holds a mesh whose grip is the origin and which runs along +Y."""
    points, _, _ = turned(sword(), 5)
    local, report = props.fitted(points, "blade", "A longsword held in the right hand.", body_height=1.8)
    assert report["length_h"] == props.LENGTH["longsword"] and abs(np.ptp(local[:, 1]) - 0.62 * 1.8) < 0.04
    assert local[:, 1].max() > 0.85 and -0.2 < local[:, 1].min() < -0.05       # blade ahead of the hand, pommel just behind it
    assert np.abs(local[:, [0, 2]]).max() < 0.3                                # and it runs along Y, nothing sticks far sideways


def test_the_words_of_the_brief_say_what_kind_of_thing_it_is_and_how_long() -> None:
    assert [props.kind_of(text) for text in ("A longsword held in the right hand.", "a two-handed axe", "a wooden staff",
                                             "A round shield strapped to the left arm", "a wooden bow", "a dagger", "a lantern")] == \
        ["blade", "hafted", "pole", "shield", "bow", "blade", None]
    assert props.length_of("a two-handed axe", "hafted") == pytest.approx(0.45 * 1.3)
    assert props.length_of("a small dagger", "blade") == pytest.approx(0.22 * 0.8)
    assert props.length_of("a curved scimitar", "blade") == 0.55


def dagger():
    """Along x: pommel at 0, a handle a third of the whole, a cross-guard at 0.32, a blade to 1.0."""
    pommel = box((0.0, -0.035, -0.035), (0.05, 0.035, 0.035), n=200, seed=11)
    handle = box((0.05, -0.02, -0.02), (0.30, 0.02, 0.02), seed=12)
    guard = box((0.30, -0.14, -0.02), (0.34, 0.14, 0.02), seed=13)
    blade = box((0.34, -1.0, -0.006), (1.0, 1.0, 0.006), n=1200, seed=14)
    blade[:, 1] *= 0.04 * (1.0 - 0.9 * (blade[:, 0] - 0.34) / 0.66)
    return np.concatenate([pommel, handle, guard, blade])


def test_a_dagger_whose_guard_sits_a_third_of_the_way_along_is_held_by_its_handle() -> None:
    """18 December, on the first dagger made alone: the rule wanted the guard in the outer 30%, found none, took the thin
    tip for the handle and held the dagger by its point."""
    points, q, shift = turned(dagger(), 6)
    held = props.grip(points, "blade")
    place = (held["point"] - shift) @ q
    assert 0.08 < place[0] < 0.26 and held["axis"] @ (np.array([1.0, 0, 0]) @ q.T) > 0.99


def test_a_stray_fragment_is_not_what_is_held() -> None:
    """The first staff made alone came with a speck a body length away; it widened the slice at one end and the staff was
    held upside down. With the faces, only the largest connected piece is read."""
    points = staff()
    order = np.argsort(points[:, 0])
    points = points[order]
    faces = np.array([[i, i + 1, i + 2] for i in range(len(points) - 2)])              # one connected strip
    speck = np.array([[-0.6, -1.1, 0.0], [-0.6, -1.08, 0.0], [-0.58, -1.1, 0.0]])
    both = np.concatenate([points, speck])
    all_faces = np.concatenate([faces, [[len(points), len(points) + 1, len(points) + 2]]])
    assert len(props.main_piece(both, all_faces)) == len(points)
    alone = props.grip(points, "pole")
    cleaned = props.grip(both, "pole", all_faces)
    assert np.allclose(cleaned["point"], alone["point"], atol=1e-9) and cleaned["axis"] @ np.array([1.0, 0, 0]) > 0.99
    assert abs(cleaned["length"] - 1.5) < 0.02 and props.grip(both, "pole")["length"] > 1.9   # without the faces the speck counts


def test_a_made_prop_is_placed_for_the_grip_socket_with_its_paint(tmp_path) -> None:
    """The motion step hangs its own sword on the hand's grip socket, grip at the origin and blade along +Y. A prop made on
    its own goes there in its place: its largest piece, sized for its owner, its paint kept, a stray fragment dropped."""
    import trimesh

    # One connected surface shaped as a sword along x: a box from 0 to 1, subdivided, its width set by where along it is.
    body = trimesh.creation.box(extents=(1.0, 1.0, 1.0), transform=trimesh.transformations.translation_matrix((0.5, 0, 0)))
    for _ in range(5):
        body = body.subdivide()
    x = body.vertices[:, 0]
    width = np.where(x < 0.2, 0.04, np.where(x < 0.23, 0.26, 0.07 * (1.0 - 0.7 * (x - 0.23) / 0.77)))
    depth = np.where(x < 0.23, 0.04, 0.012)
    body.vertices[:, 1] *= width
    body.vertices[:, 2] *= depth
    speck = trimesh.creation.icosphere(subdivisions=1, radius=0.01)
    speck.apply_translation((0.5, 0.6, 0))
    sword_mesh = trimesh.util.concatenate([body, speck])
    sword_mesh.visual.vertex_colors = np.tile([180, 30, 30, 255], (len(sword_mesh.vertices), 1))
    glb = tmp_path / "sword.glb"
    sword_mesh.export(glb)

    record = props.placement(glb, "A steel longsword", body_height=1.8, target=tmp_path / "placed.npz")
    data = np.load(tmp_path / "placed.npz")
    assert record["kind"] == "blade" and abs(np.ptp(data["vertices"][:, 1]) - props.LENGTH["longsword"] * 1.8) < 0.03
    assert data["vertices"][:, 1].max() > 0.8 and data["vertices"][:, 1].min() < 0           # the blade ahead of the hand
    assert np.abs(data["colours"] - np.array([180, 30, 30]) / 255).max() < 0.02            # the paint kept
    assert len(data["faces"]) and data["faces"].max() < len(data["vertices"])
    assert np.linalg.norm(data["vertices"], axis=1).max() < 1.2                            # the speck is not part of it


def test_a_word_that_only_ends_like_a_prop_is_not_one() -> None:
    """"elbow" ends with "bow": a requirement about elbow guards was read as a carried thing, and with props made apart
    it would have been cut from the body's description (19 December). Plurals name their prop."""
    assert props.prop_word("longswords") == "sword" and props.prop_word("axes") == "axe" and props.prop_word("Shield,") == "shield"
    assert props.prop_word("elbow") is None and props.prop_word("elbows") is None and props.prop_word("rainbow") is None
    assert props.prop_word("crossbow") == "bow" and props.prop_word("knight") is None
    assert props.kind_of("spiked elbow guards") is None and props.kind_of("two rusty swords") == "blade"
    assert props.kind_of("a sword staff") == "pole" and props.kind_of("a round shield") == "shield"


def test_a_joined_prop_takes_every_colour_layer_of_the_body_as_the_body_stores_it() -> None:
    """The first knight made with props apart was delivered white: his paint is stored per corner and the prop's was
    made per vertex under the same name, so Blender's join gave the layer to the prop and left the body white (38% of
    the surface, exactly the body's share; proven on that knight's files, 0.01% white after). The script is Blender's, so
    this pins what it does."""
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "resources/adapters/attach_props.py").read_text(encoding="utf-8")
    assert "for layer in body.color_attributes:" in script
    assert "mesh.color_attributes.new(name=layer.name, type=layer.data_type, domain=layer.domain)" in script
    assert 'rgba[corner] if layer.domain == "CORNER" else rgba' in script
    assert 'domain="POINT"' not in script


def _box(tmp_path, name, extents):
    import trimesh

    mesh = trimesh.creation.box(extents=extents)
    for _ in range(3):
        mesh = mesh.subdivide()
    path = tmp_path / f"{name}.glb"
    mesh.export(path)
    return path


def test_a_made_prop_that_is_plainly_not_its_kind_is_measured_out(tmp_path) -> None:
    """A longsword was delivered as a flat plate (0.74 as wide as it is long), 19 December."""
    good = props.read(_box(tmp_path, "sword", (0.05, 0.01, 1.0)))[0]
    plate = props.read(_box(tmp_path, "plate", (0.74, 0.03, 1.0)))[0]
    assert props.kind_fit(good, "blade")[0] and not props.kind_fit(plate, "blade")[0]
    assert props.kind_fit(props.read(_box(tmp_path, "shield", (0.9, 0.1, 1.0)))[0], "shield")[0]
    assert not props.kind_fit(good, "shield")[0]                                     # a stick is not a shield


def test_a_wrong_prop_is_made_once_more_and_the_right_one_is_kept(tmp_path) -> None:
    from types import SimpleNamespace

    from text2model_forge.make import make_props_apart

    sword = SimpleNamespace(equipment_id="longsword", category="weapon", side="right", description="A longsword held in the right hand.")
    spec = SimpleNamespace(equipment=[sword], materials=["metal"])
    plate, good = _box(tmp_path, "plate2", (0.74, 0.03, 1.0)), _box(tmp_path, "good2", (0.05, 0.01, 1.0))
    asked: list = []

    def make(prop_id, brief):
        asked.append(prop_id)
        return plate if len(asked) == 1 else good

    made = make_props_apart(lambda brief: spec, make, "A knight", "r1")
    assert asked == ["r1-prop-longsword", "r1-prop-longsword-again"] and Path(made[0]["glb"]) == good
    asked.clear()
    said: list = []
    made = make_props_apart(lambda brief: spec, lambda prop_id, brief: (asked.append(prop_id), plate)[1], "A knight", "r2",
                            tell=said.append)
    assert len(asked) == 2 and Path(made[0]["glb"]) == plate and any("still not right" in line for line in said)
    asked.clear()
    made = make_props_apart(lambda brief: spec, lambda prop_id, brief: (asked.append(prop_id), good)[1], "A knight", "r3")
    assert asked == ["r3-prop-longsword"]                                            # a good one is not made again
