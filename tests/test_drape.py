"""Long clothes of a sculpted body, on a body in a robe made of capsules."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from test_sculpted_fighter import BACK, FRONT, SHOULDER, WORDS, WRIST, Pose, person, silhouette, skin

from text2model_forge.asset_language import drape, embody
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.syntax import expanded_source, parse
from text2model_forge.asset_language.timing import _accessor

ALONE = "\n".join(line for line in WORDS.splitlines() if "weapon" not in line and "shield" not in line) + "\n"
MOVES = 'phase a idle body 1.0 1 "a"\nphase b run body 1.0 1 "b"\nphase c hit body 0.5 1 "c"\nphase d fall body 1.2 1 "d"\n'
HEM = 0.36


def robe():
    """A shell around both legs with air between them, open below, and each hand grown together with it."""
    turn = np.linspace(-np.pi / 2, np.pi / 2, 17)
    shell = [((0.2 * np.cos(t), 0.93, 0.17 * np.sin(t)), (0.36 * np.cos(t), HEM, 0.25 * np.sin(t)), 0.026) for t in turn]
    return [*shell, ((0.64, 0.8, 0), (0.24, 0.78, 0), 0.04)]


def drawn(root, mesh):
    (root / "body").mkdir()
    mesh.export(root / "body" / "mesh.glb")
    silhouette(mesh, FRONT).save(root / "body" / "front.png")
    silhouette(mesh, BACK, -1).save(root / "body" / "back.png")
    return root


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return drawn(tmp_path_factory.mktemp("robe"), person(*robe()))


@pytest.fixture(scope="module")
def hung(art):
    return embody.preview(parse(ALONE + "drape body\n" + MOVES), art)


def skin_of(clip):
    """Points of the figure, and for each the full row of its weights."""
    figure = next(m for m in clip.doc["meshes"] if m["name"] == "figure")["primitives"][0]["attributes"]
    place, weights = _accessor(clip.doc, clip.blob, figure["POSITION"], "VEC3"), _accessor(clip.doc, clip.blob, figure["WEIGHTS_0"], "VEC4")
    entry = clip.doc["accessors"][figure["JOINTS_0"]]
    owner = np.frombuffer(clip.blob, "<u2", 4 * entry["count"], clip.doc["bufferViews"][entry["bufferView"]]["byteOffset"]).reshape(-1, 4)
    names = [clip.doc["nodes"][i]["name"] for i in clip.doc["skins"][0]["joints"]]
    return place, weights, owner, names


def posed(clip, seconds):
    """The figure as a viewer shows it at one moment."""
    place, weights, owner, names = skin_of(clip)
    entry = clip.doc["accessors"][clip.doc["skins"][0]["inverseBindMatrices"]]
    back = np.frombuffer(clip.blob, "<f4", 16 * len(names), clip.doc["bufferViews"][entry["bufferView"]]["byteOffset"]).reshape(-1, 4, 4).swapaxes(1, 2)
    turn = np.stack([clip.world(name, clip.at(seconds)) @ inverse for name, inverse in zip(names, back)])
    points = np.column_stack([place, np.ones(len(place))])
    return np.einsum("ni,nijk,nk->nj", weights, turn[owner], points)[:, :3]


def test_the_line_is_read_and_written_and_older_programs_stay_as_they_were():
    plain, said = parse(ALONE), parse(ALONE + "drape body waist 0.55 hem 0.2\n")
    assert parse(expanded_source(said)) == said
    assert "drape" not in plain.model_dump()["parts"][0] and "drape" not in expanded_source(plain)
    assert parse(ALONE + "drape body\n").revision != plain.revision
    for line, reason in (("drape head", "sculpt"), ("drape body waist 0.4 hem 0.5", "below")):
        with pytest.raises(ValueError, match=reason):
            parse(ALONE + line + "\n")


def test_strips_leave_the_legs_their_skin(art, tmp_path):
    said = parse(ALONE + "drape body strips\n")
    assert parse(expanded_source(said)) == said and said.revision != parse(ALONE + "drape body\n").revision
    # A strip from the belt to below the knees, in front and behind, between two bare legs.
    strip = [((x, 0.95, z), (x, HEM, 1.4 * z), 0.02) for x in (-0.03, 0.0, 0.03) for z in (0.15, -0.15)]
    bare = drawn(tmp_path, person(*strip))
    taken = {}
    for words in ("drape body", "drape body strips"):
        clip = Pose(embody.preview(parse(ALONE + words + "\n" + MOVES), bare)[0])
        place, weights, owner, names = skin_of(clip)
        cloth = (np.char.startswith(np.array(names), "drape_")[owner] * weights).sum(axis=1) > 0.5
        taken[words] = np.abs(place[cloth, 0])
    assert len(taken["drape body strips"]) > 100
    leg = np.abs(embody.measure(*embody._made(bare / "body" / "mesh.glb")[:2], 1.84)[1].ankle[0])
    assert taken["drape body strips"].max() < leg < taken["drape body"].max()


def test_a_body_that_has_no_waist_is_refused():
    with pytest.raises(ValueError, match="hangs from a waist"):
        embody.checked(parse(ALONE.replace("part body", "stands on four legs\npart body", 1) + "drape body\n"))


def test_a_body_without_long_clothes_says_so(tmp_path):
    with pytest.raises(ValueError, match="no cloth between the legs"):
        embody.preview(parse(ALONE + "drape body\n" + MOVES), drawn(tmp_path, person()))


def test_cloth_hangs_from_joints_of_its_own(hung):
    clip, report = Pose(hung[0]), hung[1]["drape"]
    assert max(report["hem"]) * 1.8 == pytest.approx(HEM, abs=0.08)
    place, weights, owner, names = skin_of(clip)
    assert np.allclose(weights.sum(axis=1), 1, atol=1e-5)
    # A point that names one joint twice is not allowed, and Blender drops a part of it.
    for a in range(4):
        for b in range(a):
            assert not ((owner[:, a] == owner[:, b]) & (weights[:, a] > 0) & (weights[:, b] > 0)).any()
    of_cloth = np.isin(owner, [i for i, name in enumerate(names) if name.startswith("drape_")])
    share = (weights * of_cloth).sum(axis=1)
    out = np.hypot(place[:, 0] / 0.33, place[:, 2] / 0.23)
    low = (place[:, 1] > HEM) & (place[:, 1] < 0.6)
    assert share[low & (out > 1)].mean() > 0.97
    # What stands inside of the shell and below it is a leg.
    assert share[place[:, 1] < HEM - 0.08].max() == 0 and share[place[:, 1] > 1.0].max() == 0


def test_neither_the_cloth_nor_the_body_keeps_a_scrap_that_it_cannot_hold():
    turn = np.linspace(0, 2 * np.pi, drape.COLUMNS, endpoint=False)
    rows = np.linspace(1.0, 0.4, drape.ROWS + 1)
    rest = np.stack([np.stack([0.3 * np.sin(turn), np.full(len(turn), y), 0.3 * np.cos(turn)], axis=1) for y in rows], axis=1)
    hung = drape.Drape(1.0, 0.0, np.full(drape.COLUMNS, 0.4), rest, (0.1, 0.1), 3, {})
    # One sheet of 10 columns from the shoulder to the ground, and a patch of its own beside it.
    y, x = np.meshgrid(np.arange(1.2, -0.01, -0.05), np.arange(10) * 0.05, indexing="ij")
    at = np.arange(y.size).reshape(y.shape)
    quads = np.stack([at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]], axis=-1).reshape(-1, 4)
    alone = np.array([[0.6, 0.5, 0.3], [0.65, 0.5, 0.3], [0.6, 0.45, 0.3]])
    points = np.concatenate([np.column_stack([x.ravel(), y.ravel(), np.full(y.size, 0.3)]), alone])
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], [[y.size, y.size + 1, y.size + 2]]])
    column, high = points[:, 0] / 0.05, points[:, 1]
    knee = (column > 6.5) & (column < 8.5) & (abs(high - 0.55) < 0.06)
    scrap = (column < 1.5) & (abs(high - 0.6) < 0.06)
    taken = ((column < 3.5) & (high < 1.01) & (high > 0.39) & ~scrap) | knee | (column > 11)
    mine = drape.sides(hung, SimpleNamespace(height=1.8), points, triangles, taken, np.zeros(len(points)))
    inside = lambda which: which[triangles].all(axis=1)  # noqa: E731
    assert inside(knee).any() and not mine[inside(knee)].any() and mine[inside(scrap)].all() and mine[-1]
    assert mine[inside(taken & ~knee)].all() and not mine[inside((column > 3.5) & ~knee & (column < 11))].any()
    # A hand that lies on the cloth is no scrap of it.
    assert not drape.sides(hung, SimpleNamespace(height=1.8), points, triangles, taken, scrap.astype(float))[inside(scrap)].any()


def test_a_hand_that_is_grown_together_with_the_robe_comes_free(art, hung):
    before = embody.preview(parse(ALONE + 'phase a idle body 1.0 1 "a"\n'), art)[1]
    assert before["binding"]["method"] == "volume-taper" and "drape" not in before
    assert hung[1]["binding"]["method"] == "volume-local" and hung[1]["drape"]["triangles_cut_from_arms"] > 0


def test_a_thumb_that_stands_off_the_hand_stays_on_the_arm(tmp_path, monkeypatch):
    seen, limbs = [], drape.limbs
    monkeypatch.setattr(drape, "limbs", lambda *of: seen.append((of, limbs(*of))) or seen[0][1])
    thumb = [((0.7, 0.8, 0.05), (0.9, 0.66, 0.2), 0.03), ((0.9, 0.66, 0.2), (0.9, 0.6, 0.2), 0.03)]
    embody.preview(parse(ALONE + 'drape body\nphase a idle body 1.0 1 "a"\n'), drawn(tmp_path, person(*robe(), *thumb)))
    (vertices, faces, joints), (owner, free) = seen[0]
    assert (owner[vertices[:, 0] > 0.8] > 0).all()
    # With the arms cut off the robe there are the body and the two arms, and nothing between them.
    kept = faces[~drape.bridges(vertices, faces, owner, free, joints.height)]
    assert len(np.unique(drape._pieces(kept, len(vertices))[kept[:, 0]])) == 3


def test_a_cloak_right_behind_an_arm_keeps_its_front(tmp_path, monkeypatch):
    seen, limbs = [], drape.limbs
    monkeypatch.setattr(drape, "limbs", lambda *of: seen.append((of, limbs(*of))) or seen[0][1])
    cloak = [((0.75 * x, 1.42, -0.09), (x, 0.4, -0.15), 0.025) for x in np.linspace(0, 0.72, 23)]
    embody.preview(parse(ALONE + 'drape body\nphase a idle body 1.0 1 "a"\n'), drawn(tmp_path, person(*cloak)))
    (vertices, faces, _), (owner, _) = seen[0]
    x, y, z = vertices.T
    between = (y > 0.92) & (y < 1.2) & (np.abs(x) > 0.3)
    arm = owner > 0
    assert arm[between & (np.abs(z) < 0.03)].mean() > 0.9 and not arm[between & (z < -0.065)].any()


def marked(*limbs, on_one_side=()):
    """The points of someone made of a trunk and `limbs` on both sides, and which of them are an arm."""
    both = [(np.multiply(a, (side, 1, 1)), np.multiply(b, (side, 1, 1)), r) for a, b, r in limbs for side in (-1, 1)]
    mesh = skin([((0, 0.8, 0), (0, 1.38, 0), 0.19), *both, *on_one_side], (-0.84, -0.06, -0.4), (86, 97, 40))
    vertices, joints = np.asarray(mesh.vertices), SimpleNamespace(height=1.8, shoulder=SHOULDER, wrist=WRIST)
    return *vertices.T, drape.limbs(vertices, np.asarray(mesh.faces), joints)[0] > 0


def test_a_sleeve_that_lies_on_the_body_is_marked_as_the_other_one():
    arm = [(SHOULDER, WRIST, 0.055), (WRIST, (0.68, 0.76, 0), 0.075)]
    sleeve = [((x, 1.45 - 0.9 * x, 0), (x, 0.9, 0), 0.04) for x in np.linspace(0.36, 0.6, 9)]
    bag = [((0.1, y, 0), (0.33, y, 0), 0.05) for y in np.arange(0.86, 1.4, 0.05)]
    x, y, _, arm = marked(*arm, *sleeve, on_one_side=bag)
    hangs = (y > 0.88) & (y < 1.1) & (np.abs(x) > 0.4)
    assert arm[hangs & (x < 0)].mean() > 0.98 and arm[hangs & (x > 0)].mean() > 0.98


def test_an_elbow_behind_the_line_of_the_arm_is_the_arm():
    elbow = (0.5, 1.1, -0.15)
    coat = [((0.1, y, -0.1), (0.5, y, -0.15), 0.02) for y in np.arange(0.94, 1.3, 0.02)]
    x, y, _, arm = marked((SHOULDER, elbow, 0.055), (elbow, WRIST, 0.055), (WRIST, (0.68, 0.76, 0), 0.075), *coat)
    assert arm[(y > 1.0) & (y < 1.18) & (np.abs(x) > 0.53)].mean() > 0.98


def test_a_strip_of_a_cloak_that_is_grown_to_an_arm_is_not_the_arm():
    arm = [(SHOULDER, WRIST, 0.055), (WRIST, (0.68, 0.76, 0), 0.075)]
    strip = [((0, 1.3, -0.1), (0.5, 1.3, -0.3), 0.04), ((0.5, 1.3, -0.3), (0.5, 0.6, -0.3), 0.04)]
    grown = [((0.5, y, 0), (0.5, y, -0.3), 0.03) for y in (1.02, 1.06, 1.1)]
    x, y, z, arm = marked(*arm, *strip, *grown)
    here = (y > 0.96) & (y < 1.16) & (np.abs(x) > 0.4)
    assert arm[here & (np.abs(z) < 0.05)].mean() > 0.9 and not arm[here & (z < -0.17)].any()


def test_the_cloth_right_behind_an_arm_does_not_follow_it(art, monkeypatch):
    solve = embody.solve_weights

    def leaning(points, faces, rig, **how):
        dense, report = solve(points, faces, rig, **how)
        _, height, back = (points @ BASIS).T
        dense[(height > 0.75) & (height < 0.95) & (back < -0.12)] = [float(joint.joint_id == "lower_arm_l") for joint in rig.joints]
        return dense, report

    monkeypatch.setattr(embody, "solve_weights", leaning)
    place, weights, owner, names = skin_of(Pose(embody.preview(parse(ALONE + 'drape body\nphase a idle body 1.0 1 "a"\n'), art)[0]))
    behind = (place[:, 1] > 0.76) & (place[:, 1] < 0.94) & (place[:, 2] < -0.13)
    arm = np.array([name.startswith(("arm_", "forearm_", "hand_")) for name in names])
    assert behind.sum() > 100 and (weights * arm[owner]).sum(axis=1)[behind].max() < 0.01


def test_the_robe_moves_as_cloth_and_stays_outside_of_the_legs(hung):
    clip, spans = Pose(hung[0]), {i["phase"]: i for i in hung[1]["intervals"]}
    place, weights, owner, names = skin_of(clip)
    cloth = (weights * np.isin(owner, [i for i, name in enumerate(names) if name.startswith("drape_")])).sum(axis=1) > 0.95
    # What is seen of the robe is its outer side. The shin inside is 0.085 wide.
    ring = cloth & (place[:, 1] > HEM + 0.02) & (place[:, 1] < HEM + 0.12) & (np.hypot(place[:, 0] / 0.36, place[:, 2] / 0.25) > 0.985)
    through = []
    for part in np.linspace(0, 1, 11):
        moment = spans["b"]["start_s"] + part * (spans["b"]["end_s"] - spans["b"]["start_s"])
        points = posed(clip, moment)[ring]
        for side in ("right", "left"):
            knee, foot = (clip.world(f"{name}_{side}", clip.at(moment))[:3, 3] for name in ("shin", "foot"))
            along = np.clip((points - knee) @ (foot - knee) / np.sum((foot - knee) ** 2), 0, 1)
            through.append((np.linalg.norm(points - knee - along[:, None] * (foot - knee), axis=1) < 0.085).mean())
    assert ring.sum() > 1000 and np.mean(through) < 0.02 and max(through) < 0.06
    # The end of a phase that repeats meets its beginning.
    first, last = (posed(clip, spans["b"][at]) for at in ("start_s", "end_s"))
    first[:, 2] -= spans["b"]["start_z"]
    last[:, 2] -= spans["b"]["end_z"]
    assert np.abs(first - last)[cloth].max() < 0.05


def test_someone_who_lies_has_the_robe_on_the_legs(hung):
    clip, end = Pose(hung[0]), max(i["end_s"] for i in hung[1]["intervals"])
    place, weights, owner, names = skin_of(clip)
    cloth = (weights * np.isin(owner, [i for i, name in enumerate(names) if name.startswith("drape_")])).sum(axis=1) > 0.95
    points = posed(clip, end)
    front = cloth & (place[:, 2] > 0.1) & (place[:, 1] < 0.6)
    # The legs lie inside of what was in front of them, and nothing goes through the ground.
    legs = np.stack([clip.world(f"shin_{side}", clip.at(end))[:3, 3] for side in ("right", "left")])
    near = np.linalg.norm(points[front][:, None] - legs[None], axis=-1).min(axis=0)
    assert near.max() < 0.35 and points[cloth][:, 1].min() > -0.12


def test_the_front_of_a_robe_stays_before_someone_who_crouches(art):
    data, report = embody.preview(parse(ALONE + "drape body\ntemper crouch 1\n" + MOVES), art)
    clip = Pose(data)
    place, weights, owner, names = skin_of(clip)
    cloth = (weights * np.isin(owner, [i for i, name in enumerate(names) if name.startswith("drape_")])).sum(axis=1) > 0.95
    front = cloth & (place[:, 2] > 0.1) & (place[:, 1] < HEM + 0.12)
    for phase in report["intervals"]:
        ankles = [clip.world(f"foot_{side}", clip.at(phase["start_s"]))[2, 3] for side in ("right", "left")]
        assert (posed(clip, phase["start_s"])[front][:, 2] > max(ankles)).mean() > 0.95, phase["phase"]


def test_a_figure_that_only_stands_wears_its_robe_over_the_stance(art):
    data, report = embody.preview(parse(ALONE + "drape body\n"), art)
    assert report["drape"]["joints"] and b"drape_0_0" in data
    assert not report["intervals"]


def test_a_turn_never_goes_the_long_way_round(hung):
    clip = Pose(hung[0])
    for (node, path), track in clip.tracks.items():
        if path == "rotation" and clip.nodes[node]["name"].startswith("drape_"):
            turns = _accessor(clip.doc, clip.blob, track["output"], "VEC4")
            assert ((turns[1:] * turns[:-1]).sum(axis=1) > 0).all()
