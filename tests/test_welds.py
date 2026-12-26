"""The weld cut: a join between a forearm and the body is torn, and nothing else is."""
from __future__ import annotations

import numpy as np
import pytest

from text2model_forge.articulation import welds

BONES = ["hips", "hip_l", "hip_r", "knee_l", "knee_r", "shoulder_l", "elbow_l", "hand_l", "chest"]


def tube(sections: int = 21, ring: int = 12, radius: float = 0.1, step: float = 0.05):
    """An open tube along x: ``sections`` rings of ``ring`` vertices, triangulated. Returns (vertices, triangles, section)."""
    angles = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    vertices = np.array([[s * step, radius * np.cos(a), radius * np.sin(a)] for s in range(sections) for a in angles])
    triangles = []
    for s in range(sections - 1):
        for k in range(ring):
            a, b = s * ring + k, s * ring + (k + 1) % ring
            c, d = a + ring, b + ring
            triangles += [[a, b, c], [b, d, c]]
    return vertices, np.array(triangles), np.repeat(np.arange(sections), ring)


def blend(section: np.ndarray, first: str, second: str, start: int = 8, end: int = 12) -> np.ndarray:
    """All ``first`` up to section ``start``, all ``second`` from ``end``, a linear mix between: what bone heat leaves."""
    share = np.clip((section - start) / (end - start), 0.0, 1.0)
    weights = np.zeros((len(section), len(BONES)))
    weights[:, BONES.index(first)] = 1.0 - share
    weights[:, BONES.index(second)] = share
    return weights


def stretched(vertices, triangles, weights, moved: str, by=(0.0, 0.0, 1.0)) -> int:
    """Edges longer than twice their rest length when the bone ``moved`` goes ``by`` and every other bone stays."""
    posed = vertices + weights[:, [BONES.index(moved)]] * np.asarray(by)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    rest = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    return int((np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1) > 2 * rest).sum())


def test_a_hand_joined_to_the_hip_is_torn_and_no_longer_stretches() -> None:
    """18 December: the dwarf's hand was one surface with his belt, weighted 0.33 hand and 0.33 hip at the join, and
    lifting the arm drew the join into a web (3,453 edges past twice their length; 458 with the weld cut)."""
    vertices, triangles, section = tube()
    weights = blend(section, "hand_l", "hip_l")
    assert stretched(vertices, triangles, weights, "hand_l") > 0          # the fault, as bone heat leaves it

    torn_vertices, torn, torn_weights, report = welds.separate(vertices, triangles, weights, BONES)

    assert stretched(torn_vertices, torn, torn_weights, "hand_l") == 0
    arm = torn_weights[:, BONES.index("hand_l")] > 0
    body = torn_weights[:, BONES.index("hip_l")] > 0
    assert not (arm & body).any() and (arm | body).all()                   # every vertex is on one side
    assert report["cut_edges"] == 12 and report["copied_vertices"] == 12   # one ring, each vertex copied once
    assert len(torn) == len(triangles)                                     # no face is added or removed
    corners = lambda v, t: np.sort(v[t].reshape(len(t), -1), axis=1)       # noqa: E731
    assert np.allclose(corners(torn_vertices, torn), corners(vertices, triangles))   # and none moves at rest
    assert np.allclose(torn_weights.sum(axis=1), 1.0)


@pytest.mark.parametrize("first, second", [("shoulder_l", "elbow_l"), ("knee_l", "knee_r"), ("hips", "hip_l"), ("chest", "shoulder_l")])
def test_an_elbow_and_the_cloth_between_the_legs_are_left_whole(first: str, second: str) -> None:
    """The forearm meets the body at its elbow by right. A robe between the knees is cloth: cutting it there made an
    elf's leg pose stretch 207 edges where bone heat stretched 13."""
    vertices, triangles, section = tube()
    weights = blend(section, first, second)
    torn_vertices, torn, torn_weights, report = welds.separate(vertices, triangles, weights, BONES)
    assert report["cut_edges"] == 0 and report["copied_vertices"] == 0
    assert np.array_equal(torn, triangles) and np.allclose(torn_weights, weights)


def test_a_weld_cut_all_the_way_round_leaves_a_hole_to_cap_on_each_side_and_the_tubes_own_ends_are_not_counted() -> None:
    vertices, triangles, section = tube()
    _, torn, _, report = welds.separate(vertices, triangles, blend(section, "hand_l", "hip_l"), BONES)
    assert report["holes_to_cap"] == 2 and report["slit_edges"] == 0


def test_a_weld_that_runs_into_a_joint_is_a_slit() -> None:
    """A forearm fused to the chest below the upper arm: the cut runs between forearm and chest and ends where both
    meet the upper arm, which may blend with either. Nothing is cut out, so there is no hole to cap."""
    vertices, triangles, section = tube()
    one_hot = np.eye(len(BONES))
    weights = np.where(section[:, None] < 10, one_hot[BONES.index("elbow_l")], one_hot[BONES.index("chest")])
    upper = vertices[:, 2] > 0.02                       # the top of the tube is one upper arm from end to end
    weights[upper] = one_hot[BONES.index("shoulder_l")]
    _, _, _, report = welds.separate(vertices, triangles, weights, BONES)
    assert report["cut_edges"] > 0 and report["holes_to_cap"] == 0 and report["slit_edges"] == 2 * report["cut_edges"]


@pytest.mark.parametrize("body_bone", ["hips", "hip_l", "knee_l"])
def test_an_upper_arm_against_the_flank_is_a_weld_too(body_bone: str) -> None:
    """A knight's arms hung against his armour skirt, and his waist followed them (18 December). The upper arm blends
    with the chest and neck at the shoulder, and with nothing below them."""
    vertices, triangles, section = tube()
    weights = blend(section, "shoulder_l", body_bone)
    assert stretched(vertices, triangles, weights, "shoulder_l") > 0
    torn_vertices, torn, torn_weights, report = welds.separate(vertices, triangles, weights, BONES)
    assert report["cut_edges"] > 0 and stretched(torn_vertices, torn, torn_weights, "shoulder_l") == 0


def _carrying(bone_of_slab: str):
    """A forearm tube along x with a flat slab hanging from it (a shield on its straps), the slab's weight split between
    the forearm and ``bone_of_slab`` as a blend leaves it."""
    vertices, triangles, section = tube(sections=11, radius=0.04)
    n = len(vertices)
    rows, columns = 9, 9
    slab = np.array([[0.1 + 0.05 * c, 0.0, -0.04 - 0.05 * r] for r in range(rows) for c in range(columns)])
    quads = []
    for r in range(rows - 1):
        for c in range(columns - 1):
            a = n + r * columns + c
            quads += [[a, a + 1, a + columns], [a + 1, a + columns + 1, a + columns]]
    top = [n + c for c in range(columns)]                # the slab's top row is sewn to the tube's lowest line
    low = [int(np.argmin(np.linalg.norm(vertices[:, [0, 2]] - np.array([slab[c][0], -0.04]), axis=1))) for c in range(columns)]
    straps = [[low[c], top[c], low[c + 1]] for c in range(columns - 1)] + [[top[c], top[c + 1], low[c + 1]] for c in range(columns - 1)]
    bones = ["elbow_l", "wrist_l", "hand_l", "shoulder_l", "hips", "hip_l", "chest", "elbow_r", "wrist_r", "hand_r"]
    weights = np.zeros((n + len(slab), len(bones)))
    weights[:n, bones.index("elbow_l")] = 1.0
    depth = np.repeat(np.arange(rows), columns) / (rows - 1)
    weights[n:, bones.index("elbow_l")] = 1.0 - 0.6 * depth
    weights[n:, bones.index(bone_of_slab)] = 0.6 * depth
    segments = {name: ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0]) if name == "elbow_l" else ([9.0, 9.0, 9.0], [9.0, 9.0, 9.5]) for name in bones}
    segments["hip_l"] = ([0.3, 0.3, -0.6], [0.3, 0.3, -1.2])
    body = np.array([[x, 0.3 + y, -1.4 + z] for x in (0.0, 0.6) for y in (0.0, 0.1) for z in (0.0, 2.0)])   # sets the height
    all_vertices = np.concatenate([vertices, slab, body])
    weights = np.concatenate([weights, np.tile(np.eye(len(bones))[bones.index("hips")], (len(body), 1))])
    return all_vertices, np.array(triangles.tolist() + quads + straps), weights, bones, segments, np.arange(n, n + len(slab))


@pytest.mark.parametrize("other", ["hip_l", "shoulder_l", "hand_l"])
def test_what_a_forearm_carries_moves_as_one_piece(other: str) -> None:
    """18 December: a knight's shield took weight from the forearm and the hip, and bent by 24% of his height when the
    arm lifted. Found as one piece outside the body and given to the forearm, it bends by nothing."""
    from text2model_forge.articulation.rigidity import rigid_residual

    vertices, triangles, weights, bones, segments, slab = _carrying(other)
    lift = np.array([0.0, 0.0, 1.0])
    bent = vertices[slab] + weights[slab][:, [bones.index("elbow_l")]] * lift
    assert rigid_residual(vertices[slab], bent)["max_error"] > 0.05              # the fault: the slab shears

    pieces = welds.carried_pieces(vertices, triangles, weights, bones, segments)
    assert len(pieces) == 1 and pieces[0]["bone"] == "elbow_l" and pieces[0]["kind"] == "mounted"
    far = slab[vertices[slab, 2] < -0.15]
    assert set(far.tolist()) <= set(pieces[0]["vertices"].tolist())              # all of it but the rows at the straps
    torn_vertices, torn, torn_weights, report = welds.separate(vertices, triangles, weights, bones, segments)
    moved = torn_vertices[far] + torn_weights[far][:, [bones.index("elbow_l")]] * lift
    assert rigid_residual(vertices[far], moved)["max_error"] < 1e-9
    assert report["pieces"] == [{"bone": "elbow_l", "kind": "mounted", "vertices": len(pieces[0]["vertices"]), "reach_h": pieces[0]["reach_h"]}]


def test_what_only_the_body_carries_is_left_to_the_body() -> None:
    """A skirt or a pack sticks out of the body as a shield does; no forearm or hand holds it, so it is not a piece."""
    vertices, triangles, weights, bones, segments, slab = _carrying("hip_l")
    weights[slab] = np.eye(len(bones))[bones.index("hip_l")]
    assert welds.carried_pieces(vertices, triangles, weights, bones, segments) == []


def test_a_patch_of_forearm_weight_inside_the_body_is_not_torn_out() -> None:
    """Bone heat leaves stray patches (44 faces of forearm in the elf's cloak). Only a part's one largest region is the
    part; a patch takes the bone around it."""
    vertices, triangles, section = tube()
    weights = blend(section, "hips", "hips")
    patch = (section >= 5) & (section <= 6) & (vertices[:, 2] > 0.05)
    weights[patch] = 0.0
    weights[patch, BONES.index("hand_l")] = 1.0
    forearm = (section >= 16)                            # the real forearm, larger than the patch
    weights[forearm] = 0.0
    weights[forearm, BONES.index("hand_l")] = 1.0
    owners = welds.tidy(triangles, welds.face_owners(weights, triangles), BONES)
    patch_faces = np.all(patch[triangles], axis=1)
    assert patch_faces.any() and (owners[patch_faces] == BONES.index("hips")).all()
    cuts = welds.cut_edges(triangles, owners, BONES)
    assert len(cuts) and (section[cuts] >= 15).all()     # the forearm's own join is cut, and nothing around the patch
    torn_vertices, torn, torn_weights, report = welds.separate(vertices, triangles, weights, BONES)
    assert report["cut_edges"] == len(cuts)
    assert (torn_weights[: len(vertices)][patch, BONES.index("hand_l")] == 0).all()   # the patch moves with the body around it


def test_a_surface_with_holes_still_gets_weights_on_every_vertex() -> None:
    """18 December: a knight from TRELLIS.2 came out of cleanup as a shell with holes; bone heat found no solution on it
    or on its decimated copy, and D4 failed with every vertex unweighted. Distances through the volume always answer."""
    from text2model_forge.articulation.volume_weights import segment_weights

    vertices, triangles, section = tube(sections=41, ring=16, radius=0.1, step=0.025)
    rng = np.random.default_rng(7)
    holed = triangles[rng.random(len(triangles)) > 0.25]                  # a quarter of the faces are missing
    segments = np.array([[[0.0, 0, 0], [0.5, 0, 0]], [[0.5, 0, 0], [1.0, 0, 0]]])
    weights, report = segment_weights(vertices, holed, segments, resolution=48)
    assert np.isfinite(weights).all() and np.allclose(weights.sum(axis=1), 1.0)
    assert report["vertices_without_path"] == 0 and report["bones_seeded_inside"] == 2
    assert (weights[section < 16, 0] > 0.6).all() and (weights[section > 24, 1] > 0.6).all()   # each half follows its bone


def _box(centre, size):
    """A box dense enough to measure by its vertices, as a generated mesh is."""
    import trimesh
    box = trimesh.creation.box(extents=size, transform=trimesh.transformations.translation_matrix(centre))
    for _ in range(4):
        box = box.subdivide()
    return box


def test_pieces_that_touch_pass_and_parts_that_float_apart_fail_geometry() -> None:
    """19 December: a robot came out of image-to-3D as 13 pieces, its head and feet 5 to 12% of its height away from the
    body, and cleanup (which now keeps real pieces) let it through: the delivered robot stood in floating parts. Real
    pieces touch: a robe and the shoes under its hem, a body and the bow in its hand."""
    import trimesh

    from text2model_forge.mesh_metrics import piece_gaps
    from text2model_forge.studio_pipeline import FLOATING_SHARE, floating_parts_failure

    body = _box((0, 0, 0.9), (0.4, 0.3, 1.0))
    head = _box((0, 0, 1.6), (0.25, 0.25, 0.25))                 # 0.075 above the body: 4% of the 1.86 height
    shoes = [_box((x, 0, 0.36), (0.12, 0.2, 0.08)) for x in (-0.1, 0.1)]   # just under the hem
    whole = trimesh.util.concatenate([body, _box((0, 0, 1.475), (0.25, 0.25, 0.25)), *shoes])  # head on the body
    floating = trimesh.util.concatenate([body, head, *shoes])
    touching = piece_gaps(whole)
    apart = piece_gaps(floating)
    assert touching["pieces"] == 4 and touching["worst_gap"] < 0.03 and touching["far_share"] == 0.0
    assert apart["worst_gap"] > 0.03 and apart["far_share"] > FLOATING_SHARE
    assert floating_parts_failure({"floating_share": touching["far_share"], "piece_gap_h": touching["worst_gap"]}) is None
    reason = floating_parts_failure({"floating_share": apart["far_share"], "piece_gap_h": apart["worst_gap"]})
    assert reason and reason.startswith("parts float apart")


def _marked(vertices, members, name="round shield") -> dict:
    labels = np.zeros(len(vertices), dtype=np.int64)
    labels[members] = 1
    return {"points": vertices + 0.001, "labels": labels, "names": [name]}        # another mesh of the same surface: near, not equal


def test_an_item_a_finder_marked_goes_whole_to_its_bone_in_place_of_the_guess() -> None:
    vertices, triangles, weights, bones, segments, slab = _carrying("hip_l")
    item = slab[9:]                                                          # its first row lies on the arm's own points: nobody's
    found = welds.found_pieces(vertices, bones, segments, _marked(vertices, item))
    assert [(p["bone"], p["kind"], p["item"]) for p in found] == [("elbow_l", "mounted", "round shield")] and set(found[0]["vertices"].tolist()) == set(item.tolist())
    _, _, torn_weights, report = welds.separate(vertices, triangles, weights, bones, segments, _marked(vertices, item))
    assert [(p["item"], p["vertices"]) for p in report["pieces"]] == [("round shield", len(item))]
    assert (torn_weights[item][:, bones.index("elbow_l")] == 1.0).all()
    plain, same = welds.separate(vertices, triangles, weights, bones, segments)[3], welds.separate(vertices, triangles, weights, bones, segments, None)[3]
    assert plain == same and "item" not in plain["pieces"][0]


def test_an_item_held_close_to_the_arm_is_carried_though_the_guess_cannot_see_it() -> None:
    """The guess needs a piece farther out than the body reaches there, 1.6 times the arm's own thickness. A blade along the arm never is."""
    vertices, triangles, weights, bones, segments, slab = _carrying("hip_l")
    vertices = vertices.copy()
    vertices[slab, 2] = -0.04 + 0.05 * (vertices[slab, 2] + 0.04)            # the same slab pressed against the arm: 0.06 at most from its bone
    item = slab[9:]
    assert welds.carried_pieces(vertices, triangles, weights, bones, segments) == []
    found = {**_marked(vertices, item, "dagger"), "points": vertices}
    report = welds.separate(vertices, triangles, weights, bones, segments, found)
    assert [(p["item"], p["bone"], p["vertices"]) for p in report[3]["pieces"]] == [("dagger", "hand_l", len(item))]      # it lies along the forearm, and is the hand's
    assert (report[2][item][:, bones.index("hand_l")] == 1.0).all() and (weights[item][:, bones.index("hand_l")] < 1.0).all()


def test_a_guess_that_is_something_else_stays_beside_the_found_item() -> None:
    vertices, triangles, weights, bones, segments, slab = _carrying("hip_l")
    guess, elsewhere = {"bone": "elbow_l", "kind": "mounted", "vertices": slab, "reach_h": 0.1}, {"bone": "elbow_r", "kind": "mounted", "vertices": np.arange(20), "reach_h": 0.1}
    found = welds.found_pieces(vertices, bones, segments, _marked(vertices, slab))
    assert [p["bone"] for p in welds.pieces_with_found([guess, elsewhere], found)] == ["elbow_l", "elbow_r"]
    assert len(welds.pieces_with_found([guess, elsewhere], [])) == 2


def test_an_item_near_a_hand_is_held_and_one_near_no_arm_is_left_to_the_body() -> None:
    bones, segments = ["elbow_r", "wrist_r", "hand_r", "chest"], {"elbow_r": ([0, 0, 1.0], [0.3, 0, 1.0]), "wrist_r": ([0.3, 0, 1.0], [0.36, 0, 1.0]),
                                                                  "hand_r": ([0.36, 0, 1.0], [0.44, 0, 1.0]), "chest": ([0, 0, 1.0], [0, 0, 1.4])}
    sword = np.array([[0.4, 0.0, 1.0 + 0.02 * k] for k in range(40)])
    pack = np.array([[-0.5, 0.3, 0.5 + 0.02 * k] for k in range(40)])
    body = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.8]])
    vertices = np.concatenate([sword, pack, body])
    labels = np.array([1] * 40 + [2] * 40 + [0, 0])
    found = welds.found_pieces(vertices, bones, segments, {"points": vertices, "labels": labels, "names": ["longsword", "sword on the back"]})
    assert [(p["bone"], p["kind"], p["item"], len(p["vertices"])) for p in found] == [("hand_r", "held", "longsword", 40)]


def test_a_vertex_far_from_every_labelled_point_has_no_label_and_a_bad_file_is_refused(tmp_path) -> None:
    cloud, labels = np.random.default_rng(0).random((500, 3)), np.arange(500)
    points = np.concatenate([cloud[::7] + 0.0005, [[5.0, 5.0, 5.0]]])
    got = welds.nearest_label(points, cloud, labels, 0.05)
    want = np.linalg.norm(points[:, None] - cloud[None], axis=2)
    assert got[:-1].tolist() == want.argmin(axis=1)[:-1].tolist() and got[-1] == -1
    assert welds.nearest_label(np.array([[0.06, 0.0, 0.0], [0.04, 0.0, 0.0]]), np.zeros((1, 3)), np.array([3]), 0.05).tolist() == [-1, 3]      # the next cell, too far
    np.savez(tmp_path / "a.npz", points=cloud, labels=np.ones(500, int), names=np.array(["sword"]))
    assert welds.read_found(tmp_path / "a.npz")["names"] == ["sword"]
    np.savez(tmp_path / "b.npz", points=cloud, labels=np.full(500, 2), names=np.array(["sword"]))
    with pytest.raises(ValueError, match="names no item"):
        welds.read_found(tmp_path / "b.npz")
    np.savez(tmp_path / "c.npz", points=cloud, labels=np.ones(3, int), names=np.array(["sword"]))
    with pytest.raises(ValueError, match="one label"):
        welds.read_found(tmp_path / "c.npz")
