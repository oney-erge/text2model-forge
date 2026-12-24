"""Methods E, F, G, I, J-bake, retargeting and the learn package (plan §4)."""
import numpy as np
import pytest

from text2model_forge.articulation.assembly import cloth_panel, edit_requests, merge_parts, place_prop
from text2model_forge.articulation.bake import bake_part
from text2model_forge.articulation.compose import animate, typed_binding
from text2model_forge.articulation.detection import Observation, branches, reeb_skeleton, triangulate
from text2model_forge.articulation.export import bake_soft_parts, rig_arrays
from text2model_forge.articulation.motion import clip_world
from text2model_forge.articulation.retarget import retarget
from text2model_forge.articulation.segmentation import View, faces_to_vertex_masks, refine, vote
from text2model_forge.articulation.skeletons import fit_template, template
from text2model_forge.articulation.synthetic import LANDMARKS, toy_warrior
from text2model_forge.articulation.video_fit import Track, fit_tracks
from text2model_forge.learn.anatomy_data import VOCABULARY, convert_record
from text2model_forge.learn.autolabel import BEHAVIOUR_CLASSES, label_asset
from text2model_forge.learn.benchmark import RigGuess, score
from text2model_forge.learn.corruptions import corruption_set
from text2model_forge.learn.sources import weights_licence


@pytest.fixture(scope="module")
def warrior():
    return toy_warrior()


def camera(eye, target=(0.0, 0.0, 1.0), focal=800.0, size=512):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.stack([right, -up, forward])
    k = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    return k @ np.concatenate([rotation, (-rotation @ eye)[:, None]], axis=1)


def project(p, points):
    h = np.concatenate([points, np.ones((len(points), 1))], axis=1) @ p.T
    return h[:, :2] / h[:, 2:3]


def test_retarget_keeps_bone_directions_across_rest_poses(warrior):
    landmarks = {k: np.array(v, float) * 1.2 for k, v in LANDMARKS.items()}
    for side, sx in (("l", 1), ("r", -1)):
        landmarks[f"lower_arm_{side}"] = np.array([sx * 0.33, 0.0, 1.10]) * 1.2
        landmarks[f"hand_{side}"] = np.array([sx * 0.42, 0.0, 0.85]) * 1.2
    target, _ = fit_template(template("humanoid", "L1"), landmarks, source_sha256="c" * 64, family="humanoid", level="L1")
    clip, report = retarget(warrior["clips"]["attack"], warrior["spec"], target)
    assert report["matched"] == len(target.joints) and abs(report["root_scale"] - 1.2) < 1e-6
    ws, wt = clip_world(warrior["spec"], warrior["clips"]["attack"]), clip_world(target, clip)
    si = {j.joint_id: i for i, j in enumerate(warrior["spec"].joints)}
    ti = {j.joint_id: i for i, j in enumerate(target.joints)}
    for a, b in (("upper_arm_r", "lower_arm_r"), ("lower_arm_r", "hand_r")):
        ds = ws[:, si[b], :3, 3] - ws[:, si[a], :3, 3]
        dt = wt[:, ti[b], :3, 3] - wt[:, ti[a], :3, 3]
        cos = np.sum(ds * dt, axis=1) / np.linalg.norm(ds, axis=1) / np.linalg.norm(dt, axis=1)
        assert np.all(cos > 1 - 1e-9)


def test_mask_votes_with_visibility_find_the_sword(warrior):
    v, f = warrior["vertices"], warrior["faces"]
    sword_faces = warrior["part_masks"]["sword"][f].all(axis=1)
    views = []
    for eye in ([0, -4, 1.2], [3, -3, 1.2], [-3, -3, 1.2]):
        p = camera(eye)
        centres = v[f].mean(axis=1)
        uv = np.round(project(p, centres)).astype(int)
        labels = np.full((512, 512), -1)
        ok = (uv >= 0).all(axis=1) & (uv < 512).all(axis=1)
        labels[uv[ok & sword_faces, 1], uv[ok & sword_faces, 0]] = 1
        labels[uv[ok & ~sword_faces, 1], uv[ok & ~sword_faces, 0]] = np.where(labels[uv[ok & ~sword_faces, 1], uv[ok & ~sword_faces, 0]] == 1, 1, 0)
        views.append(View(projection=p, labels=labels))
    scores = vote(v, f, views, 2)
    labels = refine(scores, f, v)
    voted = labels == 1
    recall = (voted & sword_faces).sum() / sword_faces.sum()
    precision = (voted & sword_faces).sum() / max(voted.sum(), 1)
    assert recall > 0.8 and precision > 0.8
    masks = faces_to_vertex_masks(labels, f, len(v), 2)
    assert masks[1].sum() > 0


def test_triangulation_rejects_an_outlier_view():
    point = np.array([0.1, 0.2, 1.1])
    cams = [camera(e) for e in ([0, -4, 1], [4, 0, 1], [-4, 0, 1], [0, 4, 1])]
    observations = [Observation(p, project(p, point[None])[0], 0.9) for p in cams]
    observations[3] = Observation(cams[3], observations[3].pixel + 60.0, 0.9)
    result = triangulate(observations)
    assert result["inliers"] == 3 and np.linalg.norm(result["point"] - point) < 1e-6


def test_reeb_skeleton_finds_limb_tips(warrior):
    v, f = warrior["vertices"], warrior["faces"]
    body = ~(warrior["part_masks"]["sword"] | warrior["part_masks"]["cape"])
    keep = body[f].all(axis=1)
    index = -np.ones(len(v), int)
    index[body] = np.arange(body.sum())
    skeleton = reeb_skeleton(v[body], index[f[keep]], levels=20)
    assert len(skeleton["tips"]) >= 3
    assert all("direction" in b for b in branches(skeleton))


def test_video_fit_recovers_a_clip_from_two_views(warrior):
    spec = warrior["spec"]
    truth = warrior["clips"]["attack"].subset(0, 12)
    world = clip_world(spec, truth)
    cams = [camera([0, -4, 1.2]), camera([4, -1, 1.2])]
    tracks = [Track(joint_id=j.joint_id, view=k, pixels=project(p, world[:, i, :3, 3]), confidence=np.ones(truth.frames))
              for k, p in enumerate(cams) for i, j in enumerate(spec.joints)]
    clip, report = fit_tracks(spec, cams, tracks, iterations=8, movable=["upper_arm_r", "lower_arm_r", "spine_02"])
    assert report["views"] == 2 and report["mean_reprojection_px"] < 2.0
    hand = [j.joint_id for j in spec.joints].index("hand_r")
    assert np.abs(clip_world(spec, clip)[:, hand, :3, 3] - world[:, hand, :3, 3]).max() < 0.03


def test_assembly_builds_typed_pieces():
    requests = edit_requests([{"part_id": "sword", "label": "sword", "behaviour": "rigid_held"},
                              {"part_id": "cape", "label": "cape", "behaviour": "cloth"}])
    assert [r.role for r in requests] == ["body_apose", "prop:sword", "garment:cape"]
    assert "Remove sword, cape" in requests[0].prompt
    attach = np.array([[x, 0.15, 1.45] for x in np.linspace(-0.2, 0.2, 9)])
    vertices, faces, pins = cloth_panel(attach, np.array([0, 0.05, -1.0]), 0.8)
    assert pins.sum() == 2 * len(attach) and faces.max() < len(vertices)
    prop = np.array([[0, 0, 0], [0, 0, 1.0], [0.02, 0, 0.5]])
    moved, transform = place_prop(prop, np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 2.0, 3.0]), np.array([1.0, 0, 0]))
    assert np.allclose(moved[0], [1, 2, 3]) and np.allclose(moved[1], [2, 2, 3])
    merged = merge_parts((vertices[:10], faces[:2]), {"cape": (vertices, faces)}, {"cape": pins})
    assert merged.part_masks["cape"].sum() == len(vertices) and merged.pin_masks["cape"].sum() == pins.sum()


def test_bake_reproduces_simulated_cloth_and_export_arrays_are_consistent(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    binding = typed_binding(spec, v, f, warrior["part_masks"])
    animated = animate(spec, v, f, binding, warrior["clips"]["walk"].subset(0, 12), part_masks=warrior["part_masks"],
                       pin_masks=warrior["pin_masks"])
    baked = bake_soft_parts(animated)
    assert len(baked) == 1 and baked[0].error["mean_fraction"] < 0.05
    arrays = rig_arrays(spec, animated, binding, baked)
    assert arrays["world"].shape[1] == len(arrays["joint_names"]) == len(spec.joints) + baked[0].error["bones"]
    assert np.allclose(arrays["weights"].sum(axis=1), 1.0, atol=1e-6)
    single = bake_part("x", v[:50], np.repeat(v[None, :50], 3, axis=0), np.arange(50), "chest", bones=4)
    assert single.error["max_fraction"] < 1e-6


def test_weights_licence_takes_the_most_restrictive_source():
    assert weights_licence(["cmu-mocap", "forge-made"])["use"] == "commercial"
    assert weights_licence(["cmu-mocap", "uniml3d"])["use"] == "research"
    assert weights_licence(["uniml3d", "truebones-zoo"])["use"] == "excluded"
    with pytest.raises(ValueError):
        weights_licence(["somewhere"])


def test_corruptions_label_what_they_break(warrior):
    sets = corruption_set(warrior["clips"]["walk"], warrior["spec"], seed=3)
    kinds = {c.kind for c in sets}
    assert {"jitter", "foot_skate", "frozen_limb", "pop"} <= kinds
    for c in sets:
        assert c.bad_frames.any() and c.clip.frames == warrior["clips"]["walk"].frames


def test_autolabel_finds_the_rigid_sword_from_motion(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    binding = typed_binding(spec, v, f, warrior["part_masks"])
    dense = binding.dense(len(spec.joints))
    labels = label_asset(spec, v, f, dense, [warrior["clips"]["attack"]])
    sword = warrior["part_masks"]["sword"]
    assert np.all(labels.vertex_behaviour[sword] == BEHAVIOUR_CLASSES.index("rigid_held"))


def test_benchmark_gives_perfect_scores_to_the_truth(warrior):
    spec, v, f = warrior["spec"], warrior["vertices"], warrior["faces"]
    dense = typed_binding(spec, v, f, warrior["part_masks"]).dense(len(spec.joints))
    part = np.zeros(len(v), int)
    part[warrior["part_masks"]["sword"]] = 1
    behaviour = np.where(warrior["part_masks"]["sword"], 1, 0)
    guess = RigGuess(spec=spec, weights=dense, vertex_part=part, vertex_behaviour=behaviour)
    result = score(guess, truth_spec=spec, truth_weights=dense, truth_part=part, truth_behaviour=behaviour, vertices=v,
                   clips=[warrior["clips"]["attack"].subset(0, 6)], classes=BEHAVIOUR_CLASSES)
    assert result["part_iou"] == 1.0 and result["behaviour"]["accuracy"] == 1.0
    assert result["joints"]["mean"] == 0.0 and result["weight_l1"] < 1e-9 and result["motion_mean"] < 1e-9


def test_anatomy_records_from_a_rigged_asset():
    rng = np.random.default_rng(0)
    vertices = rng.normal(size=(300, 3))
    faces = np.array([[i, i + 1, i + 2] for i in range(0, 297, 3)])
    weights = np.zeros((300, 3))
    weights[:150, 0] = 1.0
    weights[150:, 1] = 0.5
    weights[150:, 2] = 0.5
    rows, cols = np.nonzero(weights)
    item = {"vertices": vertices, "faces": faces, "joints": rng.normal(size=(3, 3)), "bones": np.array([[0, 1], [1, 2]]),
            "root_index": 0, "pc_w_norm": np.concatenate([vertices[:256], rng.normal(size=(256, 3))], axis=1).astype(np.float16),
            "joint_names": ["mixamorig:Hips", "mixamorig:LeftArm", "Bone_7"], "skinning_weights_value": weights[rows, cols],
            "skinning_weights_row": rows, "skinning_weights_col": cols, "skinning_weights_shape": (300, 3), "uuid": "x"}
    record = convert_record(item)
    assert record is not None and record["points"].shape == (256, 3)
    assert VOCABULARY[record["joint_vocab"][0]] == "pelvis" and record["joint_vocab"][2] == 0
    assert record["parents"].tolist() == [-1, 0, 1]
    assert np.allclose(record["weight_value"].sum(axis=1), 1.0, atol=1e-5)


def test_corruptions_are_visible_and_sized_in_body_heights(warrior):
    # D3 calibration (10 December): a pop or a twist on a joint that carries no body is invisible, and foot skate drifted
    # in source units, so a kaiju barely slid and a mouse flew. Pops and twists go on joints that carry body, skate
    # drift scales with the rig, and every damage is measured in body heights.
    from text2model_forge.articulation.contracts import ArticulationSpec
    from text2model_forge.articulation.motion import MotionClip
    from text2model_forge.learn.corruptions import corrupt, severity_h, visible_joints

    spec, clip = warrior["spec"], warrior["clips"]["walk"]
    visible = set(visible_joints(clip, spec))
    leaves = {k for k, j in enumerate(clip.joint_ids) if not any(o.parent_id == j for o in spec.joints)}
    assert leaves and not (leaves & visible)
    for seed in range(40):
        for kind in ("pop", "limit_violation"):
            damage = corrupt(clip, spec, kind, np.random.default_rng(seed))
            assert set(np.flatnonzero(damage.bad_joints)) <= visible
    big = ArticulationSpec.model_validate({**spec.model_dump(), "joints": [
        {**j.model_dump(), "translation": [10 * v for v in j.translation]} for j in spec.joints]})
    big_clip = MotionClip(fps=clip.fps, joint_ids=clip.joint_ids, rotations=clip.rotations,
                          root_translation=clip.root_translation * 10)
    small = corrupt(clip, spec, "foot_skate", np.random.default_rng(1))
    large = corrupt(big_clip, big, "foot_skate", np.random.default_rng(1))
    assert abs(small.severity - large.severity) < 1e-9                      # the same drift in body heights
    assert 0.0 < severity_h(clip, small.clip, spec, small.bad_joints) < 1.0
