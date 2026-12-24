"""Checks for conservative posterior inspection on a skinned torso."""
import hashlib

import numpy as np
import pytest

from text2model_forge.articulation.contracts import ArticulationSpec, Joint
from text2model_forge.asset_language.cape_collision import _body_triangles
from text2model_forge.asset_language.rear_shell import inspect_posterior
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.shell import inspect_shell
from text2model_forge.asset_language.skin_import import bind_skin


def _rig(source=b''):
    rest = [
        ('pelvis', 0, .8), ('spine_01', 0, .25), ('spine_02', 0, .4),
        ('chest', 0, .55), ('neck', 0, .65), ('head', 0, .8),
        ('upper_arm_l', .2, .58), ('upper_arm_r', -.2, .58),
    ]
    return ArticulationSpec(
        source_sha256=hashlib.sha256(source).hexdigest(), family="humanoid",
        coordinate_system="right-handed z-up metres, front -y",
        joints=[Joint(joint_id=k, parent_id="pelvis" if i else None, semantic=k,
                      kind="fixed", confidence=1, translation=(x, 0, z),
                      rotation_xyzw=(0, 0, 0, 1)) for i, (k, x, z) in enumerate(rest)],
    )


def _garment(*, empty=False, notch=False, width=.04, solid=False):
    # Two walls and a rectangular rear opening surrounded by continuous fabric.
    x = [-.18, -width/2, width/2, .18]
    z = [1.06, 1.16, 1.24, 1.34]
    points = [(u, y, v) for y in (.11, -.11) for v in z for u in x]
    faces = []

    def quad(a, b, c, d):
        faces.extend([(a, b, c), (a, c, d)])

    for r in range(3):
        for c in range(3):
            i = 4*r+c
            hole = r == c == 1 and not solid
            if not (hole or (notch and r == 2 and c == 1)):
                quad(i, i+4, i+5, i+1)
            if not (hole and empty):
                quad(i+16, i+17, i+21, i+20)
        i = 4*r
        quad(i, i+16, i+20, i+4)
        quad(i+3, i+7, i+23, i+19)
    # Independent head and foot triangles establish the bind-pose height.
    for h in (0., 1.6):
        i = len(points)
        points.extend([(-.05, .1, h), (.05, .1, h), (0, .1, h+.1)])
        faces.append((i, i+2, i+1))
    return np.array(points), np.array(faces)


def test_posterior_is_read_only_without_explicit_closure():
    points, faces = _garment()
    report, repairs = inspect_posterior(points, faces, _rig())
    item, = report["candidates"]
    assert not repairs and not item["reconstructed"]
    assert item["opposite_wall_fraction"] == 1.
    assert item["width_m"] == pytest.approx(.04, abs=.002)
    assert item["height_m"] == pytest.approx(.08, abs=.002)


@pytest.mark.parametrize("options", [{"notch": True}, {"empty": True}, {"solid": True}])
def test_preserve_silhouette_and_reject_unsupported_or_intact_surface(options):
    report, repairs = inspect_posterior(*_garment(**options), _rig(), closed=True)
    assert report["candidates"] == [] and repairs == []


def test_large_opening_fails_instead_of_inventing_a_back():
    with pytest.raises(ValueError, match="too large"):
        inspect_posterior(*_garment(width=.14), _rig(), closed=True)


def test_stitched_rim_follows_arbitrary_poses_with_uv_duplicates():
    pytest.importorskip("scipy.spatial")
    from text2model_forge.asset_language.rear_shell import Rim

    # A folded mesh may be split into UV islands. Use a different vertex
    # for every triangle corner so purely index-based loops cannot succeed.
    side = 25
    z, x = np.mgrid[1.07:1.33:25j, -.16:.16:25j].reshape(2, -1)
    p = np.column_stack((x, .11-.3*x*x, z))
    i = np.arange(len(p)).reshape(side, side)[:-1, :-1].ravel()
    triangles = (i[:, None]+[0, side, side+1, 0, side+1, 1]).reshape(-1, 3)
    hole = (abs(z[triangles].mean(axis=1)-1.20) < .04) & (abs(x[triangles].mean(axis=1)) < .025)
    points = np.vstack((p[triangles[~hole].ravel()], p[triangles[:, ::-1].ravel()]*[1, -1, 1]))
    faces = np.arange(len(points)).reshape(-1, 3)
    rig = _rig()
    report, repairs = inspect_posterior(points, faces, rig, closed=True)
    (pos, normals, fill, binding), _, _, _ = repairs[0]
    assert isinstance(binding, Rim)
    count = len(binding.anchors)
    assert report["candidates"][0]["anchored_edges"] == count
    assert np.all(normals[:, 1] > 0)
    outline, multiplicity = np.unique(np.sort(fill[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                                      axis=0, return_counts=True)
    assert len(outline[multiplicity == 1]) == count
    assert set(outline[multiplicity == 1].ravel()) == set(range(count))
    source = np.zeros((len(points), len(rig.joints)))
    source[:, 1] = .5 + points[:, 0]*3.
    source[:, 2] = 1.-source[:, 1]
    weights = binding.weights(source, rig)
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    np.testing.assert_array_equal(pos[:count], points[binding.anchors])
    np.testing.assert_array_equal(weights[:count], source[binding.anchors])
    for angle in np.linspace(-1., 1., 21):
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        def pose(vertices, skin):
            return (vertices @ rotation)*skin[:, 1:2] + vertices*skin[:, 2:3]

        np.testing.assert_allclose(pose(pos, weights)[:count], pose(points, source)[binding.anchors])


def test_local_weight_reduction_keeps_the_arm_branch():
    from text2model_forge.asset_language.rear_shell import Rim

    weights = np.array([[0., .4, .3, 0., .22, 0., .08, 0.],
                        [0., 0., .5, .3, .15, 0., .05, 0.]])
    binding = Rim((), np.arange(2), np.array([[1., 0.], [0., 1.], [.5, .5]]))
    result = binding.weights(weights, _rig())
    np.testing.assert_array_equal(result[:2], weights)
    assert result[2, 6] == pytest.approx(.065)
    assert result[2].sum() == pytest.approx(1.)
    assert np.count_nonzero(result[2]) == 4


def test_tuck_preserves_the_far_wall_and_vertices_outside_the_opening():
    pytest.importorskip("scipy.spatial")
    from text2model_forge.asset_language.rear_shell import Rim

    ring = np.array([[-.02, .15, -.03], [-.02, .15, .03],
                     [.02, .15, .03], [.02, .15, -.03]])
    # One close lip, an existing lining, the inside wall, adjacent cloth, and
    # raised decoration beyond the permitted local correction.
    points = np.vstack((ring, [[.01, .151, 0], [0, .141, 0], [0, -.12, 0],
                               [.03, .15, 0], [0, .159, 0]]))
    saved = points.copy()
    joints = np.zeros((len(points), 4), dtype=int)
    weights = np.zeros_like(joints, dtype=float)
    weights[:, 0] = 1.
    normals = np.tile([0., 0., 1.], (len(points), 1))
    rig = _rig()
    source = np.zeros((4, len(rig.joints)))
    source[[0, 1], 1] = 1.
    source[[2, 3], 2] = 1.
    binding = Rim((), np.arange(4), np.eye(4))
    surface = (ring, np.tile([0., 1., 0.], (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]), binding)
    report = binding.tuck(points, normals, joints, weights, surface, source, rig, .001)
    assert report["indices"] == [4, 5] and report["relocated_indices"] == [4]
    assert report["max_recess_m"] == pytest.approx(.005)
    np.testing.assert_array_equal(np.delete(points, 4, axis=0), np.delete(saved, 4, axis=0))
    np.testing.assert_allclose(points[4], [.01, .146, 0])
    np.testing.assert_array_equal(normals[:4], surface[1])
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert weights[4, joints[4] == 2].item() == pytest.approx(.75)


@pytest.mark.parametrize("atlas", ["gradient", "uniform", "split"])
def test_fabric_swatch_requires_continuous_chart_and_measurable_improvement(atlas):
    pytest.importorskip("scipy.spatial")
    from text2model_forge.asset_language.rear_shell import fabric_uv

    z, x = np.mgrid[-.1:.1:33j, -.1:.1:33j].reshape(2, -1)
    points = np.column_stack((x, np.full(len(x), .1), z))
    uv = np.column_stack((x, z))*4 + .5
    index = np.arange(len(points)).reshape(33, 33)[:-1, :-1].ravel()
    faces = (index[:, None]+[0, 33, 34, 0, 34, 1]).reshape(-1, 3)
    if atlas == "split":
        points, uv = points[faces.ravel()], uv[faces.ravel()]
        faces = np.arange(len(points)).reshape(-1, 3)
    angle = np.arange(16)*np.pi/8
    ring = np.column_stack((.02*np.sin(angle), np.full(16, .1), .03*np.cos(angle)))
    patch = np.vstack((ring, [0., .1, 0.]))
    fill = np.column_stack((np.arange(16), np.arange(1, 17)%16, np.full(16, 16)))
    flat = np.full((len(patch), 2), .5)
    y, x = np.indices((128, 128))
    color = np.stack((x//4+8, y//4+30, x//3+75), axis=2).astype(np.uint8)
    if atlas == "uniform":
        color[:] = color[64, 64]
    for array in (points, uv, patch, flat):
        array.flags.writeable = False
    result, report = fabric_uv((color, {}), uv, points, faces, patch, fill, 16, flat, .001)
    if atlas != "gradient":
        assert report["method"] == "flat" and report["reason"]
        np.testing.assert_array_equal(result, flat)
        return
    assert report["method"] == "native chart" and report["texels"] > 0
    assert report["mean"] < report["flat_mean"] and report["p90"] < report["flat_p90"]
    assert .68 <= report["density_fraction"] <= 1
    assert .5 <= report["variation_ratio"] <= 1.5
    assert np.all((result > .1) & (result < .9)) and np.ptp(result, axis=0).min() > 0.


def test_rear_liner_preserves_existing_skin_and_does_not_trigger_side_panels():
    trimesh = pytest.importorskip("trimesh")
    Image = pytest.importorskip("PIL.Image")
    points, faces = _garment()
    mesh = trimesh.Trimesh(points @ BASIS, faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.tile([.5, .5], (len(points), 1)),
                                                image=Image.new("RGB", (8, 8), "navy"))
    source = mesh.export(file_type="glb")
    rig = _rig(source)
    glb, _ = bind_skin(source, rig, method="proximity")
    assert inspect_shell(glb, rig)[0] == glb
    result, report = inspect_shell(glb, rig, torso=True, articulated=True)
    assert report["liners"] == 1 and report["remaining_protected_openings"] == 0
    assert report["flank_openings_px"] == {"-1": [], "1": []}
    assert not report["visual_approval"]
    new, joints, weights, tris = _body_triangles(result, rig)
    for before, after in zip(_body_triangles(glb, rig), (new, joints, weights, tris)):
        np.testing.assert_array_equal(before, after[:len(before)])
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1.e-6)
    assert len(new) > len(points)
    a, b, c = new[tris[len(faces):], :3].transpose(1, 0, 2)
    assert np.all(np.cross(b-a, c-a)[:, 1] > 0)
    assert inspect_shell(result, rig, torso=True)[0] == result
