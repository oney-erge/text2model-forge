"""Geometry checks for the fitted hand independently of rendering."""

import numpy as np
import pytest

from text2model_forge.asset_language.anatomical_hand import fit, fit_free


def palm(*, hollow=False):
    """A deliberately featureless elliptical forearm with a fused hand."""
    sides = 24
    x = np.linspace(-.18, .108, 35)
    angles = np.arange(sides)*2*np.pi/sides
    vertices = np.column_stack((np.repeat(x, sides), np.tile(.048*np.cos(angles), len(x)),
                                np.tile(.028*np.sin(angles), len(x))))
    end = len(vertices)
    vertices = np.vstack((vertices, [x[-1], 0., 0.], [x[0], 0., 0.]))
    triangles = []
    for row in range(len(x)):
        for i in range(sides):
            a = row*sides+i
            b = row*sides+(i+1)%sides
            if row+1 == len(x):
                triangles.extend([(a, b, end), ((i+1)%sides, i, end+1)])
            else:
                triangles.extend([(a, b, b+sides), (a, b+sides, a+sides)])
    faces = np.asarray(triangles)
    if hollow:
        faces = np.vstack((faces, faces[:, ::-1]+len(vertices)))
        vertices = np.vstack((vertices, vertices*[.95, .84, .84]))
    return dict(points=vertices, faces=faces, strength=np.clip((vertices[:, 0]+.14)/.08, 0., 1.),
                wrist=np.array([-.09, 0., 0.]), basis=np.eye(3), centre=np.array([.09, 0., 0.]),
                shaft_sign=1, radius=.019, height=1.78)


def check_surface(source, fitted):
    old = source["faces"][fitted["keep"]]
    new = fitted["triangles"]
    added = len(source["points"])
    assert np.isin(new[new < added], old).all()
    np.testing.assert_array_equal(np.unique(new[new >= added])-added, np.arange(len(fitted["vertices"])))
    assert set(fitted["digits"]) == {0, 1, 2, 3, 4, 5}
    assert np.isin(fitted["seam"], old).all()
    assert np.all(fitted["rigidity"][fitted["digits"] > 0] == 1.)
    assert np.isfinite(fitted["source"]).all()
    assert fitted["source"].shape == fitted["vertices"].shape
    assert fitted["report"]["rest_self_intersections"] == 0
    assert not fitted["report"]["visual_approval"]

    # Each edge, including those on the new cuff seam, has exactly one
    # incident triangle on each side and opposite directed endpoints.
    points = np.vstack((source["points"], fitted["vertices"]))
    _, welded = np.unique(points.round(7), axis=0, return_inverse=True)
    all_faces = welded.ravel()[np.vstack((old, new))]
    edges = np.vstack((all_faces[:, :2], all_faces[:, 1:], all_faces[:, [2, 0]]))
    ordered, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 1)
    np.testing.assert_array_equal(ordered, np.unique(edges[:, ::-1], axis=0))


@pytest.mark.parametrize("hollow,radius", [(False, .017), (True, .022)])
def test_shaft_contact_is_independent_of_original_topology(hollow, radius):
    source = palm(hollow=hollow)
    source["radius"] = radius
    original = source["points"].copy()
    result = fit(**source)
    check_surface(source, result)
    np.testing.assert_array_equal(source["points"], original)
    assert result["report"]["clearance_m"] >= -1.e-8
    assert max(result["report"]["digit_clearance_m"]) < .002
    # Opposition must cross from opposite sides of the shaft.
    for digit in range(1, 6):
        region = (result["digits"] == digit) & (result["progress"] < .73)
        side = np.median(result["vertices"][region, 0])
        assert side < 0 if digit == 5 else side > 0


def test_reflection_reverses_winding_and_keeps_grip():
    source = palm()
    before = fit(**source)
    source["shaft_sign"] = -1
    source["faces"] = source["faces"][:, ::-1]
    source["points"][:, 1] *= -1
    after = fit(**source)
    check_surface(source, after)
    np.testing.assert_allclose(before["vertices"]*[1, -1, 1], after["vertices"], atol=1.e-7)


def test_unoccupied_hand_has_relaxed_separate_fingers():
    source = palm(hollow=True)
    for k in ("centre", "shaft_sign", "radius"):
        del source[k]
    result = fit_free(**source, side=1)
    check_surface(source, result)
    tips = result["vertices"][result["progress"] == 1.]
    assert tips.shape == (5, 3)
    assert np.ptp(tips[:, 1]) > result["report"]["width_m"]
    assert np.min(tips[:, 2]) > .005


@pytest.mark.parametrize("defect", ["oversized", "missing", "frame", "reversed"])
def test_bad_hand_is_rejected_before_mesh_edit(defect):
    source = palm()
    if defect == "oversized":
        source["radius"] = .08
    elif defect == "missing":
        source["strength"][:] = 0
    elif defect == "frame":
        source["basis"][0, 2] = np.nan
    else:
        source["faces"] = source["faces"][:, ::-1]
    with pytest.raises(ValueError):
        fit(**source)


def test_relaxed_seam_follows_oblique_wrist_influence_and_smooths_the_knuckles():
    source = palm()
    for k in ("centre", "shaft_sign", "radius"):
        del source[k]
    x, y, z = source["points"].T
    source["strength"] = np.clip((x + .51*y - .17*z + .13)/.08, 0, 1)
    fitted = fit_free(**source, side=1)
    check_surface(source, fitted)
    old = fitted["triangles"]
    seam = np.unique(old[old < len(x)])
    # Isolines of the measured wrist weights follow the oblique forearm.
    # A planar grip cut left a protruding point on an unoccupied wrist.
    assert np.ptp(source["strength"][seam]) < .25
    assert np.ptp(x[seam]) > .03


def test_animated_contact_counts_moving_and_fixed_pairs_across_block_boundaries():
    from text2model_forge.asset_language.hand_contact import _inspect

    pts = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                    [.25, .25, -1.], [.25, .25, 1.], [.2, .3, 1.]])
    # Two independent hands, one persistently folded, the other folded
    # only for a short interval spanning the boundary of three blocks.
    positions = np.repeat(np.vstack([pts, pts + [3., 0., 0.]])[None], 70, axis=0)
    positions[:31, -3:, 2] += 2.
    positions[65:, -3:, 2] += 2.
    triangles = np.arange(12).reshape(-1, 3)
    times = np.arange(70) / 60.
    full = _inspect(positions, triangles, times)
    assert full["frames_with_self_contact"] == 70
    assert full["max_overlapping_pairs"] == 2
    assert full["max_separation_m"] > 0.
    moving = _inspect(positions, triangles[2:], times)
    assert moving["frames_with_self_contact"] == 34
    assert moving["first_overlap_s"] == times[31]
    assert moving["last_overlap_s"] == times[64]
    assert moving["max_overlapping_pairs"] == 1


def test_contact_rejects_unpaired_skin_and_motion():
    from text2model_forge.asset_language.hand_contact import verify

    with pytest.raises(ValueError, match="both rig and clip"):
        verify(None, b"", rig=object())
