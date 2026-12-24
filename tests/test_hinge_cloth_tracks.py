"""Read the exported hinge poses and cape morphs, including their phase boundaries."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import trimesh

from text2model_forge.articulation.motion import MotionClip
from text2model_forge.articulation.synthetic import toy_warrior
from text2model_forge.asset_language.blockout import preview
from text2model_forge.asset_language.clips import split
from text2model_forge.asset_language.cloth_export import bake_cape
from text2model_forge.asset_language.controls import control
from text2model_forge.asset_language.rig_import import BASIS
from text2model_forge.asset_language.skin_import import bind_skin
from text2model_forge.asset_language.syntax import parse, read
from text2model_forge.asset_language.timing import _read
from text2model_forge.asset_language.transfer import append_motion

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "asset-language"
CASE = EXAMPLES / "controls" / "hinged-case.forge"


def _angle(clip, time):
    index = next(i for i, n in enumerate(clip.doc["nodes"]) if n["name"] == "cover")
    q = clip.sample(index, "rotation", np.asarray(time), ())
    np.testing.assert_allclose(q[:, 1:3], 0)
    return np.degrees(-2 * np.arctan2(q[:, 0], q[:, 3]))


def test_hinge_track_uses_actual_pivot_holds_and_survives_clip_splitting():
    program = read(CASE)
    data, receipt = preview(program)
    clip = _read(data, program.asset)
    assert len(clip.tracks) == 1
    assert clip.doc["nodes"][1]["translation"] == [0, 0.5, -0.35]
    assert receipt["intervals"][-1]["end_s"] == 3.5
    np.testing.assert_allclose(_angle(clip, [0, .5, 1, 1.2, 1.5, 2, 2.5, 3.2, 3.5]),
                               [0, 29, 38, 38, 38, 80, 108, 12, 0], atol=1e-4)
    t = np.linspace(0, 1, 201)
    np.testing.assert_allclose(_angle(clip, t), control(program, "peek", "cover", "hinge.angle", t), atol=.05)
    actions, _ = split(program, data, clip=program.asset)
    np.testing.assert_allclose(_angle(_read(actions, program.asset + ".hold"), [0, .25, .5]), 38, atol=1e-4)


@pytest.mark.parametrize("old,new", [
    ("0 38 0.5 80 1 108", "0 35 0.5 80 1 108"),
    ("0 0 0.5 29 1 38", "0 0 0.5 55 1 38"),
    ("0 108 0.7 12 1 0", "0 108 0.7 115 1 0"),
    ("0 108 0.7 12 1 0", "0 108 1 108"),
])
def test_hinge_rejects_discontinuity_reversal_and_empty_motion(old, new):
    with pytest.raises(ValueError, match="hinge"):
        parse(CASE.read_text().replace(old, new))


def test_untracked_hinge_keeps_legacy_key_count_and_right_angle():
    p = read(EXAMPLES / "chest.forge")
    clip = _read(preview(p)[0], p.asset)
    np.testing.assert_allclose(clip.grid, [0, 1, 1.75, 2.75])
    np.testing.assert_allclose(clip.sample(1, "rotation", np.array([1]), ()),
                               [[-np.sqrt(.5), 0, 0, np.sqrt(.5)]], atol=1e-6)


def test_gentle_hinge_eases_from_last_edited_angle_and_preserves_explicit_track():
    source = """asset 1 hatch "Inspection hatch"
part panel static - - panel #227788
box panel 0 0 0 0 0 0 1 1 1
part cover rigid_jointed panel hinge flap #ffdd22
box cover 0 0.5 -0.5 0 0.05 0.5 1 0.1 1
phase lift open cover 1 1 "Open smoothly"
phase pause wait cover 0.5 1 "Stay there"
phase shut close cover 1 1 "Close it gently"
track lift cover hinge.angle deg 0 0 0.5 42 1 60
"""
    program = parse(source)
    data, _ = preview(program)
    clip = _read(data, program.asset)
    # Smoothstep retains 84.375% and 15.625% at the quarter and three-quarter marks.
    times = [.5, 1, 1.25, 1.5, 1.75, 2., 2.25, 2.5]
    np.testing.assert_allclose(_angle(clip, times), [42, 60, 60, 60, 50.625, 30, 9.375, 0], atol=1e-4)
    extra = clip.doc["animations"][0]["extras"]
    assert extra["tracks"] == [program.tracks[0].model_dump(mode="json")]
    assert [t["phase"] for t in extra["inferred_tracks"]] == ["shut"]
    pieces, _ = split(program, data, clip=program.asset)
    np.testing.assert_allclose(_angle(_read(pieces, "hatch.shut"), [.75]), 9.375, atol=1e-4)

    explicit = parse(source + "track shut cover hinge.angle deg 0 60 0.5 17 1 0\n")
    edited = _read(preview(explicit)[0], explicit.asset)
    np.testing.assert_allclose(_angle(edited, [2]), 17, atol=1e-4)
    assert "inferred_tracks" not in edited.doc["animations"][0]["extras"]

    plain = parse(source.replace("Close it gently", "Close it but not gently"))
    np.testing.assert_allclose(_angle(_read(preview(plain)[0], plain.asset), [2.25]), 15, atol=1e-4)


def _cape_source(program):
    toy = toy_warrior()
    body = ~(toy["part_masks"]["sword"] | toy["part_masks"]["cape"])
    faces = toy["faces"][body[toy["faces"]].all(axis=1)]
    mesh = trimesh.Trimesh(vertices=toy["vertices"] @ BASIS, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    source = mesh.export(file_type="glb")
    rig = toy["spec"].model_copy(update={"source_sha256": hashlib.sha256(source).hexdigest(), "parts": []})
    skin, _ = bind_skin(source, rig, method="proximity")
    motion = MotionClip.rest(rig, frames=7, fps=30.)
    return append_motion(program, skin, rig, motion)[0], rig, motion


def test_cape_impulse_moves_unpinned_vertices_and_preserves_original_clip():
    text = """asset 1 garment "A cape pinned to an upright figure."
part body skin - - figure blue
part drape cloth body chest cape #781f37
phase rest wait body 0.2 1 "wait"
"""
    still = parse(text)
    wind = parse(text + """track rest drape cloth.back m/s2 0 0 0.25 8 1 0
track rest drape cloth.left m/s2 0 0 0.5 5 1 0
""")
    source, rig, motion = _cape_source(still)
    calm_data, calm = bake_cape(still, source, rig, motion, "drape")
    windy_data, windy = bake_cape(wind, source, rig, motion, "drape")
    calm_clip = _read(calm_data, still.asset)
    windy_clip = _read(windy_data, wind.asset)
    assert windy["max_pin_gap_m"] < 1e-9 and calm["max_pin_gap_m"] < 1e-9
    assert windy["cloth_controls"]["peak_acceleration_m_s2"] > 8
    assert windy_clip.doc["animations"][0]["extras"]["program_revision"] == wind.revision
    for key, (_, values, _) in calm_clip.tracks.items():
        np.testing.assert_array_equal(windy_clip.tracks[key][1], values)
    # The animation is one-hot per frame. Read the morphs directly from the GLB buffer.
    from text2model_forge.asset_language.timing import _accessor

    def positions(clip):
        targets = clip.doc["meshes"][-1]["primitives"][0]["targets"]
        return np.array([_accessor(clip.doc, clip.blob, t["POSITION"], "VEC3") for t in targets])

    delta = positions(windy_clip) - positions(calm_clip)
    np.testing.assert_allclose(delta[:, :11], 0, atol=1e-8)
    # Lateral cloth displacement peaks before the pulse ends and rebounds on the final frame.
    hem = delta[:, -11:, :2].mean(axis=1)
    assert hem[:, 0].max() > .005 and hem[:, 1].max() > .05
    with pytest.raises(ValueError, match="revision"):
        bake_cape(parse((text + "track rest drape cloth.back m/s2 0 0 1 0").replace("figure blue", "figure red")),
                  source, rig, motion, "drape")


def test_rebaking_a_cape_cannot_relabel_an_existing_jump():
    text = """asset 1 float "Jump wearing a cape."
part body skin - - figure blue
part drape cloth body chest cape #781f37
phase leap jump body 0.2 1 "jump"
"""
    source, rig, motion = _cape_source(parse(text))
    height = "track leap body jump.height height 0 0.18 1 0.18\n"
    gust = "track leap drape cloth.left m/s2 0 0 0.5 2 1 0\n"
    for proposed in (height, height + gust):
        with pytest.raises(ValueError, match="revision"):
            bake_cape(parse(text + proposed), source, rig, motion, "drape")


def test_handling_bakes_gust_only_after_the_weapon_replay():
    from text2model_forge.asset_language.performance_cape import bake_performance_cape, body_score

    text = """asset 1 garment "A cape in a crosswind."
part body skin - - figure blue
part drape cloth body chest cape #781f37
phase rest wait body 0.2 1 "wait"
track rest drape cloth.back m/s2 0 0 0.5 6 1 0
"""
    score = parse(text)
    intermediate = body_score(score)
    assert not intermediate.tracks and score.tracks
    source, rig, _ = _cape_source(intermediate)
    report = {"seconds": .2, "events": [{"phase": "perform", "start": .05, "end": .15}]}
    data, evidence = bake_performance_cape(source, score, rig, report, part_id="drape")
    assert evidence["passed"] and evidence["peak_wind_m_s2"] == pytest.approx(6.)
    assert evidence["contact"]["samples"] == 2*evidence["frames"]-1
    assert evidence["contact"]["max_pin_gap_m"] < 1.e-6
    assert evidence["sha256"] == hashlib.sha256(data).hexdigest()
    before, after = _read(source, score.asset), _read(data, score.asset)
    assert after.blob.startswith(before.blob)
    extra = after.doc["animations"][after.index]["extras"]
    assert extra["program_revision"] == score.revision
    assert extra["tracks"] == [t.model_dump(mode="json") for t in score.tracks]
    chest, = [n for n in after.doc["nodes"] if n.get("name") == "chest"]
    drape, = [i for i, n in enumerate(after.doc["nodes"]) if n.get("name") == "drape"]
    assert drape in chest["children"] and (drape, "weights") in after.tracks
    assert before.tracks.keys() == after.tracks.keys() - {(drape, "weights")}
    with pytest.raises(ValueError, match="duplicate"):
        bake_performance_cape(data, score, rig, report, part_id="drape")


def test_cape_modes_encode_both_directions_and_leave_pins_fixed():
    from text2model_forge.asset_language.performance_cape import _channels

    faces = np.array([[0, 1, 2]])
    poses = np.broadcast_to([[0., 0., 0.], [1., 0., 0.], [.5, 0., -1.]], (60, 3, 3)).copy()
    poses[:, 2, 1] = .2*np.sin(np.linspace(0, 2*np.pi, len(poses)))
    targets, weights = _channels(poses, faces, .0005)
    assert len(targets) < len(poses)
    assert weights.min() >= 0 and weights.max() <= 1
    recovered = poses[0] + np.einsum("tm,mvi->tvi", weights, targets[:, :, :3])
    assert np.linalg.norm(recovered-poses, axis=-1).max() <= .0005
    np.testing.assert_allclose(recovered[:, :2], poses[:, :2], atol=1e-12)


def test_cape_support_extends_half_a_face_between_particles(monkeypatch):
    from text2model_forge.asset_language import performance_cape

    # A single protrusion at mid-height needs a wider envelope on a coarse grid.
    points = np.array([[[0., .2, -.5]]])
    monkeypatch.setattr(performance_cape, "_surfaces", lambda *_: [(0, 0, points, None)])
    for rows in (4, 8, 16):
        sheet = np.zeros((2*(rows+1), 3))
        sheet[1::2, 0] = 1.
        sheet[:, 2] = np.repeat(-np.arange(rows+1)/rows, 2)
        faces = (2*np.arange(rows)[:, None, None]+[[0, 1, 2], [1, 2, 3]]).reshape(-1, 3)
        field, step = performance_cape._field(None, [0.], None, sheet, faces, sheet[:, 2] == 0, 1.)
        radius = round(.5/rows/step)
        mid = round(.5/step)
        assert field[0, mid+radius] == pytest.approx(.2)
        assert field[0, mid+radius+1] < .2


def test_surface_bake_verifies_delivered_glb_including_between_cloth_keys():
    p = parse("""asset 1 garment "A cape pinned to an upright figure."
part body skin - - figure blue
part drape cloth body chest cape #781f37
phase rest wait body 0.2 1 "wait"
""")
    source, rig, motion = _cape_source(p)
    data, report = bake_cape(p, source, rig, motion, "drape", surface_collision=True)
    surface = report["surface_collision"]
    check = surface["post_export"]
    assert surface["accepted_for_preview"] and check["accepted_for_preview"]
    assert check["frames_with_triangle_overlap"] == 0
    assert check["frames_with_self_contact"] == 0
    assert check["fps"] >= 240 and check["samples"] >= 49
    assert not surface["must_check_triangle_overlap_after_export"]

    from text2model_forge.asset_language.cape_contact import check_cape_contact
    from text2model_forge.asset_language.timing import _pack_glb

    # Move one target entirely past the body. Only interpolation between
    # exported morph keys intersects. The source skeleton and solver are unchanged.
    clip = _read(data, p.asset)
    blob = bytearray(clip.blob)
    target = clip.doc["meshes"][-1]["primitives"][0]["targets"][3]["POSITION"]
    accessor = clip.doc["accessors"][target]
    offset = clip.doc["bufferViews"][accessor["bufferView"]]["byteOffset"]
    np.ndarray((accessor["count"], 3), "<f4", blob, offset)[:, 1] -= 0.8
    changed = check_cape_contact(_pack_glb(clip.doc, blob), p.asset, "drape", rig)
    assert not changed["accepted_for_preview"]
    assert changed["frames_with_triangle_overlap"] > 0
    assert changed["max_overlapping_triangle_pairs"] > 0
    assert 2 / 30 < changed["first_overlap_s"] < 3 / 30


def test_legacy_cape_previews_do_not_ignore_forces(tmp_path):
    from text2model_forge.asset_language.biped import preview as armour
    from text2model_forge.asset_language.robed import build as robed

    for path, build in (("armour/start.forge", armour), ("robed/mage.forge", lambda p: robed(p, tmp_path))):
        text = (EXAMPLES / path).read_text()
        p = parse(text)
        cape = next(part for part in p.parts if part.kind == "cloth")
        tracked = parse(text + f"\ntrack {p.phases[0].id} {cape.id} cloth.back m/s2 0 0 .4 2 1 0")
        with pytest.raises(ValueError, match="reference backend"):
            build(tracked)
