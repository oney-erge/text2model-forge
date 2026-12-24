"""Track receipts and bindings must agree with the exact animation being edited."""

from copy import deepcopy
from pathlib import Path

import pytest

from text2model_forge.asset_language.bindings import discover
from text2model_forge.asset_language.blockout import preview
from text2model_forge.asset_language.clips import split
from text2model_forge.asset_language.projects import ProgramProject, digest
from text2model_forge.asset_language.runtime import Interval, execute
from text2model_forge.asset_language.syntax import parse, parse_patch, read
from text2model_forge.asset_language.timing import _pack_glb, _unpack_glb


def _case():
    program = read(Path(__file__).resolve().parents[1] / "examples/asset-language/controls/hinged-case.forge")
    return program, preview(program)[0]


def test_receipt_on_another_animation_cannot_authorize_the_requested_clip(tmp_path):
    p, data = _case()
    doc, blob = _unpack_glb(data)
    other = deepcopy(doc["animations"][0])
    other["name"] = "decoy"
    doc["animations"].append(other)
    doc["animations"][0]["extras"].pop("program_revision")
    stale = _pack_glb(doc, blob)
    intervals = [i.model_copy(update={"source_sha256": digest(stale)})
                 for i in discover(p, data)[0] if isinstance(i, Interval)]
    with pytest.raises(ValueError, match="physical track"):
        split(p, stale, clip=p.asset)
    with pytest.raises(ValueError, match="physical track"):
        ProgramProject(tmp_path, "wrong").import_bound(p, stale, intervals)

    doc["animations"][0]["extras"] = deepcopy(other["extras"])
    with pytest.raises(ValueError, match="authored clip"):
        split(p, _pack_glb(doc, blob), clip="decoy")


def test_stripping_the_source_tracks_does_not_make_the_glb_editable(tmp_path):
    p, data = _case()
    bare = p.model_copy(update={"tracks": []})
    binding = Interval(kind="interval", revision=bare.revision, source_sha256=digest(data),
                       phase="peek", clip=p.asset, start_s=0., end_s=1.)
    retime = parse_patch(f"from {bare.revision}\nrate peek 0.8")
    with pytest.raises(ValueError, match="physical track"):
        execute(bare, binding, data, patch=retime)
    with pytest.raises(ValueError, match="physical track"):
        ProgramProject(tmp_path, "auto").import_auto(bare, data)
    with pytest.raises(ValueError, match="physical track"):
        ProgramProject(tmp_path, "manual").import_bound(bare, data, binding)


def test_bound_paint_is_safe_but_retiming_and_speed_optimization_need_a_new_bake(tmp_path):
    p, data = _case()
    project = ProgramProject(tmp_path, "case")
    original = project.import_auto(p, data)
    with pytest.raises(ValueError, match="physical tracks"):
        project.optimize_speed(1.5, 0, "peek")
    with pytest.raises(ValueError, match="physical tracks"):
        project.edit(parse_patch(f"from {p.revision}\nrate peek 0.8"), 0)
    assert project.show()["selected"] == original["selected"]
    painted = project.edit(parse_patch(f"from {p.revision}\npaint cover #335566"), 0)
    assert painted["program"]["tracks"] == original["program"]["tracks"]
    assert len(project.actions(painted["selected"])[1]["clips"]) == 4


def test_metadata_alone_cannot_certify_a_missing_hinge_track():
    p, data = _case()
    doc, blob = _unpack_glb(data)
    doc["animations"][0]["channels"][0]["target"]["node"] = 0
    with pytest.raises(ValueError, match="hinge"):
        split(p, _pack_glb(doc, blob), clip=p.asset)


def test_body_only_checkpoint_cannot_stand_in_for_a_baked_cape(tmp_path):
    from test_hinge_cloth_tracks import _cape_source
    from text2model_forge.asset_language.transfer import append_motion

    body = parse("""asset 1 garment "A cape pinned to an upright figure."
part body skin - - figure blue
part drape cloth body chest cape #781f37
phase rest wait body 0.2 1 "wait"
""")
    source, rig, motion = _cape_source(body)
    doc, blob = _unpack_glb(source)
    del doc["animations"]
    skin = _pack_glb(doc, blob)
    p = body.model_validate(dict(body.model_dump(), tracks=[
        dict(phase="rest", part="drape", channel="cloth.left", unit="m/s2", keys=[[0, 0], [.5, 4], [1, 0]])
    ]))
    raw, _ = append_motion(p, skin, rig, motion, reconstruction=skin)
    with pytest.raises(ValueError, match="cloth"):
        split(p, raw, clip=p.asset)
    with pytest.raises(ValueError, match="cloth"):
        ProgramProject(tmp_path, "raw").import_auto(p, raw)
