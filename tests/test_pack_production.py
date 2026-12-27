"""Production uses the real pack builder, with local inputs and a substitute for the external renderer."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_program_build import _pack, blender
from test_program_sprites import BASE, VIEWS
from test_sculpted_fighter import WORDS, art

from text2model_forge.asset_language import embody, packing, spriting
from text2model_forge.asset_language.program import recipes
from text2model_forge.asset_language.syntax import expanded_source, parse


def test_anatomical_edits_preserve_the_program_and_do_not_change_the_drawing():
    source = WORDS + "kit armour\n"
    plain = parse(source)
    edited = parse(source + "free_arms body\nfit_grip weapon\n")
    assert edited == parse(expanded_source(edited))
    assert recipes(edited)["bind/body"] != recipes(plain)["bind/body"]
    assert recipes(edited)["shape/weapon"] != recipes(plain)["shape/weapon"]
    assert recipes(edited)["shape/body"] == recipes(plain)["shape/body"]
    assert "free_arms" not in expanded_source(plain)
    with pytest.raises(ValueError):
        parse(source + "fit_grip body\n")


def test_handle_fit_preserves_ends_and_shape_of_thin_handles():
    import trimesh

    mesh = trimesh.creation.cylinder(radius=.2, height=1.0, sections=32)
    mesh = mesh.subdivide().subdivide().subdivide()
    v = np.array(mesh.vertices[:, [0, 2, 1]])
    changed, facts = embody.fit_handle(v, mesh.faces, .07)
    assert facts["radius_before_m"] > .19
    assert np.allclose(v[abs(v[:, 1]) > .35], changed[abs(v[:, 1]) > .35])
    assert np.linalg.norm(changed[abs(v[:, 1]) < .02][:, [0, 2]], axis=1).max() < .07
    narrow = v * [.1, 1., .1]
    assert np.array_equal(embody.fit_handle(narrow, mesh.faces, .07)[0], narrow)


@pytest.mark.parametrize("strike,origin", [("throw", "grip"), ("hurl", "grip"), ("sling", "tip")])
def test_release_is_authored_and_timed(strike, origin):
    p = parse(BASE + "kit armour\n" + VIEWS + f"strike cut {strike}\n")
    _, report = packing.compiled(p)
    phase = next(s for s in report["intervals"] if s["phase"] == "cut")
    back = phase["release"].get("back_s")
    assert phase["release"] == {"part": "weapon", "origin": origin, "detach": origin == "grip", **({"back_s": back} if back else {})}
    # Who has thrown takes the next one before the phase ends, so that nothing appears in the hand of somebody who stands.
    assert (back is not None and phase["contact_s"] < back < phase["end_s"]) == (origin == "grip")
    attack = next(s for s in spriting.plan(p, report) if s["name"] == "attack")
    assert attack["release"] == phase["release"]
    assert attack["times"][4] == pytest.approx(phase["contact_s"])


def profile(root, **options):
    path = root / "production.json"
    path.write_text(json.dumps({"version": 1, "namespace": "demo", **options}))
    return path


def test_build_profile_history_target_and_shared_cache(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    settings = profile(tmp_path, targets={"lane": {"directions": ["north"], "views": {"idle": ["north", "south"]}}},
                       assets={"squire": {"target": "lane"}})
    shared = tmp_path / "library"
    def build(name, **args):
        return packing.build(pack, tmp_path / name, tmp_path / (name + "-out"), production=settings,
                             cache_dir=shared, blender="blender", **args)
    assert build("one", dry_run=True)["estimate"]["sheets"]["new"] == 5
    assert not shared.exists() and not (tmp_path / "one").exists()
    first = build("one")
    assert len(blender) == 1
    assert first["production"]["assets"]["squire"]["status"] == "needs_review"
    again = build("two")
    assert len(blender) == 1
    assert again["production"]["assets"]["squire"]["id"] == first["production"]["assets"]["squire"]["id"]
    old = first["production"]["assets"]["squire"]["id"]
    (tmp_path / "squire.forge").write_text(BASE.replace("2255AA", "334499") + "kit armour\n" + VIEWS)
    second = build("one")
    assert len(blender) == 2
    assert second["production"]["assets"]["squire"]["id"] != old
    from text2model_forge.asset_language.build_library import restore
    restore(tmp_path / "one", old, tmp_path / "earlier")
    assert (tmp_path / "earlier/Units/squire/sprites.json").read_bytes() == (tmp_path / "two-out/Units/squire/sprites.json").read_bytes()
    with pytest.raises(FileExistsError):
        restore(tmp_path / "one", old, tmp_path / "earlier")


def test_scene_identity_changes_only_dependent_images(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    for name, color in (("red", "red"), ("blue", "blue")):
        Image.new("RGBA", (24, 24), color).save(tmp_path / (name + ".png"))
    settings = profile(tmp_path, identities={"a": {"image": "red.png"}, "b": {"image": "blue.png"}},
                       styles={"winter": {"background": "#eeeeff"}},
                       scenes={"pair": {"to": "story/pair.png", "size": [80, 40], "style": "winter",
                                        "cast": [{"identity": "a", "box": [0, 0, .5, 1]},
                                                 {"identity": "b", "box": [.5, 0, 1, 1]}]},
                               "single": {"to": "story/single.png", "size": [80, 40],
                                          "cast": [{"identity": "b", "box": [0, 0, .5, 1]}]}})
    def build(**kw):
        return packing.build(pack, tmp_path / "work", tmp_path / "out", production=settings, blender="blender", **kw)
    build()
    path = tmp_path / "out/story/pair.png"
    with Image.open(path) as result:
        assert result.getpixel((20, 20))[:3] == (255, 0, 0)
        assert result.getpixel((60, 20))[:3] == (0, 0, 255)
    Image.new("RGBA", (24, 24), "yellow").save(tmp_path / "red.png")
    plan = build(dry_run=True)["production"]["scenes"]
    assert plan["pair"]["changed"] and not plan["single"]["changed"]
    assert build()["production"]["scenes"]["pair"]["written"] == 1
    assert len(blender) == 1


def test_missing_required_side_fails_before_workers(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    settings = profile(tmp_path, assets={"squire": {"target": "lane"}},
                       targets={"lane": {"directions": ["north"], "required": {"attack": ["south"]}}})
    with pytest.raises(ValueError, match="required directions"):
        packing.build(pack, tmp_path / "work", tmp_path / "out", production=settings)
    assert not blender and not (tmp_path / "work").exists()


def test_history_is_immutable_and_checks_damaged_cache(tmp_path):
    from text2model_forge.asset_language.build_library import Library, restore

    bank = Library(tmp_path / "history")
    identity = bank.save({"a.png": b"original"}, {})
    with pytest.raises(ValueError):
        restore(tmp_path, "../../other", tmp_path / "out")
    next(bank.root.glob("blobs/*/*")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="damaged"):
        restore(tmp_path, identity, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_masked_edit_and_repair_do_not_launch_unrelated_work(tmp_path, blender, monkeypatch):
    from text2model_forge.asset_language import illustrations

    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    Image.new("RGB", (32, 32), "red").save(tmp_path / "head.png")
    mask = Image.new("L", (32, 32))
    mask.paste(255, (5, 5, 12, 12))
    mask.save(tmp_path / "mask.png")
    story = {"to": "story/one.png", "size": [32, 32], "cast": [{"identity": "a", "box": [0, 0, 1, 1]}],
             "edits": [{"instruction": "Turn the patch blue", "mask": "mask.png"}]}
    settings = profile(tmp_path, identities={"a": {"image": "head.png"}}, scenes={"one": story})
    edits = []

    def paint(source, prompt, seed, url):
        edits.append(prompt)
        return illustrations._png(Image.new("RGB", (32, 32), "blue"))

    monkeypatch.setattr(illustrations, "repaint", paint)
    for _ in range(2):
        packing.build(pack, tmp_path / "work", tmp_path / "out", production=settings, only=["one"])
    assert not blender and len(edits) == 1
    with Image.open(tmp_path / "out/story/one.png") as image:
        assert image.getpixel((8, 8))[:3] == (0, 0, 255)
        assert image.getpixel((13, 8))[:3] == (255, 0, 0)


def test_legacy_or_foreign_profiles_cannot_erase_history(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    work = tmp_path / "work"
    settings = profile(tmp_path)
    packing.build(pack, work, tmp_path / "out", production=settings, blender="blender")
    saved = (work / "pack.json").read_bytes()
    with pytest.raises(ValueError, match="production"):
        packing.build(pack, work, tmp_path / "out", blender="blender")
    assert (work / "pack.json").read_bytes() == saved


def test_release_visibility_is_evaluated_before_detachment():
    from text2model_forge.asset_language import sheet_facts
    from text2model_forge.settings import resolve_settings

    sheet = dict(sheet="toss", direction="north", contact=2, frames=4, largest_step=0, equal_frames=0,
                 release={"part": "weapon", "origin": "grip", "detach": True},
                 seen=[{"part": "weapon", "share": [1, 1, 0, 0]}])
    assert not sheet_facts.found([sheet], resolve_settings())
    sheet["seen"][0]["share"][1] = 0
    assert sheet_facts.found([sheet], resolve_settings())


def test_fresh_production_scene_will_not_clobber_an_existing_file(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    Image.new("RGB", (32, 32), "red").save(tmp_path / "head.png")
    (tmp_path / "out").mkdir()
    (tmp_path / "out/one.png").write_bytes(b"original")
    scene = {"to": "one.png", "size": [32, 32], "cast": [{"identity": "a", "box": [0, 0, 1, 1]}]}
    settings = profile(tmp_path, identities={"a": {"image": "head.png"}}, scenes={"one": scene})
    with pytest.raises(ValueError, match="untracked"):
        packing.build(pack, tmp_path / "work", tmp_path / "out", production=settings, only=["one"])
    assert (tmp_path / "out/one.png").read_bytes() == b"original"


def test_target_review_matches_the_effective_program(tmp_path, blender):
    from text2model_forge.asset_language.sprite_audit import audit

    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    settings = profile(tmp_path, assets={"squire": {"target": "lane"}}, targets={"lane": {"directions": ["north"]}})
    work, out = tmp_path / "work", tmp_path / "out"
    packing.build(pack, work, out, production=settings, blender="blender")
    assert audit(pack, work, out, production=settings)["status"] == "matched"
    assert audit(pack, work, out)["status"] == "mismatch"


def test_free_arms_keeps_a_clean_body_intact(art):
    program = parse(WORDS + "free_arms body\n")
    _, facts = embody.preview(program, art)
    assert facts["binding"]["free_arms"]["bridges_removed"] == 0


def test_repair_must_preserve_a_pinned_reference(tmp_path, blender):
    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    Image.new("RGB", (32, 32), "red").save(tmp_path / "head.png")
    scene = {"to": "one.png", "size": [32, 32], "cast": [{"identity": "a", "box": [0, 0, 1, 1]}]}
    settings = profile(tmp_path, identities={"a": {"image": "head.png", "sha256": "0" * 64}}, scenes={"one": scene})
    with pytest.raises(ValueError, match="pinned"):
        packing.build(pack, tmp_path / "work", tmp_path / "out", production=settings)
    assert not blender


def test_merge_shared_geometry_only_if_local_drawings_match(tmp_path):
    from text2model_forge.asset_language.build_library import Library

    bank = Library(tmp_path / "cache")
    action = "a" * 64
    bank.save({"mesh.glb": b"new", "front.png": b"blue"}, {}, request=action)
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "front.png").write_bytes(b"red")
    assert not bank.fetch(action, folder, complete=True)
    assert not (folder / "mesh.glb").exists()
    (folder / "front.png").write_bytes(b"blue")
    assert bank.fetch(action, folder, complete=True)
    assert (folder / "mesh.glb").read_bytes() == b"new"


def test_history_can_list_previous_scene_revisions_and_resume_partial_edits(tmp_path, blender, monkeypatch):
    from text2model_forge.asset_language import illustrations, build_library

    pack = _pack(tmp_path, 'deliver "squire.forge" to "Units/*"\n', squire=BASE + "kit armour\n" + VIEWS)
    Image.new("RGB", (32, 32), "red").save(tmp_path / "head.png")
    Image.new("L", (32, 32), 255).save(tmp_path / "mask.png")
    scene = {"to": "story/one.png", "size": [32, 32], "cast": [{"identity": "a", "box": [0, 0, 1, 1]}]}
    other = {**scene, "to": "story/two.png", "edits": [{"instruction": "adjust", "mask": "mask.png"}]}
    settings = profile(tmp_path, identities={"a": {"image": "head.png"}}, scenes={"one": scene, "two": other})
    work = tmp_path / "work"

    def build():
        return packing.build(pack, work, tmp_path / "out", production=settings, only=["one", "two"])

    def fail(*args):
        raise ValueError("interrupted")

    monkeypatch.setattr(illustrations, "repaint", fail)
    with pytest.raises(ValueError, match="interrupted"):
        build()
    monkeypatch.setattr(illustrations, "repaint", lambda image, *_: image)
    assert build()["production"]["scenes"]["one"]["written"] == 0
    Image.new("RGB", (32, 32), "yellow").save(tmp_path / "head.png")
    changed = build()["production"]["scenes"]["one"]
    assert changed["differences"][0]["bounds"] == (0, 0, 32, 32)
    past = build_library.history(work, "one")
    assert {item["id"] for item in past["revisions"]} == {changed["id"], changed["previous"]}
    assert past["selected"] == changed["id"]
