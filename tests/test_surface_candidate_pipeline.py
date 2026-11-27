from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def test_surface_cache_requires_current_registered_model_hashes(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))
    registry = tmp_path / "models" / "model-registry.json"
    registry.parent.mkdir()
    registry.write_text('{"models":[{"filename":"checkpoint.safetensors","installed_sha256":"abc"},'
                        '{"filename":"depth.safetensors","installed_sha256":"def"}]}', encoding="utf-8")
    config = tmp_path / "run" / "surface_config.json"
    config.parent.mkdir()
    check = namespace["_cached_models_match_registry"]
    assert check({"checkpoint_sha256": "abc", "controlnet_sha256": "def"}, config,
                 "checkpoint.safetensors", "depth.safetensors")
    assert not check({"checkpoint_sha256": None, "controlnet_sha256": None}, config,
                     "checkpoint.safetensors", "depth.safetensors")
    assert not check({"checkpoint_sha256": "old", "controlnet_sha256": "def"}, config,
                     "checkpoint.safetensors", "depth.safetensors")


def test_surface_reviewer_accepts_configured_endpoint() -> None:
    from text2model_forge.surface_review import LocalDeploySurfaceReviewer

    reviewer = LocalDeploySurfaceReviewer(model="example", base_url="http://127.0.0.1:11434/v1")
    assert reviewer.client.base_url == "http://127.0.0.1:11434/v1"

    namespace = runpy.run_path(str(ROOT / "resources/adapters/review_surface_master.py"))
    args = namespace["_arguments"](["--surface-directory", ".", "--base-url", reviewer.client.base_url])
    assert args.base_url == reviewer.client.base_url


def test_each_surface_submission_gets_a_distinct_output_prefix() -> None:
    from text2model_forge.sprites.bake import _surface_output_prefix

    first = _surface_output_prefix("crate", "views")
    second = _surface_output_prefix("crate", "views")
    assert first.startswith("Text2Model/bake/crate/views-")
    assert first != second


def test_surface_scripts_compile_and_declare_persistent_master_contract() -> None:
    for relative in (
        "resources/adapters/bake_surface.py",
        "resources/adapters/prepare_semantic_surface_baseline.py",
        "resources/adapters/project_painted_vertex_surface.py",
        "resources/adapters/review_surface_master.py",
        "src/text2model_forge/surface_review.py",
    ):
        path = ROOT / relative
        compile(path.read_text(encoding="utf-8"), str(path), "exec")

    source = (ROOT / "resources/adapters/bake_surface.py").read_text(encoding="utf-8")
    assert "text2model_surface_master.blend" in source
    assert "maximum_alpha_mismatch_pixels" in source
    assert "rejected_black_projection_atlases" in source
    assert "workflow_run_signature" in source


def test_painted_colours_are_written_as_srgb() -> None:
    """Writing sRGB pixel values into Blender's linear ``.color`` washed out every painted surface. Verified in
    Blender 4.5: (0.42, 0.29, 0.19) written to .color is stored as (0.68, 0.58, 0.48)."""
    source = (ROOT / "resources/adapters/project_painted_vertex_surface.py").read_text(encoding="utf-8")
    assert "attribute.data[loop.index].color_srgb = rgba" in source
    assert "attribute.data[loop.index].color = rgba" not in source


def test_text2model_surface_runtime_config_keeps_paint_on_one_master(tmp_path: Path) -> None:
    namespace = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))
    master = tmp_path / "input.blend"
    baseline = tmp_path / "surface" / "semantic_surface_baseline.blend"
    baked = tmp_path / "surface" / "text2model_surface_master.blend"
    args = type(
        "Args",
        (),
        {
            "master": master,
            "checkpoint": "dreamshaper_xl_v2_turbo.safetensors",
            "seed": 42,
        },
    )()
    spec = {
        "asset_id": "test_footman",
        "title": "Test Footman",
        "description": "original stylized armored footman",
        "creative_direction": "chunky mobile-readable shapes",
        "asset_kind": "character",
        "behavior": "deformable_animated",
        "materials": ["worn steel", "blue cloth", "leather"],
        "equipment": [{"description": "one right-hand arming sword"}],
        "animations": ["idle"],
        "locked_features": ["right-hand sword"],
        "negative_constraints": ["no copied insignia"],
        "dimensions_m": [1.0, 1.8, 0.8],
    }
    config = namespace["_config"](args, baked.parent, baseline, baked, spec)
    assert config["source"] == str(baseline.resolve())
    assert config["texture_master"]["baked_source"] == str(baked)
    assert config["texture_master"]["work_root"] == str(baked.parent / "work")
    assert config["texture_master"]["icons_output"] == str(baked.parent / "icons")
    assert config["texture_master"]["views"] >= 6
    assert config["overpaint"]["enabled"] is False
    assert "right-hand arming sword" in config["overpaint"]["prompt"]
    assert config["id"] == "text2model_test_footman_surface"
    # A character never shows its underside: it keeps only the two views from above.
    assert [view["elevation"] for view in config["texture_master"]["extra_views"]] == [58.0, 58.0]


def test_a_static_prop_is_also_painted_from_below(tmp_path: Path) -> None:
    """A three-legged stool failed D8 twice (a Windows run and a clean Linux container) with
    too_many_uncovered_vertices: 8.2% of its vertices face down and every view looked slightly down at it."""
    namespace = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))
    args = type("Args", (), {"master": tmp_path / "input.blend", "checkpoint": "any.safetensors", "seed": 42})()
    spec = {
        "asset_id": "stool", "title": "Stool", "description": "a wooden stool", "asset_kind": "prop",
        "behavior": "static", "materials": ["oak"], "dimensions_m": [0.4, 0.5, 0.4],
    }
    config = namespace["_config"](args, tmp_path / "surface", tmp_path / "base.blend", tmp_path / "out.blend", spec)
    elevations = [view["elevation"] for view in config["texture_master"]["extra_views"]]
    assert sorted(elevations) == [-50.0, -50.0, 58.0, 58.0]


def test_semantic_baseline_derives_generic_materials_from_asset_spec() -> None:
    source = (ROOT / "resources/adapters/prepare_semantic_surface_baseline.py").read_text(encoding="utf-8")
    for semantic in ("skin", "cloth", "leather", "wood", "iron", "stone"):
        assert f'"{semantic}"' in source
    assert "material_face_counts" in source
    assert "asset_spec_sha256" in source
    assert "surface baseline requires Text2ModelClub" not in source


def test_qwen_surface_prompt_carries_before_current_numbers_and_stops_iteration() -> None:
    source = (ROOT / "src/text2model_forge/surface_review.py").read_text(encoding="utf-8")
    assert "previous_current_numeric_history" in source
    assert "do not justify endless iteration" in source
    assert "one bounded revision" in source
    assert "adjust_material_contrast" in source
    assert "wooden club clarity" not in source
    assert "olive skin readability" not in source


def test_surface_reviewer_uses_general_asset_features() -> None:
    from text2model_forge.surface_review import SurfaceReviewDecision

    fields = SurfaceReviewDecision.model_fields
    assert "feature_consistency" in fields
    assert "club_consistency" not in fields


def test_paint_settings_follow_the_checkpoint(tmp_path: Path) -> None:
    """The clean-machine stool was painted with Turbo settings on SDXL base: 7 steps at CFG 2.5 left it flat."""
    namespace = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))
    spec = {"asset_id": "stool", "title": "Stool", "behavior": "static", "materials": ["oak"], "dimensions_m": [0.4, 0.5, 0.4]}
    settings = {}
    for checkpoint in ("sd_xl_base_1.0.safetensors", "dreamshaper_xl_v2_turbo.safetensors"):
        args = type("Args", (), {"master": tmp_path / "input.blend", "checkpoint": checkpoint, "seed": 42})()
        block = namespace["_config"](args, tmp_path / "s", tmp_path / "base.blend", tmp_path / "out.blend", spec)["overpaint"]
        settings[checkpoint] = (block["steps"], block["cfg"], block["sampler"])
    assert settings == {
        "sd_xl_base_1.0.safetensors": (28, 6.0, "dpmpp_2m"),
        "dreamshaper_xl_v2_turbo.safetensors": (7, 2.5, "dpmpp_sde"),
    }


def test_a_wood_named_by_its_species_starts_brown_not_gray(monkeypatch) -> None:
    import importlib.util
    import sys
    import types

    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    spec = importlib.util.spec_from_file_location(
        "semantic_baseline_under_test", ROOT / "resources/adapters/prepare_semantic_surface_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    colors = {}
    monkeypatch.setattr(module, "_material", lambda name, dark, light, roughness, metallic=0.0: light)
    for description in ("wood", "oak", "weathered oak planks", "walnut", "black cloak", "weathered canvas",
                        "red paint"):
        colors[description] = module._material_descriptor(description, 0)[1]
    assert colors["oak"] == colors["weathered oak planks"] == colors["walnut"] == colors["wood"]
    assert colors["black cloak"] != colors["wood"]
    # "weathered" contains "red"; only the word means red.
    assert colors["weathered canvas"] != colors["red paint"]


def test_a_thin_object_that_was_painted_is_not_reported_unchanged(tmp_path: Path) -> None:
    from PIL import Image

    namespace = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))
    before_folder, after_folder = tmp_path / "before", tmp_path / "after"
    before_folder.mkdir(), after_folder.mkdir()
    records = [{"index": index} for index in range(4)]
    for index in range(4):
        # A blade covering 3% of the frame, repainted from gray to dark iron.
        for folder, colour in ((before_folder, (128, 128, 128, 255)), (after_folder, (70, 65, 60, 255))):
            frame = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
            frame.paste(colour, (97, 0, 103, 200))
            frame.save(folder / f"view_{index:02d}.png")
    _, metrics = namespace["_review_board"](tmp_path, records, before_folder=before_folder, after_folder=after_folder)
    assert metrics["mean_absolute_paint_delta"] >= namespace["MINIMUM_PAINT_DELTA"]

    for index in range(4):
        (after_folder / f"view_{index:02d}.png").write_bytes((before_folder / f"view_{index:02d}.png").read_bytes())
    _, metrics = namespace["_review_board"](tmp_path, records, before_folder=before_folder, after_folder=after_folder)
    assert metrics["mean_absolute_paint_delta"] < namespace["MINIMUM_PAINT_DELTA"]
