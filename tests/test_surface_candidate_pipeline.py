import importlib.util
import json
from pathlib import Path
import runpy

import pytest

from text2model_forge.surface_review import SurfaceMediatorDecision, SurfaceReviewDecision


ROOT = Path(__file__).resolve().parents[1]


def test_projection_rejects_a_surface_hidden_behind_the_first_depth_hit(monkeypatch) -> None:
    """A rear-facing-in-world surface can still face the camera through an opening or wall."""
    import sys
    from types import ModuleType
    import numpy as np

    monkeypatch.setitem(sys.modules, "bpy", ModuleType("bpy"))
    mathutils = ModuleType("mathutils")
    mathutils.Vector = lambda value: value
    monkeypatch.setitem(sys.modules, "mathutils", mathutils)
    module = runpy.run_path(str(ROOT / "resources/adapters/project_painted_vertex_surface.py"))
    view = {"forward": [0, 0, 1], "right": [1, 0, 0], "up": [0, 1, 0],
            "camera": [0, 0, 0], "scale": 2, "width": 5, "height": 5,
            "pixels": np.ones((5, 5, 4)), "depth": np.full((5, 5), 0.75),
            "depth_from_min": 0.0, "depth_from_max": 4.0, "depth_encoding": "linear"}
    weights, _ = module["_sample"](view, np.array([[0, 0, 1], [0, 0, 2]]),
                                    np.array([[0, 0, -1], [0, 0, -1]]))
    assert weights[0] > 0
    assert weights[1] == 0
    view["reference"] = True
    close_weights, _ = module["_sample"](view, np.array([[0, 0, 1], [0, 0, 1.05]]),
                                          np.array([[0, 0, -1], [0, 0, -1]]))
    assert close_weights[0] > 0
    assert close_weights[1] == 0


def test_surface_uses_the_approved_reference_for_paint_and_review(tmp_path: Path) -> None:
    from types import SimpleNamespace

    reference = tmp_path / "approved.png"
    reference.write_bytes(b"approved image")
    args = SimpleNamespace(master=tmp_path / "input.blend", checkpoint="sdxl.safetensors", seed=42,
                           reference_image=reference)
    namespace = runpy.run_path(str(ROOT / "resources/adapters/bake_surface.py"))
    spec = {"asset_id": "sample", "title": "Sample", "description": "a sample", "materials": ["metal"]}
    config = namespace["_config"](args, tmp_path / "surface", tmp_path / "base.blend", tmp_path / "out.blend", spec)
    assert config["texture_master"]["reference_image"] == str(reference.resolve())
    review = runpy.run_path(str(ROOT / "resources/adapters/review_surface_master.py"))
    parsed = review["_arguments"](["--surface-directory", ".", "--reference-image", str(reference)])
    assert parsed.reference_image == reference


def test_reference_mismatch_cannot_be_approved_by_a_broad_surface_review(tmp_path: Path, monkeypatch) -> None:
    from text2model_forge.surface_review import SurfaceAppearanceDecision

    spec = importlib.util.spec_from_file_location("review_surface_master", ROOT / "resources/adapters/review_surface_master.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Reviewer:
        def __init__(self, **kwargs):
            pass

        def compare_appearance(self, images):
            assert len(images) == 4
            return SurfaceAppearanceDecision(
                reference_colors=["blue shield"], result_colors=["brown shield"], match="no",
                difference="The shield changed from blue to brown.",
            )

        def review(self, **kwargs):
            return SurfaceReviewDecision(
                identity_preserved="yes", material_readability="good", feature_consistency="good",
                cross_view_consistency="good", visible_defects=[], overall="ready_for_final_render",
                allowed_revision="none", confidence="high", unconstrained_strategy_analysis="good",
            )

    monkeypatch.setattr(module, "LocalDeploySurfaceReviewer", Reviewer)
    (tmp_path / "surface_review.png").write_bytes(b"board")
    reference = tmp_path / "concept.png"
    reference.write_bytes(b"reference")
    report = {key: "x" for key in ("source_master_sha256", "checkpoint", "checkpoint_sha256", "controlnet",
                                    "controlnet_sha256", "surface_master_sha256")}
    report.update(seed=1, views=6, atlases=[], image_metrics={}, hard_failures=[], automatic_gate_passed=True)
    (tmp_path / "surface_validation.json").write_text(json.dumps(report), encoding="utf-8")
    assert module.main(["--surface-directory", str(tmp_path), "--reference-image", str(reference)]) == 0
    result = json.loads((tmp_path / "qwen_surface_mediator.json").read_text(encoding="utf-8"))
    assert result["corrected_overall"] == "needs_one_bounded_revision"
    assert result["recommend_more_iteration"] is True


def test_surface_reviewer_receives_the_actual_existing_mesh_backend(tmp_path: Path, monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location("review_surface_master_context", ROOT / "resources/adapters/review_surface_master.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Reviewer:
        def __init__(self, **kwargs):
            pass

        def review(self, **kwargs):
            assert kwargs["numeric_history"]["operation"]["name"] == "image_conditioned_existing_mesh_texturing"
            return SurfaceReviewDecision(identity_preserved="yes", material_readability="good", feature_consistency="good",
                                         cross_view_consistency="good", visible_defects=[], overall="ready_for_final_render",
                                         allowed_revision="none", confidence="high", unconstrained_strategy_analysis="good")

    monkeypatch.setattr(module, "LocalDeploySurfaceReviewer", Reviewer)
    (tmp_path / "surface_review.png").write_bytes(b"board")
    report = {key: "x" for key in ("source_master_sha256", "checkpoint", "checkpoint_sha256", "controlnet",
                                    "controlnet_sha256", "surface_master_sha256")}
    report.update(surface_backend="trellis2_existing_mesh", seed=1, views=6, atlases=[], image_metrics={},
                  hard_failures=[], automatic_gate_passed=True)
    (tmp_path / "surface_validation.json").write_text(json.dumps(report), encoding="utf-8")
    assert module.main(["--surface-directory", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "qwen_surface_mediator.json").read_text(encoding="utf-8"))["corrected_overall"] == "ready_for_final_render"


def test_appearance_review_sees_the_current_albedo_not_the_before_after_board(tmp_path: Path, monkeypatch) -> None:
    import base64
    from text2model_forge.surface_review import SurfaceAppearanceDecision

    spec = importlib.util.spec_from_file_location("review_surface_current_only", ROOT / "resources/adapters/review_surface_master.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Reviewer:
        def __init__(self, **kwargs):
            pass

        def compare_appearance(self, images):
            encoded = [item["image_url"]["url"].split(",", 1)[1] for item in images if item.get("type") == "image_url"]
            assert [base64.b64decode(item) for item in encoded] == [b"concept", b"albedo"]
            return SurfaceAppearanceDecision(reference_colors=["brown stool"], result_colors=["brown stool"],
                                             match="yes", difference="")

        def review(self, **kwargs):
            return SurfaceReviewDecision(identity_preserved="yes", material_readability="good", feature_consistency="good",
                                         cross_view_consistency="good", visible_defects=[], overall="ready_for_final_render",
                                         allowed_revision="none", confidence="high", unconstrained_strategy_analysis="good")

    monkeypatch.setattr(module, "LocalDeploySurfaceReviewer", Reviewer)
    (tmp_path / "surface_review.png").write_bytes(b"board")
    reference, albedo = tmp_path / "reference.png", tmp_path / "albedo.png"
    reference.write_bytes(b"concept")
    albedo.write_bytes(b"albedo")
    report = {key: "x" for key in ("source_master_sha256", "checkpoint", "checkpoint_sha256", "controlnet",
                                    "controlnet_sha256", "surface_master_sha256")}
    report.update(albedo_front=str(albedo), seed=1, views=6, atlases=[], image_metrics={}, hard_failures=[],
                  automatic_gate_passed=True)
    (tmp_path / "surface_validation.json").write_text(json.dumps(report), encoding="utf-8")
    assert module.main(["--surface-directory", str(tmp_path), "--reference-image", str(reference)]) == 0
    assert json.loads((tmp_path / "surface_appearance_review.json").read_text(encoding="utf-8"))["match"] == "yes"


def test_damaged_chroma_cutout_does_not_cause_a_confident_appearance_rejection(tmp_path: Path, monkeypatch) -> None:
    from text2model_forge.surface_review import SurfaceAppearanceDecision

    spec = importlib.util.spec_from_file_location("review_surface_bad_key", ROOT / "resources/adapters/review_surface_master.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Reviewer:
        def __init__(self, **kwargs):
            pass

        def compare_appearance(self, images):
            return SurfaceAppearanceDecision(reference_colors=["greenish brown"], result_colors=["brown"],
                                             match="no", difference="The greenish reference is brown in the result.")

        def review(self, **kwargs):
            return SurfaceReviewDecision(identity_preserved="yes", material_readability="good", feature_consistency="good",
                                         cross_view_consistency="good", visible_defects=[], overall="ready_for_final_render",
                                         allowed_revision="none", confidence="high", unconstrained_strategy_analysis="good")

    monkeypatch.setattr(module, "LocalDeploySurfaceReviewer", Reviewer)
    (tmp_path / "surface_review.png").write_bytes(b"board")
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"concept")
    report = {key: "x" for key in ("source_master_sha256", "checkpoint", "checkpoint_sha256", "controlnet",
                                    "controlnet_sha256", "surface_master_sha256")}
    report.update(seed=1, views=6, atlases=[], image_metrics={}, hard_failures=[], automatic_gate_passed=True,
                  reference_quality={"source": "generated", "backdrop": "green", "keyed_subject_share": 0.13,
                                     "key_requested": False})
    (tmp_path / "surface_validation.json").write_text(json.dumps(report), encoding="utf-8")
    assert module.main(["--surface-directory", str(tmp_path), "--reference-image", str(reference)]) == 0
    mediator = json.loads((tmp_path / "qwen_surface_mediator.json").read_text(encoding="utf-8"))
    assert mediator["corrected_overall"] == "uncertain"
    assert not mediator["recommend_more_iteration"]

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
    assert 'attribute.data.foreach_set("color_srgb", corners.ravel())' in source
    assert 'foreach_set("color",' not in source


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



@pytest.mark.parametrize("defects, overall, asked", [
    ([], "ready_for_final_render", False),
    (["a seam on the back"], "ready_for_final_render", True),
    ([], "needs_one_bounded_revision", True),
])
def test_the_surface_mediator_is_asked_only_about_a_claimed_problem(tmp_path: Path, monkeypatch, defects, overall, asked) -> None:
    """71 saved reviews that raised nothing were all confirmed by the mediator; it now runs only on a claim."""
    spec = importlib.util.spec_from_file_location("review_surface_master", ROOT / "resources/adapters/review_surface_master.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    class Reviewer:
        def __init__(self, **kwargs) -> None:
            pass

        def review(self, **kwargs):
            return SurfaceReviewDecision(
                identity_preserved="yes", material_readability="good", feature_consistency="good",
                cross_view_consistency="good", visible_defects=defects, overall=overall, allowed_revision="none",
                confidence="high", unconstrained_strategy_analysis="keep it",
            )

        def mediate(self, **kwargs):
            calls.append(kwargs)
            return SurfaceMediatorDecision(critic_supported=True, corrected_overall="ready_for_final_render",
                                           reason="checked", recommend_more_iteration=False)

    monkeypatch.setattr(module, "LocalDeploySurfaceReviewer", Reviewer)
    (tmp_path / "surface_review.png").write_bytes(b"png")
    report = {key: "x" for key in ("source_master_sha256", "checkpoint", "checkpoint_sha256", "controlnet",
                                    "controlnet_sha256", "surface_master_sha256")}
    report.update(seed=1, views=6, atlases=[], image_metrics={}, hard_failures=[], automatic_gate_passed=True)
    (tmp_path / "surface_validation.json").write_text(json.dumps(report), encoding="utf-8")

    assert module.main(["--surface-directory", str(tmp_path)]) == 0
    assert bool(calls) is asked
    record = json.loads((tmp_path / "qwen_surface_mediator.json").read_text(encoding="utf-8"))
    assert record["corrected_overall"] == "ready_for_final_render"
    assert record["reason"].startswith("Not asked") is not asked


def test_painting_for_vertex_colors_skips_the_atlas_bake(tmp_path: Path, monkeypatch) -> None:
    """The vertex projection overwrites the baked file, so a Cycles atlas baked first was thrown away."""
    import json

    from PIL import Image

    from text2model_forge.sprites import bake

    master = tmp_path / "input.blend"
    master.write_bytes(b"blend")
    config = tmp_path / "surface_config.json"
    config.write_text(json.dumps({
        "id": "crate", "source": str(master), "overpaint": {"prompt": "a crate", "checkpoint": "paint.safetensors"},
        "texture_master": {"enabled": True, "baked_source": str(tmp_path / "baked.blend"),
                           "work_root": str(tmp_path / "work"), "views": 2, "grid_cell": 32, "project_bake": False},
    }), encoding="utf-8")
    modes: list[str] = []

    def blender(executable, blend, mode, config_path, work, repo_root, output=None, **extra):
        modes.append(mode)
        (work / "views").mkdir(parents=True, exist_ok=True)
        for index in range(2):
            for kind in ("view", "depth"):
                Image.new("RGBA", (32, 32), (90, 60, 30, 255)).save(work / "views" / f"{kind}_{index:02d}.png")
        (work / "views.json").write_text(json.dumps(
            {"resolution": 32, "views": [{"index": 0}, {"index": 1}]}), encoding="utf-8")

    class Painter:
        def __init__(self, base_url):
            pass

        def checkpoints(self):
            return ["paint.safetensors"]

        def upload_image(self, name, data):
            return name

        def submit(self, workflow):
            return "job"

        def wait(self, prompt_id, timeout_seconds=600.0):
            return {}

        def download_outputs(self, history, folder):
            out = folder / "painted.png"
            Image.new("RGB", (96, 32), (120, 80, 40)).save(out)
            return [out]

    monkeypatch.setattr(bake, "_run_blender", blender)
    monkeypatch.setattr(bake, "ComfyClient", Painter)

    provenance = bake.bake_texture_master(config, tmp_path, "blender")

    assert modes == ["render-views"]
    assert provenance["atlases"] == [] and provenance["baked_sha256"] == ""
    assert (tmp_path / "work" / "views" / "painted_01.png").is_file()
def test_reprojection_is_offered_only_after_verified_registration(tmp_path: Path) -> None:
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    run = store.create("registration", "A blue shield")
    stage = run.stage("D8")
    stage.iteration = 1
    coordinator = object.__new__(StudioCoordinator)
    coordinator.store = store
    coordinator._stage_settings = lambda *_: {"backend": "views"}
    assert "surface.reproject" not in coordinator._surface_allowed_operations(run, stage)
    report = store.run_root(run.run_id) / "surface_validation.json"
    report.write_text(json.dumps({"reference_registration": {"status": "insufficient_overlap"}}), encoding="utf-8")
    store.evidence(run, "D8", report, evidence_id="d8-i01-validation", label="report",
                   media_type="application/json", metrics={"role": "surface_validation"})
    assert "surface.reproject" not in coordinator._surface_allowed_operations(run, stage)
    report.write_text(json.dumps({"reference_registration": {"status": "registered"}}), encoding="utf-8")
    assert "surface.reproject" not in coordinator._surface_allowed_operations(run, stage)  # tampered evidence
    store.evidence(run, "D8", report, evidence_id="d8-i01-validation", label="report",
                   media_type="application/json", metrics={"role": "surface_validation"})
    assert "surface.reproject" in coordinator._surface_allowed_operations(run, stage)


def test_the_concept_is_not_redrawn_for_what_the_paint_lost(tmp_path: Path) -> None:
    """Live, 17 December: an elf's leather armour passed on its concept and came out flat at D8; the judge went back to D1 and
    threw away a mesh, a rig and motion that had all passed."""
    from text2model_forge.requirements import RequirementResult
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    run = store.create("leather", "An elf in leather armour")
    stage = run.stage("D8")
    stage.iteration = 1
    coordinator = object.__new__(StudioCoordinator)
    coordinator.store = store
    coordinator._stage_settings = lambda *_: {"backend": "views"}

    def verdict(stage_id: str, result: str) -> RequirementResult:
        return RequirementResult(requirement_id="req_material_armour_leather", stage_id=stage_id, result=result, iteration=1)

    assert "route.concept" in coordinator._surface_allowed_operations(run, stage)            # nothing judged yet
    stage.requirement_results = [verdict("D8", "fail")]
    assert "route.concept" in coordinator._surface_allowed_operations(run, stage)            # the concept was not judged on it
    run.stage("D1").requirement_results = [verdict("D1", "fail")]
    assert "route.concept" in coordinator._surface_allowed_operations(run, stage)            # the concept shows it wrong: redraw
    run.stage("D1").requirement_results = [verdict("D1", "pass")]
    assert coordinator._surface_allowed_operations(run, stage) == {"surface.repaint"}        # the paint lost it: repaint
    coordinator._stage_settings = lambda *_: {"backend": "trellis2"}
    assert coordinator._surface_allowed_operations(run, stage) == {"surface.retexture"}


def test_projection_repairs_are_offered_only_where_they_can_act(tmp_path: Path, monkeypatch) -> None:
    """recolor_part and exclude_region need a registration with its crop box and a failed colour requirement with a
    located anchor; fill_hidden needs surface no camera saw (plan N.4 item 5)."""
    import text2model_forge.requirements as requirements_module
    from text2model_forge.anchors import ConceptAnchors, PartAnchor
    from text2model_forge.requirements import Requirement
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore

    store = StudioStore(tmp_path)
    run = store.create("repairs", "A blue shield")
    stage = run.stage("D8")
    stage.iteration = 1
    coordinator = object.__new__(StudioCoordinator)
    coordinator.store = store
    coordinator._stage_settings = lambda *_: {"backend": "views"}
    anchors = {"value": None}
    coordinator._selected_concept_anchors = lambda *_: anchors["value"]
    report = store.run_root(run.run_id) / "surface_validation.json"

    def publish(validation: dict) -> set[str]:
        report.write_text(json.dumps(validation), encoding="utf-8")
        store.evidence(run, "D8", report, evidence_id="d8-i01-validation", label="report",
                       media_type="application/json", metrics={"role": "surface_validation"})
        return coordinator._surface_allowed_operations(run, stage)

    registered = {"reference_registration": {"status": "registered", "crop_box": [0, 0, 10, 10]},
                  "projection_metrics": {"mesh": {"uncovered_vertices": 0}}}
    repairs = {"surface.recolor_part", "surface.exclude_region", "surface.fill_hidden"}
    assert not repairs & publish(registered)                         # nothing failed, nothing anchored
    run.requirements = [Requirement(id="req_color_shield_blue", kind="color", text="blue shield", subject="shield",
                                    value="blue")]
    failing = [type("Result", (), {"requirement_id": "req_color_shield_blue", "result": "fail"})()]
    monkeypatch.setattr(requirements_module, "current_results", lambda _stage: failing)
    assert not repairs & publish(registered)                         # failed, but no anchor
    anchors["value"] = ConceptAnchors(image_sha256="a" * 64, cutout_sha256="b" * 64, parts=[
        PartAnchor(subject="shield", requirement_ids=["req_color_shield_blue"], status="located",
                   box=(100, 100, 400, 500), dominant_rgb=(30, 60, 200))])
    offered = publish(registered)
    assert {"surface.recolor_part", "surface.exclude_region"} <= offered and "surface.fill_hidden" not in offered
    no_crop = {**registered, "reference_registration": {"status": "registered"}}
    assert not {"surface.recolor_part", "surface.exclude_region"} & publish(no_crop)   # older registration record
    assert "surface.fill_hidden" in publish({**registered, "projection_metrics": {"mesh": {"uncovered_vertices": 120}}})
