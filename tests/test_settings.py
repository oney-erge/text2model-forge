import json
import subprocess
import sys
from pathlib import Path

import pytest

from text2model_forge.settings import quality_overrides, resolve_settings, studio_overrides
from text2model_forge.studio_models import new_studio_run


def test_geometry_choice_is_specific_to_the_body_and_respects_explicit_overrides(monkeypatch, tmp_path):
    from text2model_forge.studio_pipeline import StudioCoordinator
    from types import SimpleNamespace

    machine = tmp_path / "machine.toml"
    machine.write_text('[stage_defaults.D2]\nbackend="instantmesh.large"\nworker_id="instantmesh.large"\n'
                       'character_backend="trellis2.4b"\nprop_backend="instantmesh.large"\n')
    monkeypatch.setattr("text2model_forge.settings._default_machine_path", lambda: machine)
    settings = resolve_settings(profile="simple")
    assert settings.get("stages.D2.prop_backend") == "instantmesh.large"
    assert resolve_settings(profile="base", machine_path=tmp_path / "absent").get("stages.D2.character_backend") == ""

    run = SimpleNamespace(profile="simple", spec=SimpleNamespace(behavior="deformable_animated", asset_kind="character"),
                          stage_parameters={})
    def selected():
        values = StudioCoordinator._stage_settings(None, run, "D2")
        return values["backend"], values["worker_id"]

    assert selected() == ("trellis2.4b",) * 2
    run.spec.behavior = "static"
    run.spec.asset_kind = "prop"
    assert selected() == ("instantmesh.large",) * 2
    run.spec.behavior = "deformable_animated"
    run.spec.asset_kind = "creature"
    run.stage_parameters["D2"] = {"backend": "hunyuan3d", "worker_id": "hunyuan3d"}
    assert selected() == ("hunyuan3d",) * 2
    run.stage_parameters["D2"] = {"seed": 123}
    assert selected() == ("trellis2.4b",) * 2


def test_base_profile_matches_documented_studio_defaults():
    resolved = resolve_settings(profile="base")
    assert resolved.get("studio.checkpoint") == "dreamshaper_xl_v2_turbo.safetensors"
    assert resolved.get("studio.model") == "qwen3.5:9b"
    assert resolved.origin["studio.checkpoint"] == "base"


def test_simple_profile_overlays_without_losing_base_values():
    resolved = resolve_settings(profile="simple")
    # simple.toml only sets [asset].quality and [optimizer].enabled; everything
    # else must still come from base.toml.
    assert resolved.get("asset.quality") == "standard"
    assert resolved.origin["asset.quality"] == "profile:simple"
    assert resolved.get("studio.checkpoint") == "dreamshaper_xl_v2_turbo.safetensors"
    assert resolved.origin["studio.checkpoint"] == "base"


def test_advanced_profile_overrides_stage_parameters():
    resolved = resolve_settings(profile="advanced")
    assert resolved.get("stages.D2.texture_size") == 4096
    assert resolved.origin["stages.D2.texture_size"] == "profile:advanced"
    # A key advanced.toml does not touch still resolves from base.
    assert resolved.get("stages.D2.worker_id") == "trellis2.4b"
    assert resolved.origin["stages.D2.worker_id"] == "base"


def test_base_profile_names_the_worker_d2_actually_calls():
    """Regression: base.toml claimed [stages.D2].worker_id was
    canonical.short_biped (the deterministic procedural fallback used by
    `text2model_forge run-worker`), while _run_d2 has always called trellis2.4b.
    The documented default must name the worker the stage really uses."""
    assert resolve_settings(profile="base").get("stages.D2.worker_id") == "trellis2.4b"


def test_d3_component_policy_defaults_to_automatic():
    assert resolve_settings(profile="base").get("stages.D3.component_policy") == "auto"


def test_adapter_defaults_are_separate_from_live_stage_config():
    """Values that only mirror a standalone script's argparse defaults live
    under [adapter_defaults], not [stages.*], so nobody mistakes them for
    settings the pipeline reads."""
    resolved = resolve_settings(profile="base")
    assert resolved.get("adapter_defaults.retopology.target_quads") == 20000
    assert resolved.get("stages.D2b") is None  # D2b is not a pipeline stage at all
    assert resolved.get("stages.D6") is None  # D6 adopts D4 output; runs no worker
    assert resolved.get("stages.D10") == {"checklist": "decide"}  # D10 runs no worker; it reads only this


def test_d2_is_decided_by_the_checklist_in_every_profile():
    for profile in ("base", "simple", "advanced"):
        assert resolve_settings(profile=profile).get("stages.D2.review") == "checklist", profile
        assert resolve_settings(profile=profile).get("stages.D8.steps") is not None, profile
        assert resolve_settings(profile=profile).get("stages.D8.reference_flatten") == "palette", profile
        assert resolve_settings(profile=profile).get("stages.D8.reference_edge_px") == 3, profile
        assert resolve_settings(profile=profile).get("stages.D8.reference_facing") == 0.35, profile
        assert resolve_settings(profile=profile).get("stages.D8.backend") == "views", profile
        assert resolve_settings(profile=profile).get("stages.D8.trellis2_command") == [], profile


def test_unknown_profile_falls_back_to_base_only():
    resolved = resolve_settings(profile="does-not-exist")
    assert resolved.get("studio.model") == "qwen3.5:9b"
    assert resolved.origin["studio.model"] == "base"


def test_surface_backend_selection_requires_a_configured_worker(tmp_path, monkeypatch):
    from text2model_forge.studio_models import new_studio_run
    from text2model_forge.studio_web import _new_run_overrides

    config = tmp_path / "config.toml"
    config.write_text('schema_version = 1\nworkspace_root = "runs"\n', encoding="utf-8")
    monkeypatch.setattr("text2model_forge.settings._default_machine_path", lambda: config)
    with pytest.raises(ValueError, match="configured TRELLIS"):
        _new_run_overrides({"surface_backend": "trellis2"}, "simple")
    config.write_text('schema_version = 1\nworkspace_root = "runs"\n'
                      '[stage_defaults.D8]\ntrellis2_command = ["texture-worker"]\n', encoding="utf-8")
    overrides = _new_run_overrides({"surface_backend": "trellis2"}, "simple")
    run = new_studio_run("backend-test", "a small statue", overrides)
    assert run.stage_parameters["D8"]["backend"] == "trellis2"


def test_run_overrides_win_over_profile():
    resolved = resolve_settings(profile="simple", run_overrides={"studio": {"checkpoint": "custom.safetensors"}})
    assert resolved.get("studio.checkpoint") == "custom.safetensors"
    assert resolved.origin["studio.checkpoint"] == "run"
    # sibling values under the same table are untouched by the partial override
    assert resolved.get("studio.model") == "qwen3.5:9b"


def test_stage_overrides_win_over_run_overrides():
    resolved = resolve_settings(
        profile="simple",
        run_overrides={"studio": {"checkpoint": "run-level.safetensors"}},
        stage_overrides={"studio": {"checkpoint": "stage-level.safetensors"}},
    )
    assert resolved.get("studio.checkpoint") == "stage-level.safetensors"
    assert resolved.origin["studio.checkpoint"] == "stage"


def test_machine_local_studio_defaults_override_profile(tmp_path):
    machine = tmp_path / "config.local.toml"
    machine.write_text('[studio_defaults]\nmodel = "machine-pinned-model"\n', encoding="utf-8")
    resolved = resolve_settings(profile="simple", machine_path=machine)
    assert resolved.get("studio.model") == "machine-pinned-model"
    assert resolved.origin["studio.model"] == "machine"


def test_missing_base_toml_in_an_explicit_repo_root_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_settings(profile="base", repo_root=tmp_path)


def test_studio_defaults_are_read_from_the_same_file_as_worker_bindings():
    """Regression: resolve_settings() defaulted to CWD/config.local.toml while
    text2model_forge.config read worker bindings from the package root, so the
    documented 'copy machine.example.toml to config.local.toml' workflow
    silently dropped [studio_defaults] unless CWD happened to match."""
    from text2model_forge.config import default_config_path
    from text2model_forge.settings import _default_machine_path

    assert _default_machine_path() == default_config_path()


def test_project_profiles_directory_wins_over_bundled_defaults(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "base.toml").write_text('[studio]\nmodel = "project-base-model"\n', encoding="utf-8")
    resolved = resolve_settings(profile="base", repo_root=tmp_path)
    assert resolved.get("studio.model") == "project-base-model"


def test_studio_overrides_extracts_only_known_studio_run_fields():
    resolved = resolve_settings(profile="simple")
    overrides = studio_overrides(resolved)
    assert overrides["checkpoint"] == "dreamshaper_xl_v2_turbo.safetensors"
    assert "asset_kind" not in overrides  # [asset] table is not a StudioRun field
    assert "quality" not in overrides  # the tier NAME is not a field; its resolved values are


def test_quality_overrides_resolves_asset_quality_to_its_tier_section():
    standard = resolve_settings(profile="simple")  # simple.toml pins quality="standard"
    assert quality_overrides(standard) == {
        "concept_steps": 30,
        "concept_cfg": 6.0,
        "concept_candidates": 3,
        "concept_width": 768,
        "concept_height": 1024,
        "concept_min_quality_score": 0.4,
        "vae_tiling": True,
    }

    high = resolve_settings(profile="advanced")  # advanced.toml pins quality="high"
    assert quality_overrides(high) == {
        "concept_steps": 45,
        "concept_cfg": 7.0,
        "concept_candidates": 6,
        "concept_width": 768,
        "concept_height": 1024,
        "concept_min_quality_score": 0.48,
        "vae_tiling": True,
    }


def test_quality_overrides_excludes_sprite_views_since_it_is_not_a_studio_run_field():
    resolved = resolve_settings(profile="advanced")
    assert "sprite_views" not in quality_overrides(resolved)


def test_quality_overrides_is_empty_for_an_unknown_tier():
    resolved = resolve_settings(
        profile="simple", run_overrides={"asset": {"quality": "ultra-does-not-exist"}}
    )
    assert quality_overrides(resolved) == {}


def test_studio_overrides_includes_the_resolved_quality_tiers_values():
    resolved = resolve_settings(profile="advanced")
    overrides = studio_overrides(resolved)
    assert overrides["concept_steps"] == 45
    assert overrides["concept_cfg"] == 7.0


def test_standard_quality_matches_studio_runs_own_field_defaults_exactly():
    """The whole point of pinning standard to concept_workflow()'s real
    defaults in base.toml: a run built from the resolved base/simple
    overrides must be pixel-for-pixel identical to one built with none."""
    from text2model_forge.studio_models import new_studio_run

    default_run = new_studio_run("run.a", "a run with absolutely no overrides")
    resolved = resolve_settings(profile="simple")
    resolved_run = new_studio_run("run.b", "a run built from resolved simple-profile overrides", studio_overrides(resolved))
    assert resolved_run.concept_steps == default_run.concept_steps == 30
    assert resolved_run.concept_cfg == default_run.concept_cfg == 6.0


def test_studio_overrides_translates_empty_string_to_none_for_optional_fields():
    resolved = resolve_settings(profile="simple", run_overrides={"studio": {"prop_lora": ""}})
    overrides = studio_overrides(resolved)
    assert overrides["prop_lora"] is None


def test_new_studio_run_applies_resolved_overrides_and_keeps_normal_default_identical():
    default_run = new_studio_run("run.default", "a default run with no overrides at all")
    resolved = resolve_settings(profile="base")
    resolved_run = new_studio_run(
        "run.resolved", "a run built from the base-profile resolved overrides", studio_overrides(resolved)
    )
    # base.toml mirrors StudioRun's own field defaults, so applying it changes nothing observable.
    assert resolved_run.checkpoint == default_run.checkpoint
    assert resolved_run.model == default_run.model
    assert resolved_run.style_lora == default_run.style_lora
    assert resolved_run.prop_lora == default_run.prop_lora


def test_new_studio_run_with_custom_override_actually_changes_the_field():
    run = new_studio_run("run.custom", "a run overridden to use a different checkpoint entirely", {"checkpoint": "other.safetensors"})
    assert run.checkpoint == "other.safetensors"


def test_cli_config_show_prints_value_and_origin_for_every_key(tmp_path):
    result = subprocess.run(
        [
            sys.executable, "-m", "text2model_forge", "config", "show", "--profile", "advanced",
            # A subprocess cannot see conftest's monkeypatch, so it would read
            # the developer's real config.local.toml and report "set_by:
            # machine" for anything that file overrides. Point it at a path
            # that cannot exist so the assertions below stay about base and
            # profile layers only.
            "--machine-path", str(tmp_path / "absent.toml"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["stages.D2.texture_size"] == {"value": 4096, "set_by": "profile:advanced"}
    assert report["studio.model"] == {"value": "qwen3.5:9b", "set_by": "base"}


def test_cli_config_show_values_only_is_plain_merged_json(tmp_path):
    result = subprocess.run(
        [
            sys.executable, "-m", "text2model_forge", "config", "show", "--profile", "simple",
            "--values-only", "--machine-path", str(tmp_path / "absent.toml"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    values = json.loads(result.stdout)
    assert values["studio"]["checkpoint"] == "dreamshaper_xl_v2_turbo.safetensors"
    assert values["asset"]["quality"] == "standard"


def test_speed_defaults_resolve_in_every_profile_that_does_not_override_them():
    for profile in ("simple", "advanced"):
        resolved = resolve_settings(profile=profile)
        assert resolved.get("stages.D3.manifold_policy") == "auto", profile
        assert resolved.get("optimizer.plateau_limit") == 1, profile
        assert resolved.get("autonomy.retry_escalated_gates") is False, profile
        # A missed requirement is repainted at D8 and routed back from D10.
        assert resolved.get("optimizer.stages") == ["D1", "D2", "D3", "D8", "D10"], profile


def test_the_motion_of_effects_resolves_in_every_profile():
    for profile in ("simple", "advanced"):
        effects = resolve_settings(profile=profile).get("effects")
        assert set(effects) == {"supersample", "coarse", "edge", "eddy", "stretch", "detail", "bend", "flicker_rate", "drag"}, profile
        assert effects["supersample"] >= 1 and effects["coarse"] >= 1 and effects["detail"] >= 1 and effects["drag"] >= 1, profile
        assert 0 < effects["edge"] < 0.5 and 0 < effects["eddy"] <= 1 and 0 < effects["bend"] < 1 and effects["flicker_rate"] > 0, profile


def test_what_is_measured_on_a_sheet_resolves_in_every_profile():
    for profile in ("simple", "advanced"):
        sprites = resolve_settings(profile=profile).get("sprites")
        assert sprites["moments_between"] >= 0 and sprites["seen_points"] >= 0, profile
        # Shares of the best frame and of the usual step, and a jump is more than a usual step.
        assert 0 < sprites["hidden"] < 1 and 0 < sprites["same"] < 1 < sprites["jump"], profile
        assert 0 <= sprites["inside"] < 0.1 and 0 < sprites["sunk"] < 1, profile


def test_the_repair_chooser_is_a_setting():
    for profile in ("simple", "advanced"):
        assert resolve_settings(profile=profile).get("optimizer.chooser") == "model", profile


def test_the_hands_off_profile_never_asks_and_releases_without_a_person():
    resolved = resolve_settings(profile="hands-off")
    assert resolved.get("autonomy.level") == 3
    assert resolved.get("autonomy.release_requires_human") is False
    assert resolve_settings(profile="simple").get("autonomy.release_requires_human") is True


def test_bodies_on_four_legs_are_measured_and_walk_by_named_settings():
    for profile in ("simple", "advanced"):
        resolved = resolve_settings(profile=profile)
        # Where the joints of a body on four legs are taken from its shape.
        assert resolved.get("bodies.ground") == 0.04 and resolved.get("bodies.root") == 0.5, profile
        # In a walk every foot lands on its own. In a trot the legs that lie across from each other move together.
        assert resolved.get("bodies.gait.walk.lag") == 0.25 and resolved.get("bodies.gait.run.lag") == 0.5, profile
        assert set(resolved.get("bodies.gait.walk")) == set(resolved.get("bodies.gait.run")), profile
    assert resolve_settings(run_overrides={"bodies": {"gait": {"walk": {"stride": 1.0}}}}).get("bodies.gait.walk.stride") == 1.0


def test_a_machine_chooses_how_the_asset_language_works(tmp_path):
    """A card with 24 GB sculpts with another worker than one with 8 GB, and nobody edits a checked-in file for that."""
    from text2model_forge.config import load_local_config

    machine = tmp_path / "machine.toml"
    machine.write_text('schema_version = 1\nworkspace_root = "runs"\n[asset_defaults.sculpt]\ngeometry = "trellis2.4b"\n[asset_defaults.library]\nresolution = "4k"\n', encoding="utf-8")
    settings, plain = resolve_settings(machine_path=machine), resolve_settings(machine_path=tmp_path / "absent")
    assert (settings.get("sculpt.geometry"), settings.get("library.resolution"), settings.origin["sculpt.geometry"]) == ("trellis2.4b", "4k", "machine")
    assert settings.get("sculpt.body_faces") == plain.get("sculpt.body_faces") and plain.get("sculpt.geometry") == "triposg.1.5b"
    assert load_local_config(machine).asset_defaults["library"] == {"resolution": "4k"}
    for name in ("sclupt", "studio"):
        machine.write_text(f"[asset_defaults.{name}]\nx = 1\n", encoding="utf-8")
        with pytest.raises(ValueError, match=f"no table {name}"):
            resolve_settings(machine_path=machine)
