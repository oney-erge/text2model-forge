"""A campaign runs every case and arm, keeps one results table, and resumes without repeating finished runs."""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from test_studio import (
    CHAIR_DESCRIPTION,
    ChairQwen,
    FakeComfy,
    FakeScriptRunner,
    FakeWorkerExecutor,
    _machine_config_with_blender,
)
from text2model_forge.campaign import CampaignPlan, bundled_plan, load_plan, run_campaign
from text2model_forge.studio_pipeline import StudioCoordinator


@pytest.fixture(autouse=True)
def blender_machine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "text2model_forge.studio_pipeline.load_local_config",
        lambda *a, **k: _machine_config_with_blender(tmp_path),
    )


PLAN = CampaignPlan.model_validate({
    "name": "fake", "case": [{"id": "chair", "brief": CHAIR_DESCRIPTION}],
    "arm": [{"name": "optimizer-on", "optimizer": True}, {"name": "optimizer-off", "optimizer": False}],
})


def test_bundled_plans_load() -> None:
    for name in ("stool-speed", "static-props", "optimizer-ab"):
        assert load_plan(bundled_plan(name)).case


def test_a_campaign_writes_one_table_and_resumes_without_rerunning(tmp_path: Path) -> None:
    created = []

    def factory(store):
        coordinator = StudioCoordinator(
            store, qwen_factory=lambda run: ChairQwen(), comfy_factory=lambda run: FakeComfy(),
            worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(),
        )
        original = coordinator.run_to_stop
        coordinator.run_to_stop = lambda run_id: (created.append(run_id), original(run_id))[1]
        return coordinator

    rows = run_campaign(PLAN, tmp_path, coordinator_factory=factory, progress=lambda line: None)

    assert [row["run_id"] for row in rows] == ["chair-optimizer-on-1", "chair-optimizer-off-1"]
    assert {row["state"] for row in rows} == {"completed"}
    with (tmp_path / "results.csv").open(encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    assert [item["run_id"] for item in table] == [row["run_id"] for row in rows]
    assert float(table[0]["seconds"]) >= 0 and "seconds_D2" in table[0] and "failed_checks" in table[0]
    # The fake mesh is a sphere, so the brief's four legs fail the delivered measurements: delivered, not accepted.
    assert rows[0]["accepted"] is False and "supports" in rows[0]["failed_checks"]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["plan"]["name"] == "fake" and "environment" in manifest
    assert "Optimizer on vs off" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert (tmp_path / "share" / "results.csv").is_file()

    created.clear()
    again = run_campaign(PLAN, tmp_path, coordinator_factory=factory, progress=lambda line: None)
    assert created == [] and [row["run_id"] for row in again] == [row["run_id"] for row in rows]


def test_git_output_with_non_ascii_text_does_not_break_the_manifest(monkeypatch) -> None:
    """On Windows the diff was decoded as cp1252, so one arrow in a pending change crashed the campaign."""
    import subprocess as real_subprocess

    from text2model_forge import campaign

    seen = {}

    def run(command, **kwargs):
        seen.update(kwargs)
        return real_subprocess.CompletedProcess(command, 0, stdout="pending → change", stderr="")

    monkeypatch.setattr(campaign.subprocess, "run", run)
    assert campaign._git("diff", "HEAD") == "pending → change"
    assert seen["encoding"] == "utf-8" and seen["errors"] == "replace"


def test_a_campaign_stopped_mid_run_resumes_that_run(tmp_path: Path) -> None:
    """Ctrl+C or a stopped container left the run "running"; resuming did nothing with it and reported it unfinished."""

    def factory(stop_first: bool):
        def build(store):
            coordinator = StudioCoordinator(
                store, qwen_factory=lambda run: ChairQwen(), comfy_factory=lambda run: FakeComfy(),
                worker_executor=FakeWorkerExecutor(), script_runner=FakeScriptRunner(),
            )
            if stop_first:
                def stopped(run_id):
                    run = store.load(run_id)
                    run.state = "running"
                    run.stage("D0").state = "running"
                    store.save(run)
                    raise KeyboardInterrupt

                coordinator.run_to_stop = stopped
            return coordinator

        return build

    plan = CampaignPlan.model_validate({"name": "stop", "case": [{"id": "chair", "brief": CHAIR_DESCRIPTION}]})
    with pytest.raises(KeyboardInterrupt):
        run_campaign(plan, tmp_path, coordinator_factory=factory(True), progress=lambda line: None)

    rows = run_campaign(plan, tmp_path, coordinator_factory=factory(False), progress=lambda line: None)
    assert [row["state"] for row in rows] == ["completed"]


def test_a_run_without_a_repository_can_still_name_its_commit(monkeypatch) -> None:
    """Container campaigns were all labelled "unversioned", so no result could be tied to the code that made it."""
    from text2model_forge import campaign

    monkeypatch.setattr(campaign, "_git", lambda *args: "")
    monkeypatch.setenv("TEXT2MODEL_FORGE_REVISION", "abc1234")
    assert campaign.revision_label() == "abc1234"
    monkeypatch.delenv("TEXT2MODEL_FORGE_REVISION")
    assert campaign.revision_label() == "unversioned"
