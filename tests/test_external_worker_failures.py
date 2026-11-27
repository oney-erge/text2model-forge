import sys

import pytest

from text2model_forge.external_worker import ExternalWorkerContractError, SubprocessWorkerAdapter
from text2model_forge.manifests import load_manifests
from text2model_forge.schemas import AssetStage, ExternalWorkerRequest
from text2model_forge.workers import WorkerManager


def test_worker_failure_reports_validated_worker_error(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        'import argparse,json,sys\n'
        'p=argparse.ArgumentParser(); p.add_argument("--request"); p.add_argument("--response"); a=p.parse_args()\n'
        'r=json.load(open(a.request)); json.dump({"job_id":r["job_id"],"status":"failed",'
        '"error":"RuntimeError: topology gate failed\\ntraceback"},open(a.response,"w")); sys.exit(1)\n',
        encoding="utf-8",
    )
    request = ExternalWorkerRequest(job_id="worker.failure", run_id="run", operation_id="blender.repair",
                                    stage=AssetStage.geometry, inputs=[], input_paths={},
                                    output_directory=str(tmp_path / "output"))
    adapter = SubprocessWorkerAdapter(WorkerManager(tmp_path), load_manifests()["blender"], [sys.executable, worker])
    with pytest.raises(ExternalWorkerContractError, match="topology gate failed"):
        adapter.execute(request)


def test_a_retried_job_gets_its_own_folder_and_keeps_the_earlier_one(tmp_path):
    """A stage that failed before producing output retries with the same job id; mkdir(exist_ok=False) then raised
    FileExistsError on every Resume. Live, a second campaign's D9 hit the first campaign's folder the same way."""
    worker = tmp_path / "worker.py"
    worker.write_text(
        'import argparse,json\n'
        'p=argparse.ArgumentParser(); p.add_argument("--request"); p.add_argument("--response"); a=p.parse_args()\n'
        'r=json.load(open(a.request)); json.dump({"job_id":r["job_id"],"status":"failed","error":"RuntimeError: x"},'
        'open(a.response,"w"))\n',
        encoding="utf-8",
    )
    request = ExternalWorkerRequest(job_id="studio.run.d9.i01", run_id="run", operation_id="blender.repair",
                                    stage=AssetStage.geometry, inputs=[], input_paths={},
                                    output_directory=str(tmp_path / "output"))
    adapter = SubprocessWorkerAdapter(WorkerManager(tmp_path), load_manifests()["blender"], [sys.executable, worker])
    for _ in range(2):
        with pytest.raises(ExternalWorkerContractError, match="RuntimeError: x"):
            adapter.execute(request)
    jobs = tmp_path / "jobs"
    assert (jobs / "studio.run.d9.i01" / "request.json").is_file()
    assert (jobs / "studio.run.d9.i01.retry-2" / "request.json").is_file()


def test_studio_runs_workers_in_its_own_workspace_not_the_machine_default(tmp_path, monkeypatch):
    """Campaigns use their own workspace but reuse run ids; job folders in the machine-wide one collided."""
    from text2model_forge import studio_pipeline
    from text2model_forge.studio_pipeline import StudioCoordinator
    from text2model_forge.studio_store import StudioStore
    from test_studio import _machine_config_with_blender

    machine = tmp_path / "machine"
    machine.mkdir()
    monkeypatch.setattr(studio_pipeline, "load_local_config", lambda *a, **k: _machine_config_with_blender(machine))
    seen = {}

    class Adapter:
        def __init__(self, manager, *args, **kwargs):
            seen["workspace"] = manager.workspace

        def execute(self, request, *, timeout_seconds):
            return "ok"

    monkeypatch.setattr(studio_pipeline, "SubprocessWorkerAdapter", Adapter)
    store = StudioStore(tmp_path / "campaign")
    coordinator = StudioCoordinator(store)
    request = ExternalWorkerRequest(job_id="studio.run.d9.i01", run_id="run", operation_id="blender.repair",
                                    stage=AssetStage.geometry, inputs=[], input_paths={},
                                    output_directory=str(tmp_path / "output"))
    assert coordinator._execute_worker_traced("blender", request, timeout_seconds=5) == "ok"
    assert seen["workspace"] == store.workspace
    coordinator.close()
