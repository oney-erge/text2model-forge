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


@pytest.mark.parametrize("sessions", [True, False])
def test_one_session_answers_every_request_and_keeps_what_was_done(tmp_path, sessions):
    """Each part of a figure loaded the same model again. A worker that takes sessions loads it once."""
    worker = tmp_path / "worker.py"
    worker.write_text(
        'import argparse,json,os,pathlib,sys\n'
        'p=argparse.ArgumentParser(); p.add_argument("--request",action="append"); p.add_argument("--response",action="append"); a=p.parse_args()\n'
        'for q,s in zip(a.request,a.response):\n'
        '    r=json.load(open(q)); n=r["job_id"]\n'
        '    if n=="crash": sys.exit(3)\n'
        '    d={"job_id":n,"status":"succeeded","diagnostics":{"process":os.getpid()}}\n'
        '    if n=="bad": d={"job_id":n,"status":"failed","error":"RuntimeError: no mesh"}\n'
        '    json.dump(d,open(s,"w"))\n',
        encoding="utf-8",
    )
    requests = [ExternalWorkerRequest(job_id=name, run_id="run", operation_id="blender.repair", stage=AssetStage.geometry, inputs=[],
                                      input_paths={}, output_directory=str(tmp_path / name)) for name in ("one", "bad", "two", "crash", "late")]
    manifest = load_manifests()["blender"].model_copy(update={"sessions": sessions})
    adapter = SubprocessWorkerAdapter(WorkerManager(tmp_path), manifest, [sys.executable, worker])
    one, bad, two, crash, late = adapter.execute_all(requests)
    assert (one.diagnostics["process"] == two.diagnostics["process"]) is sessions
    assert "no mesh" in str(bad) and "return_code=3" in str(crash)
    assert isinstance(late, ExternalWorkerContractError) is sessions
    if sessions:
        with pytest.raises(ValueError, match="share their run"):
            adapter.execute_all([requests[0], requests[1].model_copy(update={"run_id": "other"})])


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


@pytest.mark.parametrize(("confirms", "problem"), [(6.55, None), (None, "did not confirm"), (8.0, "did not confirm")])
def test_a_worker_admitted_for_less_has_to_confirm_its_bound(tmp_path, monkeypatch, confirms, problem):
    """A job that is let onto a small card on its word has to give that word back, and the card's own reading is kept."""
    from text2model_forge.gpu import BOUND_ENV

    worker = tmp_path / "worker.py"
    worker.write_text(
        'import argparse,json,os\n'
        'p=argparse.ArgumentParser(); p.add_argument("--request"); p.add_argument("--response"); a=p.parse_args()\n'
        f'r=json.load(open(a.request)); d={{"seen":os.environ["{BOUND_ENV}"]}}\n'
        f'if {confirms!r} is not None: d["gpu_bound_gb"]={confirms!r}\n'
        'json.dump({"job_id":r["job_id"],"status":"succeeded","diagnostics":d},open(a.response,"w"))\n',
        encoding="utf-8",
    )
    readings = iter([{"device": {"free_gb": 7.3, "used_gb": 0.7}}])
    monkeypatch.setattr("text2model_forge.gpu.gpu_memory_snapshot", lambda: next(readings, {"device": {"free_gb": 0.2, "used_gb": 7.9}}))
    monkeypatch.setattr("text2model_forge.workers.gpu_memory_snapshot", lambda: None)
    request = ExternalWorkerRequest(job_id="small.card", run_id="run", operation_id="geometry.generate_from_rgba",
                                    stage=AssetStage.geometry, inputs=[], input_paths={}, output_directory=str(tmp_path / "output"))
    adapter = SubprocessWorkerAdapter(WorkerManager(tmp_path), load_manifests()["trellis2.4b"], [sys.executable, worker])
    if problem:
        with pytest.raises(ExternalWorkerContractError, match=problem):
            adapter.execute(request)
        return
    answer = adapter.execute(request)
    assert answer.diagnostics["seen"] == "6.55" and answer.diagnostics["host_gpu_bound_gb"] == 6.55
    assert answer.diagnostics["host_gpu_used_before_gb"] == 0.7 and answer.diagnostics["host_gpu_peak_used_gb"] == 7.9
    assert any("7.20 GiB more in use" in warning for warning in answer.warnings)
