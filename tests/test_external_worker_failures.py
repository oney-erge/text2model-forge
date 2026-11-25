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
