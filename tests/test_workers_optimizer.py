from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest
from pydantic import BaseModel, ConfigDict, Field
from patience import PATIENCE

from text2model_forge.gpu import (
    GpuLease,
    GpuLeaseBusy,
    GpuMemoryAdmissionError,
    admit_gpu_memory,
)
from text2model_forge.localdeploy import LocalDeployStructuredClient
from text2model_forge.optimizer import LocalDeployOptimizer
from text2model_forge.schemas import (
    AssetStage,
    EvidenceBundle,
    EvidenceItem,
    OperationDefinition,
    WorkerJob,
)
from text2model_forge.workers import WorkerManager


def test_gpu_lease_is_exclusive_and_releasable(tmp_path) -> None:
    first = GpuLease(tmp_path, run_id="run.one", worker_id="worker.one")
    second = GpuLease(tmp_path, run_id="run.two", worker_id="worker.two")
    first.acquire()
    with pytest.raises(GpuLeaseBusy):
        second.acquire()
    first.release()
    second.acquire()
    second.release()
    assert not second.path.exists()


def test_gpu_admission_uses_live_free_memory_and_explicit_headroom() -> None:
    snapshot = {
        "device": {"name": "fixture GPU", "total_gb": 8.0, "used_gb": 1.0, "free_gb": 7.0}
    }
    assert admit_gpu_memory(6.0, safety_margin_gb=0.75, snapshot=snapshot) is snapshot
    with pytest.raises(GpuMemoryAdmissionError, match="needs 6.50 GiB plus 0.75 GiB"):
        admit_gpu_memory(6.5, safety_margin_gb=0.75, snapshot=snapshot)


def test_gpu_admission_fails_closed_when_measurement_is_required(monkeypatch) -> None:
    monkeypatch.setattr("text2model_forge.gpu.gpu_memory_snapshot", lambda: None)
    with pytest.raises(GpuMemoryAdmissionError, match="could not be measured"):
        admit_gpu_memory(4.0, require_measurement=True)


def test_worker_manager_captures_output_and_times_out_process_tree(tmp_path, monkeypatch) -> None:
    class FakeProcess:
        pid = 424242

        def __init__(self, command, *, stdout, stderr, **kwargs):
            self.command = command
            self.returncode = None
            self.stdout = stdout
            self.stderr = stderr
            self.wait_count = 0
            stdout.write("worker-ok\n")

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.wait_count += 1
            if "timeout-fixture" in self.command and self.wait_count == 1:
                raise subprocess.TimeoutExpired(self.command, timeout)
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr("text2model_forge.workers.subprocess.Popen", FakeProcess)
    monkeypatch.setattr(
        WorkerManager,
        "_terminate_tree",
        staticmethod(lambda process: process.kill()),
    )
    manager = WorkerManager(tmp_path)
    success = manager.run(
        WorkerJob(
            job_id="worker.success",
            run_id="run.one",
            worker_id="fixture.worker",
            command=[sys.executable, "-c", "print('worker-ok')"],
            cwd=str(tmp_path),
            timeout_seconds=10,
        )
    )
    assert success.return_code == 0
    with open(success.stdout_path, encoding="utf-8") as stdout:
        assert "worker-ok" in stdout.read()

    timed = manager.run(
        WorkerJob(
            job_id="worker.timeout",
            run_id="run.one",
            worker_id="fixture.worker",
            command=[sys.executable, "timeout-fixture"],
            cwd=str(tmp_path),
            timeout_seconds=0.2,
        )
    )
    assert timed.timed_out is True
    assert timed.return_code is not None


def test_worker_manager_cancels_active_job(tmp_path) -> None:
    if os.name == "nt":
        pytest.skip("real child termination requires an isolated Windows service/container boundary")
    manager = WorkerManager(tmp_path)
    job = WorkerJob(
        job_id="worker.cancel",
        run_id="run.one",
        worker_id="fixture.worker",
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=str(tmp_path),
        timeout_seconds=10,
    )
    result = []
    thread = threading.Thread(target=lambda: result.append(manager.run(job)))
    thread.start()
    deadline = time.monotonic() + PATIENCE
    while not manager.cancel(job.job_id):
        if time.monotonic() >= deadline:
            pytest.fail("worker never became active")
        time.sleep(0.02)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result[0].cancelled is True


def test_optimizer_accepts_only_registered_operations() -> None:
    operation = OperationDefinition(
        operation_id="geometry.smooth",
        worker_id="blender",
        stages=[AssetStage.geometry],
        description="Smooth an allowlisted region.",
        output_media_type="model/gltf-binary",
    )
    evidence = EvidenceBundle(
        evidence_id="geometry.shoulder.v1",
        stage=AssetStage.geometry,
        goal="Remove the shoulder spike while preserving silhouette.",
        items=[EvidenceItem(artifact_id="render.front", role="front_render")],
    )

    def sender(payload):
        prompt = payload["messages"][0]["content"][0]["text"]
        assert "previous accepted and current attempted" in prompt
        assert "hard numeric verdict is authoritative" in prompt
        proposal = {
            "schema_version": 1,
            "goal_satisfied": False,
            "technical_score": 0.8,
            "observations": [{"region": "shoulder", "issue": "spike", "severity": 0.7}],
            "root_causes": [{"cause": "surface noise", "probability": 0.8}],
            "proposals": [
                {
                    "schema_version": 1,
                    "proposal_id": "proposal.shoulder.1",
                    "operation_id": "geometry.smooth",
                    "stage": AssetStage.geometry.value,
                    "input_artifact_ids": ["mesh.v1"],
                    "parameters": {"region": "shoulder"},
                    "rationale": "Localized deterministic repair.",
                }
            ],
            "preserve": ["silhouette"],
            "confidence": 0.8,
            "request_human_review": False,
            "comparison": {
                "preferred": "current",
                "visual_delta": 0.2,
                "reason": "The current shoulder silhouette is less pinched.",
            },
        }
        return {"choices": [{"message": {"content": json.dumps(proposal)}}]}

    client = LocalDeployStructuredClient(sender=sender)
    decision = LocalDeployOptimizer(client=client).diagnose(evidence, [operation])
    assert decision.proposals[0].operation_id == "geometry.smooth"
    assert decision.comparison is not None
    assert decision.comparison.preferred == "current"
    assert decision.comparison.visual_delta == 0.2

    def bad_sender(payload):
        bad = json.loads(sender(payload)["choices"][0]["message"]["content"])
        bad["proposals"][0]["operation_id"] = "arbitrary.execute_code"
        return {"choices": [{"message": {"content": json.dumps(bad)}}]}

    with pytest.raises(ValueError, match="unregistered"):
        LocalDeployOptimizer(client=LocalDeployStructuredClient(sender=bad_sender)).diagnose(
            evidence, [operation]
        )


def test_optimizer_rejects_out_of_bounds_registered_parameters() -> None:
    class BoundedParameters(BaseModel):
        model_config = ConfigDict(extra="forbid")
        delta_fraction: float = Field(ge=-0.025, le=0.025)

    operation = OperationDefinition(
        operation_id="rig.adjust_landmark_pair",
        worker_id="blender",
        stages=[AssetStage.rig],
        description="Move a landmark pair in a bounded trust region.",
        output_media_type="application/json",
        parameter_schema=BoundedParameters.model_json_schema(),
    )
    evidence = EvidenceBundle(
        evidence_id="rig.shoulders.v1",
        stage=AssetStage.rig,
        goal="Reduce shoulder compression.",
        items=[EvidenceItem(artifact_id="rig.shoulders.front", role="stress_render")],
    )

    def sender(payload):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "schema_version": 1,
                                "goal_satisfied": False,
                                "technical_score": 0.5,
                                "proposals": [
                                    {
                                        "schema_version": 1,
                                        "proposal_id": "proposal.shoulders.1",
                                        "operation_id": "rig.adjust_landmark_pair",
                                        "stage": AssetStage.rig.value,
                                        "input_artifact_ids": ["rig.shoulders.front"],
                                        "parameters": {"delta_fraction": 0.2},
                                        "rationale": "Too large on purpose.",
                                    }
                                ],
                                "confidence": 0.9,
                            }
                        )
                    }
                }
            ]
        }

    optimizer = LocalDeployOptimizer(client=LocalDeployStructuredClient(sender=sender))
    with pytest.raises(ValueError, match="invalid parameters"):
        optimizer.diagnose(
            evidence,
            [operation],
            parameter_models={"rig.adjust_landmark_pair": BoundedParameters},
        )


def test_optimizer_repairs_one_semantically_invalid_parameter_response() -> None:
    class JointParameters(BaseModel):
        model_config = ConfigDict(extra="forbid")
        joint_pair: str = Field(pattern=r"^(shoulders|knees)$")

    operation = OperationDefinition(
        operation_id="skin.redistribute_joint_pair_weights",
        worker_id="blender",
        stages=[AssetStage.rig],
        description="Transfer bounded joint weights.",
        output_media_type="application/json",
        parameter_schema=JointParameters.model_json_schema(),
    )
    evidence = EvidenceBundle(
        evidence_id="rig.weights.v1",
        stage=AssetStage.rig,
        goal="Reduce shoulder compression.",
        items=[EvidenceItem(artifact_id="rig.weights.front", role="stress_render")],
    )
    calls = 0

    def sender(payload):
        nonlocal calls
        calls += 1
        joint_pair = "legs" if calls == 1 else "shoulders"
        if calls == 2:
            correction = payload["messages"][0]["content"][-1]["text"]
            assert "preceding decision was rejected" in correction
            assert "joint_pair" in correction
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "schema_version": 1,
                                "goal_satisfied": False,
                                "technical_score": 0.6,
                                "proposals": [
                                    {
                                        "schema_version": 1,
                                        "proposal_id": "proposal.weights.1",
                                        "operation_id": operation.operation_id,
                                        "stage": AssetStage.rig.value,
                                        "input_artifact_ids": ["rig.weights.front"],
                                        "parameters": {"joint_pair": joint_pair},
                                        "rationale": "Bounded correction.",
                                    }
                                ],
                                "confidence": 0.7,
                            }
                        )
                    }
                }
            ]
        }

    optimizer = LocalDeployOptimizer(client=LocalDeployStructuredClient(sender=sender))
    decision = optimizer.diagnose(
        evidence,
        [operation],
        parameter_models={operation.operation_id: JointParameters},
    )
    assert calls == 2
    assert decision.proposals[0].parameters["joint_pair"] == "shoulders"


def test_a_job_that_can_hold_itself_back_is_admitted_for_what_is_free() -> None:
    """A card with 8 GB refused a worker that keeps one 2.6 GB part of its model on it at a time."""
    from text2model_forge.gpu import admit_gpu_job

    small = {"device": {"free_gb": 7.3}}
    assert admit_gpu_job(24.0, least_bound_gb=6.0, safety_margin_gb=0.75, snapshot=small) == (small, 6.55)
    large = {"device": {"free_gb": 31.0}}
    assert admit_gpu_job(24.0, least_bound_gb=6.0, safety_margin_gb=0.75, snapshot=large) == (large, None)
    with pytest.raises(GpuMemoryAdmissionError, match="or 6.00 GiB if it keeps one part"):
        admit_gpu_job(24.0, least_bound_gb=6.0, safety_margin_gb=0.75, snapshot={"device": {"free_gb": 6.5}})
    with pytest.raises(GpuMemoryAdmissionError, match="job needs 24.00 GiB plus"):
        admit_gpu_job(24.0, safety_margin_gb=0.75, snapshot=small)


@pytest.mark.parametrize(("free", "bound"), [(7.3, "6.55"), (31.0, None)])
def test_only_the_admission_tells_a_worker_its_bound(tmp_path, monkeypatch, free, bound) -> None:
    import os

    from text2model_forge.gpu import BOUND_ENV

    seen = {}

    class Process:
        returncode = 0

        def __init__(self, command, env, **kwargs):
            seen.update(env)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("text2model_forge.workers.subprocess.Popen", Process)
    monkeypatch.setattr("text2model_forge.gpu.gpu_memory_snapshot", lambda: {"device": {"free_gb": free, "used_gb": 0.7}})
    monkeypatch.setattr("text2model_forge.workers.gpu_memory_snapshot", lambda: None)
    result = WorkerManager(tmp_path).run(WorkerJob(
        job_id="bound", run_id="run", worker_id="worker", command=["worker"], cwd=str(tmp_path), exclusive_gpu=True,
        gpu_memory_gb=24, gpu_least_bound_gb=6, environment={BOUND_ENV: "99"},
    ))
    assert seen.get(BOUND_ENV) == bound and BOUND_ENV not in os.environ
    assert result.gpu_bound_gb == (float(bound) if bound else None)
    assert result.gpu_admission_required_gb == (float(bound) if bound else 24)


def test_a_worker_knows_where_windows_keeps_its_programs(tmp_path, monkeypatch) -> None:
    """Found on the first run of a worker in WSL that asked Windows for the memory of the card: nvidia-smi.exe
    could not start its library, because the worker's environment did not say where the programs are."""
    seen = {}

    class Process:
        returncode = 0

        def __init__(self, command, env, **kwargs):
            seen.update(env)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setenv("ProgramFiles", "C:/Program Files")
    monkeypatch.setenv("SECRET_OF_THE_OWNER", "x")
    monkeypatch.setattr("text2model_forge.workers.subprocess.Popen", Process)
    WorkerManager(tmp_path).run(WorkerJob(job_id="where", run_id="run", worker_id="worker", command=["worker"], cwd=str(tmp_path)))
    passed = {name.upper(): value for name, value in seen.items()}
    assert passed["PROGRAMFILES"] == "C:/Program Files" and "SECRET_OF_THE_OWNER" not in passed
