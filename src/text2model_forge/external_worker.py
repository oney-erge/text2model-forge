"""Validated file contract for isolated research-worker wrappers."""
from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from .schemas import ExternalWorkerRequest, ExternalWorkerResponse, WorkerJob, WorkerManifest
from .workers import WorkerManager


class ExternalWorkerContractError(RuntimeError):
    pass


class SubprocessWorkerAdapter:
    def __init__(
        self,
        manager: WorkerManager,
        manifest: WorkerManifest,
        command_prefix: list[str | Path],
        *,
        environment: dict[str, str] | None = None,
    ) -> None:
        if manifest.adapter != "subprocess":
            raise ValueError("manifest is not a subprocess worker")
        if not command_prefix:
            raise ValueError("command_prefix is required")
        self.manager = manager
        self.manifest = manifest
        self.command_prefix = [str(item) for item in command_prefix]
        self.environment = environment or {}

    def execute(self, request: ExternalWorkerRequest, *, timeout_seconds: float = 1800) -> ExternalWorkerResponse:
        (response,) = self.execute_all([request], timeout_seconds=timeout_seconds)
        if isinstance(response, ExternalWorkerContractError):
            raise response
        return response

    def execute_all(
        self, requests: list[ExternalWorkerRequest], *, timeout_seconds: float = 1800
    ) -> list[ExternalWorkerResponse | ExternalWorkerContractError]:
        """Run several requests and return one answer for each, in order. A request that failed gives its error.

        A worker whose manifest says ``sessions`` gets them all in one process and loads its model once."""
        if len(requests) > 1 and not self.manifest.sessions:
            return [answer for request in requests for answer in self.execute_all([request], timeout_seconds=timeout_seconds)]
        request = requests[0]
        shared = {(r.run_id, r.device_policy, r.gpu_safety_margin_gb) for r in requests}
        if len(shared) > 1:
            raise ValueError("requests of one session must share their run and device policy")
        envelope = self.manifest.capability.gpu_memory
        if (
            request.device_policy == "strict_device_only"
            and self.manifest.capability.requires_gpu
            and (
                envelope is None
                or envelope.status != "measured"
                or envelope.cpu_compute_allowed
            )
        ):
            raise ExternalWorkerContractError(
                f"worker {self.manifest.capability.worker_id} has no measured, GPU-only memory envelope; "
                "strict-device execution is blocked until the entire worker is qualified"
            )
        roots = [self._job_root(r) for r in requests]
        pairs = []
        for one, root in zip(requests, roots):
            (root / "request.json").write_text(one.model_dump_json(indent=2), encoding="utf-8")
            pairs += ["--request", str(root / "request.json"), "--response", str(root / "response.json")]
        result = self.manager.run(
            WorkerJob(
                job_id=request.job_id,
                run_id=request.run_id,
                worker_id=self.manifest.capability.worker_id,
                command=[*self.command_prefix, *pairs],
                cwd=str(roots[0]),
                timeout_seconds=timeout_seconds * len(requests),
                exclusive_gpu=self.manifest.capability.exclusive_gpu,
                gpu_memory_gb=(
                    envelope.peak_vram_gb
                    if envelope is not None
                    else None
                ),
                gpu_safety_margin_gb=request.gpu_safety_margin_gb,
                require_gpu_measurement=(
                    request.device_policy in {"gpu_compute_only", "strict_device_only"}
                    and self.manifest.capability.requires_gpu
                ),
                device_policy=request.device_policy,
                environment=self.environment,
            )
        )
        answers = []
        for one, root in zip(requests, roots):
            try:
                # A session that broke off has still finished the requests before that.
                finished = len(requests) > 1 and (root / "response.json").is_file()
                answers.append(self._accept(one, root / "response.json", None if finished else result))
            except ExternalWorkerContractError as reason:
                answers.append(reason)
        return answers

    def _job_root(self, request: ExternalWorkerRequest) -> Path:
        job_root = self.manager.workspace / "jobs" / request.job_id
        if job_root.exists():
            # A stage that failed before producing output retries under the same job id. Keep the earlier attempt's
            # files and give this one its own folder; refusing made every Resume of that stage fail the same way.
            retry = 2
            while (job_root.parent / f"{request.job_id}.retry-{retry}").exists():
                retry += 1
            job_root = job_root.parent / f"{request.job_id}.retry-{retry}"
        job_root.mkdir(parents=True, exist_ok=False)
        return job_root

    def _accept(self, request: ExternalWorkerRequest, response_path: Path, result) -> ExternalWorkerResponse:
        if result and (result.timed_out or result.cancelled or result.return_code != 0):
            detail = ""
            if not result.timed_out and not result.cancelled and response_path.is_file():
                try:
                    failed = ExternalWorkerResponse.model_validate_json(response_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, ValidationError):
                    failed = None
                if failed is not None and failed.job_id == request.job_id and failed.status == "failed" and failed.error:
                    detail = f"; {failed.error.splitlines()[0][:500]}"
            raise ExternalWorkerContractError(
                f"worker failed: return_code={result.return_code} timed_out={result.timed_out} "
                f"cancelled={result.cancelled}{detail}; logs: {result.stdout_path}, {result.stderr_path}"
            )
        if not response_path.exists():
            raise ExternalWorkerContractError("worker exited successfully without response.json")
        response = ExternalWorkerResponse.model_validate_json(response_path.read_text(encoding="utf-8"))
        if response.job_id != request.job_id:
            raise ExternalWorkerContractError("worker response job_id mismatch")
        if response.status != "succeeded":
            raise ExternalWorkerContractError(response.error or f"worker status is {response.status}")
        output_root = Path(request.output_directory).resolve()
        for output in response.outputs:
            path = Path(output.path).resolve()
            if output_root != path and output_root not in path.parents:
                raise ExternalWorkerContractError("worker output escapes its declared output directory")
            if not path.is_file():
                raise ExternalWorkerContractError(f"declared worker output does not exist: {path}")
        return response
