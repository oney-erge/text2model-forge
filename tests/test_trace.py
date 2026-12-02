"""The run trace: what each step cost, and the profile built from it."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import BaseModel

import text2model_forge.gpu_drawing as gpu_drawing
from test_autonomy_pipeline import blender_machine_config, build, wait_for_completion  # noqa: F401  (fixture)
from test_studio import CHAIR_DESCRIPTION
from text2model_forge import trace
from text2model_forge.localdeploy import LocalDeployStructuredClient
from text2model_forge.run_profile import format_profile, profile_run


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_spans_nest_time_and_keep_errors(tmp_path: Path) -> None:
    with trace.activate(tmp_path / "trace.jsonl"):
        with trace.span("stage", "D3") as span:
            span["iteration"] = 2
            trace.record("blender", "render", 0.5, view="front")
        with pytest.raises(RuntimeError):
            with trace.span("worker", "blender.repair"):
                raise RuntimeError("gate failed")
    render, stage, worker = rows(tmp_path / "trace.jsonl")
    assert render["parent"] == stage["id"] and stage["iteration"] == 2 and stage["seconds"] >= 0
    assert worker["status"] == "error" and "gate failed" in worker["error"]


def test_without_an_active_trace_nothing_is_written(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(trace.ENV_PATH, raising=False)
    with trace.span("stage", "D1"):
        trace.record("blender", "render", 1)
    assert list(tmp_path.iterdir()) == []


def test_blender_lines_and_subprocess_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(trace.ENV_PATH, raising=False)
    output = 'noise\nTEXT2MODEL_FORGE_TRACE {"kind": "blender", "name": "render", "seconds": 0.25, "view": "back"}\nTEXT2MODEL_FORGE_TRACE not json\n'
    with trace.activate(tmp_path / "trace.jsonl"):
        assert trace.record_marked_lines(output) == 1
        with trace.span("script", "bake_surface.py"):
            environment = trace.child_environment({})
    assert environment[trace.ENV_PATH] == str(tmp_path / "trace.jsonl") and environment[trace.ENV_PARENT]
    assert rows(tmp_path / "trace.jsonl")[0]["view"] == "back"


class Answer(BaseModel):
    ok: bool


def test_a_model_call_keeps_prompt_answer_and_cost(tmp_path: Path) -> None:
    def sender(payload):
        return {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 7}}

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400}}
    with trace.activate(tmp_path / "trace.jsonl"):
        client = LocalDeployStructuredClient(sender=sender)
        client.request(model="m", messages=[{"role": "user", "content": [{"type": "text", "text": "look"}, image]}], response_model=Answer)
    span = rows(tmp_path / "trace.jsonl")[0]
    assert (span["kind"], span["name"], span["images"], span["prompt_tokens"], span["attempts"]) == ("llm", "Answer", 1, 900, 1)
    call = json.loads((tmp_path / "llm" / span["call"]).read_text(encoding="utf-8"))
    assert call["attempts"][0]["answer"] == '{"ok": true}'
    stored = json.dumps(call["messages"])
    assert "look" in stored and "AAAA" not in stored  # the image is kept as a digest, not inline


def test_calls_recorded_at_the_same_time_never_share_a_file(tmp_path: Path) -> None:
    """Requirements are judged four at a time: numbering files by counting them gave two calls one name, and one
    record was lost."""
    with trace.activate(tmp_path / "trace.jsonl") as active:
        first, second = active.next_llm_path(), active.next_llm_path()
    assert first != second and first.parent == tmp_path / "llm"


def test_a_run_records_every_stage_and_its_profile_accounts_for_them(tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        store, coordinator, worker = build(tmp_path, executor)
        store.create("traced", CHAIR_DESCRIPTION, {"autonomy": {"level": 3}})
        coordinator.submit("traced")
        run = wait_for_completion(store, "traced")
    assert run.state == "completed", [(s.stage_id, s.error) for s in run.stages if s.error]
    report = profile_run(store.run_root("traced"))
    assert {"D0", "D1", "D2", "D3", "D10"} <= set(report["stages"])
    assert report["stages"]["D3"]["attempts"] >= 1
    assert any(item["step"] == "worker: blender.repair" for item in report["steps"])
    text = format_profile(report)
    assert "D3" in text and "Slowest steps" in text


@pytest.mark.parametrize(("wsl", "preset", "expected"), [
    (True, {}, {"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA", "LD_LIBRARY_PATH": "/usr/lib/wsl/lib"}),
    (True, {"GALLIUM_DRIVER": "llvmpipe", "LD_LIBRARY_PATH": "/opt/x"}, {"LD_LIBRARY_PATH": "/usr/lib/wsl/lib:/opt/x"}),
    (False, {}, {}),
])
def test_wsl_makes_blender_draw_on_the_gpu(tmp_path: Path, monkeypatch, wsl: bool, preset: dict, expected: dict) -> None:
    """The clean container drew every review image in software: 13 s each instead of 0.4 s."""
    monkeypatch.setattr(gpu_drawing.sys, "platform", "linux")
    if wsl:
        (tmp_path / "dev").mkdir()
        (tmp_path / "dev" / "dxg").write_bytes(b"")
        (tmp_path / "usr/lib/wsl/lib").mkdir(parents=True)
        (tmp_path / "usr/lib/wsl/lib/libd3d12.so").write_bytes(b"")
    assert gpu_drawing.wsl_gpu_drawing_environment(preset, root=tmp_path) == expected


def test_structured_calls_turn_hidden_reasoning_off_unless_asked() -> None:
    """qwen3.5:9b thinks by default: live, every call ran to its token limit and retried, 8-20 s each."""
    from text2model_forge.localdeploy import LocalDeployStructuredClient
    from text2model_forge.schemas import StrictModel

    class Answer(StrictModel):
        ok: bool

    sent: list[dict] = []

    def sender(payload):
        sent.append(payload)
        return {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}], "usage": {}}

    client = LocalDeployStructuredClient(sender=sender)
    messages = [{"role": "user", "content": "ok?"}]
    client.request(model="m", messages=messages, response_model=Answer)
    client.complete(model="m", messages=messages)
    client.request(model="m", messages=messages, response_model=Answer, reasoning_effort=None)
    assert [payload.get("reasoning_effort") for payload in sent] == ["none", "none", None]
